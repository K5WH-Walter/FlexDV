"""NXDN 4800 (6.25 kHz) air interface, bit-exact with MMDVMHost (NXDNLICH,
NXDNSACCH, NXDNFACCH1, NXDNAudio, NXDNCRC, NXDNControl scrambler; G4KLX,
GPL-2.0).  Voice-call message layout as DroidStar (AD8DP).

Frame, 80 ms = 192 symbols = 48 bytes, bits MSB first, 2 bits per symbol:
  FSW    20 bits  CD F5 9
  LICH   16 bits  8 info bits, each followed by a 1
  SACCH  60 bits  26 bits (struct 2, RAN 6, 18 data) + CRC6 -> K=5 conv -> puncture -> interleave
  then either 2 x FACCH1 (144 bits: 80 bits + CRC12 -> conv -> puncture -> interleave)
  or 4 x VCH (72 bits: AMBE+2 3600 with FEC - Golay(24,12), Golay(23,12) + PRNG)
Everything after the FSW is XORed with a fixed scrambler pattern.
A call is: header frames (FACCH1 = VCALL), voice frames whose SACCH carries the
VCALL in four 18-bit parts (structure 3,2,1,0), then a TX_REL frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nxdn_tables import PRNG, SCRAMBLER
from .ysflib import (bits_msb, bytes_msb, bytes_to_symbols, golay24_decode, golay24_encode,  # noqa: F401
                     symbols_to_soft_bits, viterbi, conv_encode, _rem23, _GOLAY_FIX)

FSW = bytes((0xCD, 0xF5, 0x90))
FSW_SYMBOLS = bytes_to_symbols(FSW)[:10]
FRAME_BYTES, FRAME_SYMBOLS = 48, 192
LICH_OFF, SACCH_OFF, BODY_OFF = 20, 36, 96

RFCT_RDCH = 2
USC_SACCH_NS, USC_SACCH_SS = 0, 2
STEAL_FACCH, STEAL_NONE = 0, 3
DIR_INBOUND = 0
MSG_VCALL, MSG_TX_REL, MSG_IDLE = 0x01, 0x08, 0x10
SACCH_IDLE = bytes((MSG_IDLE, 0, 0))

# ---- small CRCs (bitwise, as NXDNCRC) -------------------------------------
def _crc(bits: np.ndarray, init: int, poly: int, width: int) -> int:
    crc, top = init, 1 << (width - 1)
    for b in bits:
        fb = bool(b) ^ bool(crc & top)
        crc = (crc << 1) & ((1 << width) - 1)
        if fb:
            crc ^= poly
    return crc


def crc6(bits) -> int:
    return _crc(bits, 0x3F, 0x27, 6)


def crc12(bits) -> int:
    return _crc(bits, 0xFFF, 0x80F, 12)


def _int_bits(v: int, n: int) -> np.ndarray:
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


# ---- LICH ---------------------------------------------------------------------
def lich_byte(rfct: int, fct: int, option: int, direction: int = DIR_INBOUND) -> int:
    b = (rfct & 3) << 6 | (fct & 3) << 4 | (option & 3) << 2 | (direction & 1) << 1
    if b & 0xF0 in (0x80, 0xB0):
        b |= 1
    return b


def lich_encode(bits: np.ndarray, lich: int) -> None:
    for i in range(8):
        bits[LICH_OFF + 2 * i] = (lich >> (7 - i)) & 1
        bits[LICH_OFF + 2 * i + 1] = 1


def lich_decode(soft: np.ndarray) -> int | None:
    v = 0
    for i in range(8):
        v = (v << 1) | int(soft[LICH_OFF + 2 * i] > 0)
    ok = (v & 1) == (1 if v & 0xF0 in (0x80, 0xB0) else 0)
    return v if ok else None


# ---- SACCH -----------------------------------------------------------------------
SACCH_IL = np.array([i * 5 + j for j in range(5) for i in range(12)])          # 0,5,10,..,1,6,..
SACCH_PUNCT = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71)


def sacch_encode(bits: np.ndarray, ran: int, structure: int, data18: bytes) -> None:
    d = np.zeros(26, dtype=np.uint8)
    d[0:2] = _int_bits(structure, 2)
    d[2:8] = _int_bits(ran, 6)
    d[8:26] = bits_msb(data18)[:18]
    m = np.concatenate([d, _int_bits(crc6(d), 6), np.zeros(4, dtype=np.uint8)])   # 36 incl. tail
    coded = conv_encode(m)                                                        # 72
    keep = np.array([i for i in range(72) if i not in SACCH_PUNCT])
    bits[SACCH_OFF + SACCH_IL] = coded[keep]


def _depuncture(soft: np.ndarray, total: int, punct) -> np.ndarray:
    out = np.zeros(total, dtype=np.float32)
    keep = np.array([i for i in range(total) if i not in set(punct)])
    out[keep] = soft
    return out


def sacch_decode(soft: np.ndarray) -> tuple[tuple[int, int, bytes] | None, float]:
    s = soft[SACCH_OFF + SACCH_IL]
    bits, metric = viterbi(_depuncture(s, 72, SACCH_PUNCT), 32)
    if crc6(bits[:26]) != int("".join(map(str, bits[26:32])), 2):
        return None, metric
    structure = int(bits[0]) << 1 | int(bits[1])
    ran = int("".join(map(str, bits[2:8])), 2)
    return (structure, ran, bytes_msb(np.concatenate([bits[8:26], np.zeros(6, dtype=np.uint8)]))), metric


# ---- FACCH1 --------------------------------------------------------------------------
FACCH1_IL = np.array([i * 9 + j for j in range(9) for i in range(16)])
FACCH1_PUNCT = tuple(range(1, 192, 4))


def facch1_encode(bits: np.ndarray, offset: int, data10: bytes) -> None:
    d = bits_msb(bytes(data10).ljust(10, b"\x00")[:10])
    m = np.concatenate([d, _int_bits(crc12(d), 12), np.zeros(4, dtype=np.uint8)])   # 96 incl. tail
    coded = conv_encode(m)                                                          # 192
    keep = np.array([i for i in range(192) if i not in FACCH1_PUNCT])
    bits[offset + FACCH1_IL] = coded[keep]


def facch1_decode(soft: np.ndarray, offset: int) -> tuple[bytes | None, float]:
    s = soft[offset + FACCH1_IL]
    bits, metric = viterbi(_depuncture(s, 192, FACCH1_PUNCT), 92)
    if crc12(bits[:80]) != int("".join(map(str, bits[80:92])), 2):
        return None, metric
    return bytes_msb(bits[:80]), metric


# ---- layer 3 voice-call message -------------------------------------------------------
@dataclass
class VCall:
    src: int
    dst: int
    group: bool = True
    msg: int = MSG_VCALL
    # option bytes as a real radio sends them (byte 1 CC option, byte 2 call type +
    # voice option, bytes 7-9 cipher/key); None = DroidStar's defaults
    template: bytes | None = None

    def to_bytes(self) -> bytes:
        t = self.template if self.template and len(self.template) >= 10 else None
        b1 = t[1] if t else 0x00
        b2 = t[2] if t else (0x20 if self.group else 0x80)
        tail = bytes(t[7:10]) if t else b"\x00\x00\x00"
        return bytes((self.msg & 0x3F, b1, b2, self.src >> 8 & 0xFF, self.src & 0xFF,
                      self.dst >> 8 & 0xFF, self.dst & 0xFF)) + tail

    @classmethod
    def from_bytes(cls, b: bytes) -> "VCall":
        return cls(src=b[3] << 8 | b[4], dst=b[5] << 8 | b[6], group=not (b[2] & 0x80), msg=b[0] & 0x3F,
                   template=bytes(b[:10]))

    def sacch_part(self, k: int) -> bytes:
        """The k-th (0..3) 18-bit piece carried by the SACCH of voice frames."""
        bits = bits_msb(self.to_bytes())[18 * k:18 * k + 18]
        return bytes_msb(np.concatenate([bits, np.zeros(6, dtype=np.uint8)]))


# ---- voice channel (MMDVMHost NXDNAudio) -------------------------------------------
A_TABLE = np.array((0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 1, 5, 9, 13, 17, 21))
B_TABLE = np.array((25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42))
C_TABLE = np.array((46, 50, 54, 58, 62, 66, 70, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71))


def _bits_int(b) -> int:
    v = 0
    for x in b:
        v = (v << 1) | int(x)
    return v


def vch_encode(u49: np.ndarray) -> np.ndarray:
    """49 voice bits (12 + 12 + 25, the order Fusion and the NXDN network use) -> 72 air bits."""
    a0, b0, c0 = _bits_int(u49[:12]), _bits_int(u49[12:24]), _bits_int(u49[24:49])
    a = golay24_encode(a0)
    c23 = (b0 << 11) | _rem23(b0 << 11)
    b = c23 ^ (PRNG[a0] >> 1)
    out = np.zeros(72, dtype=np.uint8)
    out[A_TABLE] = _int_bits(a, 24)
    out[B_TABLE] = _int_bits(b, 23)
    out[C_TABLE] = _int_bits(c0, 25)
    return out


def vch_decode(soft72: np.ndarray) -> tuple[np.ndarray, int]:
    """-> (49 voice bits, number of Golay corrections)."""
    hard = (np.asarray(soft72) > 0).astype(np.uint8)
    a = _bits_int(hard[A_TABLE])
    a0 = golay24_decode(a)
    fixes = int(golay24_encode(a0) != a)
    b = _bits_int(hard[B_TABLE]) ^ (PRNG[a0] >> 1)
    err = _GOLAY_FIX.get(_rem23(b), 0)
    fixes += int(err != 0)
    b0 = (b ^ err) >> 11
    c0 = _bits_int(hard[C_TABLE])
    return np.concatenate([_int_bits(a0, 12), _int_bits(b0, 12), _int_bits(c0, 25)]), fixes


# ---- whole frames ---------------------------------------------------------------------
def _finish(bits: np.ndarray) -> bytes:
    raw = bytearray(bytes_msb(bits))
    raw[0:3] = bytes(a | b for a, b in zip(raw[0:3], FSW))
    return bytes(a ^ s for a, s in zip(raw, SCRAMBLER))


def header_frame(ran: int, call: VCall) -> bytes:
    bits = np.zeros(384, dtype=np.uint8)
    lich_encode(bits, lich_byte(RFCT_RDCH, USC_SACCH_NS, STEAL_FACCH))
    sacch_encode(bits, ran, 0, SACCH_IDLE)
    facch1_encode(bits, BODY_OFF, call.to_bytes())
    facch1_encode(bits, BODY_OFF + 144, call.to_bytes())
    return _finish(bits)


def voice_frame(ran: int, call: VCall, part: int, u49s: list[np.ndarray]) -> bytes:
    """part 0..3 = position in the SACCH superframe (structure 3,2,1,0)."""
    bits = np.zeros(384, dtype=np.uint8)
    lich_encode(bits, lich_byte(RFCT_RDCH, USC_SACCH_SS, STEAL_NONE))
    sacch_encode(bits, ran, 3 - part, call.sacch_part(part))
    for k in range(4):
        bits[BODY_OFF + 72 * k:BODY_OFF + 72 * (k + 1)] = vch_encode(u49s[k])
    return _finish(bits)


def descramble_soft(soft384: np.ndarray) -> np.ndarray:
    """Undo the scrambler on soft bits (+ = 1)."""
    s = bits_msb(SCRAMBLER).astype(np.float32)
    return np.asarray(soft384, dtype=np.float32) * (1 - 2 * s)


# ---- network form (NXDNReflector / MMDVMHost's NXDN network: 33 bytes) ------------------
# [0] LICH byte, [1..4] SACCH (structure 2 + RAN 6 + 18 data bits), then 28 bytes:
# header/trailer: the FACCH1 layer-3 message at 5 and again at 19 (14-byte slots);
# voice: AMBE frames 1+2 packed back to back (98 bits) at 5, frames 3+4 at 19,
# each 49 bits in air order (the u of vch_encode/vch_decode).
def _sacch_raw(ran: int, structure: int, data18: bytes) -> bytes:
    d = np.concatenate([_int_bits(structure, 2), _int_bits(ran, 6), bits_msb(data18)[:18],
                        np.zeros(6, dtype=np.uint8)])
    return bytes_msb(d)


def _pack98(u_a: np.ndarray, u_b: np.ndarray) -> bytes:
    bits = np.zeros(112, dtype=np.uint8)
    bits[0:49] = np.asarray(u_a, dtype=np.uint8)[:49]
    bits[49:98] = np.asarray(u_b, dtype=np.uint8)[:49]
    return bytes_msb(bits)


def net_header(ran: int, call: VCall) -> bytes:
    """VCALL header or (call.msg = MSG_TX_REL) trailer."""
    l3 = call.to_bytes().ljust(14, b"\x00")[:14]
    return (bytes((lich_byte(RFCT_RDCH, USC_SACCH_NS, STEAL_FACCH),)) + _sacch_raw(ran, 0, SACCH_IDLE)
            + l3 + l3)


def net_voice(ran: int, call: VCall, part: int, u49s: list[np.ndarray]) -> bytes:
    return (bytes((lich_byte(RFCT_RDCH, USC_SACCH_SS, STEAL_NONE),))
            + _sacch_raw(ran, 3 - part, call.sacch_part(part))
            + _pack98(u49s[0], u49s[1]) + _pack98(u49s[2], u49s[3]))


def net_parse(d33: bytes):
    """-> ("header", VCall) | ("voice", [4 x u49]) | (None, None)."""
    d = bytes(d33)
    if len(d) < 33:
        return None, None
    lich = d[0]
    rfct, fct, option = lich >> 6, (lich >> 4) & 3, (lich >> 2) & 3
    if rfct != RFCT_RDCH:
        return None, None
    if fct == USC_SACCH_NS and option == STEAL_FACCH:
        return "header", VCall.from_bytes(d[5:15])
    if fct == USC_SACCH_SS and option == STEAL_NONE:
        a, b = bits_msb(d[5:19]), bits_msb(d[19:33])
        return "voice", [a[0:49], a[49:98], b[0:49], b[49:98]]
    return None, None
