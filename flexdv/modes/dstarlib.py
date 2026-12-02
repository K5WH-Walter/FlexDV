"""D-Star air-interface framing (JARL spec), bit-exact with MMDVM.

Bits go on the air least-significant bit of each byte first; a 1 bit is
the negative frequency deviation.  Interleave and scramble tables are taken
from MMDVM (DStarTX.cpp, G4KLX / CA6JAU, GPL-2.0-or-later).

  preamble  0xAA... (0101...)            bit sync, >= 64 bits
  frame sync 0xEA 0xA6 + 4 zero bits     15-bit sync, header follows
  header    660 bits: 41 bytes + CRC -> rate-1/2 K=3 conv code -> interleave -> scramble
  voice     12 bytes per 20 ms: 9 AMBE + 3 slow data; every 21st frame
            carries the data sync 0x55 0x2D 0x16 instead of slow data
  end       0x55 0x55 0x55 0x55 0xC8 0x7A
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Generated from MMDVM DStarTX.cpp (G4KLX, CA6JAU; GPL-2.0-or-later)
# INTERLEAVE_POS[i] = (byte, bit) of conv-coded bit i in the 83-byte air header, bit = 1<<bit
INTERLEAVE_TX = (
    (0, 4), (4, 0), (7, 4), (11, 0), (14, 4), (18, 0), (21, 4), (25, 0), (28, 4), (32, 0), (35, 4), (39, 0),
    (42, 4), (45, 7), (49, 2), (52, 5), (56, 0), (59, 3), (62, 6), (66, 1), (69, 4), (72, 7), (76, 2), (79, 5),
    (0, 5), (4, 1), (7, 5), (11, 1), (14, 5), (18, 1), (21, 5), (25, 1), (28, 5), (32, 1), (35, 5), (39, 1),
    (42, 5), (46, 0), (49, 3), (52, 6), (56, 1), (59, 4), (62, 7), (66, 2), (69, 5), (73, 0), (76, 3), (79, 6),
    (0, 6), (4, 2), (7, 6), (11, 2), (14, 6), (18, 2), (21, 6), (25, 2), (28, 6), (32, 2), (35, 6), (39, 2),
    (42, 6), (46, 1), (49, 4), (52, 7), (56, 2), (59, 5), (63, 0), (66, 3), (69, 6), (73, 1), (76, 4), (79, 7),
    (0, 7), (4, 3), (7, 7), (11, 3), (14, 7), (18, 3), (21, 7), (25, 3), (28, 7), (32, 3), (35, 7), (39, 3),
    (42, 7), (46, 2), (49, 5), (53, 0), (56, 3), (59, 6), (63, 1), (66, 4), (69, 7), (73, 2), (76, 5), (80, 0),
    (1, 0), (4, 4), (8, 0), (11, 4), (15, 0), (18, 4), (22, 0), (25, 4), (29, 0), (32, 4), (36, 0), (39, 4),
    (43, 0), (46, 3), (49, 6), (53, 1), (56, 4), (59, 7), (63, 2), (66, 5), (70, 0), (73, 3), (76, 6), (80, 1),
    (1, 1), (4, 5), (8, 1), (11, 5), (15, 1), (18, 5), (22, 1), (25, 5), (29, 1), (32, 5), (36, 1), (39, 5),
    (43, 1), (46, 4), (49, 7), (53, 2), (56, 5), (60, 0), (63, 3), (66, 6), (70, 1), (73, 4), (76, 7), (80, 2),
    (1, 2), (4, 6), (8, 2), (11, 6), (15, 2), (18, 6), (22, 2), (25, 6), (29, 2), (32, 6), (36, 2), (39, 6),
    (43, 2), (46, 5), (50, 0), (53, 3), (56, 6), (60, 1), (63, 4), (66, 7), (70, 2), (73, 5), (77, 0), (80, 3),
    (1, 3), (4, 7), (8, 3), (11, 7), (15, 3), (18, 7), (22, 3), (25, 7), (29, 3), (32, 7), (36, 3), (39, 7),
    (43, 3), (46, 6), (50, 1), (53, 4), (56, 7), (60, 2), (63, 5), (67, 0), (70, 3), (73, 6), (77, 1), (80, 4),
    (1, 4), (5, 0), (8, 4), (12, 0), (15, 4), (19, 0), (22, 4), (26, 0), (29, 4), (33, 0), (36, 4), (40, 0),
    (43, 4), (46, 7), (50, 2), (53, 5), (57, 0), (60, 3), (63, 6), (67, 1), (70, 4), (73, 7), (77, 2), (80, 5),
    (1, 5), (5, 1), (8, 5), (12, 1), (15, 5), (19, 1), (22, 5), (26, 1), (29, 5), (33, 1), (36, 5), (40, 1),
    (43, 5), (47, 0), (50, 3), (53, 6), (57, 1), (60, 4), (63, 7), (67, 2), (70, 5), (74, 0), (77, 3), (80, 6),
    (1, 6), (5, 2), (8, 6), (12, 2), (15, 6), (19, 2), (22, 6), (26, 2), (29, 6), (33, 2), (36, 6), (40, 2),
    (43, 6), (47, 1), (50, 4), (53, 7), (57, 2), (60, 5), (64, 0), (67, 3), (70, 6), (74, 1), (77, 4), (80, 7),
    (1, 7), (5, 3), (8, 7), (12, 3), (15, 7), (19, 3), (22, 7), (26, 3), (29, 7), (33, 3), (36, 7), (40, 3),
    (43, 7), (47, 2), (50, 5), (54, 0), (57, 3), (60, 6), (64, 1), (67, 4), (70, 7), (74, 2), (77, 5), (81, 0),
    (2, 0), (5, 4), (9, 0), (12, 4), (16, 0), (19, 4), (23, 0), (26, 4), (30, 0), (33, 4), (37, 0), (40, 4),
    (44, 0), (47, 3), (50, 6), (54, 1), (57, 4), (60, 7), (64, 2), (67, 5), (71, 0), (74, 3), (77, 6), (81, 1),
    (2, 1), (5, 5), (9, 1), (12, 5), (16, 1), (19, 5), (23, 1), (26, 5), (30, 1), (33, 5), (37, 1), (40, 5),
    (44, 1), (47, 4), (50, 7), (54, 2), (57, 5), (61, 0), (64, 3), (67, 6), (71, 1), (74, 4), (77, 7), (81, 2),
    (2, 2), (5, 6), (9, 2), (12, 6), (16, 2), (19, 6), (23, 2), (26, 6), (30, 2), (33, 6), (37, 2), (40, 6),
    (44, 2), (47, 5), (51, 0), (54, 3), (57, 6), (61, 1), (64, 4), (67, 7), (71, 2), (74, 5), (78, 0), (81, 3),
    (2, 3), (5, 7), (9, 3), (12, 7), (16, 3), (19, 7), (23, 3), (26, 7), (30, 3), (33, 7), (37, 3), (40, 7),
    (44, 3), (47, 6), (51, 1), (54, 4), (57, 7), (61, 2), (64, 5), (68, 0), (71, 3), (74, 6), (78, 1), (81, 4),
    (2, 4), (6, 0), (9, 4), (13, 0), (16, 4), (20, 0), (23, 4), (27, 0), (30, 4), (34, 0), (37, 4), (41, 0),
    (44, 4), (47, 7), (51, 2), (54, 5), (58, 0), (61, 3), (64, 6), (68, 1), (71, 4), (74, 7), (78, 2), (81, 5),
    (2, 5), (6, 1), (9, 5), (13, 1), (16, 5), (20, 1), (23, 5), (27, 1), (30, 5), (34, 1), (37, 5), (41, 1),
    (44, 5), (48, 0), (51, 3), (54, 6), (58, 1), (61, 4), (64, 7), (68, 2), (71, 5), (75, 0), (78, 3), (81, 6),
    (2, 6), (6, 2), (9, 6), (13, 2), (16, 6), (20, 2), (23, 6), (27, 2), (30, 6), (34, 2), (37, 6), (41, 2),
    (44, 6), (48, 1), (51, 4), (54, 7), (58, 2), (61, 5), (65, 0), (68, 3), (71, 6), (75, 1), (78, 4), (81, 7),
    (2, 7), (6, 3), (9, 7), (13, 3), (16, 7), (20, 3), (23, 7), (27, 3), (30, 7), (34, 3), (37, 7), (41, 3),
    (44, 7), (48, 2), (51, 5), (55, 0), (58, 3), (61, 6), (65, 1), (68, 4), (71, 7), (75, 2), (78, 5), (82, 0),
    (3, 0), (6, 4), (10, 0), (13, 4), (17, 0), (20, 4), (24, 0), (27, 4), (31, 0), (34, 4), (38, 0), (41, 4),
    (45, 0), (48, 3), (51, 6), (55, 1), (58, 4), (61, 7), (65, 2), (68, 5), (72, 0), (75, 3), (78, 6), (82, 1),
    (3, 1), (6, 5), (10, 1), (13, 5), (17, 1), (20, 5), (24, 1), (27, 5), (31, 1), (34, 5), (38, 1), (41, 5),
    (45, 1), (48, 4), (51, 7), (55, 2), (58, 5), (62, 0), (65, 3), (68, 6), (72, 1), (75, 4), (78, 7), (82, 2),
    (3, 2), (6, 6), (10, 2), (13, 6), (17, 2), (20, 6), (24, 2), (27, 6), (31, 2), (34, 6), (38, 2), (41, 6),
    (45, 2), (48, 5), (52, 0), (55, 3), (58, 6), (62, 1), (65, 4), (68, 7), (72, 2), (75, 5), (79, 0), (82, 3),
    (3, 3), (6, 7), (10, 3), (13, 7), (17, 3), (20, 7), (24, 3), (27, 7), (31, 3), (34, 7), (38, 3), (41, 7),
    (45, 3), (48, 6), (52, 1), (55, 4), (58, 7), (62, 2), (65, 5), (69, 0), (72, 3), (75, 6), (79, 1), (82, 4),
    (3, 4), (7, 0), (10, 4), (14, 0), (17, 4), (21, 0), (24, 4), (28, 0), (31, 4), (35, 0), (38, 4), (42, 0),
    (45, 4), (48, 7), (52, 2), (55, 5), (59, 0), (62, 3), (65, 6), (69, 1), (72, 4), (75, 7), (79, 2), (82, 5),
    (3, 5), (7, 1), (10, 5), (14, 1), (17, 5), (21, 1), (24, 5), (28, 1), (31, 5), (35, 1), (38, 5), (42, 1),
    (45, 5), (49, 0), (52, 3), (55, 6), (59, 1), (62, 4), (65, 7), (69, 2), (72, 5), (76, 0), (79, 3), (82, 6),
    (3, 6), (7, 2), (10, 6), (14, 2), (17, 6), (21, 2), (24, 6), (28, 2), (31, 6), (35, 2), (38, 6), (42, 2),
    (45, 6), (49, 1), (52, 4), (55, 7), (59, 2), (62, 5), (66, 0), (69, 3), (72, 6), (76, 1), (79, 4), (82, 7),
    (3, 7), (7, 3), (10, 7), (14, 3), (17, 7), (21, 3), (24, 7), (28, 3), (31, 7), (35, 3), (38, 7), (42, 3),
)
SCRAMBLE_TX = bytes((
    0x00, 0xF7, 0x34, 0x09, 0x44, 0x46, 0xD7, 0x06, 0xB3, 0x72, 0xDE, 0x42,
    0xF5, 0xA5, 0xD8, 0xF1, 0x87, 0x7B, 0x9A, 0x04, 0x22, 0xA3, 0x6B, 0x83,
    0x59, 0x39, 0x6F, 0xA1, 0xFA, 0x52, 0xEC, 0xF8, 0xC3, 0x3D, 0x4D, 0x02,
    0x91, 0xD1, 0xB5, 0xC1, 0xAC, 0x9C, 0xB7, 0x50, 0x7D, 0x29, 0x76, 0xFC,
    0xE1, 0x9E, 0x26, 0x81, 0xC8, 0xE8, 0xDA, 0x60, 0x56, 0xCE, 0x5B, 0xA8,
    0xBE, 0x14, 0x3B, 0xFE, 0x70, 0x4F, 0x93, 0x40, 0x64, 0x74, 0x6D, 0x30,
    0x2B, 0xE7, 0x2D, 0x54, 0x5F, 0x8A, 0x1D, 0x7F, 0xB8, 0xA7, 0x49, 0x20,
    0x32, 0xBA, 0x36, 0x98, 0x95, 0xF3, 0x06,
))

FRAME_SYNC = bytes((0xEA, 0xA6, 0x00))        # last byte: only its low 4 bits are sync (zeros)
DATA_SYNC = bytes((0x55, 0x2D, 0x16))
END_SYNC = bytes((0x55, 0x55, 0x55, 0x55, 0xC8, 0x7A))
SCRAMBLER = bytes((0x70, 0x4F, 0x93))
NULL_AMBE = bytes((0x9E, 0x8D, 0x32, 0x88, 0x26, 0x1A, 0x3F, 0x61, 0xE8))   # AMBE silence
NULL_SLOW = bytes((0x66, 0x66, 0x66))         # filler, before scrambling
SLOW_TEXT, SLOW_HEADER = 0x40, 0x50
FRAME_BITS = 96
SUPERFRAME = 21                              # frame 0 carries DATA_SYNC
HEADER_AIR_BITS = 660


def bits_lsb(data: bytes) -> np.ndarray:
    """Bytes -> bits in air order (LSB of each byte first)."""
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8), bitorder="little")


def bytes_lsb(bits: np.ndarray) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="little").tobytes()


FRAME_SYNC_BITS = np.concatenate([bits_lsb(b"\xAA")[4:], bits_lsb(FRAME_SYNC)[:20]])   # 24 bits, = MMDVM 0x557650
DATA_SYNC_BITS = bits_lsb(DATA_SYNC)                                                 # 24 bits, = MMDVM 0xAAB468
END_SYNC_BITS = bits_lsb(END_SYNC)                                                   # 48 bits
END_CORE_BITS = bits_lsb(END_SYNC[2:])          # 0x55 0x55 0xC8 0x7A, = MMDVM 0xAAAA135E


def crc_ccitt(data: bytes) -> int:
    """CRC used by the D-Star header (reflected CCITT, init 0xFFFF, inverted)."""
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return (~crc) & 0xFFFF


def _field(s: str, n: int) -> bytes:
    return s.upper()[:n].ljust(n).encode("ascii", "replace")


@dataclass
class Header:
    flags: bytes = b"\x00\x00\x00"
    rpt2: str = "DIRECT"
    rpt1: str = "DIRECT"
    ur: str = "CQCQCQ"
    my1: str = ""
    my2: str = ""

    def to_bytes(self) -> bytes:
        body = (self.flags + _field(self.rpt2, 8) + _field(self.rpt1, 8) + _field(self.ur, 8)
                + _field(self.my1, 8) + _field(self.my2, 4))
        crc = crc_ccitt(body)
        return body + bytes((crc & 0xFF, crc >> 8))

    @classmethod
    def from_bytes(cls, b: bytes) -> "Header":
        t = lambda x: x.decode("ascii", "replace").rstrip()
        return cls(bytes(b[0:3]), t(b[3:11]), t(b[11:19]), t(b[19:27]), t(b[27:35]), t(b[35:39]))

    @staticmethod
    def crc_ok(b: bytes) -> bool:
        return len(b) >= 41 and crc_ccitt(b[:39]) == (b[39] | (b[40] << 8))


# ---- header FEC ---------------------------------------------------------
_IL_BYTE = np.array([p[0] for p in INTERLEAVE_TX])
_IL_BIT = np.array([p[1] for p in INTERLEAVE_TX])
_IL_POS = _IL_BYTE * 8 + _IL_BIT              # LSB-first air position of coded bit i


def conv_encode(header41: bytes) -> np.ndarray:
    """Rate-1/2 K=3 code, as MMDVM: per input bit emit g1=d^d1^d2 then g0=d^d2."""
    bits = np.concatenate([bits_lsb(header41), [0, 0]])       # 328 + 2 tail = 330
    out = np.zeros(660, dtype=np.uint8)
    d1 = d2 = 0
    for i, d in enumerate(bits):
        out[2 * i] = d ^ d1 ^ d2
        out[2 * i + 1] = d ^ d2
        d2, d1 = d1, int(d)
    return out


def encode_header(h: Header) -> np.ndarray:
    """41-byte header -> 660 air bits (after the 15-bit frame sync)."""
    coded = conv_encode(h.to_bytes())
    air = np.zeros(83 * 8, dtype=np.uint8)
    air[_IL_POS] = coded
    air ^= bits_lsb(SCRAMBLE_TX[:83])
    return air[4:4 + HEADER_AIR_BITS]                      # bits 0-3 of byte 0 are frame sync


def _viterbi(soft: np.ndarray) -> tuple[np.ndarray, float]:
    """K=3 rate-1/2 soft Viterbi. soft: 660 values, + = bit 0, - = bit 1."""
    n = len(soft) // 2
    INF = 1e18
    metric = np.array([0.0, INF, INF, INF])
    prev = np.zeros((n, 4), dtype=np.int8)
    # state = (d1 << 1) | d2
    for i in range(n):
        a, b = soft[2 * i], soft[2 * i + 1]
        new = np.full(4, INF)
        src = np.zeros(4, dtype=np.int8)
        for s in range(4):
            if metric[s] >= INF:
                continue
            d1, d2 = s >> 1, s & 1
            for d in (0, 1):
                g1, g0 = d ^ d1 ^ d2, d ^ d2
                cost = metric[s] + (a if g1 else -a) + (b if g0 else -b)    # low = agrees
                ns = (d << 1) | d1
                if cost < new[ns]:
                    new[ns], src[ns] = cost, s
        metric = new
        prev[i] = src
    s = int(np.argmin(metric[[0]])) if metric[0] < INF else int(np.argmin(metric))   # tail bits force state 0
    out = np.zeros(n, dtype=np.uint8)
    for i in range(n - 1, -1, -1):
        out[i] = s >> 1
        s = int(prev[i][s])
    return out, float(metric.min())


def decode_header(soft660: np.ndarray) -> tuple[bytes, float]:
    """660 soft air bits (+ = 0, - = 1) -> (41 header bytes, path metric)."""
    air = np.zeros(83 * 8, dtype=np.float32)
    air[4:4 + HEADER_AIR_BITS] = soft660
    sc = bits_lsb(SCRAMBLE_TX[:83]).astype(np.float32)
    air = air * (1 - 2 * sc)                              # descramble (flip sign where bit=1)
    coded = air[_IL_POS]
    bits, metric = _viterbi(coded)
    return bytes_lsb(bits[:328]), metric


# ---- voice frames and slow data -------------------------------------------
def voice_frame(ambe9: bytes, slow3: bytes, index: int) -> np.ndarray:
    """One 96-bit voice frame. index 0 of each superframe carries the data sync."""
    if index % SUPERFRAME == 0:
        slow = DATA_SYNC
    else:
        slow = bytes(a ^ b for a, b in zip(slow3, SCRAMBLER))
    return bits_lsb(bytes(ambe9) + slow)


def unscramble_slow(slow3: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(slow3, SCRAMBLER))


class SlowDataTx:
    """Slow data for frames 1..20 of each superframe: the 20-character text
    message first, then the header repeated (lets late joiners see the call)."""

    def __init__(self, header: Header, text: str):
        t = text[:20].ljust(20).encode("ascii", "replace")
        self.text = b"".join(bytes((SLOW_TEXT | i,)) + t[5 * i:5 * i + 5] for i in range(4))
        h = header.to_bytes() + b"\x66" * 4                  # 45 bytes = 9 blocks
        self.hdr = b"".join(bytes((SLOW_HEADER | 5,)) + h[5 * i:5 * i + 5] for i in range(9))

    def block_for(self, superframe: int) -> bytes:
        """60 bytes (20 frames x 3) of slow data for one superframe."""
        body = self.text if superframe == 0 else self.hdr
        return body.ljust(60, b"\x66")[:60]


class SlowDataRx:
    """Reassembles text and header from the slow data of frames 1..20."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._half: bytes | None = None
        self.text = bytearray(b" " * 20)
        self.text_parts = 0
        self.hdr = bytearray()

    def add(self, slow3: bytes, index: int) -> None:
        if index % SUPERFRAME == 0:
            self._half = None
            return
        if index % 2 == 1:
            self._half = unscramble_slow(slow3)
            return
        if self._half is None:
            return
        blk = self._half + unscramble_slow(slow3)
        self._half = None
        typ = blk[0] & 0xF0
        if typ == SLOW_TEXT and (blk[0] & 0x0F) < 4:
            n = blk[0] & 0x0F
            self.text[5 * n:5 * n + 5] = blk[1:6]
            self.text_parts |= 1 << n
        elif typ == SLOW_HEADER and len(self.hdr) < 45:
            self.hdr += blk[1:6]

    def message(self) -> str | None:
        if self.text_parts != 0x0F:
            return None
        return bytes(self.text).decode("ascii", "replace").rstrip()

    def header(self) -> Header | None:
        if len(self.hdr) >= 41 and Header.crc_ok(bytes(self.hdr[:41])):
            return Header.from_bytes(bytes(self.hdr[:41]))
        return None


def preamble_bits(n_bytes: int = 64) -> np.ndarray:
    return bits_lsb(b"\xAA" * n_bytes)


def frame_sync_bits() -> np.ndarray:
    return bits_lsb(FRAME_SYNC)[:20]            # 0xEA, 0xA6 and the 4 zero bits


def end_bits() -> np.ndarray:
    return bits_lsb(END_SYNC * 3)
