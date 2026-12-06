"""System Fusion (YSF) air interface, DN mode (V/D mode 2), bit-exact with
MMDVMHost (YSFFICH/YSFPayload/YSFConvolution, G4KLX, GPL-2.0) and the voice
channel layout of YSF2DMR (MMDVM_CM).

Frame, 100 ms = 480 symbols = 120 bytes (bits MSB first, 2 bits per symbol):
  sync    5 bytes  D4 71 C9 63 4D
  FICH   25 bytes  4 info bytes + CRC16 -> 4 x Golay(24,12) -> K=5 rate-1/2
                   conv code (100 bit pairs) -> interleave 5x20
  payload 90 bytes = 5 blocks of 18 bytes
     header/terminator: block[0:9] CSD1 (dest+src), block[9:18] CSD2 (down+up),
                        each 20 bytes whitened + CRC16 -> conv -> interleave 9x20
     DN voice frame:    block[0:5] DCH (10 bytes, meaning set by FN),
                        block[5:18] VCH: 49 AMBE+2 bits (12+12+25) - first 27
                        bits sent three times, last 22 once - whitened, interleaved 26x4
Symbol mapping (MMDVM YSFTX): 11 -> +3, 10 -> +1, 00 -> -1, 01 -> -3.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Tables from MMDVMHost YSFPayload.cpp / YSFFICH.cpp (G4KLX, GPL-2.0)
INTERLEAVE_9_20 = (0, 40, 80, 120, 160, 200, 240, 280, 320, 2, 42, 82, 122, 162, 202, 242, 282, 322, 4, 44, 84, 124, 164, 204, 244, 284, 324, 6, 46, 86, 126, 166, 206, 246, 286, 326, 8, 48, 88, 128, 168, 208, 248, 288, 328, 10, 50, 90, 130, 170, 210, 250, 290, 330, 12, 52, 92, 132, 172, 212, 252, 292, 332, 14, 54, 94, 134, 174, 214, 254, 294, 334, 16, 56, 96, 136, 176, 216, 256, 296, 336, 18, 58, 98, 138, 178, 218, 258, 298, 338, 20, 60, 100, 140, 180, 220, 260, 300, 340, 22, 62, 102, 142, 182, 222, 262, 302, 342, 24, 64, 104, 144, 184, 224, 264, 304, 344, 26, 66, 106, 146, 186, 226, 266, 306, 346, 28, 68, 108, 148, 188, 228, 268, 308, 348, 30, 70, 110, 150, 190, 230, 270, 310, 350, 32, 72, 112, 152, 192, 232, 272, 312, 352, 34, 74, 114, 154, 194, 234, 274, 314, 354, 36, 76, 116, 156, 196, 236, 276, 316, 356, 38, 78, 118, 158, 198, 238, 278, 318, 358)
INTERLEAVE_5_20 = (0, 40, 80, 120, 160, 2, 42, 82, 122, 162, 4, 44, 84, 124, 164, 6, 46, 86, 126, 166, 8, 48, 88, 128, 168, 10, 50, 90, 130, 170, 12, 52, 92, 132, 172, 14, 54, 94, 134, 174, 16, 56, 96, 136, 176, 18, 58, 98, 138, 178, 20, 60, 100, 140, 180, 22, 62, 102, 142, 182, 24, 64, 104, 144, 184, 26, 66, 106, 146, 186, 28, 68, 108, 148, 188, 30, 70, 110, 150, 190, 32, 72, 112, 152, 192, 34, 74, 114, 154, 194, 36, 76, 116, 156, 196, 38, 78, 118, 158, 198)
INTERLEAVE_26_4 = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 73, 77, 81, 85, 89, 93, 97, 101, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74, 78, 82, 86, 90, 94, 98, 102, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 95, 99, 103)
WHITENING = bytes((147, 215, 81, 33, 156, 47, 108, 208, 239, 15, 248, 61, 241, 115, 32, 148, 237, 30, 124, 216))

SYNC = bytes((0xD4, 0x71, 0xC9, 0x63, 0x4D))
FI_HEADER, FI_COMM, FI_TERM = 0, 1, 2
DT_VD2 = 2
DT_VW = 3                       # Voice FR ("VW", Voice Wide): IMBE full rate, as P25
FRAME_SYMBOLS = 480
SYNC_SYMBOLS = 20
CALL_LEN = 10

# ---- bits ---------------------------------------------------------------
def bits_msb(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def bytes_msb(bits) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


_DIBIT_LEVEL = {3: 3.0, 2: 1.0, 0: -1.0, 1: -3.0}


def bytes_to_symbols(data: bytes) -> np.ndarray:
    b = bits_msb(data).reshape(-1, 2)
    d = b[:, 0] * 2 + b[:, 1]
    return np.select([d == 3, d == 2, d == 0], [3.0, 1.0, -1.0], -3.0).astype(np.float32)


def symbols_to_soft_bits(sym: np.ndarray) -> np.ndarray:
    """Soft bits (+ = 1) from symbols scaled to +-1/+-3: MSB is the sign,
    LSB is 1 for the outer levels."""
    s = np.asarray(sym, dtype=np.float32)
    out = np.empty(2 * len(s), dtype=np.float32)
    out[0::2] = np.clip(s, -1.0, 1.0)
    out[1::2] = np.clip(np.abs(s) - 2.0, -1.0, 1.0)
    return out


SYNC_SYMBOLS_REF = bytes_to_symbols(SYNC)


# ---- CRC-16 (CCITT, init 0, inverted, big-endian) -----------------------------
def crc16(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return (~crc) & 0xFFFF


def add_crc(data: bytes) -> bytes:
    c = crc16(data)
    return bytes(data) + bytes((c >> 8, c & 0xFF))


def crc_ok(data: bytes) -> bool:
    return len(data) > 2 and crc16(data[:-2]) == (data[-2] << 8 | data[-1])


# ---- Golay (24,12) ----------------------------------------------------------
_G23 = 0xC75


def _rem23(v: int) -> int:
    for i in range(22, 10, -1):
        if v & (1 << i):
            v ^= _G23 << (i - 11)
    return v & 0x7FF


def golay24_encode(d: int) -> int:
    c23 = (d << 11) | _rem23(d << 11)
    return (c23 << 1) | (bin(c23).count("1") & 1)


def _build_golay_table() -> dict:
    tab = {0: 0}
    for w in (1, 2, 3):
        from itertools import combinations
        for pos in combinations(range(23), w):
            e = 0
            for p in pos:
                e |= 1 << p
            tab.setdefault(_rem23(e), e)
    return tab


_GOLAY_FIX = _build_golay_table()


def golay24_decode(c: int) -> int:
    c23 = c >> 1
    c23 ^= _GOLAY_FIX.get(_rem23(c23), 0)
    return c23 >> 11


# ---- K=5 rate-1/2 convolutional code (YSFConvolution) ------------------------------
def conv_encode(bits: np.ndarray) -> np.ndarray:
    out = np.zeros(2 * len(bits), dtype=np.uint8)
    d1 = d2 = d3 = d4 = 0
    for i, d in enumerate(bits):
        d = int(d)
        out[2 * i] = d ^ d3 ^ d4
        out[2 * i + 1] = d ^ d1 ^ d2 ^ d4
        d4, d3, d2, d1 = d3, d2, d1, d
    return out


# state s = d1<<3 | d2<<2 | d3<<1 | d4 ; input d -> next state (d<<3) | (s>>1)
_NS = np.arange(16)
_IN = _NS >> 3                                   # input bit that leads into each state
_P0 = (_NS & 7) << 1                             # its two predecessors (differ in d4)
_P1 = _P0 | 1


def _outs(s: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d1, d2, d3, d4 = (s >> 3) & 1, (s >> 2) & 1, (s >> 1) & 1, s & 1
    return d ^ d3 ^ d4, d ^ d1 ^ d2 ^ d4


_G1_0, _G2_0 = _outs(_P0, _IN)
_G1_1, _G2_1 = _outs(_P1, _IN)


def viterbi(soft: np.ndarray, nbits: int) -> tuple[np.ndarray, float]:
    """Soft decoder; soft values + = 1.  Returns the first nbits and the path
    metric of the zero-tail path (0 = every bit agreed exactly)."""
    steps = len(soft) // 2
    metric = np.full(16, 1e9)
    metric[0] = 0.0
    choice = np.zeros((steps, 16), dtype=np.uint8)
    for t in range(steps):
        a, b = float(soft[2 * t]), float(soft[2 * t + 1])
        c0 = metric[_P0] + np.abs(a - (2 * _G1_0 - 1)) + np.abs(b - (2 * _G2_0 - 1))
        c1 = metric[_P1] + np.abs(a - (2 * _G1_1 - 1)) + np.abs(b - (2 * _G2_1 - 1))
        pick = c1 < c0
        metric = np.where(pick, c1, c0)
        choice[t] = pick
    s = 0                                      # tail bits drive the encoder to state 0
    bits = np.zeros(steps, dtype=np.uint8)
    for t in range(steps - 1, -1, -1):
        bits[t] = s >> 3
        s = ((s & 7) << 1) | int(choice[t][s])
    return bits[:nbits], float(metric[0])


def _interleave(coded: np.ndarray, table, nbytes: int) -> np.ndarray:
    out = np.zeros(nbytes * 8, dtype=np.uint8)
    t = np.asarray(table)
    out[t] = coded[0::2]
    out[t + 1] = coded[1::2]
    return out


def _deinterleave(soft: np.ndarray, table) -> np.ndarray:
    t = np.asarray(table)
    out = np.empty(2 * len(t), dtype=np.float32)
    out[0::2] = soft[t]
    out[1::2] = soft[t + 1]
    return out


# ---- FICH ---------------------------------------------------------------------
@dataclass
class Fich:
    fi: int = FI_COMM
    cs: int = 2
    cm: int = 0
    bn: int = 0
    bt: int = 0
    fn: int = 0
    ft: int = 6
    dev: bool = False
    mr: int = 0
    voip: bool = False
    dt: int = DT_VD2
    sql: bool = False
    dgid: int = 0

    def to_bytes(self) -> bytes:
        b0 = (self.fi & 3) << 6 | (self.cs & 3) << 4 | (self.cm & 3) << 2 | (self.bn & 3)
        b1 = (self.bt & 3) << 6 | (self.fn & 7) << 3 | (self.ft & 7)
        b2 = (0x40 if self.dev else 0) | (self.mr & 7) << 3 | (0x04 if self.voip else 0) | (self.dt & 3)
        b3 = (0x80 if self.sql else 0) | (self.dgid & 0x7F)
        return bytes((b0, b1, b2, b3))

    @classmethod
    def from_bytes(cls, f: bytes) -> "Fich":
        return cls(fi=f[0] >> 6, cs=(f[0] >> 4) & 3, cm=(f[0] >> 2) & 3, bn=f[0] & 3,
                   bt=f[1] >> 6, fn=(f[1] >> 3) & 7, ft=f[1] & 7, dev=bool(f[2] & 0x40),
                   mr=(f[2] >> 3) & 7, voip=bool(f[2] & 0x04), dt=f[2] & 3,
                   sql=bool(f[3] & 0x80), dgid=f[3] & 0x7F)


def fich_encode(f: Fich) -> bytes:
    m = add_crc(f.to_bytes())
    words = [(m[0] << 4) | (m[1] >> 4), ((m[1] & 0x0F) << 8) | m[2],
             (m[3] << 4) | (m[4] >> 4), ((m[4] & 0x0F) << 8) | m[5]]
    conv_in = b"".join(golay24_encode(w).to_bytes(3, "big") for w in words) + b"\x00"
    coded = conv_encode(bits_msb(conv_in)[:100])
    return bytes_msb(_interleave(coded, INTERLEAVE_5_20, 25))


def fich_decode(soft200: np.ndarray) -> tuple[Fich | None, float]:
    bits, metric = viterbi(_deinterleave(soft200, INTERLEAVE_5_20), 96)
    b = bytes_msb(bits)
    w = [golay24_decode(int.from_bytes(b[3 * i:3 * i + 3], "big")) for i in range(4)]
    m = bytes(((w[0] >> 4) & 0xFF, ((w[0] << 4) & 0xF0) | ((w[1] >> 8) & 0x0F), w[1] & 0xFF,
               (w[2] >> 4) & 0xFF, ((w[2] << 4) & 0xF0) | ((w[3] >> 8) & 0x0F), w[3] & 0xFF))
    return (Fich.from_bytes(m[:4]) if crc_ok(m) else None), metric


# ---- data channels -------------------------------------------------------------------
def _whiten(data: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(data, WHITENING))


def _dch_encode(data: bytes, table, nbytes: int) -> np.ndarray:
    raw = add_crc(_whiten(data)) + b"\x00"
    nbits = len(table)
    return _interleave(conv_encode(bits_msb(raw)[:nbits]), table, nbytes)


def _dch_decode(soft: np.ndarray, table, nbytes_data: int) -> tuple[bytes | None, float]:
    nbits = (nbytes_data + 2) * 8
    bits, metric = viterbi(_deinterleave(soft, table), nbits)
    out = bytes_msb(bits)
    if not crc_ok(out):
        return None, metric
    return _whiten(out[:nbytes_data]), metric


def callsign(s: str) -> bytes:
    return s.upper()[:CALL_LEN].ljust(CALL_LEN).encode("ascii", "replace")


def header_payload(dest: str, src: str, down: str = "", up: str = "") -> bytes:
    """Header and terminator payload: CSD1 = dest+src, CSD2 = downlink+uplink."""
    c1 = bytes_msb(_dch_encode(callsign(dest) + callsign(src), INTERLEAVE_9_20, 45))
    c2 = bytes_msb(_dch_encode(callsign(down) + callsign(up), INTERLEAVE_9_20, 45))
    return b"".join(c1[9 * i:9 * i + 9] + c2[9 * i:9 * i + 9] for i in range(5))


def header_decode(soft720: np.ndarray) -> tuple[tuple[str, str] | None, float]:
    s = np.asarray(soft720).reshape(5, 144)
    csd1 = s[:, :72].reshape(-1)
    d, metric = _dch_decode(csd1, INTERLEAVE_9_20, 20)
    if d is None:
        return None, metric
    t = lambda x: x.decode("ascii", "replace").strip()
    return (t(d[:10]), t(d[10:20])), metric


def _vch_encode(u49: np.ndarray) -> np.ndarray:
    v = np.zeros(104, dtype=np.uint8)
    v[0:81] = np.repeat(u49[:27], 3)
    v[81:103] = u49[27:49]
    v = (v ^ bits_msb(WHITENING[:13])).astype(np.uint8)
    out = np.zeros(104, dtype=np.uint8)
    out[np.asarray(INTERLEAVE_26_4)] = v
    return out


def _vch_decode(soft104: np.ndarray) -> np.ndarray:
    """-> 49 hard bits; the tripled bits are decided by summing the three copies."""
    v = np.asarray(soft104)[np.asarray(INTERLEAVE_26_4)]
    w = bits_msb(WHITENING[:13]).astype(np.float32)
    v = v * (1 - 2 * w)                          # un-whiten soft values
    trip = v[:81].reshape(27, 3).sum(axis=1)
    return np.concatenate([(trip > 0), (v[81:103] > 0)]).astype(np.uint8)


# The DVSI chip's 49-bit (2450 bps, no FEC) frame is a permutation of the order
# Fusion carries (12 + 12 + 25 bits): Fusion bit k = DVSI bit DVSI_ORDER[k].
# From DroidStar's ysf.cpp (dvsi_interleave, Doug McLain AD8DP, GPL-3), which plays
# Fusion through ThumbDVs.  v0.5.1 used the identity: garbled audio both ways.
DVSI_ORDER = np.array([
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 41, 43, 45, 47,
    1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 42, 44, 46, 48,
    2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38])


def ambe49_to_bits(ambe7: bytes) -> np.ndarray:
    """DVSI 7-byte frame -> the 49 bits in Fusion order."""
    return bits_msb(ambe7)[:49][DVSI_ORDER]


def bits_to_ambe49(bits: np.ndarray) -> bytes:
    """49 bits in Fusion order -> DVSI 7-byte frame."""
    d = np.zeros(56, dtype=np.uint8)
    d[DVSI_ORDER] = np.asarray(bits, dtype=np.uint8)[:49]
    return bytes_msb(d)


def vd2_payload(dch10: bytes, ambe: list[bytes]) -> bytes:
    """DN voice payload: DCH (10 bytes) and five 49-bit AMBE+2 frames (7 bytes each)."""
    dch = bytes_msb(_dch_encode(bytes(dch10).ljust(10, b"\x00")[:10], INTERLEAVE_5_20, 25))
    blocks = []
    for i in range(5):
        vch = bytes_msb(_vch_encode(ambe49_to_bits(ambe[i])))
        blocks.append(dch[5 * i:5 * i + 5] + vch)
    return b"".join(blocks)


def vd2_decode(soft720: np.ndarray) -> tuple[bytes | None, list[bytes], float]:
    s = np.asarray(soft720).reshape(5, 144)
    dch, metric = _dch_decode(s[:, :40].reshape(-1), INTERLEAVE_5_20, 10)
    ambe = [bits_to_ambe49(_vch_decode(s[i, 40:])) for i in range(5)]
    return dch, ambe, metric


SILENCE_49 = bytes.fromhex("00000000000000")       # replaced at runtime by the stick's own silence


def frame(fich: Fich, payload: bytes) -> bytes:
    assert len(payload) == 90
    return SYNC + fich_encode(fich) + payload
