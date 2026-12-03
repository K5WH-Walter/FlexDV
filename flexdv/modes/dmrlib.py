"""DMR Tier II air interface pieces (ETSI TS 102 361-1), ported from MMDVMHost
(G4KLX, GPL): sync words, slot type (Golay 20,8), BPTC(196,96) full LC with
RS(12,9), EMB (QR 16,7), embedded LC (Hamming 16,11,4 + 5-bit checksum).

A burst is 264 bits = 33 bytes (132 symbols):
  bits   0..107  payload half 1       (voice: AMBE; data: 98 info + 10 slot type)
  bits 108..155  sync, or EMB 8 + embedded signalling 32 + EMB 8
  bits 156..263  payload half 2       (data: 10 slot type + 98 info)
Bit lists below are numpy uint8 arrays, MSB first, as MMDVMHost's byte layout.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BURST_BITS = 264
BURST_SYMS = 132
SLOT_SYMS = 144            # 30 ms at 4800 sym/s
FRAME_SYMS = 288           # 60 ms: one TDMA frame (2 slots)

MS_VOICE_SYNC = 0x7F7D5DD57DFD
MS_DATA_SYNC = 0xD5D7F77FD757
BS_VOICE_SYNC = 0x755FD7DF75F7
BS_DATA_SYNC = 0xDFF57D75DF5D

DT_VOICE_LC_HEADER = 1
DT_TERMINATOR_WITH_LC = 2
FLCO_GROUP = 0x00
FLCO_PRIVATE = 0x03
HEADER_MASK = bytes((0x96, 0x96, 0x96))
TERMINATOR_MASK = bytes((0x99, 0x99, 0x99))

# MMDVM DMO TX: 39 bytes of pseudo-random fill between our bursts (keeps the carrier
# and the symbol clock up; no other station is in the other slot in simplex)
PR_FILL = bytes((0x63, 0xEA, 0x00, 0x76, 0x6C, 0x76, 0xC4, 0x52, 0xC8, 0x78,
                 0x09, 0x2D, 0xB8, 0x79, 0x27, 0x57, 0x9B, 0x31, 0xBC, 0x3E,
                 0xEA, 0x45, 0xC3, 0x30, 0x49, 0x17, 0x93, 0xAE, 0x8B, 0x6D,
                 0xA4, 0xA5, 0xAD, 0xA2, 0xF1, 0x35, 0xB5, 0x3C, 0x1E))


def bits_of(value: int, n: int) -> np.ndarray:
    return np.array([(value >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


def int_of(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def bits_msb(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(data), dtype=np.uint8))


def bytes_msb(bits) -> bytes:
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()


SYNC_BITS = {name: bits_of(v, 48) for name, v in
             (("ms_voice", MS_VOICE_SYNC), ("ms_data", MS_DATA_SYNC),
              ("bs_voice", BS_VOICE_SYNC), ("bs_data", BS_DATA_SYNC))}


# ---- small linear block codes ----------------------------------------------------------
class _Code:
    """Systematic block code given each parity bit's data-bit taps; nearest-codeword
    decoding over the full code book (small codes only)."""

    def __init__(self, k: int, taps: list[tuple[int, ...]]):
        self.k, self.taps = k, taps
        self.n = k + len(taps)
        words = []
        for v in range(1 << k):
            d = bits_of(v, k)
            words.append(np.concatenate([d, self._par(d)]))
        self.book = np.array(words, dtype=np.uint8)

    def _par(self, d) -> np.ndarray:
        return np.array([int(np.bitwise_xor.reduce(d[list(t)])) for t in self.taps], dtype=np.uint8)

    def encode(self, d) -> np.ndarray:
        d = np.asarray(d, dtype=np.uint8)
        return np.concatenate([d, self._par(d)])

    def decode(self, r) -> tuple[np.ndarray, int]:
        """-> (data bits, Hamming distance to the chosen codeword)"""
        dist = np.sum(self.book != np.asarray(r, dtype=np.uint8)[None, :], axis=1)
        i = int(np.argmin(dist))
        return self.book[i, :self.k].copy(), int(dist[i])


HAMMING_15113 = _Code(11, [(0, 1, 2, 3, 5, 7, 8), (1, 2, 3, 4, 6, 8, 9), (2, 3, 4, 5, 7, 9, 10), (0, 1, 2, 4, 6, 7, 10)])
HAMMING_1393 = _Code(9, [(0, 1, 3, 5, 6), (0, 1, 2, 4, 6, 7), (0, 1, 2, 3, 5, 7, 8), (0, 2, 4, 5, 8)])
HAMMING_16114 = _Code(11, [(0, 1, 2, 3, 5, 7, 8), (1, 2, 3, 4, 6, 8, 9), (2, 3, 4, 5, 7, 9, 10),
                           (0, 1, 2, 4, 6, 7, 10), (0, 2, 5, 6, 8, 9, 10)])


def _nearest(book: np.ndarray, k: int, r) -> tuple[int, int]:
    dist = np.sum(book != np.asarray(r, dtype=np.uint8)[None, :], axis=1)
    i = int(np.argmin(dist))
    return int_of(book[i, :k]), int(dist[i])


def _books() -> tuple[np.ndarray, np.ndarray]:
    """Golay (20,8) for the slot type and QR (16,7) for the EMB, from MMDVMHost's encoding tables."""
    def golay_word(v):
        ck = _GOLAY_TABLE[v]
        return bits_of((v << 12) | ((ck & 0xFF) << 4) | (ck >> 12), 20)
    return (np.array([golay_word(v) for v in range(256)], dtype=np.uint8),
            np.array([bits_of(_QR_TABLE[v], 16) for v in range(128)], dtype=np.uint8))


# MMDVMHost Golay2087.cpp ENCODING_TABLE_2087 / QR1676.cpp ENCODING_TABLE_1676
_GOLAY_TABLE = (
    0x0000, 0xB08E, 0xE093, 0x501D, 0x70A9, 0xC027, 0x903A, 0x20B4, 0x60DC, 0xD052, 0x804F, 0x30C1,
    0x1075, 0xA0FB, 0xF0E6, 0x4068, 0x7036, 0xC0B8, 0x90A5, 0x202B, 0x009F, 0xB011, 0xE00C, 0x5082,
    0x10EA, 0xA064, 0xF079, 0x40F7, 0x6043, 0xD0CD, 0x80D0, 0x305E, 0xD06C, 0x60E2, 0x30FF, 0x8071,
    0xA0C5, 0x104B, 0x4056, 0xF0D8, 0xB0B0, 0x003E, 0x5023, 0xE0AD, 0xC019, 0x7097, 0x208A, 0x9004,
    0xA05A, 0x10D4, 0x40C9, 0xF047, 0xD0F3, 0x607D, 0x3060, 0x80EE, 0xC086, 0x7008, 0x2015, 0x909B,
    0xB02F, 0x00A1, 0x50BC, 0xE032, 0x90D9, 0x2057, 0x704A, 0xC0C4, 0xE070, 0x50FE, 0x00E3, 0xB06D,
    0xF005, 0x408B, 0x1096, 0xA018, 0x80AC, 0x3022, 0x603F, 0xD0B1, 0xE0EF, 0x5061, 0x007C, 0xB0F2,
    0x9046, 0x20C8, 0x70D5, 0xC05B, 0x8033, 0x30BD, 0x60A0, 0xD02E, 0xF09A, 0x4014, 0x1009, 0xA087,
    0x40B5, 0xF03B, 0xA026, 0x10A8, 0x301C, 0x8092, 0xD08F, 0x6001, 0x2069, 0x90E7, 0xC0FA, 0x7074,
    0x50C0, 0xE04E, 0xB053, 0x00DD, 0x3083, 0x800D, 0xD010, 0x609E, 0x402A, 0xF0A4, 0xA0B9, 0x1037,
    0x505F, 0xE0D1, 0xB0CC, 0x0042, 0x20F6, 0x9078, 0xC065, 0x70EB, 0xA03D, 0x10B3, 0x40AE, 0xF020,
    0xD094, 0x601A, 0x3007, 0x8089, 0xC0E1, 0x706F, 0x2072, 0x90FC, 0xB048, 0x00C6, 0x50DB, 0xE055,
    0xD00B, 0x6085, 0x3098, 0x8016, 0xA0A2, 0x102C, 0x4031, 0xF0BF, 0xB0D7, 0x0059, 0x5044, 0xE0CA,
    0xC07E, 0x70F0, 0x20ED, 0x9063, 0x7051, 0xC0DF, 0x90C2, 0x204C, 0x00F8, 0xB076, 0xE06B, 0x50E5,
    0x108D, 0xA003, 0xF01E, 0x4090, 0x6024, 0xD0AA, 0x80B7, 0x3039, 0x0067, 0xB0E9, 0xE0F4, 0x507A,
    0x70CE, 0xC040, 0x905D, 0x20D3, 0x60BB, 0xD035, 0x8028, 0x30A6, 0x1012, 0xA09C, 0xF081, 0x400F,
    0x30E4, 0x806A, 0xD077, 0x60F9, 0x404D, 0xF0C3, 0xA0DE, 0x1050, 0x5038, 0xE0B6, 0xB0AB, 0x0025,
    0x2091, 0x901F, 0xC002, 0x708C, 0x40D2, 0xF05C, 0xA041, 0x10CF, 0x307B, 0x80F5, 0xD0E8, 0x6066,
    0x200E, 0x9080, 0xC09D, 0x7013, 0x50A7, 0xE029, 0xB034, 0x00BA, 0xE088, 0x5006, 0x001B, 0xB095,
    0x9021, 0x20AF, 0x70B2, 0xC03C, 0x8054, 0x30DA, 0x60C7, 0xD049, 0xF0FD, 0x4073, 0x106E, 0xA0E0,
    0x90BE, 0x2030, 0x702D, 0xC0A3, 0xE017, 0x5099, 0x0084, 0xB00A, 0xF062, 0x40EC, 0x10F1, 0xA07F,
    0x80CB, 0x3045, 0x6058, 0xD0D6)
_QR_TABLE = (
    0x0000, 0x0273, 0x04E5, 0x0696, 0x09C9, 0x0BBA, 0x0D2C, 0x0F5F, 0x11E2, 0x1391, 0x1507, 0x1774,
    0x182B, 0x1A58, 0x1CCE, 0x1EBD, 0x21B7, 0x23C4, 0x2552, 0x2721, 0x287E, 0x2A0D, 0x2C9B, 0x2EE8,
    0x3055, 0x3226, 0x34B0, 0x36C3, 0x399C, 0x3BEF, 0x3D79, 0x3F0A, 0x411E, 0x436D, 0x45FB, 0x4788,
    0x48D7, 0x4AA4, 0x4C32, 0x4E41, 0x50FC, 0x528F, 0x5419, 0x566A, 0x5935, 0x5B46, 0x5DD0, 0x5FA3,
    0x60A9, 0x62DA, 0x644C, 0x663F, 0x6960, 0x6B13, 0x6D85, 0x6FF6, 0x714B, 0x7338, 0x75AE, 0x77DD,
    0x7882, 0x7AF1, 0x7C67, 0x7E14, 0x804F, 0x823C, 0x84AA, 0x86D9, 0x8986, 0x8BF5, 0x8D63, 0x8F10,
    0x91AD, 0x93DE, 0x9548, 0x973B, 0x9864, 0x9A17, 0x9C81, 0x9EF2, 0xA1F8, 0xA38B, 0xA51D, 0xA76E,
    0xA831, 0xAA42, 0xACD4, 0xAEA7, 0xB01A, 0xB269, 0xB4FF, 0xB68C, 0xB9D3, 0xBBA0, 0xBD36, 0xBF45,
    0xC151, 0xC322, 0xC5B4, 0xC7C7, 0xC898, 0xCAEB, 0xCC7D, 0xCE0E, 0xD0B3, 0xD2C0, 0xD456, 0xD625,
    0xD97A, 0xDB09, 0xDD9F, 0xDFEC, 0xE0E6, 0xE295, 0xE403, 0xE670, 0xE92F, 0xEB5C, 0xEDCA, 0xEFB9,
    0xF104, 0xF377, 0xF5E1, 0xF792, 0xF8CD, 0xFABE, 0xFC28, 0xFE5B)
GOLAY_2087, QR_1676 = _books()


# ---- slot type and EMB -----------------------------------------------------------------
ST_POS = np.r_[98:108, 156:166]
EMB_POS = np.r_[108:116, 148:156]
EMBSIG_POS = np.arange(116, 148)
SYNC_POS = np.arange(108, 156)
INFO_POS = np.r_[0:98, 166:264]
VOICE_POS = np.r_[0:108, 156:264]


def slot_type_bits(cc: int, dt: int) -> np.ndarray:
    return GOLAY_2087[((cc & 15) << 4) | (dt & 15)]


def slot_type_decode(burst_bits) -> tuple[int, int, int]:
    """-> (colour code, data type, bit errors corrected)"""
    v, dist = _nearest(GOLAY_2087, 8, np.asarray(burst_bits)[ST_POS])
    return v >> 4, v & 15, dist


def emb_bits(cc: int, pi: bool, lcss: int) -> np.ndarray:
    return QR_1676[((cc & 15) << 3) | (int(pi) << 2) | (lcss & 3)]


def emb_decode(burst_bits) -> tuple[int, bool, int, int]:
    """-> (colour code, PI, LCSS, bit errors corrected)"""
    v, dist = _nearest(QR_1676, 7, np.asarray(burst_bits)[EMB_POS])
    return v >> 3, bool(v >> 2 & 1), v & 3, dist


# ---- Reed-Solomon (12,9) over GF(256), MMDVMHost RS129 -------------------------------------
_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]
_RS_POLY = (64, 56, 14, 1)


def _gmul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else _EXP[_LOG[a] + _LOG[b]]


def rs129_parity(msg: bytes) -> bytes:
    """The three check bytes as MMDVMHost stores them (lcData[9..11] = parity[2,1,0])."""
    p = [0, 0, 0, 0]
    for byte in msg[:9]:
        d = byte ^ p[2]
        for j in (2, 1):
            p[j] = p[j - 1] ^ _gmul(_RS_POLY[j], d)
        p[0] = _gmul(_RS_POLY[0], d)
    return bytes((p[2], p[1], p[0]))


# ---- BPTC (196,96) ------------------------------------------------------------------------
_DATA_IDX = np.r_[4:12, 16:27, 31:42, 46:57, 61:72, 76:87, 91:102, 106:117, 121:132]
_INTERLEAVE = (np.arange(196) * 181) % 196          # raw[_INTERLEAVE[a]] = deinterleaved[a]


def bptc_encode(data12: bytes) -> np.ndarray:
    """96 bits -> the 196 bits that go at INFO_POS of a data burst."""
    m = np.zeros(196, dtype=np.uint8)
    m[_DATA_IDX] = bits_msb(data12)[:96]
    for r in range(9):
        p = r * 15 + 1
        m[p:p + 15] = HAMMING_15113.encode(m[p:p + 11])
    for c in range(15):
        col = m[c + 1:c + 1 + 15 * 13:15]
        m[c + 1:c + 1 + 15 * 13:15] = HAMMING_1393.encode(col[:9])
    raw = np.zeros(196, dtype=np.uint8)
    raw[_INTERLEAVE] = m
    return raw


def bptc_decode(raw196) -> tuple[bytes, int]:
    """-> (12 bytes, bits corrected).  Iterative row/column Hamming as MMDVMHost."""
    m = np.asarray(raw196, dtype=np.uint8)[_INTERLEAVE].copy()
    fixes = 0
    for _ in range(5):
        changed = False
        for c in range(15):
            sl = slice(c + 1, c + 1 + 15 * 13, 15)
            col = m[sl]
            d, dist = HAMMING_1393.decode(col)
            if dist == 1:
                m[sl] = HAMMING_1393.encode(d)
                changed, fixes = True, fixes + 1
        for r in range(9):
            p = r * 15 + 1
            d, dist = HAMMING_15113.decode(m[p:p + 15])
            if dist == 1:
                m[p:p + 15] = HAMMING_15113.encode(d)
                changed, fixes = True, fixes + 1
        if not changed:
            break
    return bytes_msb(m[_DATA_IDX]), fixes


# ---- link control ---------------------------------------------------------------------
@dataclass
class LC:
    src: int
    dst: int
    flco: int = FLCO_GROUP
    fid: int = 0
    options: int = 0

    @property
    def group(self) -> bool:
        return self.flco == FLCO_GROUP

    def to_bytes(self) -> bytes:
        return bytes((self.flco & 0x3F, self.fid & 0xFF, self.options & 0xFF,
                      self.dst >> 16 & 0xFF, self.dst >> 8 & 0xFF, self.dst & 0xFF,
                      self.src >> 16 & 0xFF, self.src >> 8 & 0xFF, self.src & 0xFF))

    @classmethod
    def from_bytes(cls, b: bytes) -> "LC":
        return cls(src=b[6] << 16 | b[7] << 8 | b[8], dst=b[3] << 16 | b[4] << 8 | b[5],
                   flco=b[0] & 0x3F, fid=b[1], options=b[2])


def full_lc_encode(lc: LC, dt: int) -> np.ndarray:
    data = lc.to_bytes()
    mask = HEADER_MASK if dt == DT_VOICE_LC_HEADER else TERMINATOR_MASK
    par = bytes(a ^ b for a, b in zip(rs129_parity(data), mask))
    return bptc_encode(data + par)


def full_lc_decode(burst_bits, dt: int) -> tuple[LC | None, int]:
    data, fixes = bptc_decode(np.asarray(burst_bits)[INFO_POS])
    mask = HEADER_MASK if dt == DT_VOICE_LC_HEADER else TERMINATOR_MASK
    par = bytes(a ^ b for a, b in zip(data[9:12], mask))
    if rs129_parity(data[:9]) != par:
        return None, fixes
    return LC.from_bytes(data[:9]), fixes


# ---- embedded LC ----------------------------------------------------------------------
_EMB_DATA_IDX = np.r_[0:11, 16:27, 32:42, 48:58, 64:74, 80:90, 96:106]
_EMB_CRC_IDX = np.array([42, 58, 74, 90, 106])     # MSB first
_EMB_ORDER = []
_b = 0
for _a in range(128):
    _EMB_ORDER.append(_b)
    _b += 16
    if _b > 127:
        _b -= 127
_EMB_ORDER = np.array(_EMB_ORDER)                   # raw[a] = matrix[_EMB_ORDER[a]]


def embedded_lc_encode(lc: LC) -> list[np.ndarray]:
    """-> four 32-bit fragments for voice bursts B..E (LCSS 1, 3, 3, 2)."""
    data = lc.to_bytes()
    crc = sum(data) % 31
    m = np.zeros(128, dtype=np.uint8)
    m[_EMB_DATA_IDX] = bits_msb(data)
    m[_EMB_CRC_IDX] = bits_of(crc, 5)
    for a in range(0, 112, 16):
        m[a:a + 16] = HAMMING_16114.encode(m[a:a + 11])
    m[112:128] = np.bitwise_xor.reduce(m[:112].reshape(7, 16), axis=0)
    raw = m[_EMB_ORDER]
    return [raw[32 * i:32 * i + 32] for i in range(4)]


def embedded_lc_decode(frags: list[np.ndarray]) -> LC | None:
    raw = np.concatenate(frags).astype(np.uint8)
    m = np.zeros(128, dtype=np.uint8)
    m[_EMB_ORDER] = raw
    bad = []
    for a in range(0, 112, 16):
        d, dist = HAMMING_16114.decode(m[a:a + 16])
        if dist > 1:
            bad.append(a)          # 2 errors: detected, not located by the row code
        else:
            m[a:a + 16] = HAMMING_16114.encode(d)
    cols = np.flatnonzero(np.bitwise_xor.reduce(m.reshape(8, 16), axis=0))
    if len(bad) == 1:
        # the column parity row says which bits of the one damaged row are wrong
        a = bad[0]
        m[a + cols] ^= 1
        if HAMMING_16114.decode(m[a:a + 16])[1] != 0:
            return None
    elif bad or len(cols) > 1:
        return None
    # (one bad column with every row clean = an error in the parity row itself)
    data = bytes_msb(m[_EMB_DATA_IDX])
    if sum(data) % 31 != int_of(m[_EMB_CRC_IDX]):
        return None
    lc = LC.from_bytes(data)
    if lc.flco not in (FLCO_GROUP, FLCO_PRIVATE):
        return None
    return lc


# ---- bursts ---------------------------------------------------------------------------
def data_burst(lc: LC, cc: int, dt: int) -> bytes:
    b = np.zeros(BURST_BITS, dtype=np.uint8)
    b[INFO_POS] = full_lc_encode(lc, dt)
    b[ST_POS] = slot_type_bits(cc, dt)
    b[SYNC_POS] = SYNC_BITS["ms_data"]
    return bytes_msb(b)


def voice_burst(ambe3: list[bytes], n: int, cc: int = 0, frags: list[np.ndarray] | None = None) -> bytes:
    """n = position in the superframe, 0 (A, voice sync) .. 5 (F).
    ambe3: three 9-byte (72-bit) AMBE+2 frames as the DVSI stick gives them."""
    b = np.zeros(BURST_BITS, dtype=np.uint8)
    b[VOICE_POS] = bits_msb(b"".join(ambe3))
    if n == 0:
        b[SYNC_POS] = SYNC_BITS["ms_voice"]
    else:
        lcss = {1: 1, 2: 3, 3: 3, 4: 2}.get(n, 0)
        b[EMB_POS] = emb_bits(cc, False, lcss)
        if frags is not None and 1 <= n <= 4:
            b[EMBSIG_POS] = frags[n - 1]
    return bytes_msb(b)


def voice_ambe(burst_bits) -> list[bytes]:
    a = bytes_msb(np.asarray(burst_bits)[VOICE_POS])
    return [a[0:9], a[9:18], a[18:27]]


# ---- repeater (BS) downlink: CACH, and the wake-up CSBK ------------------------------------
CACH_SYMS = 12
TACT_POS = np.array([0, 4, 8, 12, 14, 18, 22])          # AT TC LS1 LS0 H0 H1 H2 (MMDVM DMRTX createCACH)
_TACT_BOOK = []
for _v in range(16):
    _at, _tc, _ls1, _ls0 = (_v >> 3) & 1, (_v >> 2) & 1, (_v >> 1) & 1, _v & 1
    _TACT_BOOK.append([_at, _tc, _ls1, _ls0, _at ^ _tc ^ _ls1, _tc ^ _ls1 ^ _ls0, _at ^ _tc ^ _ls0])
_TACT_BOOK = np.array(_TACT_BOOK, dtype=np.uint8)


def cach_bits(tc: int, at: int = 0, lcss: int = 0) -> np.ndarray:
    """24 CACH bits with an empty short LC (as MMDVM sends when idle)."""
    b = np.zeros(24, dtype=np.uint8)
    ls1, ls0 = (lcss >> 1) & 1, lcss & 1
    b[TACT_POS] = _TACT_BOOK[(at << 3) | (tc << 2) | (ls1 << 1) | ls0]
    return b


def cach_decode(bits24) -> tuple[int, int, int]:
    """-> (TC: 0 = the burst after it is TS1, 1 = TS2;  AT;  bit errors corrected)"""
    r = np.asarray(bits24, dtype=np.uint8)[TACT_POS]
    dist = np.sum(_TACT_BOOK != r[None, :], axis=1)
    v = int(np.argmin(dist))
    return (v >> 2) & 1, (v >> 3) & 1, int(dist[v])


DT_CSBK = 3
DT_IDLE = 9
CSBKO_BS_DWN_ACT = 0x38
CSBK_MASK = bytes((0xA5, 0xA5))


def crc_ccitt162(data: bytes) -> bytes:
    """MMDVMHost CCRC::addCCITT162: CRC-16 (0x1021, init 0, inverted), high byte first."""
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else crc << 1
            crc &= 0xFFFF
    crc ^= 0xFFFF
    return bytes((crc >> 8, crc & 0xFF))


def wakeup_burst(src: int, cc: int, bs_id: int = 0) -> bytes:
    """BS_Dwn_Act CSBK: wakes a sleeping repeater or duplex hotspot (MMDVMHost processWakeup)."""
    d = bytes((0x80 | CSBKO_BS_DWN_ACT, 0, 0, 0, bs_id >> 16 & 0xFF, bs_id >> 8 & 0xFF, bs_id & 0xFF,
               src >> 16 & 0xFF, src >> 8 & 0xFF, src & 0xFF))
    crc = bytes(a ^ b for a, b in zip(crc_ccitt162(d), CSBK_MASK))
    b = np.zeros(BURST_BITS, dtype=np.uint8)
    b[INFO_POS] = bptc_encode(d + crc)
    b[ST_POS] = slot_type_bits(cc, DT_CSBK)
    b[SYNC_POS] = SYNC_BITS["ms_data"]
    return bytes_msb(b)


def csbk_decode(burst_bits) -> bytes | None:
    data, _ = bptc_decode(np.asarray(burst_bits)[INFO_POS])
    crc = bytes(a ^ b for a, b in zip(data[10:12], CSBK_MASK))
    return data[:10] if crc_ccitt162(data[:10]) == crc else None


def bs_burst(burst: bytes, sync: str | None) -> bytes:
    """A burst as a repeater sends it: BS-sourced sync instead of MS."""
    b = bits_msb(burst).copy()
    if sync:
        b[SYNC_POS] = SYNC_BITS[sync]
    return bytes_msb(b)
