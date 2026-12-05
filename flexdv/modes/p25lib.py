"""P25 Phase 1 (C4FM, 4800 sym/s) frames: sync, NID, header (HDU), voice (LDU1/LDU2) and
terminator (TDU), with their FEC.  A port of the layouts in MMDVMHost (G4KLX, GPL-2.0+):
P25Utils (status symbols), P25NID, P25Data, P25Audio, P25LowSpeedData.

Bit numbering is MMDVMHost's: bit 0 is the first bit of the frame sync, MSB first.
Every 72 bits the air carries a 2-bit status symbol (bits 70,71 then +72): the
regions below skip those positions, as CP25Utils::encode/decode do.

Dibit to symbol (TIA-102.BAAA): 01 -> +3, 00 -> +1, 10 -> -1, 11 -> -3.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .ysflib import bits_msb, bytes_msb, golay24_decode, golay24_encode, _rem23

SYNC = bytes((0x55, 0x75, 0xF5, 0xFF, 0x77, 0xFF))
SYNC_SYMBOLS = None            # filled below (needs bytes_to_symbols)

DUID_HDU, DUID_TDU, DUID_LDU1, DUID_TSDU, DUID_LDU2, DUID_PDU, DUID_TDULC = 0x0, 0x3, 0x5, 0x7, 0xA, 0xC, 0xF
FRAME_BYTES = {DUID_HDU: 99, DUID_TDU: 18, DUID_LDU1: 216, DUID_LDU2: 216, DUID_TDULC: 54, DUID_TSDU: 45}
LCF_GROUP, LCF_PRIVATE = 0x00, 0x03
ALGO_CLEAR = 0x80
NULL_IMBE = bytes((0x04, 0x0C, 0xFD, 0x7B, 0xFB, 0x7D, 0xF2, 0x7B, 0x3D, 0x9E, 0x45))
DEFAULT_NAC = 0x293

# where the nine IMBE frames and six LC pieces sit in an LDU (start, stop bit; status symbols inside)
IMBE_REGIONS = ((114, 262), (262, 410), (452, 600), (640, 788), (830, 978), (1020, 1168), (1208, 1356),
                (1398, 1546), (1578, 1726))
LC_REGIONS = ((410, 452), (600, 640), (788, 830), (978, 1020), (1168, 1208), (1356, 1398))
LSD_REGION = (1546, 1578)
NID_REGION = (48, 114)
HDU_REGION = (114, 780)


# ---- dibits <-> symbols ---------------------------------------------------------------
def bytes_to_symbols(data: bytes) -> np.ndarray:
    return bits_to_symbols(bits_msb(data))


def bits_to_symbols(bits: np.ndarray) -> np.ndarray:
    b = np.asarray(bits, dtype=np.uint8).reshape(-1, 2)
    d = b[:, 0] * 2 + b[:, 1]
    # 01 -> +3, 00 -> +1, 10 -> -1, 11 -> -3
    return np.select([d == 1, d == 0, d == 2], [3.0, 1.0, -1.0], -3.0).astype(np.float32)


def symbols_to_bits(sym: np.ndarray) -> np.ndarray:
    """Hard decisions: first bit = negative, second bit = 1 for +3 and -3."""
    s = np.asarray(sym, dtype=np.float32)
    out = np.empty(2 * len(s), dtype=np.uint8)
    out[0::2] = s < 0
    out[1::2] = np.where(s >= 0, s > 2.0, s < -2.0)
    return out


SYNC_SYMBOLS = bytes_to_symbols(SYNC)


# ---- status-symbol-aware regions (CP25Utils) -------------------------------------------
@lru_cache(maxsize=64)
def positions(start: int, stop: int) -> np.ndarray:
    """Frame bit positions in [start, stop) that carry data (status symbols skipped)."""
    p = np.arange(start, stop)
    return p[~np.isin(p % 72, (70, 71))]


def put(frame: np.ndarray, start: int, stop: int, bits) -> None:
    pos = positions(start, stop)
    b = np.asarray(bits, dtype=np.uint8)
    frame[pos[:len(b)]] = b[:len(pos)]


def get(frame: np.ndarray, start: int, stop: int) -> np.ndarray:
    return np.asarray(frame)[positions(start, stop)]


def add_status(frame: np.ndarray, ss0: int = 1, ss1: int = 0) -> None:
    """Status symbols: 10 = 'inbound or outbound, unknown' (what a radio sends)."""
    n = len(frame)
    frame[np.arange(70, n, 72)] = ss0
    frame[np.arange(71, n, 72)] = ss1


# ---- NID: NAC (12) + DUID (4), BCH(63,16) + parity ------------------------------------
_BCH_G = (1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1,
          1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1)


@lru_cache(maxsize=4096)
def nid_bits(nac: int, duid: int) -> bytes:
    data = [(nac >> (11 - i)) & 1 for i in range(12)] + [(duid >> (3 - i)) & 1 for i in range(4)]
    n_k = 47
    bb = [0] * n_k
    for i in range(15, -1, -1):
        fb = data[i] ^ bb[n_k - 1]
        if fb:
            for j in range(n_k - 1, 0, -1):
                bb[j] = bb[j - 1] ^ 1 if _BCH_G[j] else bb[j - 1]
            bb[0] = 1 if _BCH_G[0] else 0
        else:
            bb[1:] = bb[:-1]
            bb[0] = 0
    parity = 1 if duid in (DUID_LDU1, DUID_LDU2) else 0
    return bytes(data + bb + [parity])


def nid_decode(nid64: np.ndarray, nacs=()) -> tuple[int, int, int] | None:
    """-> (nac, duid, bit errors) or None.  The NAC/DUID are read from the first 16 bits
    and checked against the full code word; the known NACs are tried as well."""
    n = np.asarray(nid64, dtype=np.uint8)[:64]
    first = int("".join(str(int(b)) for b in n[:16]), 2)
    cands = [(first >> 4, first & 0xF)]
    for nac in nacs:
        cands += [(nac, d) for d in FRAME_BYTES]
    best = None
    for nac, duid in cands:
        if duid not in FRAME_BYTES:
            continue
        errs = int(np.sum(np.frombuffer(nid_bits(nac & 0xFFF, duid), dtype=np.uint8)[:63] != n[:63]))
        if errs < 5 and (best is None or errs < best[2]):
            best = (nac & 0xFFF, duid, errs)
    return best


# ---- Hamming codes (P25 variants, as MMDVMHost CHamming) -------------------------------
def _h15113_parity(d) -> list[int]:
    return [d[0] ^ d[1] ^ d[2] ^ d[3] ^ d[4] ^ d[5] ^ d[6],
            d[0] ^ d[1] ^ d[2] ^ d[3] ^ d[7] ^ d[8] ^ d[9],
            d[0] ^ d[1] ^ d[4] ^ d[5] ^ d[7] ^ d[8] ^ d[10],
            d[0] ^ d[2] ^ d[4] ^ d[6] ^ d[7] ^ d[9] ^ d[10]]


_H15113_FIX = {0x01: 11, 0x02: 12, 0x04: 13, 0x08: 14, 0x0F: 0, 0x07: 1, 0x0B: 2, 0x03: 3, 0x0D: 4,
               0x05: 5, 0x09: 6, 0x0E: 7, 0x06: 8, 0x0A: 9, 0x0C: 10}


def h15113_decode(w) -> list[int]:
    d = [int(x) for x in w[:15]]
    p = _h15113_parity(d)
    syn = sum((p[i] != d[11 + i]) << i for i in range(4))
    if syn in _H15113_FIX:
        d[_H15113_FIX[syn]] ^= 1
    return d[:11]


def _h1063_parity(d) -> list[int]:
    return [d[0] ^ d[1] ^ d[2] ^ d[5], d[0] ^ d[1] ^ d[3] ^ d[5], d[0] ^ d[2] ^ d[3] ^ d[4], d[1] ^ d[2] ^ d[3] ^ d[4]]


_H1063_FIX = {0x01: 6, 0x02: 7, 0x04: 8, 0x08: 9, 0x07: 0, 0x0B: 1, 0x0D: 2, 0x0E: 3, 0x0C: 4, 0x03: 5}


def h1063_encode(d6) -> list[int]:
    d = [int(x) for x in d6[:6]]
    return d + _h1063_parity(d)


def h1063_decode(w) -> list[int]:
    d = [int(x) for x in w[:10]]
    p = _h1063_parity(d)
    syn = sum((p[i] != d[6 + i]) << i for i in range(4))
    if syn in _H1063_FIX:
        d[_H1063_FIX[syn]] ^= 1
    return d[:6]


# ---- Golay (23,12) and the shortened (18,6) --------------------------------------------
def golay23_encode(d12: int) -> int:
    return (d12 << 11) | _rem23(d12 << 11)


def golay23_decode(c23: int) -> int:
    return golay24_decode(c23 << 1)


def _int(bits) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def _bits(v: int, n: int) -> list[int]:
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


# ---- Reed-Solomon over GF(64) (x^6 + x + 1), first root alpha^1 -----------------------
_EXP = [0] * 128
_LOG = [0] * 64
_x = 1
for _i in range(63):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x40:
        _x ^= 0x43
for _i in range(63, 128):
    _EXP[_i] = _EXP[_i - 63]


def _mul(a: int, b: int) -> int:
    return 0 if a == 0 or b == 0 else _EXP[_LOG[a] + _LOG[b]]


def _div(a: int, b: int) -> int:
    return 0 if a == 0 else _EXP[(_LOG[a] - _LOG[b]) % 63]


@lru_cache(maxsize=8)
def _genpoly(nroots: int) -> tuple:
    g = [1]
    for i in range(1, nroots + 1):
        r = _EXP[i]
        ng = [0] * (len(g) + 1)
        for j, c in enumerate(g):
            ng[j] ^= c                    # x * g
            ng[j + 1] ^= _mul(c, r)       # - r * g (char 2)
        g = ng
    return tuple(g)                       # highest degree first


def rs_encode(data: list[int], n: int) -> list[int]:
    """Systematic RS(n, k): k = len(data) hexbits -> n hexbits (data first)."""
    nroots = n - len(data)
    g = _genpoly(nroots)
    rem = [0] * nroots
    for d in data:
        fb = d ^ rem[0]
        rem = rem[1:] + [0]
        if fb:
            for j in range(nroots):
                rem[j] ^= _mul(fb, g[j + 1])
    return list(data) + rem


def rs_decode(code: list[int], k: int) -> tuple[list[int] | None, int]:
    """-> (data hexbits or None, errors corrected).  Peterson-Gorenstein-Zierler via
    Berlekamp-Massey, Chien search and Forney on the shortened code."""
    n = len(code)
    nroots = n - k
    c = list(code)
    # syndromes: c(alpha^i), c[0] the highest power x^(n-1)
    synd = []
    for i in range(1, nroots + 1):
        s = 0
        for v in c:
            s = _mul(s, _EXP[i]) ^ v
        synd.append(s)
    if not any(synd):
        return c[:k], 0
    # Berlekamp-Massey
    lam, b = [1], [1]
    L, m, bb = 0, 1, 1
    for r in range(nroots):
        d = synd[r]
        for i in range(1, L + 1):
            if i < len(lam):
                d ^= _mul(lam[i], synd[r - i])
        if d == 0:
            m += 1
            continue
        t = lam + [0] * max(0, len(b) + m - len(lam))
        coef = _div(d, bb)
        for i, bv in enumerate(b):
            t[i + m] ^= _mul(coef, bv)
        if 2 * L <= r:
            L, b, bb, m = r + 1 - L, lam, d, 1
        else:
            m += 1
        lam = t
    lam = lam[:L + 1]
    if L > nroots // 2:
        return None, -1
    # Chien search over the code's positions (position p holds x^(n-1-p))
    errs = []
    for p in range(n):
        xinv = _EXP[(63 - (n - 1 - p)) % 63]
        v = 0
        for coef in reversed(lam):
            v = _mul(v, xinv) ^ coef
        if v == 0:
            errs.append(p)
    if len(errs) != L:
        return None, -1
    # Forney: omega = S(x) lam(x) mod x^nroots
    omega = [0] * nroots
    for i in range(nroots):
        for j in range(min(i + 1, len(lam))):
            omega[i] ^= _mul(lam[j], synd[i - j])
    dlam = [lam[i] if i % 2 == 1 else 0 for i in range(1, len(lam))]     # formal derivative
    for p in errs:
        X = _EXP[(n - 1 - p) % 63]
        xinv = _EXP[(63 - (n - 1 - p)) % 63]
        num = 0
        for i in reversed(range(nroots)):
            num = _mul(num, xinv) ^ omega[i]
        den = 0
        for i in reversed(range(len(dlam))):
            den = _mul(den, xinv) ^ dlam[i]
        if den == 0:
            return None, -1
        # first root alpha^1: e = X^(1-fcr) * omega / lam' = omega / lam'
        c[p] ^= _div(num, den)
        _ = X
    return c[:k], len(errs)


def _hex(bits) -> list[int]:
    b = np.asarray(bits, dtype=np.uint8)
    return [_int(b[i:i + 6]) for i in range(0, len(b) - 5, 6)]


def _unhex(vals) -> np.ndarray:
    return np.array([x for v in vals for x in _bits(v, 6)], dtype=np.uint8)


# ---- link control ------------------------------------------------------------------------
@dataclass
class LinkControl:
    src: int = 0
    dst: int = 0
    lcf: int = LCF_GROUP
    mfid: int = 0
    emergency: bool = False

    @property
    def group(self) -> bool:
        return self.lcf != LCF_PRIVATE

    def to_bytes(self) -> bytes:
        rs = bytearray(9)
        rs[0], rs[1] = self.lcf, self.mfid
        if self.lcf == LCF_PRIVATE:
            rs[3:6] = (self.dst & 0xFFFFFF).to_bytes(3, "big")
        else:
            rs[2] = 0x80 if self.emergency else 0
            rs[4:6] = (self.dst & 0xFFFF).to_bytes(2, "big")
        rs[6:9] = (self.src & 0xFFFFFF).to_bytes(3, "big")
        return bytes(rs)

    @classmethod
    def from_bytes(cls, rs: bytes) -> "LinkControl | None":
        lcf = rs[0]
        src = int.from_bytes(rs[6:9], "big")
        if lcf == LCF_GROUP:
            return cls(src, rs[4] << 8 | rs[5], lcf, rs[1], bool(rs[2] & 0x80))
        if lcf == LCF_PRIVATE:
            return cls(src, int.from_bytes(rs[3:6], "big"), lcf, rs[1])
        return None


def _lc_put(frame: np.ndarray, hexbits24: list[int]) -> None:
    bits = _unhex(hexbits24)                          # 144 bits -> 6 pieces of 24 data bits
    for k, (a, b) in enumerate(LC_REGIONS):
        piece = bits[24 * k:24 * (k + 1)]
        coded = [x for w in range(4) for x in h1063_encode(piece[6 * w:6 * w + 6])]
        put(frame, a, b, coded)


def _lc_get(frame: np.ndarray) -> list[int]:
    data = []
    for a, b in LC_REGIONS:
        raw = get(frame, a, b)
        for w in range(4):
            data += h1063_decode(raw[10 * w:10 * w + 10])
    return _hex(data)


# ---- IMBE voice frames (P25Audio) ---------------------------------------------------------
IMBE_INTERLEAVE = np.array((
    0, 7, 12, 19, 24, 31, 36, 43, 48, 55, 60, 67, 72, 79, 84, 91, 96, 103, 108, 115, 120, 127, 132, 139,
    1, 6, 13, 18, 25, 30, 37, 42, 49, 54, 61, 66, 73, 78, 85, 90, 97, 102, 109, 114, 121, 126, 133, 138,
    2, 9, 14, 21, 26, 33, 38, 45, 50, 57, 62, 69, 74, 81, 86, 93, 98, 105, 110, 117, 122, 129, 134, 141,
    3, 8, 15, 20, 27, 32, 39, 44, 51, 56, 63, 68, 75, 80, 87, 92, 99, 104, 111, 116, 123, 128, 135, 140,
    4, 11, 16, 23, 28, 35, 40, 47, 52, 59, 64, 71, 76, 83, 88, 95, 100, 107, 112, 119, 124, 131, 136, 143,
    5, 10, 17, 22, 29, 34, 41, 46, 53, 58, 65, 70, 77, 82, 89, 94, 101, 106, 113, 118, 125, 130, 137, 142))


def _prn(c0: int) -> np.ndarray:
    out = np.zeros(114, dtype=np.uint8)
    p = 16 * c0
    for i in range(114):
        p = (173 * p + 13849) % 65536
        out[i] = p >= 32768
    return out


def imbe_encode(imbe11: bytes) -> np.ndarray:
    """88 voice bits -> the 144 bits of one IMBE frame, interleaved (air order)."""
    u = bits_msb(imbe11)[:88]
    bit = []
    for k in range(4):
        bit += _bits(golay23_encode(_int(u[12 * k:12 * k + 12])), 23)
    for k in range(3):
        d = [int(x) for x in u[48 + 11 * k:59 + 11 * k]]
        bit += d + _h15113_parity(d)
    bit += [int(x) for x in u[81:88]]
    b = np.array(bit, dtype=np.uint8)
    b[23:137] ^= _prn(_int(u[0:12]))
    out = np.zeros(144, dtype=np.uint8)
    out[IMBE_INTERLEAVE] = b
    return out


def imbe_decode(air144: np.ndarray) -> tuple[bytes, int]:
    """144 air bits -> (11 bytes, corrections).  Golay and Hamming correct what they can."""
    b = np.asarray(air144, dtype=np.uint8)[IMBE_INTERLEAVE].copy()
    fixes = 0
    raw0 = _int(b[0:23])
    c0 = golay23_decode(raw0)
    fixes += int(golay23_encode(c0) != raw0)
    b[23:137] ^= _prn(c0)
    u = _bits(c0, 12)
    for k in range(1, 4):
        raw = _int(b[23 * k:23 * k + 23])
        d = golay23_decode(raw)
        fixes += int(golay23_encode(d) != raw)
        u += _bits(d, 12)
    for k in range(3):
        w = b[92 + 15 * k:107 + 15 * k]
        d = h15113_decode(w)
        fixes += int(d != [int(x) for x in w[:11]])
        u += d
    u += [int(x) for x in b[137:144]]
    return bytes_msb(np.array(u + [0] * 0, dtype=np.uint8)), fixes


# ---- whole frames ------------------------------------------------------------------------
def _new(duid: int, nac: int) -> np.ndarray:
    f = np.zeros(FRAME_BYTES[duid] * 8, dtype=np.uint8)
    f[0:48] = bits_msb(SYNC)
    put(f, *NID_REGION, np.frombuffer(nid_bits(nac & 0xFFF, duid), dtype=np.uint8))
    return f


def _finish(f: np.ndarray) -> bytes:
    add_status(f)
    return bytes_msb(f)


def hdu_frame(nac: int, lc: LinkControl, algid: int = ALGO_CLEAR, kid: int = 0) -> bytes:
    f = _new(DUID_HDU, nac)
    rs = bytearray(15)                       # MI (9) zero, MFID, ALGID, KID, TGID
    rs[9], rs[10] = lc.mfid, algid
    rs[11:13] = kid.to_bytes(2, "big")
    rs[13:15] = (lc.dst & 0xFFFF).to_bytes(2, "big")
    code = rs_encode(_hex(bits_msb(bytes(rs))), 36)
    bits = []
    for v in code:
        bits += _bits(golay24_encode(v) & 0x3FFFF, 18)   # shortened Golay (18,6,8)
    put(f, *HDU_REGION, bits)
    return _finish(f)


def hdu_decode(frame_bits: np.ndarray) -> int | None:
    """-> talkgroup from a header, or None."""
    raw = get(frame_bits, *HDU_REGION)[:648]
    vals = [golay24_decode(_int(raw[18 * i:18 * i + 18])) & 0x3F for i in range(36)]
    data, n = rs_decode(vals, 20)
    if data is None:
        return None
    b = bytes_msb(_unhex(data))
    return b[13] << 8 | b[14]


def ldu_frame(duid: int, nac: int, imbe: list[bytes], lc: LinkControl | None = None,
              algid: int = ALGO_CLEAR, kid: int = 0) -> bytes:
    """LDU1 (link control) or LDU2 (encryption sync) with nine 11-byte IMBE frames."""
    f = _new(duid, nac)
    for k, (a, b) in enumerate(IMBE_REGIONS):
        put(f, a, b, imbe_encode(imbe[k] if k < len(imbe) else NULL_IMBE))
    if duid == DUID_LDU1:
        _lc_put(f, rs_encode(_hex(bits_msb((lc or LinkControl()).to_bytes())), 24))
    else:
        es = bytearray(12)                   # MI (9) zero, ALGID, KID
        es[9] = algid
        es[10:12] = kid.to_bytes(2, "big")
        _lc_put(f, rs_encode(_hex(bits_msb(bytes(es))), 24))
    # low speed data: two zero bytes, each with its (zero) cyclic code parity
    put(f, *LSD_REGION, np.zeros(32, dtype=np.uint8))
    return _finish(f)


def tdu_frame(nac: int) -> bytes:
    return _finish(_new(DUID_TDU, nac))


@dataclass
class Ldu:
    duid: int
    imbe: list = field(default_factory=list)
    lc: LinkControl | None = None
    fixes: int = 0


def ldu_decode(frame_bits: np.ndarray, duid: int) -> Ldu:
    out = Ldu(duid)
    for a, b in IMBE_REGIONS:
        v, n = imbe_decode(get(frame_bits, a, b))
        out.imbe.append(v)
        out.fixes += n
    if duid == DUID_LDU1:
        data, _ = rs_decode(_lc_get(frame_bits), 12)
        if data is not None:
            out.lc = LinkControl.from_bytes(bytes_msb(_unhex(data)))
    return out


def frame_payload_symbols(duid: int) -> int:
    """Symbols after the 24-symbol sync for a frame type."""
    return FRAME_BYTES.get(duid, 18) * 4 - 24
