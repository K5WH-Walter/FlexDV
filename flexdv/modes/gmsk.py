"""GMSK modem and D-Star bit-stream receiver at 24 kHz (5 samples per bit).

TX: air bits -> NRZ (1 = negative deviation, as MMDVM) -> Gaussian filter
    (BT 0.35, 3 bits, MMDVM's taps) -> baseband for the software FM, where
    1.0 = the nominal 1200 Hz peak deviation.
RX: FM-discriminator baseband -> low-pass -> sync correlation (frame sync
    for the header, data sync every 21 frames) -> timing and level from each
    sync -> soft bits.  Voice frames are read on the flywheel between syncs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import dstarlib as D
from ..dsp import StreamingFIR

SPS = 5
# gaussfir(0.35, 1, 5) as in MMDVM DStarTX.cpp, unit DC gain per bit
_G = np.array([1001, 3514, 9333, 18751, 28499, 32767, 28499, 18751, 9333, 3514, 1001], dtype=np.float64)
GAUSS = (_G / _G.sum() * SPS).astype(np.float32)


class GmskModulator:
    def __init__(self, level: float = 1.0, invert: bool = False):
        self.level = level
        self.sign = -1.0 if invert else 1.0
        self.fir = StreamingFIR(GAUSS)

    def __call__(self, bits: np.ndarray) -> np.ndarray:
        nrz = (1.0 - 2.0 * np.asarray(bits, dtype=np.float32)) * self.sign * self.level
        up = np.zeros(len(nrz) * SPS, dtype=np.float32)
        up[::SPS] = nrz
        return self.fir(up)

    def flush(self) -> np.ndarray:
        return self.fir(np.zeros(len(GAUSS), dtype=np.float32))


def _rx_taps() -> np.ndarray:
    n = np.arange(-12, 13)
    fc = 3000.0 / 24000.0
    h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(len(n))
    return (h / h.sum()).astype(np.float32)


def _nrz(bits: np.ndarray) -> np.ndarray:
    return (1.0 - 2.0 * bits).astype(np.float32)


@dataclass
class Event:
    kind: str                      # header | voice | end | lost
    data: bytes = b""              # header: 41 bytes; voice: 9 AMBE bytes
    slow: bytes = b""              # voice: 3 raw slow-data bytes
    index: int = 0                 # voice: position in the superframe (0 = sync frame)
    quality: float = 0.0           # sync correlation, or header path metric


class DStarReceiver:
    SEARCH_RHO = 0.85              # sync correlation needed to start (both syncs)
    TRACK_RHO = 0.55               # data sync correlation that keeps us locked
    MAX_MISSES = 2                 # superframes without a data sync before giving up

    def __init__(self):
        self.fir = StreamingFIR(_rx_taps())
        self.ref_fs = _nrz(D.FRAME_SYNC_BITS)
        self.ref_ds = _nrz(D.DATA_SYNC_BITS)
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros(0, dtype=np.float32)
        self.locked = False
        self.pos = 0.0                 # sample index (in buf) of the next frame's first bit
        self.idx = 0                   # superframe index of that frame
        self.g, self.off, self.pol = 1.0, 0.0, 1.0
        self.misses = 0
        self.pending: float | None = None   # late entry: data sync seen, waiting for the next
        self.stuck = getattr(self, "stuck", 0)

    def reset_search(self) -> None:
        """Safety valve: drop everything and search afresh."""
        keep = 2100 * SPS
        self.buf = self.buf[-keep:] if len(self.buf) > keep else self.buf
        self.locked, self.pending, self.pos = False, None, 0.0

    # ---- helpers ----------------------------------------------------------
    def _at(self, p: np.ndarray) -> np.ndarray:
        """Linear interpolation of buf at fractional positions."""
        i0 = np.floor(p).astype(int)
        fr = (p - i0).astype(np.float32)
        return self.buf[i0] * (1 - fr) + self.buf[i0 + 1] * fr

    def _rho(self, start: float, ref: np.ndarray) -> float:
        seg = self._at(start + SPS * np.arange(len(ref)))
        c = seg - seg.mean()
        return float(c @ ref / ((np.linalg.norm(c) + 1e-9) * np.linalg.norm(ref)))

    def _fit(self, start: float, ref: np.ndarray, smooth: bool) -> None:
        seg = self._at(start + SPS * np.arange(len(ref)))
        a = np.vstack([self.pol * ref, np.ones_like(ref)]).T
        (g, off), *_ = np.linalg.lstsq(a, seg, rcond=None)
        if g <= 1e-6:
            return
        if smooth:
            g, off = 0.7 * self.g + 0.3 * g, 0.7 * self.off + 0.3 * off
        self.g, self.off = float(g), float(off)

    def _soft(self, start: float, n: int) -> np.ndarray:
        """n soft bits from `start`: + = bit 0, - = bit 1, ~unit amplitude."""
        v = self._at(start + SPS * np.arange(n))
        return self.pol * (v - self.off) / self.g

    def _refine(self, p: float, ref: np.ndarray, span: int) -> tuple[float, float]:
        """Best |correlation| within +-span samples of p, with parabolic sub-sample peak."""
        offs = np.arange(-span, span + 1)
        r = np.array([self._rho(p + o, ref) for o in offs])
        k = int(np.argmax(np.abs(r)))
        best = p + offs[k]
        if 0 < k < len(r) - 1:
            a, b, c = np.abs(r[k - 1]), np.abs(r[k]), np.abs(r[k + 1])
            den = a - 2 * b + c
            if den < 0:
                best += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        return best, float(r[k])

    def _search(self, lo: int, hi: int, ref: np.ndarray) -> tuple[int, float] | None:
        n = len(ref) * SPS
        if hi - lo <= 0 or hi + n > len(self.buf):
            return None
        win = np.lib.stride_tricks.sliding_window_view(self.buf[lo:hi + n], n)[:hi - lo, ::SPS]
        c = win - win.mean(axis=1, keepdims=True)
        rho = c @ ref / ((np.linalg.norm(c, axis=1) + 1e-9) * np.linalg.norm(ref))
        hits = np.flatnonzero(np.abs(rho) > self.SEARCH_RHO)
        if not len(hits):
            return None
        j0 = int(hits[0])
        j = j0 + int(np.argmax(np.abs(rho[j0:j0 + SPS])))
        return lo + j, float(rho[j])

    # ---- main entry -------------------------------------------------------
    def process(self, disc: np.ndarray) -> list[Event]:
        self.buf = np.concatenate([self.buf, self.fir(disc)])
        ev: list[Event] = []
        for _ in range(400):            # bounded: a bug must not freeze the mode worker
            got = self._step_locked(ev) if self.locked else self._step_search(ev)
            if not got:
                break
        else:
            self.stuck += 1
            self.reset_search()
        self._trim()
        return ev

    def _trim(self) -> None:
        keep_from = int(self.pos) - 8 * SPS if self.locked else len(self.buf) - (2100 * SPS)
        if self.pending is not None:
            keep_from = min(keep_from, int(self.pending) - 8 * SPS)
        keep_from = max(0, keep_from)
        if keep_from > 0:
            self.buf = self.buf[keep_from:]
            self.pos -= keep_from
            if self.pending is not None:
                self.pending -= keep_from

    def _step_search(self, ev: list[Event]) -> bool:
        L = 24 * SPS
        # late entry: confirm a data sync one superframe later
        if self.pending is not None:
            nxt = self.pending + D.SUPERFRAME * D.FRAME_BITS * SPS
            if nxt + L + 4 * SPS >= len(self.buf):
                return False
            p, r = self._refine(nxt, self.ref_ds, 3)
            cand, self.pending = self.pending, None
            if abs(r) >= self.TRACK_RHO:
                self.pol = 1.0 if r > 0 else -1.0
                self._fit(p, self.ref_ds, smooth=False)
                self._lock(p - 72 * SPS, 0, ev, r)
                return True
            # not confirmed: drop that candidate, or the next search finds it
            # again and we loop forever (v0.4.5-0.4.7 hang after an over)
            self.buf = self.buf[int(cand) + SPS:]
            return True
        hi = len(self.buf) - L - 2
        if hi <= 1:
            return False
        fs = self._search(1, hi, self.ref_fs)
        ds = self._search(1, hi, self.ref_ds)
        if fs is None and ds is None:
            self.buf = self.buf[max(0, hi - SPS):]
            return False
        if fs is not None and (ds is None or fs[0] <= ds[0]):
            j, r = fs
            hdr_start = j + L
            if hdr_start + D.HEADER_AIR_BITS * SPS + 2 * SPS >= len(self.buf):
                self.buf = self.buf[max(0, j - 2 * SPS):]       # wait for the whole header
                return False
            p, r = self._refine(j, self.ref_fs, 2)
            self.pol = 1.0 if r > 0 else -1.0
            self._fit(p, self.ref_fs, smooth=False)
            hb, metric = D.decode_header(self._soft(p + L, D.HEADER_AIR_BITS))
            if D.Header.crc_ok(hb):
                ev.append(Event("header", hb, quality=metric))
                self._lock(p + L + D.HEADER_AIR_BITS * SPS, 0, ev, r)
            else:
                self.buf = self.buf[j + SPS:]
            return True
        j, r = ds
        self.pending = float(j)        # lock on the next data sync, one superframe on
        return True

    def _lock(self, frame_start: float, idx: int, ev: list[Event], rho: float) -> None:
        self.locked, self.pos, self.idx, self.misses = True, frame_start, idx, 0

    def _find_end(self, start: float, nbits: int) -> int | None:
        """Bit offset of the end pattern (0x55 0x55 0xC8 0x7A) within nbits, or None."""
        bits = (self._soft(start, nbits) < 0).astype(np.int8)
        core = D.END_CORE_BITS.astype(np.int8)
        n = len(core)
        if len(bits) < n:
            return None
        win = np.lib.stride_tricks.sliding_window_view(bits, n)[: D.FRAME_BITS + 1]
        errs = np.sum(win != core, axis=1)
        hits = np.flatnonzero(errs <= 1)
        return int(hits[0]) if len(hits) else None

    def _step_locked(self, ev: list[Event]) -> bool:
        look = D.FRAME_BITS + len(D.END_SYNC_BITS)
        need = self.pos + (look + 4) * SPS + 2
        if need >= len(self.buf):
            return False
        # The end pattern can replace any frame (sync frame included) and some
        # radios start it off the frame grid, so look for it anywhere in this frame.
        k = self._find_end(self.pos, look)
        if k is not None:
            self.locked = False
            ev.append(Event("end"))
            self.buf = self.buf[int(self.pos) + (k + len(D.END_CORE_BITS)) * SPS:]
            self.pos = 0.0
            return True
        if self.idx % D.SUPERFRAME == 0:
            p, r = self._refine(self.pos + 72 * SPS, self.ref_ds, 2)
            if abs(r) >= self.TRACK_RHO and np.sign(r) == self.pol:
                self.pos = p - 72 * SPS
                self._fit(p, self.ref_ds, smooth=True)
                self.misses = 0
            else:
                self.misses += 1
                if self.misses > self.MAX_MISSES:
                    self.locked = False
                    ev.append(Event("lost"))
                    self.buf = self.buf[max(0, int(self.pos) - 4 * SPS):]
                    self.pos = 0.0
                    return True
        soft = self._soft(self.pos, D.FRAME_BITS)
        bits = (soft < 0).astype(np.uint8)
        b = D.bytes_lsb(bits)
        q = float(np.mean(np.minimum(np.abs(soft), 1.5)))      # ~1 clean, ~0.5 noise
        ev.append(Event("voice", b[:9], b[9:12], self.idx % D.SUPERFRAME, q))
        self.pos += D.FRAME_BITS * SPS
        self.idx += 1
        return True
