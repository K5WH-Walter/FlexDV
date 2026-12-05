"""Generic 4FSK modem on top of the Flex DFM (flat discriminator) path.

TX: symbols (+/-1, +/-3) -> zero-stuffed to sps -> pulse filter -> scaled
    baseband for the radio's FM modulator.
RX: discriminator audio -> matched filter -> sync-word search over every
    sampling phase -> gain/offset fitted on the known sync symbols ->
    frame payload symbols handed to the mode's decoder.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..dsp import StreamingFIR


class FskModulator:
    """`level` = baseband amplitude for a steady +3 symbol, as a fraction of the
    radio's DFM full scale (1.0).  FlexRadio's ThumbDV D-STAR waveform drove
    DFM at +/-0.75 for D-STAR's +/-1.2 kHz deviation, so 1.0 ~= 1.6 kHz."""

    def __init__(self, taps: np.ndarray, sps: int, level: float = 1.5, invert: bool = False):
        self.fir = StreamingFIR(taps)
        self.sps = sps
        self.level = level
        self.invert = invert
        # normalise so a run of +3 symbols comes out at exactly `level`
        self._norm = sps / float(np.sum(taps))

    def __call__(self, symbols: np.ndarray) -> np.ndarray:
        up = np.zeros(len(symbols) * self.sps, dtype=np.float32)
        up[::self.sps] = np.asarray(symbols, dtype=np.float32) * (-1 if self.invert else 1)
        return self.fir(up) * (self.level / 3.0) * self._norm

    def flush(self) -> np.ndarray:
        return self(np.zeros(len(self.fir.taps) // self.sps + 1))


@dataclass
class Frame:
    sync: int
    payload: np.ndarray       # payload symbols scaled to +/-1, +/-3
    score: float              # sync fit quality 0..1


class FskDemodulator:
    """Finds frames that start with one of `syncs` and carry `payload_syms` symbols."""

    def __init__(self, taps: np.ndarray, sps: int, syncs: dict[int, np.ndarray],
                 payload_syms: int, threshold: float = 0.80, invert: bool = False,
                 frac: bool = True, dd: bool = True, frame_len=None):
        """frame_len: for protocols whose frames differ in length (P25), a function of the
        payload symbols (at most payload_syms) giving how many belong to this frame."""
        self.frac, self.dd = frac, dd
        self.frame_len = frame_len
        self.fir = StreamingFIR(taps)
        self.sps = sps
        self.syncs = syncs                      # word -> 8..24 sync symbols
        self.sync_len = len(next(iter(syncs.values())))
        self.payload = payload_syms
        self.frame_samples = (self.sync_len + payload_syms) * sps
        self.threshold = threshold
        self.buf = np.zeros(0, dtype=np.float32)
        self.locked_phase: int | None = None
        self._g: float | None = None
        self._off = 0.0
        # Polarity is fixed by configuration: several protocols (M17's LSF and
        # stream syncs, for one) are exact inverses of each other, so a
        # polarity search would confuse frame types.
        self.polarity = -1.0 if invert else 1.0

    def _fit(self, seg: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
        """Least-squares gain/offset of received sync samples vs. known symbols."""
        a = np.vstack([ref, np.ones_like(ref)]).T
        (g, off), *_ = np.linalg.lstsq(a, seg, rcond=None)
        resid = seg - (g * ref + off)
        denom = np.sum((seg - seg.mean()) ** 2) + 1e-12
        r2 = 1 - np.sum(resid ** 2) / denom
        return float(g), float(off), float(r2)

    def _frac_offset(self, start: int, ref: np.ndarray) -> float:
        sl, sps = self.sync_len, self.sps
        if start < 1 or start + 1 + sl * sps > len(self.buf):
            return 0.0
        c = []
        for k in (-1, 0, 1):
            seg = self.buf[start + k:start + k + sl * sps:sps]
            seg = seg - seg.mean()
            c.append(float(seg @ ref) / (np.linalg.norm(seg) + 1e-12))
        den = c[0] - 2 * c[1] + c[2]
        if den >= 0:
            return 0.0
        return float(np.clip(0.5 * (c[0] - c[2]) / den, -0.5, 0.5))

    def process(self, disc: np.ndarray) -> list[Frame]:
        self.buf = np.concatenate([self.buf, self.fir(disc)])
        frames: list[Frame] = []
        sl, sps = self.sync_len, self.sps
        need = self.frame_samples + sps
        while len(self.buf) >= need:
            span = len(self.buf) - self.frame_samples
            if self.locked_phase is None:
                lo, hi = 0, span
            else:   # locked: only look a couple of samples either side
                lo, hi = max(0, self.locked_phase - 2), min(span, self.locked_phase + 3)
            win = np.lib.stride_tricks.sliding_window_view(self.buf[lo:hi + sl * sps], sl * sps)[:hi - lo, ::sps]
            if not len(win):
                break
            cen = win - win.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(cen, axis=1) + 1e-12
            best = None
            for word, ref in self.syncs.items():
                rho = cen @ ref / (norms * np.linalg.norm(ref))
                pol = self.polarity
                r = pol * rho
                hits = np.flatnonzero(r > self.threshold)
                if not len(hits):
                    continue
                # earliest sync in the buffer, refined to its peak within one symbol
                j0 = int(hits[0])
                j = j0 + int(np.argmax(r[j0:j0 + sps]))
                if best is None or j < best[1] - lo - sps // 2 or (abs(j - (best[1] - lo)) <= sps // 2 and r[j] > best[0]):
                    best = (float(r[j]), lo + j, word, pol)
            if best is None:
                if self.locked_phase is not None:
                    self.locked_phase = None      # lost lock, do a full search next pass
                    self._g = None
                    continue
                # keep the tail so a sync straddling blocks is not lost
                self.buf = self.buf[max(0, span - sl * sps):]
                break
            rho, start, word, pol = best
            ref = pol * self.syncs[word]
            seg = self.buf[start:start + sl * sps:sps]
            g, off, _ = self._fit(seg, ref)
            if self.locked_phase is not None and self._g is not None:
                # average with previous frames: 8 sync symbols alone are a noisy estimate
                g, off = 0.75 * self._g + 0.25 * g, 0.75 * self._off + 0.25 * off
            self._g, self._off = g, off
            idx = np.arange(start + sl * sps, start + self.frame_samples, sps)[:self.payload].astype(np.float64)
            if self.frac:
                # sub-sample timing from a parabola through the sync correlation
                # at start-1, start, start+1, then linear interpolation
                mu = self._frac_offset(start, ref)
                idx = np.clip(idx + mu, 0, len(self.buf) - 2)
                i0 = np.floor(idx).astype(int)
                fr = idx - i0
                pls = self.buf[i0] * (1 - fr) + self.buf[i0 + 1] * fr
            else:
                pls = self.buf[idx.astype(int)]
            sym = pol * (pls - off) / (g if abs(g) > 1e-9 else 1.0)
            n = self.payload
            if self.frame_len is not None:
                # this frame's own length, before the refit: what follows a short frame (a P25
                # terminator) may be silence, which would spoil the gain fitted over it
                n = max(1, min(self.payload, int(self.frame_len(sym))))
                sym, pls = sym[:n], pls[:n]
            if self.dd:
                # decision-directed refit of gain/offset over the whole payload
                dec = np.clip(2 * np.round((sym + 3) / 2) - 3, -3, 3)
                g2, off2, _ = self._fit(pls, pol * dec)
                if g2 * g > 0 and 0.5 < g2 / g < 2.0:
                    sym = pol * (pls - off2) / g2
            frames.append(Frame(word, sym.astype(np.float32), rho))
            # the next frame should start exactly one frame later
            keep = start + (sl + n) * sps - 2
            self.buf = self.buf[keep:]
            self.locked_phase = 2
        return frames

    def reset(self) -> None:
        self.buf = np.zeros(0, dtype=np.float32)
        self.locked_phase = None
