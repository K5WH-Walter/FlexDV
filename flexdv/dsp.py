"""Small DSP helpers shared by all modes (numpy only)."""
from __future__ import annotations

import threading
from collections import deque

import numpy as np


def rrc_taps(alpha: float, sps: int, span: int) -> np.ndarray:
    """Root-raised-cosine filter, unit energy, span in symbols."""
    n = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    taps = np.zeros_like(n, dtype=np.float64)
    for i, t in enumerate(n):
        if abs(t) < 1e-9:
            taps[i] = 1 - alpha + 4 * alpha / np.pi
        elif abs(abs(t) - 1 / (4 * alpha)) < 1e-9:
            taps[i] = (alpha / np.sqrt(2)) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
                                              + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
        else:
            taps[i] = (np.sin(np.pi * t * (1 - alpha)) + 4 * alpha * t * np.cos(np.pi * t * (1 + alpha))) \
                      / (np.pi * t * (1 - (4 * alpha * t) ** 2))
    return (taps / np.sqrt(np.sum(taps ** 2))).astype(np.float32)


def gaussian_taps(bt: float, sps: int, span: int) -> np.ndarray:
    """Gaussian pulse-shaping filter for GMSK (D-Star BT=0.5)."""
    t = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * bt)
    h = np.exp(-t ** 2 / (2 * sigma ** 2))
    return (h / h.sum()).astype(np.float32)


class StreamingFIR:
    def __init__(self, taps: np.ndarray):
        self.taps = np.asarray(taps, dtype=np.float32)
        self.state = np.zeros(len(self.taps) - 1, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self.state, np.asarray(x, dtype=np.float32)])
        y = np.convolve(buf, self.taps, mode="valid")
        self.state = buf[len(buf) - len(self.state):] if len(self.state) else self.state
        return y.astype(np.float32)


_LP8K = None


def _lp_taps() -> np.ndarray:
    global _LP8K
    if _LP8K is None:
        n = np.arange(-48, 49)
        fc = 3600 / 24000          # 3.6 kHz cutoff for 8 kHz voice
        h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(len(n))
        _LP8K = (h / h.sum()).astype(np.float32)
    return _LP8K


class Decim3:
    """24 kHz -> 8 kHz."""

    def __init__(self):
        self.fir = StreamingFIR(_lp_taps())
        self.phase = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = self.fir(x)
        out = y[self.phase::3]
        self.phase = (self.phase - len(y)) % 3
        return out


class Interp3:
    """8 kHz -> 24 kHz."""

    def __init__(self):
        self.fir = StreamingFIR(_lp_taps() * 3)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        up = np.zeros(len(x) * 3, dtype=np.float32)
        up[::3] = x
        return self.fir(up)


class SampleFifo:
    """Thread-safe float FIFO used between the realtime UDP side and mode threads."""

    def __init__(self, max_samples: int = 24000 * 4):
        self._chunks: deque[np.ndarray] = deque()
        self._count = 0
        self._max = max_samples
        self._lock = threading.Lock()

    def write(self, x: np.ndarray) -> None:
        if not len(x):
            return
        with self._lock:
            self._chunks.append(np.asarray(x, dtype=np.float32))
            self._count += len(x)
            while self._count > self._max:
                self._count -= len(self._chunks.popleft())

    def read(self, n: int, pad: bool = True) -> np.ndarray:
        with self._lock:
            out = np.zeros(n, dtype=np.float32) if pad else None
            got = 0
            parts = []
            while got < n and self._chunks:
                c = self._chunks[0]
                take = min(n - got, len(c))
                parts.append(c[:take])
                if take == len(c):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = c[take:]
                got += take
            self._count -= got
        data = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
        if pad:
            out[:len(data)] = data
            return out
        return data

    def __len__(self) -> int:
        return self._count

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._count = 0


def db_to_gain(db: float) -> float:
    return float(10 ** (db / 20))


class FmSubcarrier:
    """Software FM on an audio subcarrier, for running FM modes over a DIGU slice.

    TX: baseband (same units as the DFM path: 1.0 ~= `hz_per_unit` Hz deviation)
        -> cos(2*pi*(fc + k*v)) audio.   RX: audio -> complex mix to 0 Hz -> LPF ->
        frequency discriminator -> baseband units.
    """

    def __init__(self, fc: float = 6000.0, hz_per_unit: float = 1600.0, fs: float = 24000.0, amp: float = 0.5):
        self.fc, self.k, self.fs, self.amp = fc, hz_per_unit, fs, amp
        self.tx_phase = 0.0
        self.rx_n = 0
        n = np.arange(-40, 41)
        cutoff = 5500.0 / fs
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(len(n))
        self.lpf = (h / h.sum()).astype(np.float32)
        self.rx_state = np.zeros(len(self.lpf) - 1, dtype=np.complex64)
        self.prev = np.complex64(1.0)

    def modulate(self, v: np.ndarray) -> np.ndarray:
        inc = 2 * np.pi * (self.fc + self.k * np.asarray(v, dtype=np.float64)) / self.fs
        ph = self.tx_phase + np.cumsum(inc)
        self.tx_phase = float(ph[-1] % (2 * np.pi)) if len(ph) else self.tx_phase
        return (self.amp * np.cos(ph)).astype(np.float32)

    def modulate_iq(self, v: np.ndarray) -> np.ndarray:
        """Complex FM at -fc.  On a DIGU waveform the radio transmits only the
        negative half of the baseband and mirrors it, so this lands on the air at
        slice frequency + fc as an upright FM signal (M0LTE.Flex measurements)."""
        inc = 2 * np.pi * (self.fc + self.k * np.asarray(v, dtype=np.float64)) / self.fs
        ph = self.tx_phase + np.cumsum(inc)
        self.tx_phase = float(ph[-1] % (2 * np.pi)) if len(ph) else self.tx_phase
        return (self.amp * np.exp(-1j * ph)).astype(np.complex64)

    def demodulate(self, x: np.ndarray) -> np.ndarray:
        n = self.rx_n + np.arange(len(x))
        self.rx_n += len(x)
        z = np.asarray(x, dtype=np.float32) * np.exp(-2j * np.pi * self.fc * n / self.fs).astype(np.complex64)
        buf = np.concatenate([self.rx_state, z])
        y = np.convolve(buf, self.lpf, mode="valid")
        self.rx_state = buf[len(buf) - len(self.rx_state):]
        prev = np.concatenate([[self.prev], y[:-1]])
        self.prev = y[-1] if len(y) else self.prev
        f = np.angle(y * np.conj(prev)) * self.fs / (2 * np.pi)
        return (f / self.k).astype(np.float32)


class VoiceGate:
    """Turns decoded audio down during speech pauses.

    Low-rate vocoders (Codec2, AMBE) render the far end's background noise as
    a warbling "washing machine" sound between words. Each 20 ms block is
    compared with a peak tracker of recent speech level; blocks more than
    `open_below_db` under it are pauses. After a short hangover (so word
    endings and quiet syllables are kept) the gain glides down to
    -`depth_db`, and it snaps back the moment speech returns. Not a hard
    mute, so pauses sound quiet rather than chopped.
    """

    BLOCK = 160                 # 20 ms at 8 kHz

    def __init__(self, depth_db: float = 20.0, open_below_db: float = 18.0,
                 hang_ms: float = 200.0, release_ms: float = 80.0):
        self.depth_db = depth_db
        self.open_below_db = open_below_db
        self.hang = max(1, int(hang_ms / 20))
        self.release_blocks = max(1.0, release_ms / 20)
        self.reset()

    # decoded Codec2/AMBE speech peaks sit around -20..-30 dBFS; starting the
    # tracker here means pause noise heard first is never mistaken for speech
    START_REF_DB = -25.0
    IDLE_RESET_S = 4.0             # no audio this long = a new over (dropouts are shorter)

    def reset(self) -> None:
        self.ref_db = self.START_REF_DB   # speech peak tracker
        self.floor_db: float | None = None   # background-noise tracker
        self._pw: list[float] = []  # last three block powers
        self.atten_db = 0.0        # current attenuation
        self.quiet = 0             # blocks since speech
        self.run = 0               # consecutive speech blocks
        self._hold = self.hang
        self._last = 0.0

    def __call__(self, pcm: np.ndarray) -> np.ndarray:
        import time
        now = time.monotonic()
        if now - self._last > self.IDLE_RESET_S:   # long silence: new over
            self.reset()
        self._last = now
        if self.depth_db <= 0:
            return pcm
        out = np.asarray(pcm, dtype=np.float32).copy()
        for i in range(0, len(out), self.BLOCK):
            blk = out[i:i + self.BLOCK]
            # judge on a 60 ms average: syllables last longer than that,
            # the vocoder's noise bursts do not
            self._pw.append(float(np.mean(blk ** 2)))
            del self._pw[:-3]
            lvl = 10 * np.log10(sum(self._pw) / len(self._pw) + 1e-12)
            # background level: drops quickly, rises ~5 dB/s
            if self.floor_db is None:
                self.floor_db = lvl
            elif lvl < self.floor_db:
                self.floor_db += 0.5 * (lvl - self.floor_db)
            else:
                self.floor_db += 0.1
            speech = lvl > self.ref_db - self.open_below_db and (
                lvl > self.floor_db + 9.0 or lvl > self.ref_db - 6.0)
            # peak tracker: jumps up at once; decays ~1 dB/s only during
            # speech and holds through pauses, so a long pause can never
            # drag it down to the background-noise level
            self.ref_db = max(lvl, self.ref_db - (0.02 if speech else 0.0))
            if speech:
                self.quiet = 0
                self.run += 1
            else:
                if self.quiet == 0:   # speech just ended: hold open only after a real syllable
                    self._hold = self.hang if self.run >= 4 else 1
                self.quiet += 1
                self.run = 0
            start = self.atten_db
            if self.quiet == 0:
                self.atten_db = 0.0
            elif self.quiet > self._hold:
                self.atten_db = min(self.depth_db, self.atten_db + self.depth_db / self.release_blocks)
            # ramp across the block to avoid clicks
            g0, g1 = 10 ** (-start / 20), 10 ** (-self.atten_db / 20)
            blk *= np.linspace(g0, g1, len(blk), dtype=np.float32)
        return out
