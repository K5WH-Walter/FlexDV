"""Mode engine framework.

Every digital mode plugs in as a ModeEngine.  The waveform core hands it
24 kHz discriminator audio (receive) and 24 kHz microphone audio
(transmit) one VITA packet at a time; the engine returns the same number
of samples for the speaker or the modulator.  Heavy work (vocoder,
FEC, Viterbi) runs in the engine's own worker thread so the realtime
UDP path never blocks.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..dsp import Decim3, Interp3, SampleFifo

if TYPE_CHECKING:
    from ..waveform import WaveformContext

log = logging.getLogger("flexdv.mode")

VOICE_RATE = 8000
VOICE_FRAME = 160            # 20 ms at 8 kHz


@dataclass
class ModeStatus:
    state: str = "idle"                 # idle | rx | tx | net-rx | net-tx | error
    last_heard: str = ""
    last_heard_dest: str = ""
    last_heard_time: float = 0.0
    signal_quality: float = 0.0         # 0..1 sync/BER based
    detail: str = ""
    extra: dict = field(default_factory=dict)


class ModeEngine:
    #: SmartSDR mode button text (<=4 chars) and long name
    short: str = "????"
    name: str = "Unknown"
    config_key: str = ""
    symbol_rate: int = 4800
    # DFM filter edges (Hz) passed to "waveform set ... rx_filter/tx_filter"
    rx_filter = (-4800, 4800)
    tx_filter = (0, 4800)
    needs_ambe: bool = True
    #: radio mode the waveform rides on ("waveform create ... underlying_mode=")
    underlying: str = "DFM"

    def __init__(self, ctx: "WaveformContext"):
        self.ctx = ctx
        self.status = ModeStatus()
        self.sps = 24000 // self.symbol_rate
        self.speaker = SampleFifo()       # 24 kHz audio to the Flex speaker
        self.modulator = SampleFifo()     # 24 kHz baseband to the Flex DFM modulator
        self._rxq: "queue.Queue" = queue.Queue(maxsize=2000)
        self._txq: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=400)
        self._decim = Decim3()
        self._interp = Interp3()
        self._mic8k = np.zeros(0, dtype=np.float32)
        self._mic_stats = [0.0, 0.0, 0]           # peak, sum of squares, samples (this transmission)
        self.transmitting = False
        self._tx_ending = False
        self._running = False
        self._thread: threading.Thread | None = None
        self.diag = {"rx_packets": 0, "tx_packets": 0, "rx_rms": 0.0, "tx_peak": 0.0,
                     "rx_packet_len": 0, "rx_zero_tail": 0}
        self.capture = None            # list of arrays while a diagnostic capture runs
        self._gate = None              # VoiceGate, quiets vocoder noise in speech pauses
        self.capture_out = None        # decoded 8 kHz audio (as played) while a capture runs
        self.external_rx = False       # True while receive comes from DAX IQ, not the waveform stream
        self.full_duplex = False       # satellite split: keep receiving the downlink while transmitting
        self.worker_beat = 0.0          # last time the worker loop came round (watchdog)

    # ---- lifecycle (called by the waveform core) ---------------------
    def activate(self) -> None:
        if self._running:
            return
        self._running = True
        self.on_activate()
        self._thread = threading.Thread(target=self._worker, name=f"mode-{self.short}", daemon=True)
        self._thread.start()

    def deactivate(self) -> None:
        self._running = False
        self.on_deactivate()

    def _mic_level(self, frame: np.ndarray) -> np.ndarray:
        """Per-mode mic gain before the vocoder, then a soft limiter.  The Flex mic
        stream can run near full scale, which AMBE+2 (Fusion) turns into harsh,
        over-driven audio; D-STAR's vocoder copes with it."""
        st = self._mic_stats
        st[0] = max(st[0], float(np.max(np.abs(frame))) if len(frame) else 0.0)
        st[1] += float(np.sum(frame.astype(np.float64) ** 2))
        st[2] += len(frame)
        try:
            db = float(self.ctx.config.get(self.config_key, "mic_gain_db", default=self.default_mic_gain_db))
        except (TypeError, ValueError):
            db = self.default_mic_gain_db
        if db:
            frame = frame * (10 ** (db / 20))
        lim, top = 0.8, 0.95                        # soft knee up to a ceiling: never hard-clips
        over = np.abs(frame) > lim
        if over.any():
            frame = frame.copy()
            frame[over] = np.sign(frame[over]) * (lim + (top - lim) * np.tanh((np.abs(frame[over]) - lim) / (top - lim)))
        return frame

    default_mic_gain_db = 0.0

    def learned_inverted(self) -> bool:
        return bool(self.ctx.config.get(self.config_key, "rf", "learned_inverted", default=False))

    def remember_polarity(self, inverted: bool) -> None:
        """Keep the polarity the last station was heard with, across idle time and
        restarts: transmitting with the wrong one makes a Yaesu with AMS fall back
        to analog FM, and then nothing works either way."""
        if inverted != self.learned_inverted():
            self.ctx.config.update({self.config_key: {"rf": {"learned_inverted": bool(inverted)}}})
            log.info("%s: transmit polarity (auto) is now %s, saved", self.short,
                     "inverted" if inverted else "normal")

    def start_tx(self) -> None:
        log.info("%s transmit start (%s)", self.short, "network" if self.network_mode else "RF")
        self._mic_stats = [0.0, 0.0, 0]
        self._mic8k = np.zeros(0, dtype=np.float32)
        self.modulator.clear()
        self.transmitting, self._tx_ending = True, False
        self._tx_dry, self._tx_fed = [0, 0], False
        self.status.state = "net-tx" if self.network_mode else "tx"
        self.release_ptt = False
        self._tx_entry = None
        self.on_tx_start()

    def end_tx(self) -> None:
        if self._tx_ending:
            return
        dry = self._tx_dry or [0, 0]
        if dry[0]:
            log.warning("%s transmit buffer ran dry %d times this over (%.0f ms of gaps): microphone audio "
                        "arrived late from the radio; a repeater may drop the signal at each gap",
                        self.short, dry[0], 1000 * dry[1] / 24000)
        pk, ss, n = self._mic_stats
        if n:
            db = lambda v: 20 * np.log10(max(v, 1e-6))
            try:
                gain = float(self.ctx.config.get(self.config_key, "mic_gain_db", default=self.default_mic_gain_db))
            except (TypeError, ValueError):
                gain = self.default_mic_gain_db
            log.info("%s mic into the vocoder: peak %.1f dBFS, average %.1f dBFS before the %+.0f dB mic gain "
                     "(aim for peaks near -6 dBFS after it)", self.short, db(pk), db(np.sqrt(ss / n)), gain)
        self._tx_ending = True
        self._tx_end_time = time.monotonic()
        if self._tx_entry and getattr(self.ctx, "heard", None) is not None:
            self.ctx.heard.tx_ended(self._tx_entry)
        self._tx_entry = None
        self.on_tx_end()

    _tx_dry = None
    _tx_fed = False
    release_ptt = False                 # set by an engine whose transmission is complete (a wake-up)

    def tx_finished(self) -> bool:
        # the worker may still be framing the last mic audio; give it 0.3 s
        return self._tx_ending and len(self.modulator) == 0 and \
            time.monotonic() - getattr(self, "_tx_end_time", 0) > 0.3

    def rx_resumed(self) -> None:
        self.transmitting = self._tx_ending = False
        self.status.state = "idle"

    @property
    def network_mode(self) -> bool:
        return self.ctx.config.get(self.config_key, "operation", default="rf") == "network"

    # ---- realtime path (asyncio thread) ------------------------------
    def rx_packet(self, samples: np.ndarray) -> np.ndarray:
        d = self.diag
        d["rx_packets"] += 1
        d["rx_packet_len"] = len(samples)
        if len(samples) >= 16 and not samples[-8:].any() and samples[:-16].any():
            d["rx_zero_tail"] += 1      # radio padded the packet with zeros (seen on 0.1.3)
        d["rx_rms"] = 0.98 * d["rx_rms"] + 0.02 * float(np.sqrt(np.mean(samples ** 2)))
        if self.external_rx:            # receive comes from DAX IQ; still feed the speaker
            return self.speaker.read(len(samples))
        if self.capture is not None:
            self.capture.append(samples.copy())
        if not self.network_mode:
            try:
                self._rxq.put_nowait(samples)
            except queue.Full:
                pass
        return self.speaker.read(len(samples))

    @property
    def iq_demod(self):
        if getattr(self, "_iq_demod", None) is None:
            from ..flex.daxiq import IqChannelDemod
            self._iq_demod = IqChannelDemod()
        return self._iq_demod

    def feed_iq(self, payload: bytes, rate: int) -> None:
        """A raw DAX IQ payload (asyncio thread): queue it, the worker demodulates."""
        if self.network_mode or self.transmitting:
            return
        try:
            self._rxq.put_nowait(("iq", payload, rate))
        except queue.Full:
            self.diag["iq_dropped"] = self.diag.get("iq_dropped", 0) + 1

    def wants_daxiq(self) -> bool:
        return False

    def xit_hz(self) -> int:
        return 0

    def access(self) -> str:
        """simplex | duplex (repeater / duplex hotspot, transmit on receive + offset) |
        split (two slices, satellite; every mode).  DMR calls duplex 'repeater'."""
        a = str(self.ctx.config.get(self.config_key, "rf", "access", default="simplex") or "simplex").lower()
        return "duplex" if a == "repeater" else a

    def repeater_offset_khz(self) -> float:
        """Transmit offset in duplex access (the mode page's 'Repeater offset', kHz).
        None in simplex or split, and in network operation: nothing goes out over RF then."""
        if self.network_mode or self.access() != "duplex":
            return 0.0
        try:
            return float(self.ctx.config.get(self.config_key, "rf", "repeater_offset_khz", default=0) or 0)
        except (TypeError, ValueError):
            return 0.0

    def split_allowed(self) -> bool:
        return self.access() == "split"

    def rit_hz(self) -> int:
        return 0

    def tx_packet(self, mic: np.ndarray) -> np.ndarray:
        try:
            self._txq.put_nowait(mic)
        except queue.Full:
            pass
        self.diag["tx_packets"] += 1
        if self.network_mode:
            # nothing goes out over RF: drop anything queued for the modulator (the end-of-over
            # padding), or the over never counts as finished and the radio stays keyed
            self.modulator.clear()
            return np.zeros(len(mic), dtype=np.float32)   # RF power is held at 0
        test = self.ctx.config.get("radio", "tx_test", default="off")
        if test and test != "off":
            return self._test_signal(test, len(mic))
        avail = len(self.modulator)
        if self._tx_dry is None:
            self._tx_dry = [0, 0]
        if avail < len(mic) and not self._tx_ending and self._tx_fed:
            # the modulator ran dry mid-over: the gap goes out as silence and shifts every later
            # frame (a repeater modem tracking the frame spacing then declares the signal lost)
            self._tx_dry[0] += 1
            self._tx_dry[1] += len(mic) - avail
        if avail:
            self._tx_fed = True
        out = self.shape_tx(self.modulator.read(len(mic)))
        if len(out):
            self.diag["tx_peak"] = max(0.95 * self.diag["tx_peak"], float(np.max(np.abs(out))))
        return out

    def _test_signal(self, kind: str, n: int) -> np.ndarray:
        """Lab: a known signal instead of the mode, to measure the radio's TX path."""
        level = float(self.ctx.config.get("radio", "tx_test_level", default=0.5))
        if kind == "noise":
            return (np.random.default_rng().standard_normal(n) * level / 3).astype(np.float32)
        freq = {"tone1k": 1000.0, "tone3k": 3000.0, "tone5k": 5000.0}.get(kind, 1000.0)
        ph = getattr(self, "_test_phase", 0.0) + 2 * np.pi * freq / 24000 * np.arange(1, n + 1)
        self._test_phase = float(ph[-1] % (2 * np.pi))
        return (level * np.sin(ph)).astype(np.float32)

    def shape_tx(self, baseband: np.ndarray) -> np.ndarray:
        """Hook: turn modem baseband into what the underlying radio mode needs."""
        return baseband

    def _track_offset(self, disc: np.ndarray) -> None:
        """How far off frequency received stations are, in Hz (the discriminator's average
        during an over).  The repeater's own transmitter is accurate, so its offset is our
        frequency error - and the transverter shares it on transmit.  K5WH: the repeater
        hears the Flex weak and broken in every mode while radios on frequency are clean."""
        fm = getattr(self, "fm", None)
        if fm is None or not len(disc):
            return
        st = self.status.state
        acc = self.__dict__.setdefault("_off_acc", [0.0, 0])
        if st == "rx":
            acc[0] += float(np.sum(disc)) * fm.k
            acc[1] += len(disc)
        elif acc[1] > 24000:                    # at least 1 s of a received over
            hz = acc[0] / acc[1]
            self.diag["rx_offset_hz"] = round(hz)
            log.info("%s received station %+.0f Hz off frequency%s", self.short, hz,
                     " - our transmit is probably off by the same amount (transverter oscillator?)"
                     if abs(hz) > 300 else "")
            acc[0], acc[1] = 0.0, 0
        else:
            acc[0], acc[1] = 0.0, 0

    def shape_rx(self, audio: np.ndarray) -> np.ndarray:
        """Hook: turn the radio's audio into discriminator-style baseband."""
        return audio

    # ---- worker ------------------------------------------------------
    def _worker(self) -> None:
        while self._running:
            self.worker_beat = time.monotonic()
            did = False
            try:
                mic = self._txq.get_nowait()
                did = True
                if self.transmitting and not self._tx_ending:
                    self._mic8k = np.concatenate([self._mic8k, self._decim(mic)])
                    while len(self._mic8k) >= VOICE_FRAME:
                        frame, self._mic8k = self._mic8k[:VOICE_FRAME], self._mic8k[VOICE_FRAME:]
                        frame = self._mic_level(frame)
                        self.encode_voice(frame)
            except queue.Empty:
                pass
            except Exception:
                log.exception("%s tx error", self.short)
            try:
                rx = self._rxq.get_nowait()
                did = True
                if not self.transmitting or self.full_duplex:
                    if isinstance(rx, tuple):          # raw DAX IQ payload(s)
                        # Batch ~40 ms: one DSP pass per batch instead of per tiny packet
                        # (packet-at-a-time cost half a Pi 4 core at 192 kS/s).
                        rate, parts, nbytes = rx[2], [rx[1]], len(rx[1])
                        target = int(rate * 0.04) * 8
                        while nbytes < target:
                            try:
                                nxt = self._rxq.get_nowait()
                            except queue.Empty:
                                time.sleep(0.005)
                                try:
                                    nxt = self._rxq.get_nowait()
                                except queue.Empty:
                                    break
                            if not isinstance(nxt, tuple) or nxt[2] != rate:
                                break                  # (rare) rate change: drop the odd one out
                            parts.append(nxt[1])
                            nbytes += len(nxt[1])
                        disc = self.iq_demod(b"".join(parts), rate)
                        d = self.diag
                        d["rx_rms"] = 0.98 * d["rx_rms"] + 0.02 * float(np.sqrt(np.mean(disc ** 2))) if len(disc) else d["rx_rms"]
                        if self.capture is not None:
                            self.capture.append(disc.copy())
                        self.demodulate(disc)
                    else:
                        disc = self.shape_rx(rx)
                        self._track_offset(disc)
                        self.demodulate(disc)
            except queue.Empty:
                pass
            except Exception:
                log.exception("%s rx error", self.short)
            try:
                did = self.background() or did
            except Exception:
                log.exception("%s background error", self.short)
            if not did:
                time.sleep(0.002)

    # ---- helpers for subclasses --------------------------------------
    def new_over(self) -> None:
        """A transmission started or ended: forget the last talker's level."""
        if self._gate is not None:
            self._gate.reset()

    def play_voice(self, pcm8k: np.ndarray) -> None:
        gain = 10 ** (self.ctx.config.get("radio", "rx_volume_db", default=0.0) / 20)
        if self._gate is None:
            from ..dsp import VoiceGate
            self._gate = VoiceGate()
        self._gate.depth_db = float(self.ctx.config.get("radio", "rx_pause_reduction_db", default=20.0))
        pcm = self._gate(np.asarray(pcm8k, dtype=np.float32))
        if self.capture_out is not None:
            self.capture_out.append(pcm * gain)
        if getattr(self.ctx, "heard", None) is not None:
            self.ctx.heard.touch(self.short)
        self.speaker.write(self._interp(pcm) * gain)

    def tx_heard(self, src, dst: str = "") -> None:
        """Our own over, for the heard list (marked TX; timed until unkey)."""
        if getattr(self.ctx, "heard", None) is None:
            return
        try:
            self._tx_entry = self.ctx.heard.transmitted(self.short, str(src), dst,
                                                        "Net" if self.network_mode else "RF")
        except Exception:
            log.exception("heard log (TX)")

    _tx_entry = None

    def heard(self, src: str, dst: str = "", quality: float | None = None) -> None:
        if src and src != self.status.last_heard:
            log.info("%s heard %s -> %s", self.short, src, dst)
        self.status.last_heard, self.status.last_heard_dest = src, dst
        self.status.last_heard_time = time.time()
        if getattr(self.ctx, "heard", None) is not None:
            try:
                self.ctx.heard.heard(self.short, src, dst, "Net" if self.network_mode else "RF")
            except Exception:
                log.exception("heard log")
        if quality is not None:
            self.status.signal_quality = quality

    # ---- to implement per mode ---------------------------------------
    def background(self) -> bool:
        """Extra work on the mode thread (e.g. vocoding network audio)."""
        return False

    def on_activate(self) -> None: ...
    def on_deactivate(self) -> None: ...
    def on_tx_start(self) -> None: ...
    def on_tx_end(self) -> None: ...

    def encode_voice(self, pcm8k: np.ndarray) -> None:
        """20 ms of 8 kHz mic audio (float -1..1): vocode, frame, modulate
        into self.modulator, or send to the network in network mode."""
        raise NotImplementedError

    def demodulate(self, disc: np.ndarray) -> None:
        """24 kHz DFM discriminator samples from the radio."""
        raise NotImplementedError

    def describe(self) -> dict:
        s = self.status
        return {"mode": self.short, "name": self.name, "state": s.state,
                "operation": "network" if self.network_mode else "rf",
                "last_heard": s.last_heard, "last_heard_dest": s.last_heard_dest,
                "last_heard_time": s.last_heard_time, "quality": round(s.signal_quality, 2),
                "detail": s.detail, "implemented": self.implemented(),
                "diag": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.diag.items()}}

    def implemented(self) -> dict:
        return {"rf_tx": False, "rf_rx": False, "net_tx": False, "net_rx": False}
