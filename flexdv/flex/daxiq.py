"""Receive through DAX IQ, the way FlexRadio's own DAX program does.

The operator assigns a DAX IQ channel (default 4) to the panadapter that shows
the digital slice, in SmartSDR.  FlexDV only creates the stream for that
channel: it does not create panadapters, slices or GUI clients.  (v0.3.1
created its own panadapter; on the FLEX-8000 that produced an extra slice,
ownership errors and a client-limit refusal.)

DAX IQ is centred on the panadapter centre, so the digital channel is
shifted to 0 Hz in software, low-passed, decimated to 24 kSPS and
FM-demodulated.  The heavy DSP runs on the mode's worker thread, not the
asyncio loop that also carries the radio API.
DAX IQ payloads are little-endian float32 I/Q pairs (M0LTE).
"""
from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger("flexdv.daxiq")

STANDARD_RATES = (24000, 48000, 96000, 192000)


def _parse_hex(text: str) -> int | None:
    for tok in text.replace(",", " ").split():
        try:
            return int(tok, 16)
        except ValueError:
            continue
    return None


class IqChannelDemod:
    """DAX IQ payloads -> shift channel to 0 Hz -> LPF/decimate to 24 kSPS -> FM discriminator."""

    def __init__(self, hz_per_unit: float = 1600.0, cutoff: float = 6500.0):
        self.k = hz_per_unit
        self.cutoff = cutoff
        self.rate = 0
        self.offset_hz = 0.0        # channel frequency minus panadapter centre
        self.little_endian: bool | None = None
        self._n = 0
        self._prev = np.complex64(1.0)

    def _setup(self, rate: int) -> None:
        self.rate = rate
        self.dec = max(1, rate // 24000)
        half = 24 * self.dec
        n = np.arange(-half, half + 1)
        fc = self.cutoff / rate
        h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(len(n))
        self.taps = (h / h.sum()).astype(np.complex64)[::-1]
        self.buf = np.zeros(len(self.taps) - 1, dtype=np.complex64)
        self.phase = 0
        self._n = 0
        log.info("DAX IQ demodulator set for %d S/s (decimate by %d)", rate, self.dec)

    def floats(self, raw: bytes) -> np.ndarray:
        raw = raw[: len(raw) // 8 * 8]
        if self.little_endian is None:
            le, be = np.frombuffer(raw, dtype="<f4"), np.frombuffer(raw, dtype=">f4")
            ok_le = bool(np.all(np.isfinite(le)) and np.max(np.abs(le), initial=0) < 50)
            ok_be = bool(np.all(np.isfinite(be)) and np.max(np.abs(be), initial=0) < 50)
            if ok_le != ok_be:
                self.little_endian = ok_le
                log.info("DAX IQ payload is %s-endian float32", "little" if ok_le else "big")
        return np.frombuffer(raw, dtype="<f4" if self.little_endian is not False else ">f4")

    def __call__(self, raw: bytes, rate: int) -> np.ndarray:
        if rate != self.rate:
            self._setup(rate)
        f = self.floats(raw)
        z = (f[0::2] + 1j * f[1::2]).astype(np.complex64)
        if not len(z):
            return np.zeros(0, dtype=np.float32)
        # shift the channel to 0 Hz (phase-continuous)
        n = self._n + np.arange(len(z))
        self._n = (self._n + len(z)) % (rate * 1000)
        z = z * np.exp(-2j * np.pi * self.offset_hz * n / rate).astype(np.complex64)
        # polyphase low-pass + decimate: only compute the samples we keep
        buf = np.concatenate([self.buf, z])
        L = len(self.taps)
        starts = np.arange(self.phase, len(buf) - L + 1, self.dec)
        if len(starts):
            win = np.lib.stride_tricks.sliding_window_view(buf, L)[starts]
            y = win @ self.taps
            self.phase = int(starts[-1] + self.dec - (len(buf) - L + 1))
        else:
            y = np.zeros(0, dtype=np.complex64)
            self.phase -= len(z)
        self.buf = buf[len(buf) - (L - 1):]
        if not len(y):
            return np.zeros(0, dtype=np.float32)
        prev = np.concatenate([[self._prev], y[:-1]])
        self._prev = y[-1]
        fdev = np.angle(y * np.conj(prev)) * (rate / self.dec) / (2 * np.pi)
        return (fdev / self.k).astype(np.float32)


class DaxIqReceiver:
    """Owns the DAX IQ stream; packets are passed raw to `on_payload(bytes, rate)`."""

    def __init__(self, api, channel: int = 4, rate_hz: int = 48000, on_payload=None):
        self.api = api
        self.channel = channel
        self.rate = rate_hz            # rate we assume until the radio reports one
        self.on_payload = on_payload
        self.stream_id: int | None = None
        self.state = "off"
        self.packets = 0
        self.gaps = 0
        self.samples = 0
        self._last_seq = None
        self._t0 = None
        self.measured_rate = 0
        self.level = 0.0
        self.started_at = 0.0

    async def _cmd(self, cmd: str, timeout: float = 5.0) -> tuple[int, str]:
        code, msg = await self.api.command(cmd, timeout=timeout)
        if code:
            log.warning("DAX IQ: '%s' failed: %08x %s", cmd, code, msg)
        return code, msg

    async def start(self, udp_port: int, want_rate_hz: int) -> bool:
        self.state = "starting"
        # The FLEX-8000 has taken >5 s to answer this; v0.3.2 gave up, retried and
        # ended up with two streams.  Wait long enough, and never retry while pending.
        code, msg = await self._cmd(f"stream create type=dax_iq daxiq_channel={self.channel}", timeout=20.0)
        sid = _parse_hex(msg) if not code else None
        if sid is None:
            self.state = f"stream refused ({code:08x} {msg})".strip()
            return False
        self.stream_id = sid
        self.state = "running"
        self.started_at = time.monotonic()
        log.info("DAX IQ stream 0x%08X open on channel %d", sid, self.channel)
        # the radio may answer slowly; the rate is confirmed by stream status or measurement
        code, _ = await self._cmd(f"stream set 0x{sid:08X} daxiq_rate={want_rate_hz}")
        if not code:
            self.rate = want_rate_hz
        return True

    async def stop(self) -> None:
        if self.stream_id is not None:
            await self._cmd(f"stream remove 0x{self.stream_id:08X}")
            self.stream_id = None
        self.state = "off"

    def stream_status(self, sid: str, kv: dict) -> None:
        """Also closes any other DAX IQ stream on our channel left from an earlier attempt."""
        try:
            other = int(sid, 16)
        except ValueError:
            return
        if (kv.get("type") == "dax_iq" and kv.get("daxiq_channel") == str(self.channel)
                and self.stream_id is not None and other != self.stream_id and "removed" not in kv):
            log.info("closing a leftover DAX IQ stream 0x%08X on channel %d", other, self.channel)
            import asyncio
            asyncio.ensure_future(self._cmd(f"stream remove 0x{other:08X}"))
        try:
            if self.stream_id is not None and int(sid, 16) == self.stream_id and "daxiq_rate" in kv:
                r = int(float(kv["daxiq_rate"]))
                self.rate = r * 1000 if r < 1000 else r
        except ValueError:
            pass

    def handle(self, pkt) -> bool:
        if self.stream_id is None or pkt.stream_id != self.stream_id:
            return False
        self.packets += 1
        if self._last_seq is not None and pkt.seq != (self._last_seq + 1) % 16:
            self.gaps += 1
        self._last_seq = pkt.seq
        n = len(pkt.payload) // 8
        now = time.monotonic()
        if self._t0 is None:
            self._t0, self.samples = now, 0
        self.samples += n
        span = now - self._t0
        if span > 3.0:
            self.measured_rate = int(self.samples / span)
            nearest = min(STANDARD_RATES, key=lambda r: abs(r - self.measured_rate))
            if abs(nearest - self.measured_rate) < 0.15 * nearest and nearest != self.rate:
                log.info("DAX IQ measured %d S/s; using %d", self.measured_rate, nearest)
                self.rate = nearest
            self._t0, self.samples = now, 0
        if self.on_payload is not None:
            self.on_payload(pkt.payload, self.rate)
        return True

    def describe(self) -> dict:
        return {"state": self.state, "channel": self.channel, "rate": self.rate,
                "measured_rate": self.measured_rate,
                "stream": f"0x{self.stream_id:08X}" if self.stream_id else None,
                "packets": self.packets, "seq_gaps": self.gaps}
