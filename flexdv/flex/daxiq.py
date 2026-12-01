"""Receive through DAX IQ instead of the waveform's receive stream.

On the FLEX-8000 the waveform receive stream only carries 16 usable I/Q
samples per 128-sample packet (measured with FlexDV's packet capture), which
is fine for narrow voice but not for 9 kHz FM data modes.  DAX IQ is the
radio's documented raw I/Q stream, so FlexDV opens its own panadapter
centred on the digital channel, assigns it a DAX IQ channel, and
demodulates FM in software.

Command sequence follows the bring-up that M0LTE documented on a FLEX-6500:
display pan c -> display pan s <pan> daxiq_channel= -> dax iq set <ch> pan= rate=
-> stream create type=dax_iq -> stream set <id> daxiq_rate=.
DAX IQ payloads are little-endian float32 I/Q pairs (unlike waveform audio).
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("flexdv.daxiq")


def _parse_hex(text: str) -> int | None:
    for tok in text.replace(",", " ").split():
        try:
            return int(tok, 16)
        except ValueError:
            continue
    return None


class FmDiscriminator:
    """Complex I/Q at `fs_in` -> low-pass -> decimate to 24 kSPS -> FM discriminator.

    Output is in the same units as the transmit side: Hz deviation / hz_per_unit.
    """

    def __init__(self, fs_in: int = 48000, fs_out: int = 24000, cutoff: float = 6500.0,
                 hz_per_unit: float = 1600.0):
        self.dec = max(1, fs_in // fs_out)
        self.fs_out = fs_in / self.dec
        self.k = hz_per_unit
        n = np.arange(-48, 49)
        fc = cutoff / fs_in
        h = 2 * fc * np.sinc(2 * fc * n) * np.hamming(len(n))
        self.taps = (h / h.sum()).astype(np.float32)
        self.state = np.zeros(len(self.taps) - 1, dtype=np.complex64)
        self.phase = 0
        self.prev = np.complex64(1.0)

    def __call__(self, z: np.ndarray) -> np.ndarray:
        buf = np.concatenate([self.state, z.astype(np.complex64)])
        y = np.convolve(buf, self.taps, mode="valid")
        self.state = buf[len(buf) - len(self.state):]
        y = y[self.phase::self.dec]
        self.phase = (self.phase - len(buf) + len(self.state)) % self.dec if self.dec > 1 else 0
        if not len(y):
            return np.zeros(0, dtype=np.float32)
        prev = np.concatenate([[self.prev], y[:-1]])
        self.prev = y[-1]
        f = np.angle(y * np.conj(prev)) * self.fs_out / (2 * np.pi)
        return (f / self.k).astype(np.float32)


class DaxIqReceiver:
    def __init__(self, api, channel: int = 4, rate_ksps: int = 48, on_samples=None):
        self.api = api
        self.channel = channel
        self.rate = rate_ksps
        self.on_samples = on_samples          # callback(disc: np.ndarray at 24 kSPS)
        self.pan_id: str | None = None
        self.stream_id: int | None = None
        self.center_mhz = 0.0
        self.state = "off"
        self.packets = 0
        self.gaps = 0
        self._last_count = None
        self.little_endian: bool | None = None
        self.disc = FmDiscriminator(fs_in=rate_ksps * 1000)
        self.level = 0.0
        self._retune_at = 0.0

    async def _cmd(self, cmd: str) -> tuple[int, str]:
        code, msg = await self.api.command(cmd)
        if code:
            log.warning("DAX IQ: '%s' failed: %08x %s", cmd, code, msg)
        return code, msg

    async def start(self, center_mhz: float, antenna: str, udp_port: int) -> bool:
        self.center_mhz = center_mhz
        self.state = "starting"
        await self._cmd(f"client udpport {udp_port}")
        cmd = f"display pan c freq={center_mhz:.6f}" + (f" ant={antenna}" if antenna else "")
        code, msg = await self._cmd(cmd)
        if code:
            # M0LTE's bring-up registers as a GUI client before creating a panadapter
            log.info("DAX IQ: retrying panadapter create after 'client gui'")
            await self._cmd("client gui")
            code, msg = await self._cmd(cmd)
        if code:
            self.state = f"panadapter refused ({code:08x})"
            return False
        pan = _parse_hex(msg)
        if pan is None:
            self.state = f"no panadapter id in reply '{msg}'"
            return False
        self.pan_id = f"0x{pan:08X}"
        for c in (f"display pan s {self.pan_id} daxiq_channel={self.channel}",
                  f"dax iq set {self.channel} pan={self.pan_id} rate={self.rate}"):
            await self._cmd(c)
        code, msg = await self._cmd(f"stream create type=dax_iq daxiq_channel={self.channel}")
        sid = _parse_hex(msg) if not code else None
        if sid is None:
            self.state = f"DAX IQ stream refused ({code:08x} {msg})"
            await self.stop()
            return False
        self.stream_id = sid
        await self._cmd(f"stream set 0x{sid:08X} daxiq_rate={self.rate}")
        self.state = "running"
        log.info("DAX IQ receive running: channel %d, %d kSPS, pan %s at %.6f MHz, stream 0x%08X",
                 self.channel, self.rate, self.pan_id, center_mhz, sid)
        return True

    async def retune(self, center_mhz: float) -> None:
        if not self.pan_id or abs(center_mhz - self.center_mhz) < 1e-6:
            return
        self.center_mhz = center_mhz
        await self._cmd(f"display pan s {self.pan_id} center={center_mhz:.6f}")
        log.info("DAX IQ panadapter retuned to %.6f MHz", center_mhz)

    async def stop(self) -> None:
        if self.stream_id is not None:
            await self._cmd(f"stream remove 0x{self.stream_id:08X}")
            self.stream_id = None
        if self.pan_id:
            await self._cmd(f"display pan r {self.pan_id}")
            self.pan_id = None
        self.state = "off"

    # ---- packets (asyncio thread) ---------------------------------------
    def handle(self, pkt) -> bool:
        if self.stream_id is None or pkt.stream_id != self.stream_id:
            return False
        self.packets += 1
        if self._last_count is not None and pkt.seq != (self._last_count + 1) % 16:
            self.gaps += 1
        self._last_count = pkt.seq
        raw = pkt.payload[: len(pkt.payload) // 8 * 8]
        if self.little_endian is None:
            le = np.frombuffer(raw, dtype="<f4")
            be = np.frombuffer(raw, dtype=">f4")
            ok_le = np.all(np.isfinite(le)) and np.max(np.abs(le), initial=0) < 50
            ok_be = np.all(np.isfinite(be)) and np.max(np.abs(be), initial=0) < 50
            if ok_le != ok_be:
                self.little_endian = bool(ok_le)
                log.info("DAX IQ payload is %s-endian float32", "little" if ok_le else "big")
        f = np.frombuffer(raw, dtype="<f4" if self.little_endian is not False else ">f4").astype(np.float32)
        z = f[0::2] + 1j * f[1::2]
        self.level = 0.98 * self.level + 0.02 * float(np.sqrt(np.mean(np.abs(z) ** 2))) if len(z) else self.level
        if self.on_samples is not None and len(z):
            self.on_samples(self.disc(z))
        return True

    def describe(self) -> dict:
        return {"state": self.state, "channel": self.channel, "rate_ksps": self.rate,
                "pan": self.pan_id, "stream": f"0x{self.stream_id:08X}" if self.stream_id else None,
                "center_mhz": round(self.center_mhz, 6), "packets": self.packets,
                "seq_gaps": self.gaps, "iq_level": round(self.level, 5),
                "endian": {None: "?", True: "little", False: "big"}[self.little_endian]}
