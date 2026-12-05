"""FlexDV entry point: find the radio, register the modes, serve the config page."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import socket
from pathlib import Path

from . import __version__
from .ambe.manager import AmbeManager
from .config import Config
from .flex import vita
from .modes.ambe_modes import ALL as AMBE_ENGINES
from .net.manager import NetworkManager
from .waveform import Waveform, WaveformContext
from .web.server import WebServer

log = logging.getLogger("flexdv")


class _Discovery(asyncio.DatagramProtocol):
    def __init__(self, fut: asyncio.Future):
        self.fut = fut

    def datagram_received(self, data, addr):
        pkt = vita.parse(data)
        info = vita.parse_discovery(pkt) if pkt else None
        if info and not self.fut.done():
            self.fut.set_result((info.get("ip") or addr[0], info))


def _discovery_socket() -> socket.socket:
    """UDP 4992 shared with the radio's own discovery traffic (same as freedv-flex: SO_REUSEADDR)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except OSError:
            pass
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.bind(("0.0.0.0", vita.DISCOVERY_PORT))
    s.setblocking(False)
    return s


async def radio_on_localhost() -> bool:
    """Running inside the radio's container, the API is on this host."""
    try:
        _r, w = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", 4992), 1.5)
        w.close()
        return True
    except (OSError, asyncio.TimeoutError):
        return False


def _internal(ip: str) -> bool:
    """The radio's container network (the radio is 172.30.x.x seen from inside)."""
    return ip.startswith("127.") or ip.startswith("172.30.")


async def running_in_radio(config) -> bool:
    if os.environ.get("FLEXDV_IN_RADIO") in ("0", "1"):
        return os.environ["FLEXDV_IN_RADIO"] == "1"
    addr = os.environ.get("SSDR_RADIO_ADDRESS") or config.get("radio", "address") or ""
    if addr:
        return _internal(addr)
    try:
        import socket
        if _internal(socket.gethostbyname(socket.gethostname())):
            return True
    except OSError:
        pass
    return await radio_on_localhost()


async def discover(timeout: float = 30) -> tuple[str, dict]:
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    try:
        sock = _discovery_socket()
    except OSError as e:
        log.warning("cannot listen for discovery on UDP %d: %s", vita.DISCOVERY_PORT, e)
        await asyncio.sleep(timeout)
        raise asyncio.TimeoutError
    transport, _ = await loop.create_datagram_endpoint(lambda: _Discovery(fut), sock=sock)
    try:
        return await asyncio.wait_for(fut, timeout)
    finally:
        transport.close()


class RingLog(logging.Handler):
    """Keeps the last lines of the log for the configuration page."""

    def __init__(self, size: int = 500):
        super().__init__()
        from collections import deque
        self.lines = deque(maxlen=size)
        self.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))

    def emit(self, record):
        self.lines.append(self.format(record))


RING = RingLog()


class App:
    def __init__(self, config: Config):
        self.config = config
        self.ctx = WaveformContext(config)
        self.ctx.ambe = AmbeManager(config)
        self.ctx.net = NetworkManager(self.ctx)
        from .net.lists import Lists
        self.ctx.lists = Lists(Path(config.path).with_name("flexdv-lists.json"))
        from .heardlog import HeardLog
        from .userdb import UserDb
        try:
            self.userdb = UserDb(Path(config.path).with_name("flexdv-users.sqlite"),
                                 autostart=os.environ.get("FLEXDV_NO_USERDB_UPDATE") != "1")
        except Exception as e:                 # never stop the waveform over the contact list
            log.warning("user database unavailable (%s); names and locations will not be shown", e)
            self.userdb = None
        self.ctx.heard = HeardLog(self.userdb, Path(config.path).with_name("flexdv-heard.json"))
        if self.userdb is not None:
            self.userdb.on_updated = self.ctx.heard.relookup
        self.engines = self._engines()
        self.waveform: Waveform | None = None
        self.last_capture: bytes = b""
        self.last_capture_out: bytes = b""
        self.last_raw: bytes = b""
        self.role = "waveform"
        import json
        self._ambe_cfg = json.dumps(self.config.get("ambe", default={}), sort_keys=True)
        self.log_lines = RING.lines

    def _engines(self):
        engines = []
        try:
            from .modes.m17 import M17Engine
            engines.append(M17Engine(self.ctx))
        except OSError as e:          # libm17 / libcodec2 missing
            log.error("M17 disabled: %s", e)
        engines += [cls(self.ctx) for cls in AMBE_ENGINES]
        from .modes.p25 import P25Engine         # IMBE in software: no stick, no libm17
        engines.append(P25Engine(self.ctx))
        return engines

    async def config_saved(self) -> None:
        """After Save on the web page.  v0.5.3 closed the AMBE stick on every save
        (e.g. changing the mic level) and nothing reopened it: no voice either
        way until a restart.  Only an AMBE settings change touches the stick now,
        and it is found again straight away."""
        import json
        now = json.dumps(self.config.get("ambe", default={}), sort_keys=True)
        if now != self._ambe_cfg:
            self._ambe_cfg = now
            self.ctx.ambe.reset()
            asyncio.get_running_loop().run_in_executor(None, self.ctx.ambe.locate)
        await self.ctx.net.reconnect()
        if self.waveform is not None:
            await self.waveform.apply_operation()           # RF <-> network: transmit power
            await self.waveform.set_repeater_offset(reset_hold=True)   # repeater offset / access changed

    def rescan_ambe(self) -> None:
        self.ctx.ambe.reset()
        self.ctx.ambe.locate()

    async def capture(self, seconds: float) -> dict:
        """Record what the radio sends the active mode (discriminator audio) for analysis."""
        eng = next((e for e in self.engines if self.waveform and e.short == self.waveform.active_mode), None)
        if eng is None:
            return {"ok": False, "error": "Put a slice in a FlexDV mode first."}
        eng.capture, eng.capture_out = [], []
        await asyncio.sleep(max(1.0, min(seconds, 30.0)))
        chunks, eng.capture = eng.capture, None
        heard, eng.capture_out = eng.capture_out, None
        import io
        import wave
        import numpy as np
        x = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        pcm = (x / (peak or 1.0) * 0.9 * 32767).astype("<i2") if len(x) else np.zeros(0, dtype="<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(pcm.tobytes())
        self.last_capture = buf.getvalue()
        # what the speaker got (after decoding and pause quieting), true level
        y = np.concatenate(heard) if heard else np.zeros(0, dtype=np.float32)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
        self.last_capture_out = buf.getvalue()
        log.info("captured %.1f s of %s receive audio (peak %.4f before normalising)", len(x) / 24000, eng.short, peak)
        return {"ok": True, "seconds": round(len(x) / 24000, 2), "peak": round(peak, 5), "mode": eng.short,
                "decoded_seconds": round(len(y) / 8000, 2)}

    async def raw_capture(self, seconds: float) -> dict:
        """Lab: every VITA datagram in and out, untouched, plus a summary in the log."""
        if not self.waveform:
            return {"ok": False, "error": "not connected to the radio"}
        import struct
        import zipfile
        import io
        from collections import Counter
        self.waveform.raw_capture = []
        await asyncio.sleep(max(1.0, min(seconds, 10.0)))
        pk, self.waveform.raw_capture = self.waveform.raw_capture, None
        t0 = pk[0][0] if pk else 0.0
        lines, sizes, seqgaps, last_seq = [], Counter(), 0, {}
        bin_buf = io.BytesIO()
        for t, d, way in pk:
            if len(d) < 28:
                continue
            ptype, tst, length, sid = struct.unpack_from(">BBHI", d)
            seq = tst & 0x0F
            key = (way, sid)
            if way == "in" and key in last_seq and seq != (last_seq[key] + 1) % 16:
                seqgaps += 1
            last_seq[key] = seq
            sizes[(way, f"{sid:08x}", len(d), length)] += 1
            lines.append(f"{t - t0:9.5f} {way:3s} sid={sid:08x} type={ptype:02x} tst={tst:02x} seq={seq:2d} "
                         f"lenfield={length} bytes={len(d)}")
            bin_buf.write(struct.pack(">dB H", t - t0, 1 if way == "in" else 0, len(d)) + d)
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("packets.txt", "\n".join(lines))
            z.writestr("packets.bin", bin_buf.getvalue())
            z.writestr("README.txt", "packets.bin: repeated [float64 time][uint8 1=in 0=out][uint16 len][datagram]\n")
        self.last_raw = zbuf.getvalue()
        log.info("raw capture: %d datagrams; sequence gaps %d", len(pk), seqgaps)
        for (way, sid, n, lf), c in sizes.most_common(10):
            log.info("  %s stream %s: %d packets of %d bytes (length field %d words)", way, sid, c, n, lf)
        return {"ok": True, "packets": len(pk), "seq_gaps": seqgaps}

    def relay_enabled(self) -> bool:
        return self.role == "ambe_relay" or bool(self.config.get("ambe", "share_usb", default=False))

    def status(self) -> dict:
        return {"version": __version__, "role": self.role,
                "waveform": self.waveform.describe() if self.waveform else {"connected": False},
                "modes": [e.describe() for e in self.engines],
                "ambe": self.ctx.ambe.describe(),
                "network": self.ctx.net.describe()}

    async def _decide_role(self) -> str:
        role = str(self.config.get("radio", "role", default="auto"))
        if role in ("waveform", "ambe_relay"):
            return role
        # auto: inside the radio, receive through the waveform stream doesn't work
        # (FLEX-8000), so the in-radio copy only shares the AMBE stick with the Pi
        return "ambe_relay" if await running_in_radio(self.config) else "waveform"

    async def _health(self) -> None:
        """Every 30 s a one-line health report; if the radio loop or the active
        mode's worker stalls for 3 s, dump every thread's stack into the log."""
        import faulthandler
        import sys
        import threading
        import time as _t
        try:
            faulthandler.register(signal.SIGUSR1, all_threads=True)   # manual: systemctl kill -s USR1 flexdv
        except (AttributeError, ValueError):
            pass
        loop_beat = [_t.monotonic()]
        stop = threading.Event()

        def watch():
            dumped = float("-inf")
            while not stop.wait(1.0):
                now = _t.monotonic()
                wf = self.waveform
                eng = wf.engines.get(wf.active_mode) if wf and wf.active_mode else None
                stalled = []
                if now - loop_beat[0] > 3:
                    stalled.append(f"radio loop {now - loop_beat[0]:.0f} s")
                if eng is not None and eng._running and eng.worker_beat and now - eng.worker_beat > 3:
                    stalled.append(f"{eng.short} worker {now - eng.worker_beat:.0f} s")
                if stalled and now - dumped > 60:
                    dumped = now
                    log.error("STALL: %s - thread stacks follow", ", ".join(stalled))
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        threading.Thread(target=watch, name="watchdog", daemon=True).start()
        last = {}
        n = 0
        while True:
            await asyncio.sleep(1)
            loop_beat[0] = _t.monotonic()
            n += 1
            if n % 30:
                continue
            wf = self.waveform
            eng = wf.engines.get(wf.active_mode) if wf and wf.active_mode else None
            if eng is None:
                continue
            d = eng.diag
            rx, tx = d.get("rx_packets", 0), d.get("tx_packets", 0)
            drx, dtx = rx - last.get("rx", rx), tx - last.get("tx", tx)
            last.update(rx=rx, tx=tx)
            dev = self.ctx.ambe.dev
            log.info("health %s: radio packets rx +%d tx +%d in 30 s, worker %s (%.1f s ago), rx queue %d, "
                     "state %s, AMBE %s fails %s stale %s, threads %d", eng.short, drx, dtx,
                     "alive" if eng._thread and eng._thread.is_alive() else "DEAD",
                     _t.monotonic() - eng.worker_beat if eng.worker_beat else -1, eng._rxq.qsize(),
                     eng.status.state, "ok" if dev else "none", getattr(dev, "fails", "-"),
                     getattr(dev, "stale", "-"), threading.active_count())

    async def run(self, web_port: int) -> None:
        self.role = await self._decide_role()
        asyncio.ensure_future(self._health())
        await WebServer(self, port=web_port).start()
        loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:
                pass
        if self.role == "ambe_relay":
            log.info("AMBE relay role: sharing the AMBE stick on this host's USB with FlexDV on your Pi/PC "
                     "(no waveforms registered). Set radio.role to 'waveform' to run the full waveform here.")
            dev = await loop.run_in_executor(None, self.ctx.ambe.locate)
            if dev is None or getattr(dev.t, "kind", "") != "usb":
                log.warning("AMBE relay: no stick found on USB yet; plug it in and press Rescan")
            self.ctx.ambe.start_udp_relay(int(self.config.get("ambe", "relay_udp_port", default=2460)))
            await stop.wait()
            return
        loop.run_in_executor(None, self.ctx.ambe.locate)
        if self.relay_enabled():
            self.ctx.ambe.start_udp_relay(int(self.config.get("ambe", "relay_udp_port", default=2460)))
        while not stop.is_set():
            ip = os.environ.get("SSDR_RADIO_ADDRESS") or self.config.get("radio", "address")
            if not ip and await radio_on_localhost():
                ip = "127.0.0.1"
                log.info("running on the radio itself (API on 127.0.0.1)")
            if not ip:
                log.info("waiting for a FlexRadio discovery broadcast...")
                try:
                    ip, info = await discover()
                    log.info("found %s %s (%s) at %s", info.get("model"), info.get("nickname"), info.get("callsign"), ip)
                except asyncio.TimeoutError:
                    continue
            # Inside the radio (Docker waveform) the radio is reached on its internal
            # network; DAX IQ can't be delivered there (radio needs a LAN MAC address).
            self.ctx.extra["in_radio"] = _internal(ip) or os.environ.get("FLEXDV_IN_RADIO") == "1"
            if self.ctx.extra["in_radio"]:
                log.info("running inside the radio: DAX IQ receive is not available here")
            self.waveform = Waveform(self.ctx, self.engines, ip)
            try:
                await self.waveform.start()
                done = asyncio.create_task(self.waveform.api.connected.wait())
                # stay until the radio drops us or we are told to stop
                while self.waveform.api.connected.is_set() and not stop.is_set():
                    await asyncio.sleep(1)
                done.cancel()
            except (OSError, asyncio.TimeoutError) as e:
                log.error("radio %s: %s; retrying in 5 s", ip, e)
                await asyncio.sleep(5)
                continue
            if stop.is_set():
                await self.waveform.stop()
            else:
                log.warning("lost the radio, reconnecting")
                await asyncio.sleep(3)


def main() -> None:
    ap = argparse.ArgumentParser(description="FlexDV multi-mode digital voice waveform for FlexRadio")
    ap.add_argument("--config", help="config file (default /data/flexdv.json or ~/.config/flexdv)")
    ap.add_argument("--web-port", type=int, default=int(os.environ.get("FLEXDV_WEB_PORT", 8017)))
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger().addHandler(RING)
    log.info("FlexDV %s starting", __version__)
    asyncio.run(App(Config(a.config)).run(a.web_port))


if __name__ == "__main__":
    main()
