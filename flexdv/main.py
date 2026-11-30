"""FlexDV entry point: find the radio, register the modes, serve the config page."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import socket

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


class App:
    def __init__(self, config: Config):
        self.config = config
        self.ctx = WaveformContext(config)
        self.ctx.ambe = AmbeManager(config)
        self.ctx.net = NetworkManager(self.ctx)
        self.engines = self._engines()
        self.waveform: Waveform | None = None

    def _engines(self):
        engines = []
        try:
            from .modes.m17 import M17Engine
            engines.append(M17Engine(self.ctx))
        except OSError as e:          # libm17 / libcodec2 missing
            log.error("M17 disabled: %s", e)
        engines += [cls(self.ctx) for cls in AMBE_ENGINES]
        return engines

    async def config_saved(self) -> None:
        self.ctx.ambe.reset()
        await self.ctx.net.reconnect()

    def rescan_ambe(self) -> None:
        self.ctx.ambe.reset()
        self.ctx.ambe.locate()

    def status(self) -> dict:
        return {"version": __version__,
                "waveform": self.waveform.describe() if self.waveform else {"connected": False},
                "modes": [e.describe() for e in self.engines],
                "ambe": self.ctx.ambe.describe(),
                "network": self.ctx.net.describe()}

    async def run(self, web_port: int) -> None:
        await WebServer(self, port=web_port).start()
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, self.ctx.ambe.locate)
        stop = asyncio.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:
                pass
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
    log.info("FlexDV %s starting", __version__)
    asyncio.run(App(Config(a.config)).run(a.web_port))


if __name__ == "__main__":
    main()
