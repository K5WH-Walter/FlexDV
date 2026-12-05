"""Link/keepalive clients for D-Star (DExtra), Fusion (YSF) and NXDN reflectors.

These hold the link up and report status on the configuration page.
Voice frame bridging for these three is on the roadmap (README).
"""
from __future__ import annotations

import asyncio
import logging
import time

log = logging.getLogger("flexdv.net")


class _Keepalive(asyncio.DatagramProtocol):
    mode = "?"
    interval = 5.0

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self.transport = None
        self.state = "disconnected"
        self.last_rx = 0.0
        self.listener = None

    async def start(self) -> None:
        if not self.host:
            self.state = "no host set"
            return
        await asyncio.get_running_loop().create_datagram_endpoint(lambda: self, remote_addr=(self.host, self.port))
        asyncio.create_task(self._loop())

    def connection_made(self, transport):
        self.transport = transport
        self.state = "linking"
        self.link()

    async def _loop(self) -> None:
        while self.transport:
            await asyncio.sleep(self.interval)
            if not self.transport:          # stopped while asleep
                break
            self.poll()
            if self.last_rx and time.time() - self.last_rx > 6 * self.interval:
                self.state = "no reply"

    def datagram_received(self, data, addr):
        self.last_rx = time.time()
        self.handle(data)

    def link(self) -> None: ...
    def poll(self) -> None: ...
    def handle(self, data: bytes) -> None: ...
    def unlink(self) -> None: ...

    async def stop(self) -> None:
        if self.transport:
            self.unlink()
            self.transport.close()
            self.transport = None
        self.state = "disconnected"


class YsfReflector(_Keepalive):
    mode = "YSF"

    def __init__(self, callsign: str, host: str, port: int = 42000):
        super().__init__(host, port)
        self.cs = callsign.upper().ljust(10)[:10].encode()

    def link(self):
        self.transport.sendto(b"YSFP" + self.cs)

    poll = link

    def handle(self, data):
        if data.startswith(b"YSFP"):
            self.state = "linked"
        elif data.startswith(b"YSFD"):
            self.state = "linked (traffic)"

    def unlink(self):
        self.transport.sendto(b"YSFU" + self.cs)


class NxdnReflector(_Keepalive):
    mode = "NXDN"

    def __init__(self, callsign: str, tg: int, host: str, port: int = 41400):
        super().__init__(host, port)
        self.cs = callsign.upper().ljust(10)[:10].encode()
        self.tg = tg

    def link(self):
        self.transport.sendto(b"NXDNP" + self.cs + self.tg.to_bytes(2, "big"))

    poll = link

    def handle(self, data):
        if data.startswith(b"NXDNP"):
            self.state = f"linked TG {self.tg}"
        elif data.startswith(b"NXDND"):
            self.state = f"linked TG {self.tg} (traffic)"

    def unlink(self):
        self.transport.sendto(b"NXDNU" + self.cs + self.tg.to_bytes(2, "big"))


class DExtraReflector(_Keepalive):
    """XRF / XLX reflectors (DExtra, UDP 30001)."""
    mode = "DSTR"
    interval = 3.0

    def __init__(self, callsign: str, module: str, host: str, port: int = 30001, my_module: str = "B"):
        super().__init__(host, port)
        self.cs = callsign.upper().ljust(8)[:8].encode()
        self.module, self.my_module = module.upper()[:1], my_module.upper()[:1]

    def link(self):
        self.transport.sendto(self.cs + self.my_module.encode() + self.module.encode() + b"\x00")

    def poll(self):
        self.transport.sendto(self.cs + b"\x00")

    def handle(self, data):
        if len(data) == 14 and data[10:13] == b"ACK":
            self.state = f"linked {self.module}"
        elif len(data) == 14 and data[10:13] == b"NAK":
            self.state = "refused"
        elif len(data) == 9:
            if not self.state.startswith("linked"):
                self.state = "linked"
        elif data.startswith(b"DSVT") and len(data) >= 27 and self.listener:
            # 27-byte voice packet: 9 bytes AMBE at offset 15, sequence at 14 (0x40 = last)
            self.listener.net_ambe(0, 0, [data[15:24]], end=bool(data[14] & 0x40))

    def unlink(self):
        self.transport.sendto(self.cs + self.my_module.encode() + b" \x00")
