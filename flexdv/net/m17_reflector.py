"""M17 reflector client (mrefd / URF protocol, UDP 17000)."""
from __future__ import annotations

import asyncio
import logging
import struct
import time

log = logging.getLogger("flexdv.net.m17")


class M17Reflector(asyncio.DatagramProtocol):
    mode = "M17"

    def __init__(self, callsign: str, reflector: str, module: str, host: str, port: int = 17000):
        from ..modes import m17lib
        self.lib = m17lib
        self.callsign, self.reflector, self.module = callsign.upper(), reflector.upper(), module.upper()
        self.host, self.port = host, port
        self.transport = None
        self.state = "disconnected"
        self.last_rx = 0.0
        self.listener = None          # engine with net_voice(src, dst, fn, payload)
        self._my = m17lib.encode_callsign(self.callsign)

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        if not self.host:
            self.state = "no host set"
            return
        log.info("M17: linking to %s module %s at %s:%d as %s", self.reflector, self.module, self.host,
                 self.port, self.callsign)
        await loop.create_datagram_endpoint(lambda: self, remote_addr=(self.host, self.port))
        asyncio.create_task(self._watchdog())

    def connection_made(self, transport):
        self.transport = transport
        self._connect()

    def _connect(self) -> None:
        self.state = "connecting"
        self.transport.sendto(b"CONN" + self._my + self.module.encode()[:1])

    async def _watchdog(self) -> None:
        while self.transport:
            await asyncio.sleep(10)
            if time.time() - self.last_rx > 30:
                log.info("M17 reflector %s silent, reconnecting", self.reflector)
                self._connect()

    def datagram_received(self, data: bytes, addr) -> None:
        self.last_rx = time.time()
        magic = data[:4]
        if magic == b"ACKN":
            self.state = f"linked {self.reflector} {self.module}"
            log.info("M17 %s", self.state)
        elif magic == b"NACK":
            if not self.state.startswith("refused"):
                log.error("M17 reflector %s refused the link to module %s (NACK): check the module "
                          "is open on that reflector", self.reflector, self.module)
            self.state = "refused (NACK)"
        elif magic == b"PING":
            self.transport.sendto(b"PONG" + self._my)
        elif magic == b"DISC":
            self.state = "disconnected by reflector"
        elif magic == b"M17 " and len(data) >= 54:
            dst, src = data[6:12], data[12:18]
            fn = struct.unpack_from(">H", data, 34)[0]
            payload = data[36:52]
            if self.listener:
                self.listener.net_voice(self.lib.callsign(src), self.lib.callsign(dst), fn, payload)

    def send_voice(self, stream_id: int, lsf, fn: int, payload16: bytes) -> None:
        if not self.transport or not self.state.startswith("linked"):
            return
        lsd = lsf.to_bytes()[:28]            # LSF without its CRC
        body = b"M17 " + struct.pack(">H", stream_id) + lsd + struct.pack(">H", fn) + bytes(payload16)
        self.transport.sendto(body + struct.pack(">H", self.lib.crc(body)))

    async def stop(self) -> None:
        if self.transport:
            self.transport.sendto(b"DISC" + self._my)
            self.transport.close()
            self.transport = None
        self.state = "disconnected"
