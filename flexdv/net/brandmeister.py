"""Brandmeister / DMR+ "Homebrew" (MMDVM) hotspot protocol client, UDP 62031.

Login:  RPTL<id>  -> RPTACK<salt>
        RPTK<id><sha256(salt+password)> -> RPTACK
        RPTC<config> -> RPTACK      (now logged in)
Keepalive RPTPING<id> -> MSTPONG ; voice/data in DMRD packets.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import struct
import time

log = logging.getLogger("flexdv.net.bm")


def build_rptc(cs: str, rid: int, rx_hz: int, tx_hz: int, cc: int, lat: float, lon: float,
               location: str, description: str = "FlexDV FlexRadio waveform") -> bytes:
    def f(v, n):
        return str(v).encode("ascii", "replace")[:n].ljust(n)
    return (b"RPTC" + struct.pack(">I", rid) + f(cs, 8) + f(f"{rx_hz:09d}", 9) + f(f"{tx_hz:09d}", 9)
            + f("01", 2) + f(f"{cc:02d}", 2) + f(f"{lat:08.4f}", 8) + f(f"{lon:09.4f}", 9) + f("000", 3)
            + f(location, 20) + f(description, 19) + b"4" + f("https://k5wh.net", 124)
            + f("20261129", 40) + f("FlexDV-0.1", 40))


def dmr_burst_ambe(burst33: bytes) -> list[bytes]:
    """Pull the three 72-bit AMBE+2 frames out of a 264-bit DMR voice burst."""
    bits = int.from_bytes(burst33, "big")
    def take(start, n):
        return (bits >> (264 - start - n)) & ((1 << n) - 1)
    f1 = take(0, 72)
    f2 = (take(72, 36) << 36) | take(156, 36)   # straddles the 48-bit sync/EMB centre
    f3 = take(192, 72)
    return [f.to_bytes(9, "big") for f in (f1, f2, f3)]


class Brandmeister(asyncio.DatagramProtocol):
    mode = "DMR"

    def __init__(self, callsign: str, repeater_id: int, password: str, host: str, port: int = 62031,
                 cc: int = 1, lat: float = 0.0, lon: float = 0.0, location: str = "",
                 rx_hz: int = 0, tx_hz: int = 0, slot: int = 2):
        self.callsign, self.rid, self._pw = callsign, repeater_id, password
        self.host, self.port = host, port
        self.cc, self.lat, self.lon, self.location = cc, lat, lon, location
        self.rx_hz, self.tx_hz, self.slot = rx_hz, tx_hz, slot
        self.transport = None
        self.state = "disconnected"
        self.last_pong = 0.0
        self.listener = None          # DMR engine: net_ambe(src, dst, frames, end)
        self._stream = None

    async def start(self) -> None:
        if not (self.host and self.rid and self._pw):
            self.state = "needs DMR ID, master and hotspot password"
            return
        loop = asyncio.get_running_loop()
        await loop.create_datagram_endpoint(lambda: self, remote_addr=(self.host, self.port))
        asyncio.create_task(self._keepalive())

    def connection_made(self, transport):
        self.transport = transport
        self._login()

    def _login(self) -> None:
        self.state = "login"
        self.transport.sendto(b"RPTL" + struct.pack(">I", self.rid))

    async def _keepalive(self) -> None:
        while self.transport:
            await asyncio.sleep(5)
            if self.state == "connected":
                self.transport.sendto(b"RPTPING" + struct.pack(">I", self.rid))
                if time.time() - self.last_pong > 30:
                    log.warning("Brandmeister master silent, logging in again")
                    self._login()
            elif self.state in ("login", "auth", "config", "refused"):
                self._login()

    def datagram_received(self, data: bytes, addr) -> None:
        if data.startswith(b"RPTACK"):
            if self.state == "login":
                salt = data[6:10]
                self.state = "auth"
                digest = hashlib.sha256(salt + self._pw.encode()).digest()
                self.transport.sendto(b"RPTK" + struct.pack(">I", self.rid) + digest)
            elif self.state == "auth":
                self.state = "config"
                self.transport.sendto(build_rptc(self.callsign, self.rid, self.rx_hz, self.tx_hz,
                                                 self.cc, self.lat, self.lon, self.location))
            elif self.state == "config":
                self.state = "connected"
                self.last_pong = time.time()
                log.info("logged in to Brandmeister %s as %s/%d", self.host, self.callsign, self.rid)
        elif data.startswith(b"MSTNAK"):
            self.state = "refused"
            log.error("Brandmeister refused login (check DMR ID and hotspot security password)")
        elif data.startswith(b"MSTPONG"):
            self.last_pong = time.time()
        elif data.startswith(b"MSTCL"):
            self.state = "closed by master"
        elif data.startswith(b"DMRD") and len(data) >= 53:
            self._dmrd(data)

    def _dmrd(self, d: bytes) -> None:
        src = int.from_bytes(d[5:8], "big")
        dst = int.from_bytes(d[8:11], "big")
        flags = d[15]
        frame_type = (flags >> 4) & 0x3
        dtype = flags & 0xF
        burst = d[20:53]
        if not self.listener:
            return
        if frame_type in (0, 1):                       # voice / voice sync
            self.listener.net_ambe(src, dst, dmr_burst_ambe(burst), end=False)
        elif frame_type == 2 and dtype == 2:           # voice terminator
            self.listener.net_ambe(src, dst, [], end=True)

    async def stop(self) -> None:
        if self.transport:
            self.transport.sendto(b"RPTCL" + struct.pack(">I", self.rid))
            self.transport.close()
            self.transport = None
        self.state = "disconnected"
