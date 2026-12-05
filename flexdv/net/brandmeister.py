"""Brandmeister / TGIF "Homebrew" (MMDVM) hotspot protocol client, UDP 62031.

Login:  RPTL<id>  -> RPTACK<salt>
        RPTK<id><sha256(salt+password)> -> RPTACK
        RPTC<config> -> RPTACK      (now logged in)
Keepalive RPTPING<id> -> MSTPONG ; voice/data in DMRD packets.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import random
import struct
import time

from .. import __version__

log = logging.getLogger("flexdv.net.bm")


def build_rptc(cs: str, rid: int, rx_hz: int, tx_hz: int, cc: int, lat: float, lon: float,
               location: str, description: str = "FlexDV FlexRadio waveform", slots: str = "4") -> bytes:
    def f(v, n):
        return str(v).encode("ascii", "replace")[:n].ljust(n)
    return (b"RPTC" + struct.pack(">I", rid) + f(cs, 8) + f(f"{rx_hz:09d}", 9) + f(f"{tx_hz:09d}", 9)
            + f("01", 2) + f(f"{cc:02d}", 2) + f(f"{lat:08.4f}", 8) + f(f"{lon:09.4f}", 9) + f("000", 3)
            + f(location, 20) + f(description, 19) + f(slots, 1) + f("https://k5wh.net", 124)
            + f("20261202", 40) + f(f"FlexDV-{__version__}", 40))


def dmrd(seq: int, src: int, dst: int, rid: int, slot: int, group: bool, kind: int, n: int,
         stream: int, burst33: bytes) -> bytes:
    """One DMRD packet (MMDVMHost CDMRNetwork::write).  kind: 'sync' voice A, 'voice' B..F
    (n = 1..5), or a data type (1 voice LC header, 2 terminator)."""
    flags = (0x80 if slot == 2 else 0x00) | (0x00 if group else 0x40)
    if kind == "sync":
        flags |= 0x10
    elif kind == "voice":
        flags |= n & 0x0F
    else:
        flags |= 0x20 | (int(kind) & 0x0F)
    return (b"DMRD" + bytes([seq & 0xFF]) + src.to_bytes(3, "big") + dst.to_bytes(3, "big")
            + struct.pack(">I", rid) + bytes([flags]) + struct.pack(">I", stream) + bytes(burst33)
            + b"\x00\x00")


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
    """Also TGIF: the same protocol, network="TGIF"."""
    mode = "DMR"

    def __init__(self, callsign: str, repeater_id: int, password: str, host: str, port: int = 62031,
                 cc: int = 1, lat: float = 0.0, lon: float = 0.0, location: str = "",
                 rx_hz: int = 0, tx_hz: int = 0, slot: int = 2, network: str = "Brandmeister"):
        self.network = network
        self.callsign, self.rid, self._pw = callsign, repeater_id, password
        self.host, self.port = host, port
        self.cc, self.lat, self.lon, self.location = cc, lat, lon, location
        # a network-only hotspot still reports a frequency: zeros are refused by some masters
        self.rx_hz, self.tx_hz, self.slot = rx_hz or 435000000, tx_hz or rx_hz or 435000000, slot
        self.transport = None
        self.state = "disconnected"
        self.last_pong = 0.0
        self.listener = None          # DMR engine: net_ambe(src, dst, frames, end)
        self._stream = None
        self._loop = None
        self._seq = 0
        self._refused = 0
        self._refused_at = time.time()
        self._tx_stream = 0
        self.sent = 0

    async def start(self) -> None:
        if not (self.host and self.rid and self._pw):
            self.state = "needs DMR ID, server and hotspot password"
            log.warning("%s: %s (Station and DMR tabs)", self.network, self.state)
            return
        loop = asyncio.get_running_loop()
        self._loop = loop
        log.info("%s: logging in to %s:%d as %s, hotspot ID %d", self.network, self.host, self.port,
                 self.callsign, self.rid)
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
                    log.warning("%s server silent, logging in again", self.network)
                    self._login()
            elif self.state == "refused":
                # don't hammer the server: once a minute after a refusal
                if time.time() - self._refused_at > 60:
                    self._refused_at = time.time()
                    self._login()
            elif self.state in ("login", "auth", "config"):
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
                # "4" = simplex hotspot (everything on TS2); "3" = duplex, both slots
                self.transport.sendto(build_rptc(self.callsign, self.rid, self.rx_hz, self.tx_hz,
                                                 self.cc, self.lat, self.lon, self.location,
                                                 slots="4" if self.slot == 2 else "3"))
            elif self.state == "config":
                self.state = "connected"
                self._refused = 0
                self.last_pong = time.time()
                log.info("logged in to %s %s as %s/%d (timeslot %d)", self.network, self.host,
                         self.callsign, self.rid, self.slot)
        elif data.startswith(b"MSTNAK"):
            step = {"login": "the ID (RPTL)", "auth": "the password (RPTK)", "config": "the configuration (RPTC)",
                    "connected": "the session (logged out by the server)"}.get(self.state, self.state)
            self.state = "refused"
            self._refused += 1
            self._refused_at = time.time()
            if self._refused == 1 or self._refused % 10 == 0:
                why = ("Check the hotspot security password (BrandMeister SelfCare), and that no other "
                       "hotspot is logged in with this ID (else set a Hotspot SSID on the Station tab)." if step.startswith("the password")
                       else "The password was accepted. The master turns the configuration down when this hotspot ID "
                            "is already logged in elsewhere (your repeater, Pi-Star or openSPOT using the same ID "
                            "and SSID): give FlexDV its own Hotspot SSID on the Station tab, e.g. 08. "
                            "If that does not help, set the hotspot security password again in SelfCare and here."
                       if step.startswith("the configuration") else
                       "Check the DMR ID and the hotspot security password.")
                log.error("%s refused the login at %s, hotspot ID %d, callsign %s (%d refusals). %s Trying "
                          "again every 60 s.", self.network, step, self.rid, self.callsign, self._refused, why)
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
        if self.slot == 1 and flags & 0x80:
            return                                     # duplex login: only our timeslot
        frame_type = (flags >> 4) & 0x3
        dtype = flags & 0xF
        burst = d[20:53]
        if not self.listener:
            return
        if frame_type in (0, 1):                       # voice / voice sync
            self.listener.net_ambe(src, dst, dmr_burst_ambe(burst), end=False)
        elif frame_type == 2 and dtype == 2:           # voice terminator
            self.listener.net_ambe(src, dst, [], end=True)

    # ---- transmit (called from the waveform's worker thread) ---------------------------
    @property
    def connected(self) -> bool:
        return self.state == "connected" and self.transport is not None

    def new_stream(self) -> None:
        self._tx_stream = random.randint(1, 0xFFFFFFFE)

    def send_burst(self, src: int, dst: int, group: bool, kind, n: int, burst33: bytes) -> bool:
        if not self.connected or self._loop is None:
            return False
        pkt = dmrd(self._seq, src, dst, self.rid, self.slot, group, kind, n, self._tx_stream, burst33)
        self._seq = (self._seq + 1) & 0xFF
        self.sent += 1
        tr = self.transport
        self._loop.call_soon_threadsafe(lambda: tr.sendto(pkt) if tr is not None and not tr.is_closing() else None)
        return True

    async def stop(self) -> None:
        if self.transport:
            self.transport.sendto(b"RPTCL" + struct.pack(">I", self.rid))
            self.transport.close()
            self.transport = None
        self.state = "disconnected"
