"""Link/keepalive clients for D-Star (DExtra), Fusion (YSF) and NXDN reflectors.

Each holds the link up, hands received voice to the mode engine (listener) and
sends the engine's voice to the reflector:
  YSF   YSFReflector  "YSFD" + gateway/src/dst callsigns + count + the 120-byte air frame
  NXDN  NXDNReflector "NXDND" + src/dst IDs + flags + 33 bytes (LICH, SACCH, FACCH1 or 4x AMBE)
  D-STAR DExtra (XRF/XLX)  "DSVT" 56-byte header and 27-byte voice packets
Sends may come from the mode's worker thread: they are handed to the event loop.
"""
from __future__ import annotations

import asyncio
import logging
import random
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
        self._aloop = None
        self.sent = 0

    async def start(self) -> None:
        if not self.host:
            self.state = "no host set"
            log.warning("%s: no reflector address known", self.mode)
            return
        self._aloop = asyncio.get_running_loop()
        log.info("%s: linking to %s:%d", self.mode, self.host, self.port)
        await self._aloop.create_datagram_endpoint(lambda: self, remote_addr=(self.host, self.port))
        asyncio.create_task(self._loop())

    @property
    def connected(self) -> bool:
        return self.transport is not None and self.state.startswith("linked")

    def _send(self, pkt: bytes) -> None:
        """Thread-safe send (the engine's worker thread calls this)."""
        tr, lp = self.transport, self._aloop
        if tr is None or lp is None:
            return
        self.sent += 1
        lp.call_soon_threadsafe(lambda: tr.sendto(pkt) if not tr.is_closing() else None)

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
            if not self.state.startswith("linked"):
                log.info("YSF: linked to %s:%d", self.host, self.port)
            self.state = "linked"
        elif data.startswith(b"YSFD") and len(data) >= 155:
            self.state = "linked (traffic)"
            if self.listener is not None and hasattr(self.listener, "net_ysf"):
                src = data[14:24].decode("ascii", "replace").strip()
                self.listener.net_ysf(bytes(data[35:155]), src, bool(data[34] & 1))

    def unlink(self):
        self.transport.sendto(b"YSFU" + self.cs)

    def send_frame(self, frame120: bytes, n: int, end: bool = False, dest: str = "ALL") -> None:
        """One 120-byte air frame (sync + FICH + payload), as MMDVMHost's YSFNetwork::write."""
        dst = dest.upper().ljust(10)[:10].encode("ascii", "replace")
        self._send(b"YSFD" + self.cs + self.cs + dst + bytes((((n % 128) << 1) | (1 if end else 0),))
                   + bytes(frame120)[:120].ljust(120, b"\x00"))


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
            if not self.state.startswith("linked"):
                log.info("NXDN: linked to TG %d at %s:%d", self.tg, self.host, self.port)
            self.state = f"linked TG {self.tg}"
        elif data.startswith(b"NXDND") and len(data) >= 43:
            self.state = f"linked TG {self.tg} (traffic)"
            if self.listener is not None and hasattr(self.listener, "net_nxdn"):
                self.listener.net_nxdn(data[5] << 8 | data[6], data[7] << 8 | data[8], data[9], bytes(data[10:43]))

    def send_data(self, data33: bytes, src: int, dst: int, group: bool = True) -> None:
        """NXDNGateway's writeData: the flags say group, and header (0x04) / trailer (0x08)."""
        d = bytes(data33)[:33].ljust(33, b"\x00")
        flags = 0x01 if group else 0x00
        if d[0] in (0x81, 0x83):
            flags |= 0x04 if d[5] == 0x01 else 0x08 if d[5] == 0x08 else 0
        self._send(b"NXDND" + (src & 0xFFFF).to_bytes(2, "big") + (dst & 0xFFFF).to_bytes(2, "big")
                   + bytes((flags,)) + d)

    def unlink(self):
        self.transport.sendto(b"NXDNU" + self.cs + self.tg.to_bytes(2, "big"))


class DExtraReflector(_Keepalive):
    """XRF / XLX reflectors (DExtra, UDP 30001)."""
    mode = "DSTR"
    interval = 3.0

    def __init__(self, callsign: str, module: str, host: str, port: int = 30001, my_module: str = "B",
                 reflector: str = ""):
        super().__init__(host, port)
        self.callsign = callsign.upper()
        self.cs = callsign.upper().ljust(8)[:8].encode()
        self.module, self.my_module = module.upper()[:1], my_module.upper()[:1]
        self.reflector = (reflector or "").upper()[:7]
        self._stream = 0
        self._rx_stream = None

    def link(self):
        self.transport.sendto(self.cs + self.my_module.encode() + self.module.encode() + b"\x00")

    def poll(self):
        self.transport.sendto(self.cs + b"\x00")

    def handle(self, data):
        if len(data) == 14 and data[10:13] == b"ACK":
            if not self.state.startswith("linked"):
                log.info("D-STAR: linked to %s module %s (%s:%d)", self.reflector or "reflector", self.module,
                         self.host, self.port)
            self.state = f"linked {self.module}"
        elif len(data) == 14 and data[10:13] == b"NAK":
            if self.state != "refused":
                log.error("D-STAR: %s refused the link to module %s", self.reflector or "reflector", self.module)
            self.state = "refused"
        elif len(data) == 9:
            if not self.state.startswith("linked"):
                self.state = "linked"
        elif data.startswith(b"DSVT") and len(data) == 56 and data[4] == 0x10:
            # header: flags at 15, then RPT2, RPT1, UR, MY, MY suffix, CRC
            from ..modes.dstarlib import Header
            self._rx_stream = data[12:14]
            if self.listener is not None and hasattr(self.listener, "net_dstar_header"):
                self.listener.net_dstar_header(Header.from_bytes(bytes(data[15:56])))
        elif data.startswith(b"DSVT") and len(data) >= 27 and data[4] == 0x20 and self.listener:
            # 27-byte voice packet: 9 bytes AMBE at offset 15, sequence at 14 (0x40 = last)
            self.listener.net_ambe(0, 0, [bytes(data[15:24])], end=bool(data[14] & 0x40))

    # ---- transmit (ircDDBGateway's DExtra packets) ----------------------------------
    _BAND = b"\x20\x00\x02\x01"

    def rpt_fields(self) -> tuple[str, str]:
        """RPT1 = our 'repeater' (callsign + our module), RPT2 = the reflector + its module."""
        return (self.callsign[:7].ljust(7) + self.my_module,
                (self.reflector or "XRF000")[:7].ljust(7) + self.module)

    def send_header(self, header41: bytes) -> None:
        self._stream = random.randint(1, 0xFFFF)
        pkt = b"DSVT\x10\x00\x00\x00" + self._BAND + self._stream.to_bytes(2, "little") + b"\x80" + bytes(header41)
        for _ in range(2):
            self._send(pkt)

    def send_voice(self, ambe9: bytes, slow3: bytes, seq: int, end: bool = False) -> None:
        self._send(b"DSVT\x20\x00\x00\x00" + self._BAND + self._stream.to_bytes(2, "little")
                   + bytes(((seq % 21) | (0x40 if end else 0),)) + bytes(ambe9) + bytes(slow3))

    def unlink(self):
        self.transport.sendto(self.cs + self.my_module.encode() + b" \x00")


# ---- P25 (P25Reflector: the voice records MMDVMHost sends P25Gateway, polled with 0xF0) ------
P25_REC = {
    0x62: bytes((0x62, 0x02, 0x02, 0x0C, 0x0B, 0x12, 0x64, 0x00, 0x00, 0x80)) + bytes(12),
    0x6B: bytes((0x6B, 0x02, 0x02, 0x0C, 0x0B, 0x12, 0x64, 0x00, 0x00, 0x80)) + bytes(12),
    0x63: bytes((0x63,)) + bytes(12) + b"\x02", 0x6C: bytes((0x6C,)) + bytes(12) + b"\x02",
    0x67: bytes((0x67, 0xF0, 0x9D, 0x6A)) + bytes(12) + b"\x02",
    0x68: bytes((0x68, 0x19, 0xD4, 0x26)) + bytes(12) + b"\x02",
    0x69: bytes((0x69, 0xE0, 0xEB, 0x7B)) + bytes(12) + b"\x02",
    0x71: bytes((0x71, 0xAC, 0xB8, 0xA4)) + bytes(12) + b"\x02",
    0x72: bytes((0x72, 0x9B, 0xDC, 0x75)) + bytes(12) + b"\x02",
    0x6A: bytes((0x6A, 0x00, 0x00, 0x02)) + bytes(12), 0x73: bytes((0x73, 0x00, 0x00, 0x02)) + bytes(12),
}
for _t in (0x64, 0x65, 0x66, 0x6D, 0x6E, 0x6F, 0x70):
    P25_REC[_t] = bytes((_t,)) + bytes(15) + b"\x02"
P25_END = bytes((0x80,)) + bytes(16)
# where each record carries its IMBE frame (11 bytes)
P25_IMBE_AT = {0x62: 10, 0x63: 1, 0x6A: 4, 0x6B: 10, 0x6C: 1, 0x73: 4,
               **{t: 5 for t in (0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6D, 0x6E, 0x6F, 0x70, 0x71, 0x72)}}
LDU1_RECS = (0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A)
LDU2_RECS = (0x6B, 0x6C, 0x6D, 0x6E, 0x6F, 0x70, 0x71, 0x72, 0x73)


class P25Reflector(_Keepalive):
    mode = "P25"

    def __init__(self, callsign: str, tg: int, host: str, port: int = 41000):
        super().__init__(host, port)
        self.cs = callsign.upper().ljust(10)[:10].encode()
        self.tg = tg
        self._rx = {"src": 0, "dst": 0, "lcf": 0}

    def link(self):
        self.transport.sendto(b"\xF0" + self.cs)

    poll = link

    def unlink(self):
        self.transport.sendto(b"\xF1" + self.cs)

    def handle(self, data):
        if not data:
            return
        t = data[0]
        if t == 0xF0:
            if not self.state.startswith("linked"):
                log.info("P25: linked to TG %d at %s:%d", self.tg, self.host, self.port)
            self.state = f"linked TG {self.tg}"
            return
        if t == 0x80:
            if self.listener is not None and hasattr(self.listener, "net_p25"):
                self.listener.net_p25(self._rx["src"], self._rx["dst"], None, True)
            return
        at = P25_IMBE_AT.get(t)
        if at is None or len(data) < at + 11:
            return
        self.state = f"linked TG {self.tg} (traffic)"
        r = self._rx
        if t == 0x64:
            r["lcf"] = data[1]
        elif t == 0x65:
            r["dst"] = int.from_bytes(data[1:4], "big")
        elif t == 0x66:
            r["src"] = int.from_bytes(data[1:4], "big")
        if self.listener is not None and hasattr(self.listener, "net_p25"):
            self.listener.net_p25(r["src"], r["dst"], bytes(data[at:at + 11]), False)

    def send_ldu(self, ldu2: bool, imbe9: list, src: int, dst: int, group: bool = True,
                 end: bool = False) -> None:
        """Nine IMBE frames as the nine records of an LDU1 (with the call's IDs) or LDU2."""
        for k, t in enumerate(LDU2_RECS if ldu2 else LDU1_RECS):
            b = bytearray(P25_REC[t])
            at = P25_IMBE_AT[t]
            b[at:at + 11] = bytes(imbe9[k])[:11]
            if t == 0x64:
                b[1], b[2] = (0x00 if group else 0x03), 0x00
            elif t == 0x65:
                b[1:4] = (dst & 0xFFFFFF).to_bytes(3, "big")
            elif t == 0x66:
                b[1:4] = (src & 0xFFFFFF).to_bytes(3, "big")
            self._send(bytes(b))
        if end:
            self._send(P25_END)

    def send_end(self) -> None:
        self._send(P25_END)
