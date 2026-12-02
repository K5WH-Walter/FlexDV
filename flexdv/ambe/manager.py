"""Finds the AMBE stick: radio USB first, then an AMBEserver on the LAN."""
from __future__ import annotations

import logging
import threading

from . import dv3000

log = logging.getLogger("flexdv.ambe")


class AmbeManager:
    def __init__(self, config):
        self.config = config
        self.dev: dv3000.DV3000 | None = None
        self.where = "not found"
        self._lock = threading.Lock()
        self.relayed = 0
        self.clients: dict[str, float] = {}

    def locate(self) -> dv3000.DV3000 | None:
        with self._lock:
            if self.dev:
                return self.dev
            c = self.config.get("ambe", default={})
            mode = c.get("mode", "auto")
            if mode in ("auto", "usb"):
                self.dev = dv3000.scan_serial(c.get("serial_port", ""), int(c.get("baud", 0) or 0))
            if not self.dev and mode in ("auto", "network"):
                self.dev = dv3000.connect_network(c.get("server_host", ""), int(c.get("server_port", 2460)),
                                                  c.get("server_transport", "auto"),
                                                  int(c.get("tunnel_port", 8017)))
            if self.dev:
                self.where = str(self.dev.t)
            else:
                self.where = "not found"
                log.warning("no AMBE vocoder found (mode=%s). DMR/D-Star/YSF/NXDN voice needs one; M17 does not.", mode)
            return self.dev

    # ---- relay: share a local USB stick with FlexDV on a Pi/PC -----------------
    def relay(self, pkt: bytes) -> bytes | None:
        """Pass one DV3000 packet to the local stick and return its reply."""
        dev = self.dev or self.locate()
        if dev is None or getattr(dev.t, "kind", "") != "usb":
            return None
        # a reset takes the chip ~1 s; everything else answers in a few ms
        timeout = 1.5 if len(pkt) >= 5 and pkt[3] == dv3000.TYPE_CTRL and pkt[4] == dv3000.F_RESET else 0.3
        with dev.lock:
            flush = getattr(dev.t, "flush_input", None)
            if flush:
                flush()
            dev.t.write(pkt)
            r = dev.t.read_packet(timeout)
        dev.profile = None          # the remote side set the rate; don't trust our cache
        self.relayed += 1
        return r

    def start_udp_relay(self, port: int = 2460) -> None:
        """AMBEserver-compatible UDP service, so any AMBEserver client can use the stick."""
        import socket

        def serve():
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("0.0.0.0", port))
            except OSError as e:
                log.warning("AMBE relay: UDP %d unavailable: %s", port, e)
                return
            log.info("AMBE relay listening on UDP %d (AMBEserver protocol)", port)
            while True:
                try:
                    data, addr = s.recvfrom(1024)
                except OSError:
                    continue
                self.clients[f"{addr[0]} (udp)"] = __import__("time").time()
                r = self.relay(data)
                if r:
                    s.sendto(r, addr)

        threading.Thread(target=serve, name="ambe-relay-udp", daemon=True).start()

    def reset(self) -> None:
        with self._lock:
            if self.dev:
                self.dev.close()
            self.dev = None

    def describe(self) -> dict:
        d = self.dev
        return {"found": bool(d), "where": self.where,
                "product": d.product if d else "", "version": d.version if d else "",
                "profile": d.profile if d else None,
                "relayed": self.relayed, "relay_clients": sorted(self.clients)}
