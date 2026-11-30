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

    def locate(self) -> dv3000.DV3000 | None:
        with self._lock:
            if self.dev:
                return self.dev
            c = self.config.get("ambe", default={})
            mode = c.get("mode", "auto")
            if mode in ("auto", "usb"):
                self.dev = dv3000.scan_serial(c.get("serial_port", ""), int(c.get("baud", 0) or 0))
            if not self.dev and mode in ("auto", "network"):
                self.dev = dv3000.connect_network(c.get("server_host", ""), int(c.get("server_port", 2460)))
            if self.dev:
                self.where = str(self.dev.t)
            else:
                self.where = "not found"
                log.warning("no AMBE vocoder found (mode=%s). DMR/D-Star/YSF/NXDN voice needs one; M17 does not.", mode)
            return self.dev

    def reset(self) -> None:
        with self._lock:
            if self.dev:
                self.dev.close()
            self.dev = None

    def describe(self) -> dict:
        d = self.dev
        return {"found": bool(d), "where": self.where,
                "product": d.product if d else "", "version": d.version if d else "",
                "profile": d.profile if d else None}
