"""Opens the network link for whichever mode is active in network operation."""
from __future__ import annotations

import asyncio
import logging

from .brandmeister import Brandmeister
from .links import DExtraReflector, NxdnReflector, P25Reflector, YsfReflector
from .m17_reflector import M17Reflector

log = logging.getLogger("flexdv.net")


def _pick(items: list[dict], name: str) -> dict:
    for it in items:
        if it.get("name") == name:
            return it
    return items[0] if items else {}


class NetworkManager:
    def __init__(self, ctx):
        self.ctx = ctx
        self.active = None
        self.active_mode: str | None = None

    def lists(self):
        if getattr(self.ctx, "lists", None) is None:
            from .lists import Lists
            self.ctx.lists = Lists(None)
        return self.ctx.lists

    def client(self, mode: str):
        return self.active if self.active_mode == mode else None

    selected = None              # (mode, engine) on the slice now, network or not

    def mode_selected(self, mode: str, engine) -> None:
        self.selected = (mode, engine)
        asyncio.ensure_future(self._switch(mode, engine))

    def deselect(self) -> None:
        self.selected = None

        async def stop():
            if self.active is not None:
                await self.active.stop()
                self.active, self.active_mode = None, None
        asyncio.ensure_future(stop())

    async def reconnect(self) -> None:
        """Called after the config page saves (new talkgroup, reflector, or RF <-> network).
        v0.17.0 only reconnected an open link: switching the selected mode from RF to network
        on the page linked nothing until the mode was selected again (K5WH, P25)."""
        if self.selected is not None:
            await self._switch(*self.selected, force=True)
        elif self.active_mode and self.active and self.active.listener:
            await self._switch(self.active_mode, self.active.listener, force=True)

    async def _switch(self, mode: str, engine, force: bool = False) -> None:
        if self.active and (force or self.active_mode != mode or not engine.network_mode):
            await self.active.stop()
            self.active, self.active_mode = None, None
        if not engine.network_mode or self.active:
            return
        cli = self._build(mode)
        if cli is None:
            return
        cli.listener = engine
        self.active, self.active_mode = cli, mode
        try:
            await cli.start()
        except OSError as e:
            cli.state = f"error: {e}"
            log.error("%s network link failed: %s", mode, e)

    def _build(self, mode: str):
        c, cs = self.ctx.config, self.ctx.callsign
        if mode == "DMR":
            st, net, rf = c.get("station"), c.get("dmr", "network"), c.get("dmr", "rf")
            rid = int(st["dmr_id"]) * 100 + int(st["dmr_ssid"]) if st["dmr_ssid"] else int(st["dmr_id"])
            lists = self.lists()
            if net.get("network") == "tgif":
                host = lists.server_address("tgif", net.get("tgif_server", ""))
                pw, name = net.get("tgif_password") or "passw0rd", "TGIF"
            else:
                host = lists.server_address("brandmeister", net.get("master", ""))
                pw, name = net.get("password", ""), "Brandmeister"
            return Brandmeister(cs, rid, pw, host, int(net.get("port", 62031)),
                                cc=int(rf["color_code"]), lat=float(st["latitude"]), lon=float(st["longitude"]),
                                location=st["location"], slot=int(net.get("timeslot", 2)), network=name)
        if mode == "M17":
            sel = c.get("m17", "network")
            r = self._reflector("m17", sel["reflector"])
            return M17Reflector(cs, r.get("name", ""), sel.get("module") or r.get("module", "A"),
                                r.get("host", ""), int(r.get("port", 17000)))
        if mode == "YSF":
            r = self._reflector("ysf", c.get("ysf", "network", "reflector"))
            return YsfReflector(cs, r.get("host", ""), int(r.get("port", 42000)))
        if mode == "P25":
            r = self._reflector("p25", c.get("p25", "network", "reflector"))
            return P25Reflector(cs, int(r.get("tg", 10200)), r.get("host", ""), int(r.get("port", 41000)))
        if mode == "NXDN":
            r = self._reflector("nxdn", c.get("nxdn", "network", "reflector"))
            return NxdnReflector(cs, int(r.get("tg", 65000)), r.get("host", ""), int(r.get("port", 41400)))
        if mode == "DSTR":
            sel = c.get("dstar", "network")
            r = self._reflector("dstar", sel["reflector"])
            if r.get("protocol", "dextra") != "dextra":
                log.warning("D-Star %s protocol not supported yet; use an XRF/XLX (DExtra) reflector",
                            r.get("protocol"))
                return None
            return DExtraReflector(cs, sel.get("module") or r.get("module", "A"), r.get("host", ""),
                                   int(r.get("port", 30001)), reflector=r.get("name") or sel.get("reflector", ""))
        return None

    def _reflector(self, mode: str, name: str) -> dict:
        """Chosen reflector -> host/port: the page's own table, then the published lists."""
        own = self.ctx.config.get(mode, "reflectors") or []
        r = self.lists().resolve(mode, name, own)
        if not r.get("host"):
            log.warning("%s reflector %r: no address known (not in the published list or the "
                        "table on the %s page)", mode.upper(), name, mode.upper())
        return r or _pick(own, name)

    def describe(self) -> dict:
        d = {"mode": self.active_mode,
             "state": getattr(self.active, "state", "idle") if self.active else "idle"}
        if self.active is not None and getattr(self.active, "network", None):
            d["network"], d["server"] = self.active.network, getattr(self.active, "host", "")
        return d
