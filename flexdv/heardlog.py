"""Stations heard in every mode: who (callsign, name, location from the user database),
on what (talkgroup, reflector, UR call), how (RF or network) and for how long."""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from pathlib import Path

log = logging.getLogger("flexdv.heard")

KEEP = 300
SAME_OVER_S = 3.0          # a repeat of the same station within this is the same transmission
NOW_S = 1.5                # receiving "now" if audio came this recently


class HeardLog:
    def __init__(self, userdb=None, path: Path | None = None):
        self.userdb = userdb
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self.entries: deque = deque(maxlen=KEEP)
        self._saved = 0.0
        self._dirty = False
        if self.path and self.path.exists():
            try:
                self.entries.extend(json.loads(self.path.read_text())[-KEEP:])
            except (OSError, ValueError):
                pass

    def heard(self, mode: str, src: str, dst: str = "", via: str = "RF") -> dict:
        now = time.time()
        src = str(src or "").strip()
        if not src:
            return {}
        with self._lock:
            for e in reversed(self.entries):
                if e["mode"] == mode and not e.get("tx"):
                    if e["src"] == src and now - e["last"] < SAME_OVER_S:
                        e["last"] = now
                        if dst and not e["dst"]:
                            e["dst"] = dst
                        return e
                    break
        # names are looked up when the page asks (describe), never on the receive thread:
        # a user-database update could make a lookup wait
        e = {"mode": mode, "src": src, "dst": str(dst or ""), "via": via, "first": now, "last": now,
             "call": "", "name": "", "location": "", "id": "", "looked": False}
        with self._lock:
            self.entries.append(e)
        self._save(now)
        return e

    def touch(self, mode: str) -> None:
        """Voice is still coming from the last station heard in this mode."""
        now = time.time()
        with self._lock:
            for e in reversed(self.entries):
                if e["mode"] == mode and not e.get("tx"):
                    if now - e["last"] < SAME_OVER_S:
                        e["last"] = now
                    return

    def transmitted(self, mode: str, src: str, dst: str = "", via: str = "RF") -> dict:
        """K5WH: our own overs in the list too, marked TX, timed until unkey (tx_ended)."""
        now = time.time()
        src = str(src or "").strip()
        if not src:
            return {}
        e = {"mode": mode, "src": src, "dst": str(dst or ""), "via": f"TX {via}", "tx": True, "first": now,
             "last": now, "call": "", "name": "", "location": "", "id": "", "looked": False}
        with self._lock:
            self.entries.append(e)
        self._save(now)
        return e

    def tx_ended(self, e: dict) -> None:
        if e:
            now = time.time()
            with self._lock:
                e["last"] = max(e["first"], now)
            self._save(now)

    def clear(self) -> None:
        with self._lock:
            self.entries.clear()
        self._save(time.time(), force=True)

    def _save(self, now: float, force: bool = False) -> None:
        if not self.path:
            return
        if not force and 0 <= now - self._saved < 5:
            self._dirty = True                # written by the next save or page refresh
            return
        self._saved, self._dirty = now, False
        try:
            with self._lock:
                data = json.dumps(list(self.entries))
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(data)
            tmp.replace(self.path)
        except OSError as e:
            log.debug("heard log not saved: %s", e)

    def _lookup(self, e: dict) -> None:
        info = {}
        if self.userdb is not None:
            try:
                info = self.userdb.lookup(e["mode"], e["src"])
            except Exception as ex:          # database busy or damaged: show the raw ID
                log.debug("lookup failed: %s", ex)
        e.update({"call": info.get("call") or e["src"], "name": info.get("name", ""),
                  "location": info.get("location", ""), "id": info.get("id", ""), "looked": True})

    def relookup(self) -> None:
        """After a database update: names for stations heard before it."""
        with self._lock:
            for e in self.entries:
                e["looked"] = False

    def describe(self, limit: int = 100) -> dict:
        now = time.time()
        if self._dirty:
            self._save(now)                   # stations heard within 5 s of the last save
        with self._lock:
            todo = [e for e in list(self.entries)[-limit:] if not e.get("looked")]
        for e in todo:
            self._lookup(e)
        with self._lock:
            items = [dict(e) for e in list(self.entries)[-limit:]][::-1]
        for e in items:
            e["seconds"] = round(max(0.0, e["last"] - e["first"]), 1)
            e["now"] = now - e["last"] < NOW_S and not e.get("tx")
        return {"now": [e for e in items if e["now"] and not e.get("tx")], "log": items, "time": now}
