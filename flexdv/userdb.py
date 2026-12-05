"""Who is that?  RadioID's user database (DMR and NXDN IDs -> callsign, name, location)
kept in SQLite next to the config, as a DMR radio keeps its digital contact list.

DMR and NXDN stations are looked up by ID; D-STAR, Fusion and M17 send callsigns, which
are looked up in the same data (most hams with a DMR ID are in it).

Sources are tried in order; columns are found from each file's header row, so either
RadioID's own CSV or the daily Anytone-format mirror on GitHub works.
"""
from __future__ import annotations

import csv
import gzip
import io
import logging
import os
import sqlite3
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

log = logging.getLogger("flexdv.userdb")

SOURCES = {
    "dmr": ["https://radioid.net/static/user.csv",
            "https://raw.githubusercontent.com/CraigHead/Anytone-DMR-Users/main/dmr_users.csv"],
    "nxdn": ["https://radioid.net/static/nxdn.csv",
             "https://www.pistar.uk/downloads/NXDN.csv"],
}
AUTO_UPDATE_S = 26 * 3600      # missed a night (Pi was off): catch up at start
NIGHTLY_HOUR = 3               # RadioID refreshes user.csv nightly; fetch it at 03:00 local time
TIMEOUT_S = 60


def _fetch_to_file(url: str, progress=None) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "FlexDV (K5WH digital voice waveform)",
                                               "Accept-Encoding": "gzip"})
    fd, path = tempfile.mkstemp(prefix="flexdv-users-", suffix=".csv")
    got = 0
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r, os.fdopen(fd, "wb") as f:
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if progress:
                    progress(got)
        with open(path, "rb") as f:
            magic = f.read(2)
        if magic == b"\x1f\x8b":
            with gzip.open(path, "rb") as g:
                data = g.read()
            with open(path, "wb") as f:
                f.write(data)
        return path
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


def _columns(header: list[str]) -> dict[str, int]:
    """Map our fields to the file's columns from its header row."""
    h = [c.strip().strip('"').lower().replace(" ", "_").replace("-", "_") for c in header]
    col: dict[str, int] = {}
    for i, c in enumerate(h):
        if "id" not in col and c in ("radio_id", "radioid", "id", "dmr_id", "nxdn_id"):
            col["id"] = i
        elif "call" not in col and c in ("callsign", "call", "call_sign"):
            col["call"] = i
        elif "first" not in col and c in ("first_name", "firstname", "name", "fname"):
            col["first"] = i
        elif "last" not in col and c in ("last_name", "lastname", "surname"):
            col["last"] = i
        elif "city" not in col and c == "city":
            col["city"] = i
        elif "state" not in col and c in ("state", "state/prov", "state_prov", "province"):
            col["state"] = i
        elif "country" not in col and c == "country":
            col["country"] = i
    return col


def parse_rows(text_lines):
    """Rows of (id, call, name, location) from a CSV with a header row."""
    rd = csv.reader(text_lines)
    header = next(rd, None)
    if not header:
        return
    col = _columns(header)
    if "id" not in col or "call" not in col:
        raise ValueError(f"no ID/callsign columns in header {header[:8]}")

    def get(row, k):
        i = col.get(k)
        return row[i].strip() if i is not None and i < len(row) else ""
    for row in rd:
        try:
            rid = int(get(row, "id"))
        except ValueError:
            continue
        call = get(row, "call").upper()
        if not call:
            continue
        name = " ".join(x for x in (get(row, "first"), get(row, "last")) if x)
        loc = ", ".join(x for x in (get(row, "city"), get(row, "state"), get(row, "country")) if x)
        yield rid, call, " ".join(name.split()), " ".join(loc.split())


def base_call(s: str) -> str:
    """'K5WH    /ID51', 'K5WH-1', 'K5WH D', 'k5wh' -> 'K5WH'."""
    s = (s or "").strip().upper()
    for sep in ("/", " ", "-", "."):
        s = s.split(sep)[0]
    return s


class UserDb:
    def __init__(self, path: Path | None, fetch=_fetch_to_file, autostart: bool = True):
        self.path = Path(path) if path else None
        self._fetch = fetch
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(self.path) if self.path else ":memory:", check_same_thread=False, timeout=30)
        if self.path:
            self.db.execute("PRAGMA journal_mode=WAL")      # lookups keep working during a load
        self.db.execute("CREATE TABLE IF NOT EXISTS users (kind TEXT, id INTEGER, call TEXT, name TEXT, loc TEXT, "
                        "PRIMARY KEY (kind, id)) WITHOUT ROWID")
        self.db.execute("CREATE INDEX IF NOT EXISTS users_call ON users (call)")
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS users_new (kind TEXT, id INTEGER, call TEXT, name TEXT, loc TEXT)")
        self.db.commit()
        self.progress = {"running": False, "message": "", "bytes": 0}
        self.update_hour = NIGHTLY_HOUR
        self.on_updated = None          # called after a successful update (heard log re-lookup)
        self._thread: threading.Thread | None = None
        self.update_hour = NIGHTLY_HOUR
        if autostart:
            if self.age_s() > AUTO_UPDATE_S:
                self.update_async(reason="the list is empty or more than a day old")
            threading.Thread(target=self._nightly, name="userdb-nightly", daemon=True).start()

    def due(self, now: float | None = None) -> bool:
        """Nightly: in the update hour (local time), once."""
        now = time.time() if now is None else now
        return time.localtime(now).tm_hour == self.update_hour and self.age_s() > 20 * 3600

    def _nightly(self) -> None:
        while True:
            time.sleep(300)
            try:
                if self.due():
                    self.update_async(reason=f"nightly update ({self.update_hour:02d}:00)")
            except Exception:
                log.exception("nightly user database update")

    # ---- status ----------------------------------------------------------------------
    def _meta(self, k: str, default: str = "") -> str:
        with self._lock:
            r = self.db.execute("SELECT v FROM meta WHERE k = ?", (k,)).fetchone()
        return r[0] if r else default

    def age_s(self) -> float:
        t = float(self._meta("updated", "0") or 0)
        return time.time() - t if t else float("inf")

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self.db.execute("SELECT kind, COUNT(*) FROM users GROUP BY kind").fetchall()
        return {k: n for k, n in rows}

    def status(self) -> dict:
        return {"counts": self.counts(), "updated": float(self._meta("updated", "0") or 0),
                "update_hour": self.update_hour,
                "sources": {k: self._meta(f"source_{k}") for k in SOURCES}, **self.progress}

    # ---- lookups -----------------------------------------------------------------------
    def lookup(self, mode: str, src: str) -> dict:
        """-> {call, name, location, id}; empty strings where unknown."""
        src = str(src or "").strip()
        out = {"call": "", "name": "", "location": "", "id": ""}
        with self._lock:
            if src.isdigit() and mode in ("DMR", "NXDN", "P25"):
                kind = "dmr" if mode == "P25" else mode.lower()      # P25 IDs are DMR IDs on the ham networks
                r = self.db.execute("SELECT id, call, name, loc FROM users WHERE kind = ? AND id = ?",
                                    (kind, int(src))).fetchone()
                out["id"] = src
                if r is None and kind == "nxdn":
                    return out
            else:
                call = base_call(src)
                out["call"] = call or src
                if not call:
                    return out
                r = self.db.execute("SELECT id, call, name, loc FROM users WHERE call = ? "
                                    "ORDER BY kind = 'dmr' DESC LIMIT 1", (call,)).fetchone()
        if r:
            out.update({"call": r[1], "name": r[2], "location": r[3]})
            if not out["id"] and mode in ("DMR", "NXDN", "P25"):
                out["id"] = str(r[0])
        return out

    # ---- updating ----------------------------------------------------------------------
    def _load(self, kind: str, path: str) -> int:
        """Stream the CSV into users_new in batches, on its own connection, so receive
        (which looks names up) is never held up and memory stays small."""
        target = str(self.path) if self.path else None
        con = sqlite3.connect(target) if target else self.db
        lock = threading.Lock() if target else self._lock
        n = 0
        with lock:
            con.execute("CREATE TABLE IF NOT EXISTS users_new (kind TEXT, id INTEGER, call TEXT, name TEXT, loc TEXT)")
            con.execute("DELETE FROM users_new")
            batch = []
            with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
                for r in parse_rows(f):
                    batch.append((kind, *r))
                    if len(batch) >= 20000:
                        con.executemany("INSERT INTO users_new VALUES (?, ?, ?, ?, ?)", batch)
                        n += len(batch)
                        batch = []
                        self.progress["message"] = f"loading {kind.upper()} users ({n:,})"
            if batch:
                con.executemany("INSERT INTO users_new VALUES (?, ?, ?, ?, ?)", batch)
                n += len(batch)
            con.commit()
        if target:
            con.close()
        return n

    def update_async(self, reason: str = "requested") -> bool:
        if self._thread is not None and self._thread.is_alive():
            return False
        self.progress = {"running": True, "message": f"starting ({reason})", "bytes": 0}
        self._thread = threading.Thread(target=self.update, name="userdb-update", daemon=True)
        self._thread.start()
        return True

    def update(self) -> dict:
        result = {}
        self.progress["running"] = True
        try:
            for kind, urls in SOURCES.items():
                result[kind] = self._update_kind(kind, urls)
            with self._lock:
                self.db.execute("INSERT OR REPLACE INTO meta VALUES ('updated', ?)", (str(time.time()),))
                self.db.commit()
            c = self.counts()
            self.progress["message"] = "updated: " + ", ".join(f"{n:,} {k.upper()}" for k, n in sorted(c.items()))
            log.info("user database %s", self.progress["message"])
            if self.on_updated:
                self.on_updated()
        finally:
            self.progress["running"] = False
        return result

    def _update_kind(self, kind: str, urls: list[str]) -> int:
        for url in urls:
            self.progress.update({"message": f"downloading {kind.upper()} users from {url}", "bytes": 0})
            try:
                path = self._fetch(url, progress=lambda n: self.progress.__setitem__("bytes", n))
            except Exception as e:
                log.info("user database: %s failed (%s); trying the next source", url, e)
                continue
            try:
                self.progress["message"] = f"loading {kind.upper()} users"
                n = self._load(kind, path)
            except (ValueError, csv.Error, sqlite3.Error) as e:
                log.info("user database: %s is not a user list (%s); trying the next source", url, e)
                continue
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            if n < 100:
                log.info("user database: %s had only %d rows; trying the next source", url, n)
                continue
            with self._lock:
                # swap in the new list in one short transaction (lookups wait well under a second)
                self.db.execute("DELETE FROM users WHERE kind = ?", (kind,))
                self.db.execute("INSERT OR REPLACE INTO users SELECT kind, id, call, name, loc FROM users_new")
                self.db.execute("DELETE FROM users_new")
                self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (f"source_{kind}", url))
                self.db.commit()
            log.info("user database: %d %s users from %s", n, kind.upper(), url)
            return n
        log.warning("user database: no %s source could be downloaded; keeping the old list", kind.upper())
        return 0


def load_rows_for_test(db: UserDb, kind: str, text: str) -> None:
    rows = [(kind, *r) for r in parse_rows(io.StringIO(text))]
    with db._lock:
        db.db.executemany("INSERT OR REPLACE INTO users VALUES (?, ?, ?, ?, ?)", rows)
        db.db.commit()
