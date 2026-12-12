"""Server and talkgroup lists for the pulldowns, fetched from each network's own
published list (so they stay current for stations anywhere), cached on disk, with a
built-in copy for when the computer running FlexDV has no internet.

Brandmeister masters  https://api.brandmeister.network/v2/master     [{id, country, address}]
Brandmeister TGs      https://api.brandmeister.network/v2/talkgroup  {"91": "World-wide", ...}
TGIF TGs              http://tgif.network/tglist_json.php            [{network, id, name}]

Reflectors (the host files Pi-Star and WPSD use; first source that answers wins):
D-STAR XRF   DExtra_Hosts.txt   "XRF757<tab>ip"            (DExtra, UDP 30001)
D-STAR XLX   XLXHosts.txt       "757;ip;module"            (reached over DExtra, UDP 30001)
Fusion       YSFHosts.txt       "id;name;description;ip;port[;...]"
NXDN         NXDNHosts.txt      "tg<ws>host<ws>port"
M17          M17Hosts.txt       "M17-XXX<ws>ip<ws>port"
"""
from __future__ import annotations

import html
import json
import re
import logging
import threading
import time
import urllib.request
from pathlib import Path

log = logging.getLogger("flexdv.lists")

REFRESH_S = 24 * 3600
RETRY_S = 15 * 60
TIMEOUT_S = 15

BM_MASTER_URL = "https://api.brandmeister.network/v2/master"
BM_TG_URL = "https://api.brandmeister.network/v2/talkgroup"
TGIF_TG_URL = "http://tgif.network/tglist_json.php"

# Brandmeister master list as published in Dec 2026 (all use UDP 62031)
BM_MASTERS_BUILTIN = [
    (2022, "GR", "185.4.134.95"), (2041, "NL", "44.137.42.20"), (2061, "BE", "194.146.121.130"),
    (2081, "FR", "54.38.172.68"), (2082, "FR", "217.182.129.131"), (2141, "ES", "84.232.5.113"),
    (2162, "HU", "185.187.75.192"), (2222, "IT", "31.14.134.183"), (2262, "RO", "94.176.6.38"),
    (2282, "CH", "185.46.59.78"), (2302, "CZ", "80.250.21.206"), (2322, "AT", "62.171.130.35"),
    (2341, "GB", "51.68.220.36"), (2382, "DK", "185.51.76.16"), (2402, "SE", "44.5.24.178"),
    (2421, "NO", "80.89.46.242"), (2441, "FI", "85.188.1.107"), (2502, "RU", "44.32.144.132"),
    (2503, "RU", "164.215.71.108"), (2602, "PL", "195.26.76.59"), (2621, "DE", "87.106.126.49"),
    (2622, "DE", "178.238.234.72"), (2682, "PT", "193.137.237.12"), (2721, "IE", "44.155.254.5"),
    (2841, "BG", "44.31.90.2"), (2931, "SI", "46.54.227.93"), (3021, "CA", "158.69.203.89"),
    (3102, "US", "74.91.114.19"), (3103, "US", "74.91.118.251"), (3104, "US", "162.248.88.117"),
    (3341, "MX", "72.1.241.232"), (4251, "IL", "31.154.7.7"), (4501, "KR", "211.60.41.188"),
    (4602, "CN", "43.129.83.124"), (5021, "MY", "103.197.58.171"), (5051, "AU", "103.230.158.71"),
    (5151, "PH", "120.89.61.77"), (6551, "ZA", "154.66.196.131"), (7242, "BR", "69.62.93.116"),
    (7301, "CL", "170.239.84.17"),
]
TGIF_SERVERS = [{"id": "tgif.network", "label": "tgif.network (main)", "address": "tgif.network"},
                {"id": "prime.tgif.network", "label": "prime.tgif.network", "address": "prime.tgif.network"}]

# a few well-known groups so the list is never empty offline (the live lists replace these)
BM_TG_BUILTIN = {"9": "Local", "91": "World-wide", "92": "Europe", "93": "North America",
                 "3100": "USA - Nationwide", "9990": "Parrot (private call)"}
TGIF_TG_BUILTIN = {"31665": "TGIF hub"}

COUNTRY = {
    "AR": "Argentina", "AT": "Austria", "AU": "Australia", "BE": "Belgium", "BG": "Bulgaria", "BR": "Brazil",
    "CA": "Canada", "CH": "Switzerland", "CL": "Chile", "CN": "China", "CZ": "Czechia", "DE": "Germany",
    "DK": "Denmark", "ES": "Spain", "FI": "Finland", "FR": "France", "GB": "United Kingdom", "GR": "Greece",
    "HU": "Hungary", "IE": "Ireland", "IL": "Israel", "IT": "Italy", "JP": "Japan", "KR": "South Korea",
    "MX": "Mexico", "MY": "Malaysia", "NL": "Netherlands", "NO": "Norway", "NZ": "New Zealand",
    "PH": "Philippines", "PL": "Poland", "PT": "Portugal", "RO": "Romania", "RU": "Russia", "SE": "Sweden",
    "SI": "Slovenia", "US": "United States", "ZA": "South Africa",
}


# where the masters are, for countries with more than one (Brandmeister wiki); pick the nearest
BM_MASTER_PLACE = {"3102": "Dallas, TX", "3103": "San Jose, CA", "3104": "Chicago, IL"}


def _bm_master_entry(mid, country, address) -> dict:
    cc = str(country).upper()
    name = COUNTRY.get(cc, cc)
    place = BM_MASTER_PLACE.get(str(mid), "")
    return {"id": str(mid), "label": f"{mid} - {place or name}", "address": str(address), "country": cc,
            "country_name": name, "place": place}


def _fetch_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "FlexDV (K5WH digital voice waveform)"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (FlexDV digital voice waveform)"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return r.read().decode("utf-8", "replace")


HOSTFILES = ("https://www.pistar.uk/downloads/", "https://hostfiles.refcheck.radio/")
NXDN_NAMES_URL = "https://www.pistar.uk/nxdn_reflectors.php"
P25_NAMES_URL = "https://www.pistar.uk/p25_reflectors.php"


def _hostfile(*names: str) -> list[str]:
    return [h + n for h in HOSTFILES for n in names]


def _lines(text: str):
    for ln in str(text).splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            yield ln


def _dstar_hosts(prefix: str, port: int, protocol: str):
    def parse(text) -> list[dict]:
        out = []
        for ln in _lines(text):
            f = ln.split()
            if len(f) >= 2 and f[0].upper().startswith(prefix):
                out.append({"name": f[0].upper(), "host": f[1], "port": port, "protocol": protocol})
        return out
    return parse


parse_dextra_hosts = _dstar_hosts("XRF", 30001, "dextra")
parse_dplus_hosts = _dstar_hosts("REF", 20001, "dplus")     # linked through a repeater only (URCALL)
parse_dcs_hosts = _dstar_hosts("DCS", 30051, "dcs")


def parse_xlx_hosts(text) -> list[dict]:
    out = []
    for ln in _lines(text):
        f = [x.strip() for x in ln.split(";")]
        if len(f) >= 2 and f[0] and f[1]:
            out.append({"name": "XLX" + f[0].upper(), "host": f[1], "port": 30001, "protocol": "dextra",
                        "desc": "XLX (DExtra)"})
    return out


def parse_ysf_hosts(text) -> list[dict]:
    out = []
    for ln in _lines(text):
        f = [x.strip() for x in ln.split(";")]
        if len(f) >= 5 and f[1] and f[3] and f[4].isdigit():
            out.append({"name": f[1], "id": f[0], "desc": f[2], "host": f[3], "port": int(f[4])})
    return out


def parse_nxdn_hosts(text) -> list[dict]:
    out = []
    for ln in _lines(text):
        f = ln.split()
        if len(f) >= 3 and f[0].isdigit() and f[2].isdigit():
            out.append({"name": f"TG {int(f[0])}", "tg": int(f[0]), "host": f[1], "port": int(f[2])})
    return out


_NXDN_ROW = re.compile(r'<tr>\s*<td[^>]*>\s*(\d+)\s*</td>\s*<td[^>]*>(.*?)</td>', re.S | re.I)


def parse_nxdn_names(text) -> list[dict]:
    out = []
    for tg, desc in _NXDN_ROW.findall(str(text)):
        desc = " ".join(html.unescape(re.sub(r"<[^>]+>", "", desc)).split())
        out.append({"tg": int(tg), "desc": desc})
    return out


def parse_m17_hosts(text) -> list[dict]:
    out = []
    for ln in _lines(text):
        f = ln.split()
        if len(f) >= 2 and f[0].upper().startswith("M17-"):
            port = int(f[2]) if len(f) >= 3 and f[2].isdigit() else 17000
            out.append({"name": f[0].upper(), "host": f[1], "port": port})
    return out


REFLECTOR_KEYS = {"dstar": ("dstar_xrf", "dstar_xlx"),
                  # what a repeater or hotspot can link to by URCALL (REF and DCS too)
                  "dstar_link": ("dstar_ref", "dstar_xrf", "dstar_dcs", "dstar_xlx"), "ysf": ("ysf_hosts",), "nxdn": ("nxdn_hosts",),
                  "p25": ("p25_hosts",),
                  "m17": ("m17_hosts",)}


def parse_bm_masters(data) -> list[dict]:
    out = []
    for m in data:
        try:
            if m.get("address"):
                out.append(_bm_master_entry(int(m["id"]), m.get("country", ""), m["address"]))
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
    return sorted(out, key=lambda e: int(e["id"]))


def parse_bm_talkgroups(data) -> dict[str, str]:
    return {str(int(k)): " ".join(str(v).split()) for k, v in data.items() if str(k).isdigit()}


def parse_tgif_talkgroups(data) -> dict[str, str]:
    out = {}
    for t in data:
        try:
            tid = str(int(str(t["id"]).strip()))
        except (TypeError, ValueError, KeyError):
            continue
        out[tid] = " ".join(str(t.get("name", "")).split())
    return out


class Lists:
    """Thread-safe cache; get() never blocks on the network (refreshes in the background)."""

    SOURCES = {
        "bm_masters": (BM_MASTER_URL, parse_bm_masters),
        "bm_tgs": (BM_TG_URL, parse_bm_talkgroups),
        "tgif_tgs": (TGIF_TG_URL, parse_tgif_talkgroups),
        "dstar_xrf": ([h + "DExtra_Hosts.txt" for h in HOSTFILES], parse_dextra_hosts),
        "dstar_xlx": ([h + "XLXHosts.txt" for h in HOSTFILES], parse_xlx_hosts),
        "dstar_ref": ([h + "DPlus_Hosts.txt" for h in HOSTFILES], parse_dplus_hosts),
        "dstar_dcs": ([h + "DCS_Hosts.txt" for h in HOSTFILES], parse_dcs_hosts),
        # Pi-Star names these with an underscore (YSF_Hosts.txt); older mirrors without
        "ysf_hosts": (_hostfile("YSF_Hosts.txt", "YSFHosts.txt"), parse_ysf_hosts),
        "nxdn_hosts": (_hostfile("NXDN_Hosts.txt", "NXDNHosts.txt"), parse_nxdn_hosts),
        "m17_hosts": (_hostfile("M17_Hosts.txt", "M17Hosts.txt"), parse_m17_hosts),
        # NXDN_Hosts.txt has numbers only: the names come from Pi-Star's NXDN reflector page
        "nxdn_names": ([NXDN_NAMES_URL], parse_nxdn_names),
        "p25_hosts": (_hostfile("P25_Hosts.txt", "P25Hosts.txt"), parse_nxdn_hosts),     # same "tg host port"
        "p25_names": ([P25_NAMES_URL], parse_nxdn_names),
    }

    def __init__(self, cache_path: Path | None = None, fetch=_fetch_json, autostart: bool = True,
                 fetch_text=_fetch_text):
        self.path = cache_path
        self._fetch = fetch
        self._fetch_text = fetch_text
        self._lock = threading.Lock()
        self._save_lock = threading.Lock()
        self._data: dict = {}
        self._tried: dict[str, float] = {}
        self._busy: set[str] = set()
        self.autostart = autostart
        if cache_path and cache_path.exists():
            try:
                self._data = json.loads(cache_path.read_text())
            except (OSError, ValueError):
                self._data = {}

    def _builtin(self, key: str):
        if key == "bm_masters":
            return [_bm_master_entry(*m) for m in BM_MASTERS_BUILTIN]
        if key not in ("bm_tgs", "tgif_tgs"):
            return []                       # reflector lists: the page's own table covers offline use
        return dict(BM_TG_BUILTIN if key == "bm_tgs" else TGIF_TG_BUILTIN)

    def _entry(self, key: str) -> tuple[object, str, float]:
        with self._lock:
            e = self._data.get(key)
        if e and e.get("items"):
            return e["items"], e.get("source", "cached"), float(e.get("time", 0))
        return self._builtin(key), "built-in", 0.0

    def refresh(self, key: str) -> bool:
        """Fetch one list now (blocking).  True when a fresh list was stored."""
        url, parse = self.SOURCES[key]
        items = None
        try:
            if isinstance(url, list):           # text host files: first source that answers
                err = None
                for u in url:
                    try:
                        items = parse(self._fetch_text(u))
                        if items:
                            url = u
                            break
                    except Exception as e:
                        err = e
                if not items:
                    raise err or ValueError("empty list")
            else:
                items = parse(self._fetch(url))
        except Exception as e:      # network, JSON, anything: keep what we have
            log.info("could not fetch %s (%s); using the %s list", url, e, self._entry(key)[1])
            return False
        finally:
            with self._lock:
                self._tried[key] = time.time()
                self._busy.discard(key)
        if not items:
            return False
        with self._lock:
            self._data[key] = {"items": items, "time": time.time(), "source": "live"}
        if self.path:
            # the lists download in parallel threads: one save at a time, each
            # writing the latest of everything (they used to share one temp file)
            with self._save_lock:
                with self._lock:
                    snapshot = json.dumps(self._data)
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = self.path.with_suffix(".tmp")
                    tmp.write_text(snapshot)
                    tmp.replace(self.path)
                except OSError as e:
                    log.warning("could not save the list cache: %s", e)
        log.info("updated %s: %d entries", key, len(items))
        return True

    def _maybe_refresh(self, key: str) -> None:
        if not self.autostart:
            return
        items, source, when = self._entry(key)
        now = time.time()
        with self._lock:
            if key in self._busy:
                return
            stale = source == "built-in" or now - when > REFRESH_S
            if not stale or now - self._tried.get(key, 0.0) < RETRY_S:
                return
            self._busy.add(key)
        threading.Thread(target=self.refresh, args=(key,), name=f"lists-{key}", daemon=True).start()

    def get(self, key: str):
        self._maybe_refresh(key)
        items, source, when = self._entry(key)
        if source == "live" and time.time() - when > REFRESH_S:
            source = "cached"
        return items, source, when

    # ---- what the page and the network client need -----------------------------------
    def dmr(self, network: str) -> dict:
        network = "tgif" if str(network).lower() == "tgif" else "brandmeister"
        if network == "tgif":
            servers, ssrc = TGIF_SERVERS, "built-in"
            tgs, tsrc, when = self.get("tgif_tgs")
        else:
            servers, ssrc, _ = self.get("bm_masters")
            # relabel (a saved copy may predate the place names)
            servers = [_bm_master_entry(m["id"], m.get("country", ""), m["address"]) for m in servers]
            tgs, tsrc, when = self.get("bm_tgs")
        tg_list = sorted(({"id": int(k), "name": v} for k, v in tgs.items()), key=lambda t: t["id"])
        return {"network": network, "servers": servers, "servers_source": ssrc,
                "talkgroups": tg_list, "talkgroups_source": tsrc, "updated": when}

    def server_address(self, network: str, server: str) -> str:
        """Server choice (BM master id, TGIF host, or a host typed in) -> address to use."""
        server = str(server or "").strip()
        if str(network).lower() == "tgif":
            return server or "tgif.network"
        digits = "".join(ch for ch in server.split(".")[0] if ch.isdigit())
        if server.isdigit() or (server.endswith("master.brandmeister.network") and digits):
            for m in self.get("bm_masters")[0]:
                if m["id"] == digits:
                    return m["address"]
            for m in BM_MASTERS_BUILTIN:
                if str(m[0]) == digits:
                    return m[2]
        return server

    # ---- reflectors ---------------------------------------------------------------------
    def reflectors(self, mode: str, own: list | None = None) -> dict:
        """The page's own table first (entries with a host), then the published list."""
        items, srcs, when = [], [], 0.0
        seen = set()
        for r in own or []:
            if r.get("name") and r.get("host"):
                items.append(dict(r, own=True))
                seen.add(r["name"].upper())
        for key in REFLECTOR_KEYS.get(mode, ()):
            got, src, w = self.get(key)
            srcs.append(src)
            when = max(when, w)
            if key in ("nxdn_hosts", "p25_hosts"):
                names = {n["tg"]: n["desc"] for n in self.get(key.replace("hosts", "names"))[0] if n.get("desc")}
                got = [dict(r, desc=names[r["tg"]]) if r.get("tg") in names else r for r in got]
            for r in got:
                if r["name"].upper() not in seen:
                    items.append(r)
                    seen.add(r["name"].upper())
        return {"mode": mode, "reflectors": items, "source": "/".join(sorted(set(srcs))) or "none",
                "updated": when}

    def resolve(self, mode: str, name: str, own: list | None = None) -> dict:
        """Reflector name (as chosen or typed) -> {name, host, port, ...}; {} if unknown."""
        want = str(name or "").strip().upper()
        if not want:
            return {}

        def norm(x):
            return "".join(ch for ch in str(x).upper() if ch.isalnum())
        for r in own or []:
            if str(r.get("name", "")).upper() == want and r.get("host"):
                return r
        digits = "".join(ch for ch in want if ch.isdigit())
        for key in REFLECTOR_KEYS.get(mode, ()):
            for r in self.get(key)[0]:
                n = r["name"].upper()
                if n == want or norm(n) == norm(want) or (mode == "ysf" and str(r.get("id", "")) == want) or \
                        (mode in ("nxdn", "p25") and digits and str(r.get("tg")) == digits and want.startswith("TG")) or \
                        (mode in ("nxdn", "p25") and want.isdigit() and str(r.get("tg")) == want):
                    return r
        for r in own or []:                     # a table row without a host: last resort
            if str(r.get("name", "")).upper() == want:
                return r
        return {}
