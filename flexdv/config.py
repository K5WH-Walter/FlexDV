"""Persistent configuration for the FlexDV multi-mode waveform.

Everything the web configuration page edits lives here, stored as one JSON
file.  Secrets (the Brandmeister hotspot security password) are never
returned to the browser; the page only learns whether one is set.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any

SECRET_KEYS = {("dmr", "network", "password"), ("dmr", "network", "tgif_password")}

CONFIG_VERSION = 3

DEFAULTS: dict[str, Any] = {
    "config_version": CONFIG_VERSION,
    "station": {
        "callsign": "",            # blank = use the callsign set in SmartSDR
        "dmr_id": 0,               # 7-digit DMR ID (RadioID.net)
        "dmr_ssid": 0,             # 0-99, appended for hotspot ID (dmr_id*100+ssid)
        "location": "",
        "latitude": 0.0,
        "longitude": 0.0,
    },
    "radio": {
        "address": "",             # blank = auto-discover over the LAN
        "role": "auto",            # auto | waveform | ambe_relay (auto: relay when running inside the radio)
        "rx_volume_db": 0.0,
        "rx_pause_reduction_db": 20.0,
        "set_agc": True,            # put the slice AGC on slow / threshold 0 while in a FlexDV mode
        "agc_mode": "slow",
        "agc_threshold": 0,  # quiet vocoder background noise between words; 0 = off
        "tx_lead_ms": 0,     # transmit head start: signal sent ahead at key-up (0 = one answer per packet)
        "tx_level_db": 0.0,
        "rx_invert": False,        # flip if your DFM receive polarity is reversed
        "tx_invert": False,
        "daxiq_channel": 4,        # DAX IQ channel FlexDV may use for receive
        "daxiq_rate": 48,          # kSPS
        "held_rfpower": "",        # RF power to give back after network operation (survives restarts)
        "held_txfilter": "",       # "lo,hi" transmit filter to give back on leaving FlexDV (survives restarts)
        "txfilter_restore": "previous",   # previous (what it was) | fixed (the two values below)
        "txfilter_restore_lo": 100,
        "txfilter_restore_hi": 2900,
        "dstar_mode_name": "DTR",  # D-STAR's name in the radio's mode list (DSTR isn't selectable outside SmartSDR)
        "tx_test": "off",          # off | tone1k | tone3k | tone5k | noise
        "tx_test_level": 0.5,
    },
    "ambe": {
        "mode": "auto",            # auto | usb | network
        "serial_port": "",         # blank = scan /dev/ttyUSB*, /dev/ttyACM*
        "baud": 0,                 # 0 = try 460800, 230400, 921600
        "server_host": "",         # AMBEserver, or the radio's IP when the stick is in the radio
        "server_port": 2460,
        "server_transport": "auto",  # auto | udp (AMBEserver) | tunnel (FlexDV relay on the web port)
        "tunnel_port": 8017,
        "share_usb": False,        # also share this host's stick (relay) while running the waveform
        "relay_udp_port": 2460,
    },
    "modes": {
        "DMR": True, "DSTR": True, "YSF": True, "NXDN": True, "P25": True, "M17": True,
    },
    "dmr": {
        "operation": "rf",         # rf | network
        "rf": {
            "access": "simplex",   # simplex (direct mode) | repeater (repeater or duplex hotspot)
            "color_code": 1,
            "timeslot": 2,         # repeater: the timeslot to listen and talk on
            "talkgroup": 99,       # 99 = the usual simplex calling group
            "tg_list": "brandmeister",  # talkgroup list offered on the page: brandmeister | tgif | none
            "tx_timing_ms": 0.0,   # repeater: Flex transmit timing correction (found automatically)
            "tx_timing_auto": True,
            "tx_timing_locked": False,
            "tx_monitor_target_ms": 0.0,   # self-monitor: where on air our burst lands on overs that work
            "call_type": "group",  # group | private
            "repeater_offset_khz": 0,
            "offset_hz": 5000, "dial_is_channel": True,
            "tx_level_db": 0.0,    # deviation trim (0 dB = +-1944 Hz outer symbols)
            "tx_polarity": "auto",  # auto (match the last station heard) | normal | inverted
            "learned_inverted": False,
            "follow_heard": True,  # transmit with the colour code / TG / call type of the last station heard
            "tx_radio_timestamps": False,  # repeater: reply with the radio's own packet timestamps (experiment)
            "rx_tg_only": False,   # play only the talkgroup chosen (RF and network); else every call heard
            "hear_private": True,  # ...and always private calls to your own DMR ID
            "learned_cc": None, "learned_tg": None, "learned_private": False,
            "preamble_ms": 200,
        },
        "mic_gain_db": -25.0,      # mic level into the vocoder (AMBE+2 2450, as Fusion/NXDN)
        "talkgroups": [            # quick-pick list shown on the page
            {"id": 91, "name": "Worldwide"},
            {"id": 93, "name": "North America"},
            {"id": 3148, "name": "Texas"},
            {"id": 9990, "name": "Parrot (private)"},
        ],
        "network": {
            "network": "brandmeister",   # brandmeister | tgif
            "master": "3102",            # Brandmeister master ID (address from Brandmeister's list)
            "port": 62031,
            "password": "",              # Brandmeister hotspot security password (one for all masters)
            "tgif_server": "tgif.network",
            "tgif_password": "",         # TGIF hotspot security key (blank = legacy "passw0rd")
            "talkgroup": 91,             # talkgroup (or ID for a private call) to talk on
            "call_type": "group",        # group | private
            "timeslot": 2,               # 2 = simplex hotspot login; 1 = duplex login, TS1 only
            "static_talkgroups": [],
        },
    },
    "dstar": {
        "operation": "rf",
        "rf": {
            "rpt1": "",            # repeater callsign + module, e.g. "W5HN   B"
            "rpt2": "",            # gateway, e.g. "W5HN   G"
            "learned_rpt1": "", "learned_rpt2": "",  # duplex with RPT1 blank: the repeater last heard
            "repeaters": [],       # saved RPT1/RPT2 pairs for the page's lists: [{"rpt1": "W5HN   B", "rpt2": "W5HN   G"}]
            "urcall": "CQCQCQ",
            "my_suffix": "",
            "message": "",         # 20-char slow-data text
            "access": "simplex",   # simplex | duplex (repeater: TX on receive + offset) | split (satellite, two slices)
            "repeater_offset_khz": 0,
            "offset_hz": 5000,     # D-STAR signal is generated this far above the carrier
            "dial_is_channel": True,  # XIT/RIT so the dial shows the D-STAR channel
            "tx_level_db": 0.0,    # deviation trim (0 dB = 1.2 kHz)
            "tx_polarity": "auto",  # auto (match the last station heard) | normal | inverted
            "learned_inverted": False,  # set by auto: polarity of the last D-STAR station heard
            "preamble_ms": 300,    # bit sync before the header (Icom radios like >= 250 ms)
        },
        "reflectors": [
            {"name": "REF030", "module": "C", "host": "", "port": 20001, "protocol": "dplus"},
            {"name": "XRF757", "module": "A", "host": "", "port": 30001, "protocol": "dextra"},
            {"name": "DCS006", "module": "B", "host": "", "port": 30051, "protocol": "dcs"},
        ],
        "network": {"reflector": "XRF757", "module": "A"},
        "mic_gain_db": 0.0,           # mic level into the vocoder
    },
    "ysf": {
        "operation": "rf",
        "voice_mode": "dn",             # transmit: dn (AMBE+2 2450, the stick) | vw (IMBE 4400, software)
        "rf": {"dg_id_tx": 0, "dg_id_rx": 0, "access": "simplex", "repeater_offset_khz": 0,
               "radio_id": "FLXDV",     # 5-character Fusion radio ID
               "offset_hz": 5000, "dial_is_channel": True,
               "tx_level_db": 0.0,      # deviation trim (0 dB = +-2.7 kHz outer symbols)
               "tx_polarity": "auto",   # auto (match the last station heard) | normal | inverted
               "learned_inverted": False,  # set by auto: polarity of the last Fusion station heard
               "preamble_ms": 200},
        "mic_gain_db": -25.0,           # mic level into the vocoder (K5WH: -25 dB best on air)
        "reflectors": [
            {"name": "America Link", "host": "", "port": 42000},
        ],
        "network": {"reflector": "America Link"},
    },
    "nxdn": {
        "operation": "rf",
        "rf": {"ran": 1, "talkgroup": 65000, "access": "simplex", "repeater_offset_khz": 0,
               "nxdn_id": 0,            # your 16-bit NXDN ID (radioid.net)
               "offset_hz": 5000, "dial_is_channel": True,
               "tx_level_db": 0.0,      # deviation trim (0 dB = +-1050 Hz outer symbols)
               "tx_polarity": "auto",   # auto (match the last station heard) | normal | inverted
               "learned_inverted": False,
               "follow_heard": True,    # transmit with the RAN/TG/call options of the last station heard
               "learned_ran": None, "learned_tg": None, "learned_vcall": "",
               "rx_tg_only": False,     # play only the talkgroup chosen (else every talkgroup heard)
               "hear_gateway": True,    # ...and always TG 9999: the repeater's gateway announcements
               "preamble_ms": 200},
        "mic_gain_db": -25.0,           # mic level into the vocoder (same AMBE+2 rate as Fusion)
        "reflectors": [
            {"name": "TG 65000 World", "tg": 65000, "host": "", "port": 41400},
        ],
        "network": {"reflector": "TG 65000 World"},
    },
    "p25": {
        "operation": "rf",
        "rf": {"nac": 0x293, "talkgroup": 10200, "access": "simplex", "repeater_offset_khz": 0,
               "p25_id": 0,             # your P25 unit ID (0 = use the DMR ID on the Station tab)
               "offset_hz": 5000, "dial_is_channel": True,
               "tx_level_db": 0.0,      # deviation trim (0 dB = +-1800 Hz outer symbols)
               "tx_polarity": "auto",   # auto (match the last station heard) | normal | inverted
               "learned_inverted": False,
               "follow_heard": True,    # transmit with the NAC of the last station heard
               "learned_nac": None,
               "rx_tg_only": False,     # play only the talkgroup chosen (else every talkgroup heard)
               "hear_gateway": True,    # ...and always TG 9999: the repeater's gateway announcements
               "preamble_ms": 400},
        "mic_gain_db": 0.0,             # mic level into the IMBE vocoder (software)
        "reflectors": [
            {"name": "TG 10200 North America", "tg": 10200, "host": "", "port": 41000},
        ],
        "network": {"reflector": "TG 10200"},
    },
    "m17": {
        "operation": "rf",
        "rf": {
            "destination": "@ALL",  # @ALL broadcast, a callsign, or "M17-XXX C"
            "can": 0,               # channel access number 0-15
            "offset_hz": 5000,      # M17 signal sits this far above the transmit carrier
            "dial_is_channel": True,  # use XIT so the dial shows the M17 channel frequency
            "rx_source": "waveform",  # waveform | daxiq (DAX IQ sent no data on the FLEX-8000)
            "access": "simplex",      # simplex | duplex (repeater: TX on receive + offset)
            "repeater_offset_khz": 0,
        },
        "mic_gain_db": 0.0,             # mic level into the Codec 2 vocoder (software)
        "reflectors": [
            {"name": "M17-M17", "module": "A", "host": "", "port": 17000},
        ],
        "network": {"reflector": "M17-M17", "module": "A"},
    },
}

OPERATIONS = ("rf", "network")


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def default_path() -> Path:
    env = os.environ.get("FLEXDV_CONFIG")
    candidates = [Path("/data"), Path.home() / ".config" / "flexdv", Path("/tmp/flexdv")]
    if env:
        # the radio may start the container without its /data volume: make the
        # folder, and fall back to another writable one rather than lose settings
        candidates.insert(0, Path(env).parent)
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write-test"
            probe.write_text("ok")
            probe.unlink()
            return candidate / (Path(env).name if env else "flexdv.json")
        except OSError:
            continue
    return Path("flexdv.json")


class Config:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else default_path()
        self._lock = threading.Lock()
        self._data = copy.deepcopy(DEFAULTS)
        self._listeners: list = []
        self.load()

    # ---- persistence -------------------------------------------------
    def load(self) -> None:
        if self.path.exists():
            with open(self.path) as f:
                saved = json.load(f)
            self._data = _deep_merge(DEFAULTS, saved)
            net = self._data["dmr"]["network"]
            m = str(net.get("master", ""))
            if m.endswith("master.brandmeister.network") and m.split(".")[0].isdigit():
                net["master"] = m.split(".")[0]       # v0.7 and earlier saved the host name
            net.pop("masters", None)
            for mode in ("dstar", "ysf", "nxdn", "p25", "m17"):
                # before v0.12.1 a repeater offset alone meant repeater use
                srf = saved.get(mode, {}).get("rf", {}) if isinstance(saved.get(mode), dict) else {}
                if "access" not in srf and float(srf.get("repeater_offset_khz", 0) or 0):
                    self._data[mode]["rf"]["access"] = "duplex"
            drf = self._data["dstar"]["rf"]
            if "repeaters" not in (saved.get("dstar", {}).get("rf", {}) if isinstance(saved.get("dstar"), dict) else {}) \
                    and str(drf.get("rpt1", "")).strip():
                # v0.18.20 keeps a list of repeaters; start it with the one already set
                drf["repeaters"] = [{"rpt1": drf.get("rpt1", ""), "rpt2": drf.get("rpt2", "")}]
            old = int(saved.get("config_version", 1))
            if old < 3:
                if old < 2:
                    # v0.3.x pages saved "rx_source": "daxiq" as a default; DAX IQ sent no
                    # data on the FLEX-8000, so move to the waveform stream once.
                    self._data["m17"]["rf"]["rx_source"] = "waveform"
                # v0.18.23 saved DSTR as the default name; programs other than SmartSDR
                # won't select a mode called DSTR, so D-STAR is DTR from v0.18.24 (once)
                if str(self._data["radio"].get("dstar_mode_name", "")).upper() == "DSTR":
                    self._data["radio"]["dstar_mode_name"] = "DTR"
                self._data["config_version"] = CONFIG_VERSION
                try:
                    self.save()
                except OSError:
                    pass

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(self._data, f, indent=2)
        try:
            os.chmod(tmp, 0o600)   # file holds the hotspot password
        except OSError:
            pass
        os.replace(tmp, self.path)

    # ---- access ------------------------------------------------------
    def get(self, *keys, default=None):
        node: Any = self._data
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    def public(self) -> dict:
        """Config safe to send to the browser (secrets replaced)."""
        data = copy.deepcopy(self._data)
        for path in SECRET_KEYS:
            node = data
            for k in path[:-1]:
                node = node[k]
            node[path[-1] + "_set"] = bool(node.get(path[-1]))
            node[path[-1]] = ""
        return data

    def update(self, incoming: dict) -> list[str]:
        """Merge a change from the web page; returns validation errors."""
        errors = validate(incoming)
        if errors:
            return errors
        incoming = copy.deepcopy(incoming)
        for path in SECRET_KEYS:          # blank secret = keep existing
            node = incoming
            for k in path[:-1]:
                node = node.get(k, {}) if isinstance(node, dict) else {}
            if isinstance(node, dict):
                node.pop(path[-1] + "_set", None)
                if not node.get(path[-1]):
                    node.pop(path[-1], None)
        with self._lock:
            self._data = _deep_merge(self._data, incoming)
            self.save()
        for fn in list(self._listeners):
            fn(self)
        return []

    # ---- backup / restore (K5WH: fast recovery if the Pi's card dies) ------------------
    def backup(self) -> dict:
        """Everything FlexDV keeps, secrets included (so a restore is complete)."""
        import datetime
        from . import __version__
        with self._lock:
            data = copy.deepcopy(self._data)
        return {"flexdv_backup": 1, "flexdv_version": __version__,
                "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "config": data}

    def restore(self, backup: dict) -> list[str]:
        """Replace the whole configuration with a backup (or a bare config.json)."""
        if not isinstance(backup, dict):
            return ["Not a FlexDV backup file."]
        data = backup.get("config") if "flexdv_backup" in backup else backup
        if not isinstance(data, dict) or not any(k in data for k in ("station", "dmr", "dstar", "radio")):
            return ["Not a FlexDV backup file (no station or mode settings in it)."]
        errors = validate(data)
        if errors:
            return errors
        with self._lock:
            old = self._data
            tmp = self.path.with_suffix(".restore")
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            try:
                # load() fills in settings newer than the backup and runs the same upgrades
                # an old config.json gets at start-up
                keep, self.path = self.path, tmp
                self.load()
            except (OSError, ValueError) as e:
                self._data = old
                return [f"Could not read the backup: {e}"]
            finally:
                self.path = keep
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if self.path.exists():
                try:
                    os.replace(self.path, self.path.with_suffix(".before-restore.json"))
                except OSError:
                    pass
            self.save()
        for fn in list(self._listeners):
            fn(self)
        return []

    def on_change(self, fn) -> None:
        self._listeners.append(fn)


def _validate_dstar_repeaters(c: dict) -> list[str]:
    reps = ((c.get("dstar") or {}).get("rf") or {}).get("repeaters")
    if reps is None:
        return []
    if not isinstance(reps, list) or not all(isinstance(r, dict) for r in reps):
        return ["D-STAR saved repeaters must be a list of RPT1/RPT2 pairs."]
    if any(len(str(r.get("rpt1", ""))) > 8 or len(str(r.get("rpt2", ""))) > 8 for r in reps):
        return ["D-STAR RPT1 and RPT2 are at most 8 characters."]
    return []


def validate(c: dict) -> list[str]:
    errs = _validate_dstar_repeaters(c)
    return errs + _validate(c)


def _validate(c: dict) -> list[str]:
    errs: list[str] = []
    if c.get("ysf", {}).get("voice_mode", "dn") not in ("dn", "vw"):
        errs.append("Fusion voice mode must be dn or vw.")
    st = c.get("station", {})
    if "callsign" in st and st["callsign"] and (len(st["callsign"]) > 9 or not st["callsign"].replace("/", "").isalnum()):
        errs.append("Callsign must be letters/digits (max 9).")
    if "dmr_id" in st and st["dmr_id"] and not (1_000_000 <= int(st["dmr_id"]) <= 9_999_999):
        errs.append("DMR ID must be 7 digits.")
    if "dmr_ssid" in st and not (0 <= int(st["dmr_ssid"]) <= 99):
        errs.append("DMR hotspot SSID must be 0-99.")
    for mode in ("dmr", "dstar", "ysf", "nxdn", "p25", "m17"):
        op = c.get(mode, {}).get("operation")
        if op is not None and op not in OPERATIONS:
            errs.append(f"{mode}: operation must be one of {OPERATIONS}.")
    rf = c.get("dmr", {}).get("rf", {})
    if "color_code" in rf and not (0 <= int(rf["color_code"]) <= 15):
        errs.append("DMR color code must be 0-15.")
    if "tx_timing_ms" in rf and not (0 <= float(rf["tx_timing_ms"]) < 60):
        errs.append("DMR TX timing must be 0 to 59.9 ms.")
    if "timeslot" in rf and int(rf["timeslot"]) not in (1, 2):
        errs.append("DMR timeslot must be 1 or 2.")
    if "talkgroup" in rf and not (1 <= int(rf["talkgroup"]) <= 16_777_215):
        errs.append("DMR talkgroup out of range.")
    net = c.get("dmr", {}).get("network", {})
    if "timeslot" in net and int(net["timeslot"]) not in (1, 2):
        errs.append("DMR network timeslot must be 1 or 2.")
    if "talkgroup" in net and not (1 <= int(net["talkgroup"]) <= 16_777_215):
        errs.append("DMR network talkgroup out of range.")
    if "network" in net and net["network"] not in ("brandmeister", "tgif"):
        errs.append("DMR network must be Brandmeister or TGIF.")
    for mode, ok in (("dstar", ("simplex", "duplex", "split")), ("ysf", ("simplex", "duplex", "split")),
                     ("nxdn", ("simplex", "duplex", "split")), ("p25", ("simplex", "duplex", "split")),
                     ("m17", ("simplex", "duplex", "split")), ("dmr", ("simplex", "repeater", "duplex", "split"))):
        a = c.get(mode, {}).get("rf", {}).get("access")
        if a is not None and a not in ok:
            errs.append(f"{mode}: access must be one of {ok}.")
    m = c.get("m17", {}).get("rf", {})
    if "can" in m and not (0 <= int(m["can"]) <= 15):
        errs.append("M17 CAN must be 0-15.")
    p = c.get("p25", {}).get("rf", {})
    if "nac" in p and not (0 <= int(p["nac"]) <= 0xFFF):
        errs.append("P25 NAC must be 000-FFF (hex).")
    n = c.get("nxdn", {}).get("rf", {})
    if "ran" in n and not (0 <= int(n["ran"]) <= 63):
        errs.append("NXDN RAN must be 0-63.")
    y = c.get("ysf", {}).get("rf", {})
    for k in ("dg_id_tx", "dg_id_rx"):
        if k in y and not (0 <= int(y[k]) <= 99):
            errs.append("YSF DG-ID must be 0-99.")
    r = c.get("radio", {})
    if "tx_test" in r and r["tx_test"] not in ("off", "tone1k", "tone3k", "tone5k", "noise"):
        errs.append("Unknown transmit test signal.")
    if "tx_test_level" in r and not (0.0 < float(r["tx_test_level"]) <= 2.0):
        errs.append("Test level must be between 0 and 2.")
    if "daxiq_channel" in r and not (1 <= int(r["daxiq_channel"]) <= 4):
        errs.append("DAX IQ channel must be 1-4.")
    if "daxiq_rate" in r and int(r["daxiq_rate"]) not in (24, 48, 96, 192):
        errs.append("DAX IQ rate must be 24, 48, 96 or 192 kSPS.")
    if "dstar_mode_name" in r:
        n = str(r["dstar_mode_name"]).upper()
        if not (2 <= len(n) <= 4 and n.isalnum() and n.isascii()):
            errs.append("D-STAR mode name must be 2-4 capital letters or digits.")
        elif n in ("DMR", "YSF", "NXDN", "P25", "M17", "FM", "NFM", "DFM", "AM", "SAM", "USB",
                   "LSB", "CW", "DIGU", "DIGL", "RTTY", "FDV", "FDVU", "FDVL"):
            errs.append(f"D-STAR mode name {n} is already used by another mode.")
    amb = c.get("ambe", {})
    if "mode" in amb and amb["mode"] not in ("auto", "usb", "network"):
        errs.append("AMBE location must be auto, usb or network.")
    return errs
