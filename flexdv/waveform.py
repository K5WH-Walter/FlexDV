"""Waveform core: registers the digital modes with the radio and routes
slice audio between the radio and the active mode engine."""
from __future__ import annotations

import asyncio
import collections
import logging
import time
from dataclasses import dataclass, field

import numpy as np


from . import __version__
from .config import Config
from .flex import vita
from .flex.api import FlexApi

log = logging.getLogger("flexdv.waveform")

WAVEFORM_PREFIX = "FlexDV-"
TX_TIMEOUT_S = 180          # hard limit on one transmission


SPLIT_UPLINK_FILTER = (100, 2800)
SPLIT_HEAD = 16                     # samples of each downlink block the radio sends in the other packet
PACKETS_PER_S = 24000 / 128          # receive packets per second from one slice
_HANN128 = np.hanning(128).astype(np.float32)
_F128 = np.fft.rfftfreq(128, 1 / 24000)
_HI_BINS = _F128 >= 4000
_LO_BINS = (_F128 >= 200) & (_F128 < 4000)
# SmartSDR's built-in modes; any other slice mode is a waveform (FlexDV's or another one)
RADIO_MODES = {"USB", "LSB", "AM", "SAM", "FM", "NFM", "DFM", "CW", "DIGU", "DIGL", "RTTY"}


def _letter(i) -> str:
    return chr(ord("A") + i) if isinstance(i, int) and 0 <= i < 26 else str(i)


@dataclass
class SliceState:
    mode: str = ""
    tx: bool = False
    in_use: bool = True
    client_handle: int = 0
    rf_mhz: float = 0.0
    filter_lo: str = ""
    filter_hi: str = ""
    pan: str = ""
    rxant: str = ""
    xit_on: str = "0"
    xit_freq: str = "0"
    rit_on: str = "0"
    rit_freq: str = "0"
    agc_mode: str = ""
    agc_threshold: str = ""
    rep_lo: str = ""          # filter as last reported by the radio (never frozen)
    rep_hi: str = ""
    rep_by: int | None = None # client whose command the last filter status answered
    offset_dir: str = ""
    offset_mhz: str = ""
    tx_offset: str = ""


@dataclass
class Registration:
    engine: object
    tx_in: int = 0
    tx_out: int = 0
    rx_in: int = 0
    rx_out: int = 0


@dataclass
class WaveformContext:
    config: Config
    ambe: object = None          # ambe.manager.AmbeManager
    net: object = None           # net.manager.NetworkManager
    lists: object = None         # net.lists.Lists (server and talkgroup pulldowns)
    heard: object = None         # heardlog.HeardLog (stations heard, all modes)
    radio_callsign: str = ""
    radio_grid: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def callsign(self) -> str:
        return (self.config.get("station", "callsign") or self.radio_callsign or "N0CALL").upper()


class _VitaProtocol(asyncio.DatagramProtocol):
    def __init__(self, owner: "Waveform"):
        self.owner = owner
        self.transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        raw = self.owner.raw_capture
        if raw is not None and len(raw) < 20000:
            raw.append((time.monotonic(), bytes(data), "in"))
        pkt = vita.parse(data)
        dax = self.owner.daxiq
        if pkt is not None and dax is not None and dax.handle(pkt):
            return
        if pkt is not None and pkt.is_waveform_in:
            self.owner.on_audio(pkt)


class Waveform:
    def __init__(self, ctx: WaveformContext, engines: list, radio_ip: str,
                 api_port: int = 4992, vita_port: int = vita.RADIO_VITA_PORT):
        self.ctx = ctx
        self.radio_ip = radio_ip
        self.vita_port = vita_port
        self.api = FlexApi(radio_ip, api_port)
        self.engines = {e.short: e for e in engines}
        # D-STAR shows as DTR in the radio's mode list (programs other than
        # SmartSDR won't select a mode called DSTR, the old FlexRadio D-STAR
        # waveform's name); FlexDV keeps calling it DSTR inside and translates
        self.radio_names = {k: k for k in self.engines}
        n = str(ctx.config.get("radio", "dstar_mode_name", default="DTR") or "DTR").upper()
        if "DSTR" in self.radio_names and n != "DSTR":
            self.radio_names["DSTR"] = n
        self.from_radio = {v: k for k, v in self.radio_names.items()}
        self.regs: dict[str, Registration] = {}
        self.stream_map: dict[int, tuple[Registration, str]] = {}
        self.packetizers: dict[int, vita.AudioPacketizer] = {}
        self.slices: dict[int, SliceState] = {}
        self.active_slice: int | None = None
        self.active_mode: str | None = None
        self.transmitting = False
        self._saved_rfpower: str | None = None
        self._last_rfpower: str = ""
        self._interlock = "READY"
        self._radio_txfilter = ("100", "2900")    # last transmit filter the radio reported
        self._saved_txfilter: tuple | None = None
        self.raw_capture: list | None = None     # lab: raw datagrams, both directions
        self.daxiq = None                        # DaxIqReceiver while a mode receives via DAX IQ
        self._daxiq_starting = False
        self._daxiq_disabled = False
        self._saved_xit: tuple | None = None
        self._saved_rit: tuple | None = None
        self._saved_agc: tuple | None = None
        self._saved_offset: tuple | None = None
        self._lead_left = 0                          # transmit head start still to send this over
        self._lead_sent = 0                          # samples of head start the radio holds
        self._rekey_handle = False                   # an xmit 1 of ours is in flight (DMR wake-up)
        self._rekey_task = None
        self._txrate = {"n": 0, "pts": []}       # transmit packet clock, measured per over
        self._rxrate = {"n": 0, "pts": collections.deque()}   # receive clock, last 10 s before key-up
        self._dup: dict | None = None                # duplex transmit in progress: slice, rx/tx MHz, ready
        self.dup_error = ""
        self.split_slice: int | None = None       # satellite split: the uplink (TX) slice
        self._filter_fixes: dict[int, list] = {}
        self._filter_warned: dict[int, float] = {}
        self._split_saved: dict | None = None
        self._demux_reset()
        self.daxiq_note = ""
        self.pans: dict[str, dict] = {}
        self._tx_started = 0.0
        self._tx_sent = 0
        self._tx_done_logged = False
        self._vita: _VitaProtocol | None = None
        self.udp_port = 0
        self.api.on_status(self._on_status)

    # ---- startup / shutdown -------------------------------------------
    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        transport, proto = await loop.create_datagram_endpoint(
            lambda: _VitaProtocol(self), local_addr=("0.0.0.0", 0),
            remote_addr=(self.radio_ip, self.vita_port))
        self._vita = proto
        self.udp_port = transport.get_extra_info("sockname")[1]
        await self.api.connect()
        log.info("connected to radio %s (API %s, handle %08x)", self.radio_ip, self.api.version, self.api.handle or 0)
        # Tell the radio our UDP port first, before anything that streams
        # (standard client bring-up; DAX IQ needs it).  v0.3.3 sent it only when
        # DAX IQ started, it timed out, and the radio never sent a DAX IQ packet.
        code, msg = await self.api.command(f"client udpport {self.udp_port}", timeout=10)
        log.info("client udpport %d: %s", self.udp_port, "ok" if not code else f"{code:08x} {msg}")
        enabled = self.ctx.config.get("modes", default={})
        for short, engine in self.engines.items():
            if enabled.get(short, True):
                await self._register(engine)
        asyncio.create_task(self._tx_watchdog())
        await self.api.command("sub slice all")
        await self.api.command("sub radio all")
        await self.api.command("sub gps all")
        await self.api.command("sub pan all")
        await self.api.command("sub tx all")
        await self.api.command("sub client all")   # names of the programs connected, for the logs

        async def held_txfilter_later():
            await asyncio.sleep(3.0)              # once the slices have reported their modes
            try:
                await self.restore_held_txfilter()
            except Exception:
                log.exception("transmit filter restore at start-up")
        asyncio.ensure_future(held_txfilter_later())
        await self.api.command(f'message severity=info "FlexDV {__version__} connected: {" ".join(self.regs)}"')

    async def stop(self) -> None:
        if self.active_slice is not None:
            await self.api.command(f"slice set {self.active_slice} mode=FM")
        await self._restore_rfpower()
        await self._restore_txfilter()
        await self._restore_xit()
        await self._restore_rit()
        await self._restore_agc()
        await self._restore_offset()
        await self._dup_unkey()
        await self._restore_split_slice()
        await self._stop_daxiq()
        # The radio has been seen to misbehave when a client removes several
        # waveforms in a row (see freedv-integrations FlexTcpTask.cpp);
        # remove the first registered one and let disconnect clean the rest.
        if self.regs:
            first = next(iter(self.regs))
            await self.api.command(f"waveform remove {WAVEFORM_PREFIX}{first}")
        await self.api.close()

    async def _register(self, engine) -> None:
        name = WAVEFORM_PREFIX + engine.short
        await self.api.command(f"waveform remove {name}")
        code, res = await self.api.command(
            f"waveform create name={name} mode={self.radio_names.get(engine.short, engine.short)} underlying_mode={engine.underlying} version={__version__}")
        if code:
            log.error("could not register %s: %08x %s", name, code, res)
            return
        from .flex.api import parse_kv
        kv = parse_kv(res)
        reg = Registration(engine,
                           tx_in=int(kv.get("tx_stream_in_id", "0"), 0),
                           tx_out=int(kv.get("tx_stream_out_id", "0"), 0),
                           rx_in=int(kv.get("rx_stream_in_id", "0"), 0),
                           rx_out=int(kv.get("rx_stream_out_id", "0"), 0))
        self.regs[engine.short] = reg
        self.stream_map[reg.rx_in] = (reg, "rx")
        self.stream_map[reg.tx_in] = (reg, "tx")
        for sid in (reg.rx_out, reg.tx_out):
            self.packetizers[sid] = vita.AudioPacketizer(sid)
        p = f"waveform set {name} "
        # Exactly what freedv-flex sends: no rx_filter/tx_filter edges (they are
        # accepted but changed the receive stream), depth=256, then the UDP port.
        for cmd in ("tx=1", "rx_filter depth=256", "tx_filter depth=256", f"udpport={self.udp_port}"):
            await self.api.command(p + cmd)
        log.info("registered %s (%s, underlying %s) rx_in=%08x tx_in=%08x (radio also listed rx_out=%08x tx_out=%08x)",
                 name, engine.name, engine.underlying, reg.rx_in, reg.tx_in, reg.rx_out, reg.tx_out)

    # ---- realtime audio ---------------------------------------------
    def on_audio(self, pkt: vita.VitaPacket) -> None:
        entry = self.stream_map.get(pkt.stream_id)
        if entry is None or self._vita is None or self._vita.transport is None:
            return
        reg, direction = entry
        engine = reg.engine
        if self.active_mode != engine.short:
            return
        samples = pkt.mono()
        if direction == "rx":
            if self.split_slice is not None:
                if self._demux(pkt, samples):
                    out = engine.rx_packet(self._splice(pkt, samples))   # downlink: decode it, full duplex
                else:
                    out = np.zeros(len(samples), dtype=np.float32)   # uplink slice: silence
            else:
                if not self.transmitting:
                    q = self._rxrate
                    q["n"] += len(samples)
                    q["pts"].append((time.monotonic(), q["n"]))
                    while q["pts"] and q["pts"][-1][0] - q["pts"][0][0] > 10.0:
                        q["pts"].popleft()
                out = engine.rx_packet(samples)
                if self.transmitting:
                    return                  # freedv-flex sends no receive audio while transmitting
        else:
            # Transmit audio only between PTT and the end of our tail.  The radio
            # unkeys only after the waveform goes quiet on the TX stream (~10 ms,
            # per freedv-flex); answering every mic packet held it in transmit.
            if not engine.transmitting or engine.tx_finished():
                if engine.transmitting and not self._tx_done_logged:
                    self._tx_done_logged = True
                    log.info("%s transmit tail sent (%d packets, peak %.2f); waiting for the radio to unkey",
                             engine.short, self._tx_sent, engine.diag["tx_peak"])
                return
            if engine.release_ptt and engine.modulator is not None and len(engine.modulator) == 0 \
                    and (self._dup is None or self._dup["ready"]):
                engine.release_ptt = False
                log.info("%s: transmission complete; unkeying so the slice can listen", engine.short)
                engine.end_tx()
                asyncio.ensure_future(self.api.command("xmit 0"))
                if getattr(engine, "rekey_when_up", False):
                    self._rekey_task = asyncio.ensure_future(self._rekey_when_up(engine, time.monotonic()))
            r = self._txrate
            r["n"] += len(samples)
            r["pts"].append((time.monotonic(), r["n"]))
            d = self._dup
            if d is not None and not d["ready"]:
                out = np.zeros(len(samples), dtype=np.float32)   # no RF until the slice is on the input
            else:
                out = engine.tx_packet(samples)
                out = out * (10 ** (self.ctx.config.get("radio", "tx_level_db", default=0.0) / 20))
            self._tx_sent += 1
        # Reply on the stream id the radio used for this packet, exactly as
        # freedv-flex does (FlexVitaTask: txStreamId_ = packet->stream_id).
        sid = pkt.stream_id
        pz = self.packetizers.get(sid)
        if pz is None:
            pz = self.packetizers[sid] = vita.AudioPacketizer(sid)
        rts = None
        if self.transmitting and self.active_mode and getattr(self.engines.get(self.active_mode), "echo_radio_ts", False) \
                and getattr(pkt, "ts_int", None) is not None and getattr(pkt, "ts_frac", None) is not None:
            rts = (pkt.ts_int, pkt.ts_frac)
        datagram = pz.build(out, rts)
        if self.raw_capture is not None and len(self.raw_capture) < 20000:
            self.raw_capture.append((time.monotonic(), datagram, "out"))
        self._vita.transport.sendto(datagram)
        if direction != "rx" and self._lead_left and engine.transmitting and not engine._tx_ending \
                and (self._dup is None or self._dup["ready"]):
            # (DMR on a repeater's timing too: K5WH v0.18.8 - every over whose microphone packets
            # were answered 100-160 ms late with no head start lost the repeater or came back on
            # the other slot; every over answered within about 10 ms went through clean.)
            # Head start: the radio holds only what we have answered, so a late batch of its
            # packets left it without signal and it patched the gap - a jump in the transmitted
            # samples that loses an MMDVM repeater's Fusion/DMR lock and D-STAR's bit timing.
            # Send this much signal ahead once; afterwards one answer per packet keeps the lead.
            n, self._lead_left = self._lead_left, 0
            self._lead_sent = n * len(samples)
            gain = 10 ** (self.ctx.config.get("radio", "tx_level_db", default=0.0) / 20)
            engine.in_lead = True
            try:
                for _ in range(n):
                    extra = engine.tx_packet(np.zeros(len(samples), dtype=np.float32)) * gain
                    self._vita.transport.sendto(pz.build(extra))
            finally:
                engine.in_lead = False
            log.info("%s transmit head start: %d packets (%.0f ms) sent ahead", engine.short, n,
                     1000 * n * len(samples) / 24000)

    # ---- status from the radio --------------------------------------
    def _on_status(self, name: str, obj: str, kv: dict) -> None:
        if name == "client" and obj:
            self._on_client(obj, kv)
            return
        if name == "slice":
            self._on_slice(int(obj), kv)
        elif name == "interlock":
            self._on_interlock(kv)
        elif name == "radio" and "callsign" in kv:
            self.ctx.radio_callsign = kv["callsign"]
        elif name == "transmit":
            if "rfpower" in kv and self._saved_rfpower is None:
                self._last_rfpower = kv["rfpower"]
            if self._saved_txfilter is None and ("lo" in kv or "hi" in kv):
                self._radio_txfilter = (kv.get("lo", self._radio_txfilter[0]), kv.get("hi", self._radio_txfilter[1]))
        elif name == "gps" and "grid" in kv:
            self.ctx.radio_grid = kv["grid"]
        elif name == "pan" and obj:
            p = self.pans.setdefault(obj.lower(), {})
            if "center" in kv:
                p["center"] = float(kv["center"])
            if "daxiq_channel" in kv:
                p["daxiq"] = int(kv["daxiq_channel"] or 0)
            if "removed" in kv:
                self.pans.pop(obj.lower(), None)
            self._daxiq_check()
        elif name == "stream" and obj and self.daxiq is not None:
            self.daxiq.stream_status(obj, kv)

    def _on_client(self, obj: str, kv: dict) -> None:
        """Remember what each connected program calls itself, to name who changes our slices."""
        try:
            h = int(obj, 16)
        except ValueError:
            return
        clients = self.__dict__.setdefault("clients", {})
        if kv.get("state") == "disconnected":
            gone = clients.pop(h, None)
            if gone:
                log.info("radio client %s disconnected", gone)
            return
        info = clients.setdefault(h, {})
        for k in ("program", "station", "client_id", "local_ptt"):
            if k in kv:
                info[k] = kv[k]
        name = self.client_name(h)
        if name and info.get("_logged") != name:
            info["_logged"] = name
            log.info("radio client 0x%08X: %s", h, name)

    def client_name(self, h: int | None) -> str:
        if h is None:
            return "unknown"
        if h == 0:
            return "the radio itself"
        if self.api is not None and h == getattr(self.api, "handle", None):
            return "FlexDV"
        info = self.__dict__.get("clients", {}).get(h, {})
        prog = (info.get("program") or "").replace("\x7f", " ").strip()
        station = (info.get("station") or "").replace("\x7f", " ").strip()
        if prog:
            return f"{prog}" + (f" on {station}" if station else "") + f" (0x{h:08X})"
        return f"client 0x{h:08X} (did not give its name)"

    def _on_slice(self, sid: int, kv: dict) -> None:
        s = self.slices.setdefault(sid, SliceState())
        if kv.get("mode") in self.from_radio:
            kv = dict(kv, mode=self.from_radio[kv["mode"]])
        if "client_handle" in kv:
            s.client_handle = int(kv["client_handle"], 16)
        if "tx" in kv:
            s.tx = kv["tx"] == "1"
        if "RF_frequency" in kv:
            s.rf_mhz = float(kv["RF_frequency"])
        if "pan" in kv:
            s.pan = kv["pan"].lower()
        if sid == self.active_slice and ("RF_frequency" in kv or "pan" in kv):
            self._daxiq_check()
        if "rxant" in kv:
            s.rxant = kv["rxant"]
        # remember the operator's settings, not the ones FlexDV set (per slice)
        mine_x = (self._saved_xit is not None and self._saved_xit[0] == sid) or \
            (self._split_saved is not None and self._split_saved["sid"] == sid)
        mine_r = self._saved_rit is not None and self._saved_rit[0] == sid
        if "xit_on" in kv and not mine_x:
            s.xit_on = kv["xit_on"]
        if "xit_freq" in kv and not mine_x:
            s.xit_freq = kv["xit_freq"]
        if "rit_on" in kv and not mine_r:
            s.rit_on = kv["rit_on"]
        if "rit_freq" in kv and not mine_r:
            s.rit_freq = kv["rit_freq"]
        if "repeater_offset_dir" in kv and self._saved_offset is None:
            s.offset_dir = kv["repeater_offset_dir"]
        if "fm_repeater_offset_freq" in kv and self._saved_offset is None:
            s.offset_mhz = kv["fm_repeater_offset_freq"]
        if "tx_offset_freq" in kv and kv["tx_offset_freq"] != s.tx_offset:
            s.tx_offset = kv["tx_offset_freq"]
            if sid == self.active_slice and self._saved_offset is not None:
                log.info("slice %d transmit offset now %s MHz (radio's report)", sid, s.tx_offset)
        if "agc_mode" in kv and self._saved_agc is None:
            s.agc_mode = kv["agc_mode"]
        if "agc_threshold" in kv and self._saved_agc is None:
            s.agc_threshold = kv["agc_threshold"]
        if "filter_lo" in kv or "filter_hi" in kv:
            if not (self._split_saved is not None and self._split_saved["sid"] == sid):
                s.filter_lo, s.filter_hi = kv.get("filter_lo", s.filter_lo), kv.get("filter_hi", s.filter_hi)
            lo_hi = (kv.get("filter_lo", s.rep_lo), kv.get("filter_hi", s.rep_hi))
            s.rep_lo, s.rep_hi = lo_hi
            s.rep_by = getattr(self.api, "status_client", None)     # whose command this status answers
            if sid == self.active_slice or sid == self.split_slice:
                log.info("slice %d filter now %s .. %s Hz", sid, *lo_hi)
            # a status that also changes the mode is followed by FlexDV's own setup; one
            # that repeats the mode (the S.A.T controller sends mode + filter together) is not
            mode_change = "mode" in kv and kv["mode"] != s.mode
            self._filter_check(sid, lo_hi, kv.get("mode") if mode_change else None)
        if kv.get("in_use") == "0":
            s.in_use = False
            self._check_conflicts()
            if sid == self.split_slice:
                self._split_check()
            if sid == self.active_slice:
                if self.split_slice is not None:
                    self._leave_split("the downlink slice closed")
                self._set_active(None, None)
            return
        if kv.get("in_use") == "1":
            s.in_use = True
        if "mode" not in kv:
            if "tx" in kv:
                self._split_check()                 # the TX slice moved
            return
        s.mode = kv["mode"]
        self._check_conflicts()
        if s.mode in self.regs:
            if sid == self.active_slice and s.mode == self.active_mode:
                self._split_check()
                return                              # repeated status, nothing changed
            if self.active_slice is not None and self.active_slice != sid:
                if s.mode == self.active_mode:
                    self._split_check()             # two slices in the same mode: satellite split
                else:
                    # Never change the operator's other slice (v0.3.1 did, and fought
                    # SmartSDR); just stay on the first.
                    log.warning("slice %d selected %s while slice %d runs %s; FlexDV stays on slice %d",
                                sid, s.mode, self.active_slice, self.active_mode, self.active_slice)
                return
            self._set_active(sid, s.mode)
        else:
            if sid == self.split_slice:
                self._split_check()
            if sid == self.active_slice:
                if self.split_slice is not None:
                    self._leave_split("the downlink slice left the mode")
                self._set_active(None, None)

    # ---- filters other programs change ------------------------------------------------
    def _filter_check(self, sid: int, lo_hi, mode_in_status) -> None:
        """K5WH: the S.A.T controller (a second SmartSDR client) put the downlink slice
        back to 300-3000 Hz; FlexDV's signal sits at +5 kHz in the slice audio, so nothing
        decoded.  Put the filter FlexDV needs back, but don't fight another program."""
        if self.active_mode is None or mode_in_status is not None:
            return                       # a mode change is followed by FlexDV's own setup
        try:
            lo, hi = int(float(lo_hi[0])), int(float(lo_hi[1]))
        except (TypeError, ValueError):
            return
        eng = self.engines[self.active_mode]
        if sid == self.active_slice:
            want = tuple(eng.rx_filter)
            bad = hi < want[1] - 1500 or lo > want[0] + 600
        elif sid == self.split_slice:
            want = SPLIT_UPLINK_FILTER
            bad = hi > want[1] + 700
        else:
            return
        if not bad:
            return
        now = time.monotonic()
        hist = [t for t in self._filter_fixes.get(sid, []) if now - t < 60]
        letter = chr(ord("A") + sid) if 0 <= sid < 26 else str(sid)
        st = self.slices.get(sid)
        who = self.client_name(getattr(st, "rep_by", None)) if st is not None else "unknown"
        if len(hist) >= 4:
            last = self._filter_warned.get(sid)
            if last is None or now - last > 60:
                self._filter_warned[sid] = now
                log.warning("another program keeps setting slice %s's filter to %d..%d Hz (last change by %s). "
                            "%s needs %d..%d Hz on this slice%s: set it there, or "
                            "stop that program changing the filter.", letter, lo, hi, who, eng.short, want[0], want[1],
                            " (downlink: its signal is at +5 kHz in the slice audio)" if sid == self.active_slice
                            else " (uplink: a narrow filter tells its audio apart from the downlink's)")
            return
        hist.append(now)
        self._filter_fixes[sid] = hist
        log.info("slice %s filter was changed to %d..%d Hz by %s; setting %d..%d Hz again for %s %s", letter, lo,
                 hi, who, want[0], want[1], eng.short, "downlink" if sid == self.active_slice and self.split_slice is not None
                 else "uplink" if sid == self.split_slice else "")

        async def fix():
            await asyncio.sleep(0.5)
            code, _ = await self.api.command(f"filt {sid} {want[0]} {want[1]}")
            if not code:
                self._filter_accepted(sid, want[0], want[1])
        asyncio.ensure_future(fix())

    # ---- satellite split: receive one slice (downlink), transmit another (uplink) ----
    def _split_pair(self) -> tuple[int, int] | None:
        """(downlink, uplink) when two slices run FlexDV's active mode and one of them
        is the TX slice; None otherwise."""
        if self.active_mode is None or not self.engines[self.active_mode].split_allowed():
            return None
        same = [sid for sid, st in sorted(self.slices.items()) if st.in_use and st.mode == self.active_mode]
        if len(same) < 2:
            return None
        txs = [sid for sid in same if self.slices[sid].tx]
        if len(txs) != 1:
            return None if self.split_slice is None else (self.active_slice, self.split_slice)
        up = txs[0]
        down = next(sid for sid in same if sid != up)
        return down, up

    def _split_check(self) -> None:
        pair = self._split_pair()
        if pair is None:
            if self.split_slice is not None:
                self._leave_split("only one slice runs the mode now")
            return
        down, up = pair
        if (down, up) == (self.active_slice, self.split_slice):
            return
        asyncio.ensure_future(self._enter_split(down, up))

    async def _enter_split(self, down: int, up: int) -> None:
        eng = self.engines[self.active_mode]
        old_up = self.split_slice
        if old_up is not None and old_up != up:
            await self._restore_split_slice()
        if down != self.active_slice:
            # the downlink takes FlexDV's receive setup (filter, RIT, AGC)
            await self._restore_xit()
            await self._restore_rit()
            await self._restore_agc()
            self.active_slice = down
            await self._mode_setup(down, eng)
        self.split_slice = up
        s = self.slices.get(up)
        if self._split_saved is None and s is not None:
            self._split_saved = {"sid": up, "xit_on": s.xit_on, "xit_freq": s.xit_freq,
                                 "lo": s.filter_lo, "hi": s.filter_hi}
        xit = eng.xit_hz()
        if xit:
            await self.api.command(f"slice set {up} xit_on=1 xit_freq={xit}")
        # a narrow receive filter on the uplink slice tells its audio apart from the
        # downlink's: the radio interleaves both slices' audio on one stream
        await self.api.command(f"filt {up} {SPLIT_UPLINK_FILTER[0]} {SPLIT_UPLINK_FILTER[1]}")
        self._demux_reset()
        eng.full_duplex = True
        L = lambda i: chr(ord("A") + i) if 0 <= i < 26 else str(i)
        log.info("split: %s receives on slice %s (downlink, %.6f MHz) and transmits on slice %s "
                 "(uplink, %.6f MHz), full duplex", eng.short, L(down), self.slices[down].rf_mhz, L(up),
                 self.slices[up].rf_mhz if up in self.slices else 0.0)

    async def _restore_split_slice(self) -> None:
        sv, self._split_saved = self._split_saved, None
        if sv is None:
            return
        sid = sv["sid"]
        if sid in self.slices and self.slices[sid].in_use:
            await self.api.command(f"slice set {sid} xit_on={sv['xit_on']} xit_freq={sv['xit_freq']}")
            if sv["lo"] and sv["hi"]:
                await self.api.command(f"filt {sid} {sv['lo']} {sv['hi']}")

    def _leave_split(self, why: str) -> None:
        if self.split_slice is None:
            return
        log.info("split ended (%s): back to one slice", why)
        self.split_slice = None
        if self.active_mode:
            self.engines[self.active_mode].full_duplex = False
        asyncio.ensure_future(self._restore_split_slice())

    def _demux_reset(self) -> None:
        from collections import deque
        self._dmx_times: deque = deque(maxlen=2000)
        self._dmx_par = [1.0, 1.0]                    # energy >4 kHz / <4 kHz, per sequence-number parity
        self._dmx_cnt = [0, 0]
        self._dmx_down_par = 1
        self._dmx_dual = False
        self._dmx_down = 0                            # (for the status page) 1 = downlink found by content
        self._dmx_dropped = 0
        self._dmx_warned = 0.0
        self._dmx_head = None                         # (seq, first samples) of the last uplink-parity packet
        self._dmx_quiet = 1.0                         # EMA: downlink packets' head level / body level (1 = not split)
        self._dmx_spliced = 0

    def _demux(self, pkt, samples, now: float | None = None) -> bool:
        """True if this receive packet is the downlink slice's.

        With two slices in the mode the radio may send both slices' audio on the one
        stream id (K5WH's raw capture: twice the packet rate), or only one (his SO-131
        test: the normal rate).  v0.11.0 paired packets by timestamp, but the radio
        also sends single-stream packets back to back, so it dropped real downlink
        audio (4-7 packet holes; D-STAR lost sync).  Now: at the normal packet rate every
        packet is the downlink; at double rate each packet is judged by its own sound
        (the downlink's wide filter gives far more high-frequency noise than the
        uplink's 100-2800 Hz)."""
        now = time.monotonic() if now is None else now
        t = self._dmx_times
        t.append(now)
        while t and now - t[0] > 3.0:
            t.popleft()
        # 3 s: one slice ~562 packets, two ~1125.  The network delivers packets in bunches,
        # so a short window (v0.11.2: 0.5 s) kept calling one slice "two" and dropped half.
        n3 = len(t) if now - t[0] > 2.5 else 0
        dual = n3 > 4.8 * PACKETS_PER_S if not self._dmx_dual else n3 > 3.9 * PACKETS_PER_S
        if dual != self._dmx_dual:
            self._dmx_dual = dual
            log.info("satellite split: the radio is sending %s", "both slices' audio (one packet each per block); "
                     "picking the downlink by its wide filter" if dual else "one slice's audio: all of it is the downlink")
        par = int(getattr(pkt, "seq", 0)) & 1
        if len(samples) >= 128:
            spec = np.abs(np.fft.rfft(samples[:128] * _HANN128)) ** 2
            hf = float(spec[_HI_BINS].sum() / (spec[_LO_BINS].sum() + 1e-12))
            self._dmx_par[par] = 0.95 * self._dmx_par[par] + 0.05 * min(hf, 20.0)
            self._dmx_cnt[par] += 1
        if not dual:
            return True
        # Both slices share one packet counter and alternate, so the parity of the VITA
        # sequence number says which slice a packet is (K5WH's capture: downlink odd 558/558,
        # uplink even 558/558).  Which parity is the downlink is decided from many packets:
        # energy above 4 kHz / below it, 300-3000 Hz slice 0.08, wide slice 1.47, a D-STAR
        # downlink 5.3.
        a, b = self._dmx_par[self._dmx_down_par], self._dmx_par[1 - self._dmx_down_par]
        if min(self._dmx_cnt) > 40 and b > 2.0 * a:
            self._dmx_down_par = 1 - self._dmx_down_par
            log.info("satellite split: downlink audio is in the %s-numbered packets",
                     "odd" if self._dmx_down_par else "even")
        hi, lo = max(self._dmx_par), min(self._dmx_par)
        if min(self._dmx_cnt) > 200 and hi < 3.0 * lo and now - self._dmx_warned > 30:
            self._dmx_warned = now
            log.warning("satellite split: can't tell the two slices' audio apart; check that the downlink "
                        "slice's filter is wide (200..10000 Hz) and the uplink's narrow (%d..%d Hz)",
                        *SPLIT_UPLINK_FILTER)
        down = par == self._dmx_down_par
        if not down:
            self._dmx_dropped += 1
            self._dmx_head = (int(getattr(pkt, "seq", 0)) & 15, samples[:SPLIT_HEAD].copy())
        self._dmx_down = 1
        return down

    def _splice(self, pkt, samples: np.ndarray) -> np.ndarray:
        """Put back the start of a downlink block that the radio sent in the other packet.

        In split mode the radio's 128-sample downlink block is cut at sample 16: samples
        0-15 come at the head of the preceding (other-parity) packet and the downlink
        packet's own first 16 are near silence (K5WH's SO-131 captures, all three).
        Dropping the other packet left a 16-sample hole in every block - a click every
        5.3 ms - and D-STAR never found a sync (126 of ~150 voice frames decode with the
        head put back, none without).  Only done while the downlink packets really do
        start quiet, so a firmware that doesn't split the block is left alone."""
        if not self._dmx_dual or len(samples) <= 2 * SPLIT_HEAD:
            return samples
        head = float(np.sqrt(np.mean(samples[:SPLIT_HEAD] ** 2)))
        body = float(np.sqrt(np.mean(samples[SPLIT_HEAD:] ** 2))) + 1e-9
        self._dmx_quiet = 0.95 * self._dmx_quiet + 0.05 * min(head / body, 1.0)
        prev, self._dmx_head = self._dmx_head, None
        seq = int(getattr(pkt, "seq", 0)) & 15
        if prev is None or prev[0] != (seq - 1) & 15 or self._dmx_quiet > 0.2:
            return samples
        out = samples.copy()
        out[:SPLIT_HEAD] = prev[1]
        self._dmx_spliced += 1
        return out

    def _set_active(self, sid: int | None, mode: str | None) -> None:
        if self.split_slice is not None and (mode is None or mode != self.active_mode):
            self._leave_split("mode changed")
        if self.active_mode and self.active_mode != mode:
            self.engines[self.active_mode].deactivate()
            asyncio.ensure_future(self._stop_daxiq())
            asyncio.ensure_future(self._restore_rfpower())
            asyncio.ensure_future(self._restore_txfilter())
            asyncio.ensure_future(self._restore_xit())
            asyncio.ensure_future(self._restore_rit())
            asyncio.ensure_future(self._restore_agc())
            asyncio.ensure_future(self._restore_offset())
            if self._dup is not None:
                asyncio.ensure_future(self._dup_unkey())
        self.active_slice, self.active_mode = sid, mode
        if mode:
            eng = self.engines[mode]
            eng.activate()
            log.info("slice %s now %s (%s operation)", sid, mode, "network" if eng.network_mode else "RF")
            asyncio.ensure_future(self._mode_setup(sid, eng))
            asyncio.ensure_future(self.apply_operation())
            if self.ctx.net:
                self.ctx.net.mode_selected(mode, eng)
        elif self.ctx.net and hasattr(self.ctx.net, "deselect"):
            self.ctx.net.deselect()                  # the slice left FlexDV's modes

    def _channel_mhz(self, sid: int) -> float:
        s = self.slices.get(sid)
        eng = self.engines.get(self.active_mode) if self.active_mode else None
        off = eng.channel_offset_hz() if eng is not None and hasattr(eng, "channel_offset_hz") else 0.0
        return (s.rf_mhz if s else 0.0) + off / 1e6

    async def _mode_setup(self, sid: int, eng) -> None:
        """One command at a time: v0.3.3 sent filter, TX filter and DAX IQ together
        on mode select and the radio answered none of them within 5 s."""
        fm = getattr(eng, "fm", None)
        if fm is not None:
            try:
                fc = float(self.ctx.config.get(eng.config_key, "rf", "offset_hz", default=fm.fc) or fm.fc)
            except (TypeError, ValueError):
                fc = fm.fc
            if 2000 <= fc <= 8000 and fc != fm.fc:
                log.info("%s signal tone moved from %.0f to %.0f Hz", eng.short, fm.fc, fc)
                fm.fc = fc
        await self._set_slice_filter(sid, eng)
        await self._open_txfilter(eng)
        await self._set_xit(sid, eng)
        if not eng.wants_daxiq() or self._daxiq_disabled:
            await self._set_rit(sid, eng)       # waveform-stream receive needs the same offset
        await self._set_agc(sid)
        await self.set_repeater_offset(sid, eng)
        if self.active_mode == eng.short:
            self._daxiq_check()

    async def _set_xit(self, sid: int, eng) -> None:
        """The radio transmits only one side of the waveform signal, so it's generated
        at +5 kHz; XIT -5 kHz moves it back onto the dial frequency."""
        xit = eng.xit_hz()
        if not xit:
            return
        s = self.slices.get(sid)
        if self._saved_xit is None and s is not None:
            self._saved_xit = (sid, s.xit_on, s.xit_freq)
        code, msg = await self.api.command(f"slice set {sid} xit_on=1 xit_freq={xit}")
        if code:
            log.warning("XIT %d Hz refused (%08x %s): the signal will be %d Hz above the dial",
                        xit, code, msg, -xit)
        else:
            log.info("XIT set to %d Hz on slice %d so the dial shows the %s channel", xit, sid, eng.short)

    async def _set_rit(self, sid: int, eng) -> None:
        rit = eng.rit_hz()
        if not rit:
            return
        s = self.slices.get(sid)
        if self._saved_rit is None and s is not None:
            self._saved_rit = (sid, s.rit_on, s.rit_freq)
        code, msg = await self.api.command(f"slice set {sid} rit_on=1 rit_freq={rit}")
        if code:
            log.warning("RIT %d Hz refused (%08x %s): tune %d Hz below the channel to receive", rit, code, msg, -rit)
        else:
            log.info("RIT set to %d Hz on slice %d so receive matches the dial", rit, sid)

    async def _set_agc(self, sid: int) -> None:
        """The slice AGC pumps up the near-silence FlexDV sends between words, which
        brings back the vocoder's background swish. Slow AGC at threshold 0 stops
        that (found on the FLEX-8000); the operator's settings come back on exit."""
        cfg = self.ctx.config
        if not cfg.get("radio", "set_agc", default=True):
            return
        mode = str(cfg.get("radio", "agc_mode", default="slow"))
        thr = int(cfg.get("radio", "agc_threshold", default=0))
        s = self.slices.get(sid)
        if self._saved_agc is None and s is not None and s.agc_mode:
            self._saved_agc = (sid, s.agc_mode, s.agc_threshold)
        code, msg = await self.api.command(f"slice set {sid} agc_mode={mode} agc_threshold={thr}")
        if code:
            log.warning("AGC %s/%d refused (%08x %s): set AGC to slow and the AGC slider to 0 in SmartSDR "
                        "to stop background swish in pauses", mode, thr, code, msg)
        else:
            log.info("AGC on slice %d set to %s, threshold %d", sid, mode, thr)

    async def set_repeater_offset(self, sid: int | None = None, eng=None, reset_hold: bool = False) -> None:
        """Called on mode select and Save: the access setting (simplex / duplex / split)
        may have changed.  Duplex needs nothing until PTT (see _dup_key)."""
        await self._restore_offset()                 # v0.9-v0.11 used SmartSDR's FM-only offset
        if sid is None:
            sid = self.active_slice
            eng = self.engines.get(self.active_mode) if self.active_mode else None
        if eng is None or sid is None:
            return
        khz = float(eng.repeater_offset_khz())
        s = self.slices.get(sid)
        if not khz and not eng.network_mode and eng.access() == "duplex":
            # K5WH (P25): Duplex chosen with the offset left at 0 kHz looked "stuck on simplex"
            self.dup_error = (f"{eng.name} is set to Duplex but its repeater offset is 0 kHz: transmit stays on "
                              f"the receive frequency (set the offset on the {eng.name} tab)")
            log.warning("%s", self.dup_error)
        elif self.dup_error.startswith(f"{eng.name} is set to Duplex"):
            self.dup_error = ""
        if khz and s is not None and s.rf_mhz:
            log.info("%s duplex: receive %.6f MHz, transmit %.6f MHz (%+.0f kHz) on the same slice",
                     eng.short, s.rf_mhz, s.rf_mhz + khz / 1000.0, khz)
        self._split_check()

    def _duplex_info(self, s) -> dict | None:
        eng = self.engines.get(self.active_mode) if self.active_mode else None
        khz = float(eng.repeater_offset_khz()) if eng is not None and self.split_slice is None else 0.0
        if not khz or s is None or not s.rf_mhz:
            return None
        rx = self._dup["rx"] if self._dup else s.rf_mhz
        return {"rx_mhz": rx, "tx_mhz": round(rx + khz / 1000.0, 6), "offset_khz": khz,
                "on_input": bool(self._dup and self._dup.get("ready"))}

    # ---- duplex (repeater) on one slice ------------------------------------------
    # SmartSDR's repeater offset moves only its FM modes; on a FlexDV slice the OPT offset
    # leaves the transmitter on the output (K5WH, 444.450 +5 MHz), and XIT can't reach
    # MHz.  On a DIGU waveform slice there is no RF until FlexDV sends transmit audio, so
    # at PTT the slice is tuned to the input, transmit audio is held back until the radio
    # has taken the frequency, and after unkey it's tuned back to the output.
    async def _dup_key(self) -> None:
        d = self._dup
        if d is None:
            return
        code, msg = await self.api.command(f"slice tune {d['sid']} {d['tx']:.6f}")
        if self._dup is not d:
            return
        if code:
            log.warning("duplex: the radio would not tune slice %s to the input %.6f MHz (%08x %s); "
                        "not transmitting", _letter(d["sid"]), d["tx"], code, msg)
            self.dup_error = f"the radio refused the input frequency {d['tx']:.4f} MHz ({msg or hex(code)})"
            d["failed"] = True
            await self._abort_tx("duplex retune refused")
            return
        await asyncio.sleep(0.03)
        if self._dup is d:
            d["ready"] = True
            self.dup_error = ""
            log.info("duplex: transmitting on %.6f MHz (slice %s, back to %.6f MHz after unkey)",
                     d["tx"], _letter(d["sid"]), d["rx"])

    async def _dup_unkey(self) -> None:
        d, self._dup = self._dup, None
        if d is None or d.get("failed"):
            return
        s = self.slices.get(d["sid"])
        if s is None or not s.in_use:
            return
        code, msg = await self.api.command(f"slice tune {d['sid']} {d['rx']:.6f}")
        if code:
            log.warning("duplex: could not tune slice %s back to %.6f MHz (%08x %s)",
                        _letter(d["sid"]), d["rx"], code, msg)

    async def _rekey_when_up(self, eng, woke: float, wait_s: float = 6.0) -> None:
        """One press does it, as on a DMR radio: after the wake-up FlexDV unkeyed to listen
        (one slice can't hear while keyed); when the repeater's downlink is heard it keys
        the radio again and the press carries on as voice on the repeater's timing."""
        released = False
        while time.monotonic() - woke < wait_s + 1.0:
            await asyncio.sleep(0.05)
            if not self.transmitting:
                released = True
            elif released:
                return                                # the operator keyed again meanwhile
            # (K5WH v0.18.1: the radio often took over 0.5 s to unkey after the wake-up, which
            # was taken for the operator keying again, so FlexDV never keyed for voice and the
            # repeater's 3 s after a wake-up ran out before a hand on the PTT could catch it)
            if self.active_mode is None or self.engines.get(self.active_mode) is not eng:
                return
            up = eng.repeater_heard_since(woke)
            if up and not self.transmitting:
                log.info("%s: repeater is up; keying again for voice", eng.short)
                eng.status.detail = "Repeater is up: transmitting (talk now)"
                self._rekey_handle = True
                code, msg = await self.api.command("xmit 1")
                await asyncio.sleep(0.5)
                self._rekey_handle = False
                if code:
                    log.warning("%s: the radio would not key again (%08x %s): press MOX now to talk",
                                eng.short, code, msg)
                    eng.status.detail = "Repeater is up: key now"
                return
        log.warning("%s: no downlink from the repeater within %.0f s of the wake-up; it may not have "
                    "come up (check its log for 'Downlink Activate')", eng.short, wait_s)
        eng.status.detail = "Repeater did not answer the wake-up"

    def _report_txrate(self, short: str) -> None:
        """How fast the radio really takes transmit audio.  Packets arrive in bursts, so take
        the earliest-arriving packets (lowest arrival - samples/24000) at each end of the over.
        K5WH: an MMDVM repeater loses Fusion after one frame and DMR within seconds, while
        M17 and D-STAR hold - the signature of a transmit sample rate off by several 100 ppm."""
        self._report_tx_jitter(short)
        rx = self._clock(getattr(self, "_rx_before", []))
        tx = self._clock(self._txrate["pts"])
        if tx is None:
            return
        rate, span = tx
        log.info("%s transmit audio clock: %.1f samples/s over %.1f s (%+.0f ppm from 24000)%s; "
                 "an MMDVM repeater holds Fusion only within about +-400 ppm, DMR +-700, M17 +-1000",
                 short, rate, span, (rate / 24000.0 - 1) * 1e6,
                 "" if rx is None else f"; receive clock before key-up {rx[0]:.1f} ({(rx[0] / 24000.0 - 1) * 1e6:+.0f} ppm)")

    def _report_tx_jitter(self, short: str) -> None:
        """How late, at worst, the radio's microphone packets were answered, against a steady
        24 kHz clock.  FlexDV answers each one with transmit audio; the radio holds only the
        head start (radio.tx_lead_ms) in hand, so a delay longer than that leaves a gap on the
        air - which an MMDVM repeater reports as 'transmission lost' and then 'late entry'
        (K5WH, Fusion: BER 0.1-0.8% yet the over broke up).  Late here = the radio sent late or
        the network delayed it, or FlexDV was busy; either way the head start has to cover it."""
        pts = list(self._txrate["pts"])
        if len(pts) < 50:
            return
        t = np.array([a for a, _ in pts])
        n = np.array([b for _, b in pts], dtype=float)
        late = t - n / 24000.0
        late = (late - np.min(late)) * 1000.0
        try:
            lead = float(self.ctx.config.get("radio", "tx_lead_ms", default=0) or 0)
        except (TypeError, ValueError):
            lead = 0.0
        over = int(np.sum((late[1:] > lead) & (late[:-1] <= lead))) if lead else 0
        worst = float(np.max(late))
        msg = (f"{short} transmit timing: microphone packets answered up to {worst:.0f} ms late against a "
               f"steady clock (transmit head start {lead:.0f} ms)")
        if lead and over:
            log.warning("%s; %d time(s) longer than the head start: the radio probably ran out of "
                        "transmit audio there (a repeater loses the signal); raise Transmit head start "
                        "on the Radio tab", msg, over)
        else:
            log.info("%s", msg)

    @staticmethod
    def _clock(pts):
        pts = list(pts)
        if len(pts) < 400:
            return None
        t = np.array([a for a, _ in pts])
        n = np.array([b for _, b in pts], dtype=float)
        span = t[-1] - t[0]
        if span < 4:
            return None
        head, tail = t - t[0] < 1.5, t > t[-1] - 1.5
        lag = t - n / 24000.0
        i0 = np.flatnonzero(head)[np.argmin(lag[head])]
        i1 = np.flatnonzero(tail)[np.argmin(lag[tail])]
        return (n[i1] - n[i0]) / (t[i1] - t[i0]), t[i1] - t[i0]

    async def _abort_tx(self, why: str) -> None:
        eng = self.engines.get(self.active_mode) if self.active_mode else None
        log.warning("ending transmit: %s", why)
        if eng is not None and eng.transmitting:
            eng.end_tx()
        await self.api.command("xmit 0")

    async def _restore_offset(self) -> None:
        if self._saved_offset is not None:
            sid, d, mhz = self._saved_offset
            self._saved_offset = None
            await self.api.command(f"slice set {sid} repeater_offset_dir={d.lower()} fm_repeater_offset_freq={mhz}")
            log.info("repeater offset on slice %d restored (%s %s MHz)", sid, d, mhz)

    async def _restore_agc(self) -> None:
        if self._saved_agc is not None:
            sid, mode, thr = self._saved_agc
            self._saved_agc = None
            cmd = f"slice set {sid} agc_mode={mode}" + (f" agc_threshold={thr}" if thr != "" else "")
            await self.api.command(cmd)
            log.info("AGC on slice %d restored (%s, threshold %s)", sid, mode, thr)

    async def _restore_rit(self) -> None:
        if self._saved_rit is not None:
            sid, on, freq = self._saved_rit
            self._saved_rit = None
            await self.api.command(f"slice set {sid} rit_on={on} rit_freq={freq}")
            log.info("RIT on slice %d restored (on=%s, %s Hz)", sid, on, freq)

    async def _restore_xit(self) -> None:
        if self._saved_xit is not None:
            sid, on, freq = self._saved_xit
            self._saved_xit = None
            await self.api.command(f"slice set {sid} xit_on={on} xit_freq={freq}")
            log.info("XIT on slice %d restored (on=%s, %s Hz)", sid, on, freq)

    # ---- DAX IQ receive --------------------------------------------------
    def _daxiq_check(self) -> None:
        """Open/close/retune DAX IQ to follow the active slice and its panadapter."""
        eng = self.engines.get(self.active_mode) if self.active_mode else None
        want = eng is not None and eng.wants_daxiq()
        ch = int(self.ctx.config.get("radio", "daxiq_channel", default=4))
        s = self.slices.get(self.active_slice) if self.active_slice is not None else None
        pan = self.pans.get(s.pan) if s and s.pan else None
        assigned = bool(pan and pan.get("daxiq") == ch)
        if want and assigned and self.daxiq is None and not self._daxiq_starting and not self._daxiq_disabled:
            self._daxiq_starting = True
            asyncio.ensure_future(self._start_daxiq(eng))
        elif self.daxiq is not None and (not want or not assigned):
            asyncio.ensure_future(self._stop_daxiq())
        if want and not self._daxiq_disabled:
            if not assigned:
                self.daxiq_note = (f"In SmartSDR, set DAX IQ channel {ch} on the panadapter that shows "
                                   f"slice {self.active_slice}.")
            elif pan and "center" in pan and s:
                off = (self._channel_mhz(self.active_slice) - pan["center"]) * 1e6
                eng.iq_demod.offset_hz = off
                rate = self.daxiq.rate if self.daxiq else 48000
                self.daxiq_note = ("" if abs(off) < 0.42 * rate else
                                   f"The digital channel is {off / 1000:+.1f} kHz from the panadapter centre, "
                                   f"outside the {rate // 1000} kS/s DAX IQ window. Centre the panadapter "
                                   f"on the slice, or raise the DAX IQ rate.")
        elif not self._daxiq_disabled:
            self.daxiq_note = ""

    async def _start_daxiq(self, eng) -> None:
        from .flex.daxiq import DaxIqReceiver
        cfg = self.ctx.config
        try:
            rx = DaxIqReceiver(self.api, channel=int(cfg.get("radio", "daxiq_channel", default=4)),
                               on_payload=eng.feed_iq)
            ok = await rx.start(self.udp_port, int(cfg.get("radio", "daxiq_rate", default=48)) * 1000)
            if ok and self.active_mode == eng.short:
                self.daxiq = rx
                eng.external_rx = True
                self._daxiq_check()            # set the channel offset
            else:
                log.warning("DAX IQ receive not available (%s); using the waveform receive stream", rx.state)
                self.daxiq_note = f"DAX IQ: {rx.state}"
                await rx.stop()
                if self.active_slice is not None and self.active_mode == eng.short:
                    await self._set_rit(self.active_slice, eng)
        finally:
            self._daxiq_starting = False

    async def _stop_daxiq(self) -> None:
        rx, self.daxiq = self.daxiq, None
        for e in self.engines.values():
            e.external_rx = False
        if rx is not None:
            await rx.stop()
            log.info("DAX IQ receive stopped")

    def _txfilter_to_restore(self) -> tuple:
        """What the transmit filter goes back to when you leave the FlexDV modes.
        K5WH: it stayed at 100..10000 Hz on HF - FlexDV had been restarted while a FlexDV
        mode was selected, then took its own wide setting for 'what it was'.  So the
        value is kept across restarts, FlexDV's own wide filter is never taken as yours,
        and the Radio tab can name the HF filter outright."""
        r = self.ctx.config.get("radio", default={}) or {}
        fixed = (str(r.get("txfilter_restore_lo", 100)), str(r.get("txfilter_restore_hi", 2900)))
        if str(r.get("txfilter_restore", "previous")) == "fixed":
            return fixed
        held = str(r.get("held_txfilter", "") or "")
        if "," in held:
            lo, hi = held.split(",", 1)
            return (lo.strip(), hi.strip())
        cur = self._radio_txfilter
        if self._is_our_txfilter(cur):
            return fixed
        return cur

    def _is_our_txfilter(self, lh) -> bool:
        try:
            lo, hi = int(float(lh[0])), int(float(lh[1]))
        except (TypeError, ValueError, IndexError):
            return False
        return any((lo, hi) == tuple(e.tx_filter) for e in self.engines.values())

    async def restore_held_txfilter(self) -> None:
        """At start-up: a transmit filter FlexDV opened before a restart goes back."""
        held = str(self.ctx.config.get("radio", "held_txfilter", default="") or "")
        if held and self.active_mode is None and self.api is not None:
            self._saved_txfilter = self._txfilter_to_restore()
            await self._restore_txfilter()

    async def _open_txfilter(self, eng) -> None:
        """The radio's transmit filter is global (default ~3 kHz SSB) and limits
        waveform TX; the waveform's own tx_filter has no effect.  Open it for the
        digital mode and put the operator's setting back afterwards."""
        lo, hi = eng.tx_filter
        if self._saved_txfilter is None:
            self._saved_txfilter = self._txfilter_to_restore()
            if not self.ctx.config.get("radio", "held_txfilter", default=""):
                self.ctx.config.update({"radio": {"held_txfilter": ",".join(self._saved_txfilter)}})
        code, msg = await self.api.command(f"transmit set filter_low={lo} filter_high={hi}")
        if code:
            log.warning("transmit filter %d..%d refused: %08x %s", lo, hi, code, msg)
        else:
            log.info("transmit filter opened to %d..%d Hz for %s (was %s..%s)", lo, hi, eng.short,
                     *self._saved_txfilter)

    async def _restore_txfilter(self) -> None:
        if self._saved_txfilter is not None:
            lo, hi = self._saved_txfilter
            if str(self.ctx.config.get("radio", "txfilter_restore", default="previous")) == "fixed":
                lo, hi = self._txfilter_to_restore()
            self._saved_txfilter = None
            await self.api.command(f"transmit set filter_low={lo} filter_high={hi}")
            log.info("transmit filter restored to %s..%s Hz", lo, hi)
            if self.ctx.config.get("radio", "held_txfilter", default=""):
                self.ctx.config.update({"radio": {"held_txfilter": ""}})

    async def _set_slice_filter(self, sid: int, eng) -> None:
        """Open the slice filter for the mode, as freedv-flex does on every mode change."""
        lo, hi = eng.rx_filter
        code, msg = await self.api.command(f"filt {sid} {lo} {hi}")
        if code:
            log.warning("slice %d filter %d..%d refused: %08x %s", sid, lo, hi, code, msg)
        else:
            log.info("slice %d filter set to %d..%d Hz for %s", sid, lo, hi, eng.short)
            self._filter_accepted(sid, lo, hi)

    def _on_interlock(self, kv: dict) -> None:
        state = kv.get("state")
        if state:
            log.info("interlock %s (source=%s, tx_client=%s)", state, kv.get("source", "-"),
                     kv.get("tx_client_handle", "-"))
            self._interlock = state
        if self.active_mode is None or self.active_slice is None:
            return
        eng = self.engines[self.active_mode]
        # Ending transmit is never filtered: whatever the client handle, an
        # unkey or READY from the radio always stops our transmit audio.
        if state == "UNKEY_REQUESTED":
            if eng.transmitting:
                eng.end_tx()
                if self._lead_sent and eng.modulator is not None and not eng.network_mode:
                    # the radio still holds the head start when it unkeys and drops it: pad the
                    # over by that much carrier, so what is dropped isn't the end pattern
                    # (K5WH's MMDVM logged 'transmission lost' instead of an end of transmission)
                    eng.modulator.write(np.zeros(self._lead_sent + 480, dtype=np.float32))
            return
        if state == "READY":
            if self.transmitting:
                log.info("%s back to receive", eng.short)
                self._report_txrate(eng.short)
            self.transmitting = False
            if self._dup is not None:
                asyncio.ensure_future(self._dup_unkey())
            eng.rx_resumed()
            return
        handle = kv.get("tx_client_handle")
        slice_ = self.slices.get(self.split_slice if self.split_slice is not None else self.active_slice)
        if handle is not None and self._rekey_handle and slice_ is not None and \
                int(handle, 16) == (self.api.handle or -1):
            handle = f"{slice_.client_handle:08x}"   # FlexDV's own re-key after a DMR wake-up
        if state == "PTT_REQUESTED" and (handle is None or slice_ is None or not slice_.tx
                                         or int(handle, 16) != slice_.client_handle):
            log.warning("PTT ignored: transmit slice is not FlexDV's slice %s (tx=%s, keyed by client %s, "
                        "slice owned by %08x)", self.split_slice if self.split_slice is not None else self.active_slice,
                        slice_.tx if slice_ else "?", handle,
                        slice_.client_handle if slice_ else 0)
            return
        if handle is None or slice_ is None or int(handle, 16) != slice_.client_handle or not slice_.tx:
            return
        if state == "PTT_REQUESTED" and kv.get("source") != "TUNE":
            self.transmitting = True
            self._tx_started = time.monotonic()
            self._tx_sent = 0
            self._tx_done_logged = False
            self._warned_nomic = False
            try:
                lead_ms = float(self.ctx.config.get("radio", "tx_lead_ms", default=0) or 0)
            except (TypeError, ValueError):
                lead_ms = 0.0
            self._lead_left = max(0, min(40, int(round(lead_ms * 24000 / 1000 / 128))))
            self._lead_sent = 0
            self._txrate = {"n": 0, "pts": []}
            self._rx_before = list(self._rxrate["pts"])
            self._rxrate = {"n": 0, "pts": collections.deque()}
            khz = float(eng.repeater_offset_khz()) if self.split_slice is None else 0.0
            s = self.slices.get(self.active_slice)
            if khz and s is not None and s.rf_mhz and self._dup is None:
                self._dup = {"sid": self.active_slice, "rx": s.rf_mhz, "tx": round(s.rf_mhz + khz / 1000.0, 6),
                             "ready": False, "t": time.monotonic()}
                asyncio.ensure_future(self._dup_key())
            eng.start_tx()

    def _filter_accepted(self, sid: int, lo: int, hi: int) -> None:
        """K5WH v0.18.11: the radio took FlexDV's filt command but sent no filter status back,
        so FlexDV kept the old 300..3000 Hz it had stored and its own 3 s check 'put it back'
        four times a minute - blaming 'another program' (and then 'the radio itself': the
        handle of whatever status came last).  An accepted command is the new filter."""
        st = self.slices.get(sid)
        if st is not None:
            st.rep_lo, st.rep_hi, st.rep_by = str(lo), str(hi), getattr(self.api, "handle", None)

    def _filter_sweep(self) -> None:
        """Every few seconds: is the filter on FlexDV's slices still what the mode needs?"""
        for sid in (self.active_slice, self.split_slice):
            st = self.slices.get(sid) if sid is not None else None
            if st is not None and st.rep_lo != "" and st.rep_hi != "":
                self._filter_check(sid, (st.rep_lo, st.rep_hi), None)

    async def _tx_watchdog(self) -> None:
        """Never leave the radio stuck in transmit (and drop a silent DAX IQ stream)."""
        n = 0
        while True:
            await asyncio.sleep(0.5)
            n += 1
            if n % 6 == 0 and not self.transmitting:
                self._filter_sweep()
            rx = self.daxiq
            if rx is not None and rx.packets == 0 and rx.started_at and time.monotonic() - rx.started_at > 8:
                log.warning("DAX IQ stream 0x%08X sent no packets in 8 s; closing it and using the waveform "
                            "receive stream. (DAX IQ will not be retried until FlexDV restarts.)",
                            rx.stream_id or 0)
                self._daxiq_disabled = True
                self.daxiq_note = "The radio created the DAX IQ stream but sent no data to FlexDV."
                await self._stop_daxiq()
                if self.active_slice is not None and self.active_mode:
                    await self._set_rit(self.active_slice, self.engines[self.active_mode])
            if not self.transmitting or self.active_mode is None:
                continue
            eng = self.engines[self.active_mode]
            now = time.monotonic()
            if self._tx_sent == 0 and now - self._tx_started > 1.0 and not getattr(self, "_warned_nomic", False):
                self._warned_nomic = True
                log.warning("transmitting for 1 s but the radio has sent no mic audio on the %s TX stream "
                            "(mic packets seen this TX: %d)", eng.short, eng.diag["tx_packets"])
            d = self._dup
            if d is not None and not d["ready"] and not d.get("failed") and now - d["t"] > 2.0:
                d["failed"] = True
                self.dup_error = "the radio did not confirm the input frequency within 2 s"
                await self._abort_tx("duplex: " + self.dup_error)
                continue
            stuck_tail = eng.tx_finished() and self._interlock not in ("READY",) and \
                (now - getattr(eng, "_tx_end_time", now)) > 3.0
            too_long = (now - self._tx_started) > TX_TIMEOUT_S
            if stuck_tail or too_long:
                log.warning("radio still in transmit (%s) %s; sending xmit 0",
                            self._interlock, "3 s after our tail" if stuck_tail else f"after {TX_TIMEOUT_S} s")
                eng.end_tx()
                await self.api.command("xmit 0")
                self.transmitting = False
                await self._dup_unkey()
                eng.rx_resumed()

    # ---- network-only operation keeps the transmitter quiet ----------
    async def apply_operation(self) -> None:
        """Network operation holds the transmitter at 0 W; RF operation gives the power back.
        Called on mode select and after every Save (v0.8/0.9 only restored on a slice mode
        change, and lost the saved power across a restart: the Flex stayed at 0 W)."""
        eng = self.engines.get(self.active_mode) if self.active_mode else None
        if eng is not None and eng.network_mode:
            await self._hold_rfpower()
        else:
            await self._restore_rfpower()

    async def _hold_rfpower(self) -> None:
        if self._saved_rfpower is None:
            held = str(self.ctx.config.get("radio", "held_rfpower", default="") or "")
            # after a restart the radio reports the 0 W we set; the real setting was saved
            self._saved_rfpower = held or self._last_rfpower
            if self._saved_rfpower and self._saved_rfpower not in ("0", "0.0") and not held:
                self.ctx.config.update({"radio": {"held_rfpower": self._saved_rfpower}})
            await self.api.command("transmit set rfpower=0")
            log.info("network operation: RF power held at 0 W (was %s)", self._saved_rfpower or "?")

    async def _restore_rfpower(self) -> None:
        val = self._saved_rfpower
        held = str(self.ctx.config.get("radio", "held_rfpower", default="") or "")
        if val is None and not held:
            return
        val = held or val
        self._saved_rfpower = None
        if val and val not in ("0", "0.0"):
            await self.api.command(f"transmit set rfpower={val}")
            log.info("RF power restored to %s", val)
        else:
            log.warning("RF power was 0 before FlexDV held it; set the power in SmartSDR")
        if held:
            self.ctx.config.update({"radio": {"held_rfpower": ""}})

    def conflicts(self) -> list[dict]:
        """Slices in another waveform's mode (e.g. the radio's own FreeDV, FDVU/FDVL).
        K5WH: a FreeDV slice running left the D-STAR slice with nothing but noise in
        both directions; the radio runs one waveform slice at a time."""
        return [{"slice": sid, "letter": chr(ord("A") + sid) if 0 <= sid < 26 else str(sid), "mode": st.mode}
                for sid, st in sorted(self.slices.items())
                if st.in_use and st.mode and st.mode not in RADIO_MODES and st.mode not in self.regs]

    def _check_conflicts(self) -> None:
        now = tuple((c["slice"], c["mode"]) for c in self.conflicts())
        if now == getattr(self, "_conflicts_seen", ()):
            return
        self._conflicts_seen = now
        for c in self.conflicts():
            log.warning("slice %s is in %s, another waveform. The radio runs one waveform slice at a time: "
                        "FlexDV's slice will hear only noise and its transmissions won't be decoded. Set slice %s "
                        "to USB (or any normal mode) while using FlexDV.", c["letter"], c["mode"], c["letter"])
        if not now:
            log.info("no other waveform slices: FlexDV has the radio's waveform path to itself")

    def describe(self) -> dict:
        s = self.slices.get(self.active_slice) if self.active_slice is not None else None
        return {"radio": self.radio_ip, "api_version": self.api.version,
                "connected": self.api.connected.is_set(),
                "registered": list(self.regs), "active_slice": self.active_slice,
                "active_mode": self.active_mode, "transmitting": self.transmitting,
                "frequency_mhz": s.rf_mhz if s else None,
                "slice_filter": f"{s.filter_lo} .. {s.filter_hi} Hz" if s and s.filter_lo else "",
                "daxiq": self.daxiq.describe() if self.daxiq else None,
                "daxiq_note": self.daxiq_note,
                "channel_mhz": (s.rf_mhz + self.engines[self.active_mode].channel_offset_hz() / 1e6)
                if s and self.active_mode and hasattr(self.engines[self.active_mode], "channel_offset_hz") else None,
                "callsign": self.ctx.callsign, "grid": self.ctx.radio_grid,
                "conflicts": self.conflicts(),
                "split": None if self.split_slice is None else {
                    "downlink": self.active_slice, "uplink": self.split_slice,
                    "downlink_mhz": s.rf_mhz if s else None,
                    "uplink_mhz": self.slices[self.split_slice].rf_mhz if self.split_slice in self.slices else None,
                    "both_slices_streamed": self._dmx_dual, "blocks_rejoined": self._dmx_spliced},
                "duplex": self._duplex_info(s),
                "duplex_error": self.dup_error}
