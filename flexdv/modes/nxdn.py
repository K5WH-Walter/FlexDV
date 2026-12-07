"""NXDN 4800 (6.25 kHz) over a DIGU slice: 4FSK 2400 sym/s with the FM done in
software (as M17, D-STAR and Fusion), AMBE+2 voice on the DVSI stick.

RF TX: mic -> DV3000 (AMBE+2 2450, 49 bits) -> 4 per 80 ms frame with NXDN's
       own FEC -> RRC 0.2 + sinc (MMDVM) -> +-1050/350 Hz -> FM at +5 kHz.
RF RX: waveform stream -> FM discriminator -> FSW sync -> LICH/SACCH/FACCH1/VCH.
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from . import nxdnlib as N
from . import ysflib as Y
from .ambe_base import AmbeEngine
from .fsk4 import FskDemodulator, FskModulator
from .ysf import rrc_taps

log = logging.getLogger("flexdv.nxdn")

SPS = 10
HZ_PER_UNIT = 700.0            # FskModulator level 1.5 -> outer symbols +-1050 Hz (MMDVM NXDN levels)
FSW_WORD = 0xCDF59
RRC_NXDN = rrc_taps(0.2, SPS, 9)
# MMDVM NXDNTX.cpp sinc filter (applied after the RRC on transmit)
_SINC = np.array([572, -1003, -253, 254, 740, 1290, 1902, 2527, 3090, 3517, 3747, 3747, 3517, 3090, 2527,
                  1902, 1290, 740, 254, -253, -1003, 572], dtype=np.float64)
TX_TAPS = np.convolve(RRC_NXDN, _SINC / _SINC.sum()).astype(np.float32)
PREAMBLE = bytes((0x57, 0x75, 0xFD))
SYNC_BYTE = 0x5F


class NxdnEngine(AmbeEngine):
    short, name, config_key, profile = "NXDN", "NXDN", "nxdn", "NXDN"
    underlying = "DIGU"
    symbol_rate = 2400
    rx_filter = (200, 10000)
    tx_filter = (100, 10000)
    default_mic_gain_db = -25.0      # same AMBE+2 rate as Fusion (K5WH: -25 dB best)

    def __init__(self, ctx):
        super().__init__(ctx)
        from ..dsp import FmSubcarrier
        self.fm = FmSubcarrier(fc=float(self._rf("offset_hz", 5000)), hz_per_unit=HZ_PER_UNIT, amp=0.7)
        sync = {FSW_WORD: N.FSW_SYMBOLS}
        self.demods = {pol: FskDemodulator(RRC_NXDN, SPS, sync, N.FRAME_SYMBOLS - 10,
                                           threshold=0.90, invert=pol) for pol in (False, True)}
        self._pol: bool | None = None
        self._pol_time = 0.0
        self.mod = FskModulator(TX_TAPS, SPS, level=1.5)
        self._tx_ambe: list[bytes] = []
        self._part = 0
        self._call: N.VCall | None = None
        self._silence: bytes | None = None
        self._rx_call: N.VCall | None = None
        self._sacch_parts: dict[int, bytes] = {}
        self._over_frames = 0
        self._decq: "queue.Queue" = queue.Queue(maxsize=200)
        self._dec_thread: threading.Thread | None = None
        self._dec_times: list[float] = []
        self.diag.update({"lich_ok": 0, "lich_bad": 0, "headers_ok": 0, "voice_frames": 0, "late_entry": 0,
                          "rx_polarity": "?", "last_ran": None, "ambe_missing": 0, "late_drops": 0,
                          "golay_fixes": 0})

    def _rf(self, key, default=None):
        return self.ctx.config.get("nxdn", "rf", key, default=default)

    def implemented(self) -> dict:
        return {"rf_tx": True, "rf_rx": True, "net_tx": True, "net_rx": True}

    # ---- identities -------------------------------------------------------------------
    def _my_id(self) -> int:
        try:
            return int(self._rf("nxdn_id", 0) or 0) & 0xFFFF
        except (TypeError, ValueError):
            return 0

    def _follow(self) -> bool:
        """Answer with the RAN, talkgroup and call options of the last NXDN station heard
        (an AT-890 on another RAN or group ignores us even though it can decode us)."""
        return bool(self._rf("follow_heard", True)) and self._rf("learned_ran") is not None

    # NXDNGateway's own talkgroup: keying it unlinks the repeater ("not linked"), and the
    # gateway's announcements come from it, so it is never one to follow
    GATEWAY_TG = 9999

    _muted = False

    def _hear(self, dst: int | None) -> bool:
        """Receive filter: every talkgroup, or only the one chosen (plus 9999, the gateway's
        announcements, if 'hear repeater announcements' is on)."""
        if dst is None or not self._rf("rx_tg_only", False):
            return True
        if dst == self.GATEWAY_TG and self._rf("hear_gateway", True):
            return True
        if self.network_mode:
            cli = self.ctx.net.client("NXDN") if getattr(self.ctx, "net", None) else None
            return cli is None or dst == getattr(cli, "tg", dst)
        try:
            return dst == int(self._rf("talkgroup", 65000) or 0)
        except (TypeError, ValueError):
            return True

    def _tg(self) -> int:
        try:
            # through a repeater or hotspot the talkgroup picks the reflector: always the one chosen
            # (K5WH: following the gateway's "not linked" announcement keyed TG 9999, which unlinks)
            if self._follow() and self.access() != "duplex" and self._rf("learned_tg") not in (None, self.GATEWAY_TG):
                return int(self._rf("learned_tg")) & 0xFFFF
            return int(self._rf("talkgroup", 65000) or 0) & 0xFFFF
        except (TypeError, ValueError):
            return 65000

    def _ran(self) -> int:
        try:
            if self._follow():
                return int(self._rf("learned_ran")) & 0x3F
            return int(self._rf("ran", 1) or 0) & 0x3F
        except (TypeError, ValueError):
            return 1

    def _template(self) -> bytes | None:
        if not self._follow():
            return None
        try:
            t = bytes.fromhex(str(self._rf("learned_vcall", "") or ""))
            return t if len(t) >= 10 else None
        except ValueError:
            return None

    def _learn(self, ran: int | None, call: N.VCall | None, partial: bool = False) -> None:
        """partial: the call came from the SACCH superframe (late entry), which carries only
        the first 9 bytes, so it fills in a template but never replaces one from a header."""
        upd = {}
        if ran is not None and ran != self._rf("learned_ran"):
            upd["learned_ran"] = ran
        if call is not None and call.msg == N.MSG_VCALL:
            if call.dst != self._rf("learned_tg") and call.dst != self.GATEWAY_TG:
                upd["learned_tg"] = call.dst
            if call.template and call.template.hex() != self._rf("learned_vcall") and \
                    not (partial and self._rf("learned_vcall")):
                upd["learned_vcall"] = call.template.hex()
        if upd:
            self.ctx.config.update({"nxdn": {"rf": upd}})
            log.info("NXDN: learned from the station heard: %s", ", ".join(f"{k[8:]} {v}" for k, v in upd.items()))

    def tx_inverted(self) -> bool:
        mode = str(self._rf("tx_polarity", "auto")).lower()
        if mode in ("inverted", "normal"):
            return mode == "inverted"
        return self.learned_inverted()

    # ---- transmit ---------------------------------------------------------------------
    def _symbols(self, data: bytes) -> np.ndarray:
        return Y.bytes_to_symbols(data)

    _net = None

    def on_tx_start(self) -> None:
        self._net = None
        if self.network_mode:
            self._call = None
            cli = self.ctx.net.client("NXDN") if getattr(self.ctx, "net", None) else None
            if cli is None or not getattr(cli, "connected", False):
                state = getattr(cli, "state", "not started") if cli is not None else "not started"
                self.status.detail = f"Not transmitting: not linked to the NXDN reflector ({state})"
                log.warning("NXDN network transmit: not linked (%s)", state)
                return
            if not self._my_id():
                self.status.detail = "Not transmitting: set your NXDN ID on the NXDN tab"
                log.warning("NXDN: no NXDN ID set (NXDN tab); not transmitting")
                return
            self._net = cli
            self._call = N.VCall(src=self._my_id(), dst=cli.tg)
            self._tx_ambe, self._part = [], 0
            for _ in range(2):
                cli.send_data(N.net_header(self._ran(), self._call), self._call.src, self._call.dst)
            self.status.detail = f"TX ID {self._call.src} -> TG {self._call.dst} (network)"
            self.tx_heard(self._call.src, f"TG {self._call.dst}")
            log.info("NXDN network TX ID %d -> TG %d at %s:%d", self._call.src, self._call.dst, cli.host, cli.port)
            return
        if not self._my_id():
            # ID 0 is not a valid NXDN unit ID: radios (AT-890) decode it and stay muted
            self._call = None
            self.status.detail = "Not transmitting: set your NXDN ID on the NXDN tab"
            log.warning("NXDN: no NXDN ID set (NXDN tab); not transmitting")
            return
        self._call = N.VCall(src=self._my_id(), dst=self._tg(), template=self._template())
        self.mod = FskModulator(TX_TAPS, SPS, level=1.5 * 10 ** (float(self._rf("tx_level_db", 0.0)) / 20),
                                invert=self.tx_inverted())
        self._tx_ambe, self._part = [], 0
        pre = int(max(400.0, float(self._rf("preamble_ms", 400))) * 0.6)  # bytes of 0x5F, 600/s; >= 400 ms as Fusion
        hdr = N.header_frame(self._ran(), self._call)
        self.modulator.write(self.mod(self._symbols(bytes([SYNC_BYTE]) * pre + PREAMBLE + hdr)))
        self.status.detail = f"TX ID {self._call.src} -> TG {self._call.dst} (RAN {self._ran()})"
        self.tx_heard(self._call.src, f"TG {self._call.dst}")
        log.info("NXDN TX header ID %d -> TG %d, RAN %d, polarity %s%s, VCALL %s", self._call.src,
                 self._call.dst, self._ran(), "inverted" if self.tx_inverted() else "normal",
                 " (following the station heard)" if self._follow() else "", self._call.to_bytes().hex())

    def _silence49(self) -> bytes:
        if self._silence is None:
            s = self._ambe("encode", np.zeros(160, dtype=np.float32))
            if s is not None and len(s) == 7:
                self._silence = s
        return self._silence or bytes(7)

    def encode_voice(self, pcm8k: np.ndarray) -> None:
        if self._call is None or (self.network_mode and self._net is None):
            return
        a = self._ambe("encode", pcm8k)
        if a is None or len(a) != 7:
            self.diag["ambe_missing"] += 1
            a = self._silence49()
        self._tx_ambe.append(a)
        if len(self._tx_ambe) == 4:
            self._send_voice()

    def _send_voice(self) -> None:
        ambe, self._tx_ambe = self._tx_ambe[:4], self._tx_ambe[4:]
        u = [Y.ambe49_to_bits(a) for a in ambe]                 # DVSI order -> network/air order
        if self._net is not None:
            self._net.send_data(N.net_voice(self._ran(), self._call, self._part, u), self._call.src, self._call.dst)
        else:
            f = N.voice_frame(self._ran(), self._call, self._part, u)
            self.modulator.write(self.mod(self._symbols(f)))
        self._part = (self._part + 1) % 4

    def on_tx_end(self) -> None:
        if self._call is None or (self.network_mode and self._net is None):
            return
        if self._tx_ambe:
            self._tx_ambe += [self._silence49()] * (4 - len(self._tx_ambe))
            self._send_voice()
        rel = N.VCall(src=self._call.src, dst=self._call.dst, msg=N.MSG_TX_REL, template=self._call.template)
        if self._net is not None:
            for _ in range(2):
                self._net.send_data(N.net_header(self._ran(), rel), rel.src, rel.dst)
            log.info("NXDN network TX ended: %d packets sent", self._net.sent)
            self._net, self._call = None, None
            return
        self.modulator.write(self.mod(self._symbols(N.header_frame(self._ran(), rel))))
        self.modulator.write(self.mod.flush())
        self._call = None

    # ---- receive --------------------------------------------------------------------------
    def demodulate(self, disc: np.ndarray) -> None:
        if self.network_mode:
            return
        if self._pol is not None and time.monotonic() - self._pol_time > 10:
            self._pol = None
        for pol, demod in self.demods.items():
            if self._pol is not None and pol != self._pol:
                continue
            for fr in demod.process(disc):
                self._frame(pol, fr.payload)

    def _frame(self, pol: bool, sym: np.ndarray) -> None:
        d = self.diag
        soft = np.concatenate([np.zeros(20, dtype=np.float32), Y.symbols_to_soft_bits(sym)])   # FSW + 364
        soft = N.descramble_soft(soft)
        # every LICH info bit is followed by a 1: 8 known bits, a cheap check before any decoding
        if np.sum(soft[N.LICH_OFF + 1:N.SACCH_OFF:2] > 0) < 7:
            d["lich_bad"] += 1
            return
        lich = N.lich_decode(soft)
        if lich is None:
            d["lich_bad"] += 1
            return
        rfct, fct, option = lich >> 6, (lich >> 4) & 3, (lich >> 2) & 3
        if rfct != N.RFCT_RDCH:
            return
        d["lich_ok"] += 1
        if option == N.STEAL_FACCH:
            msg = None
            for off in (N.BODY_OFF, N.BODY_OFF + 144):
                data, _ = N.facch1_decode(soft, off)
                if data is not None:
                    msg = N.VCall.from_bytes(data)
                    break
            if msg is None:
                return
            self._good(pol)
            sac, _ = N.sacch_decode(soft)
            ran = sac[1] if sac else None
            if ran is not None:
                d["last_ran"] = ran
            if msg.msg == N.MSG_VCALL:
                d["headers_ok"] += 1
                if self.status.state != "rx":
                    log.info("NXDN header frame: RAN %s, LICH %02x, VCALL %s", ran, lich, msg.template.hex())
                    self._start_over(msg)
                self._learn(ran, msg)
            elif msg.msg == N.MSG_TX_REL:
                self._end_over()
            return
        if fct == N.USC_SACCH_SS and option == N.STEAL_NONE:
            sac, _ = N.sacch_decode(soft)
            if sac is None and self.status.state != "rx":
                return                                     # don't start an over on an unconfirmed frame
            self._good(pol)
            if self.status.state != "rx":
                d["late_entry"] += 1
                self._start_over(None)
            if sac is not None:
                structure, ran, data = sac
                d["last_ran"] = ran
                self._sacch_parts[3 - structure] = data
                if self._rx_call is None and len(self._sacch_parts) == 4:
                    bits = np.concatenate([Y.bits_msb(self._sacch_parts[k])[:18] for k in range(4)])
                    call = N.VCall.from_bytes(Y.bytes_msb(np.concatenate([bits, np.zeros(8, dtype=np.uint8)])))
                    if call.msg == N.MSG_VCALL:
                        self._rx_call = call
                        self._muted = not self._hear(call.dst)
                        self.heard(str(call.src), f"TG {call.dst}")
                        log.info("NXDN (late entry) ID %d -> TG %d, RAN %d", call.src, call.dst, ran)
                        self._learn(ran, call, partial=True)
            d["voice_frames"] += 1
            self._over_frames += 1
            for k in range(4):
                u, fixes = N.vch_decode(soft[N.BODY_OFF + 72 * k:N.BODY_OFF + 72 * (k + 1)])
                d["golay_fixes"] += fixes
                if not self._muted:
                    self._queue_decode(Y.bits_to_ambe49(u))

    def net_nxdn(self, src: int, dst: int, flags: int, data33: bytes) -> None:
        """A packet from the NXDN reflector (asyncio thread)."""
        if not self.network_mode or self.transmitting:
            return
        kind, x = N.net_parse(data33)
        if kind == "header":
            if x.msg == N.MSG_VCALL:
                if self.status.state != "rx":
                    self._start_over(x)
            elif x.msg == N.MSG_TX_REL:
                self._end_over()
        elif kind == "voice":
            if self.status.state != "rx":
                self.diag["late_entry"] += 1
                self._start_over(N.VCall(src=src, dst=dst))
            self.diag["voice_frames"] += 1
            self._over_frames += 1
            if not self._muted:
                for u in x:
                    self._queue_decode(Y.bits_to_ambe49(u))

    def _good(self, pol: bool) -> None:
        if self._pol != pol:
            self.diag["rx_polarity"] = "inverted" if pol else "normal"
            log.info("NXDN station received with %s polarity", self.diag["rx_polarity"])
        self._pol, self._pol_time = pol, time.monotonic()
        self.remember_polarity(bool(pol))

    def _start_over(self, call: N.VCall | None) -> None:
        self.status.state = "rx"
        self._rx_call = call
        self._sacch_parts = {}
        self._over_frames = 0
        self._muted = not self._hear(call.dst if call is not None else None)
        self.new_over()
        if call is not None and self._muted:
            log.info("NXDN: ID %d -> TG %d not played (Receive: talkgroup chosen only)", call.src, call.dst)
        if call is not None:
            self.heard(str(call.src), f"TG {call.dst}")
            log.info("NXDN header: ID %d -> TG %d%s", call.src, call.dst, "" if call.group else " (individual)")

    def _end_over(self) -> None:
        if self.status.state != "rx":
            return
        t = self._dec_times
        dev = self._dev()
        log.info("NXDN over ended from ID %s: %d frames%s, Golay fixes %d, AMBE %s",
                 self._rx_call.src if self._rx_call else "?", self._over_frames,
                 f", AMBE decode avg {1000 * sum(t) / len(t):.1f} ms" if t else "", self.diag["golay_fixes"],
                 (getattr(dev, "rate_note", "") or "rate ?") if dev else "no stick")
        self.status.state = "idle"
        self._over_frames, self._dec_times = 0, []
        self.new_over()

    # ---- AMBE decoding on its own thread ----------------------------------------------------
    MAX_DECODE_LAG = 0.3

    def _queue_decode(self, ambe7: bytes) -> None:
        if self._dec_thread is None or not self._dec_thread.is_alive():
            self._dec_thread = threading.Thread(target=self._decoder, name="nxdn-ambe-dec", daemon=True)
            self._dec_thread.start()
        try:
            self._decq.put_nowait((time.monotonic(), ambe7))
        except queue.Full:
            self.diag["late_drops"] += 1

    def _decoder(self) -> None:
        while True:
            queued, ambe = self._decq.get()
            if time.monotonic() - queued > self.MAX_DECODE_LAG:
                self.diag["late_drops"] += 1
                continue
            t0 = time.monotonic()
            pcm = self._ambe("decode", ambe)
            self._dec_times.append(time.monotonic() - t0)
            if pcm is None:
                self.diag["ambe_missing"] += 1
                continue
            self.play_voice(pcm)

    def flush_decoder(self, timeout: float = 2.0) -> None:
        end = time.monotonic() + timeout
        while self._decq.qsize() and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.02)

    def _ambe(self, op: str, arg):
        dev = self._dev()
        if dev is None:
            return None
        try:
            return getattr(dev, op)(arg)
        except OSError as e:
            if time.monotonic() - getattr(self, "_ambe_fail", 0.0) > 5:
                self._ambe_fail = time.monotonic()
                log.warning("AMBE stick connection lost (%s); searching again", e)
                self.ctx.ambe.reset()
                self.on_activate()
            return None

    # ---- software FM on the DIGU I/Q stream ------------------------------------------
    def shape_tx(self, baseband):
        return self.fm.modulate_iq(baseband) if len(baseband) else baseband

    def shape_rx(self, audio):
        return self.fm.demodulate(audio)

    def dial_is_channel(self) -> bool:
        return bool(self._rf("dial_is_channel", True))

    def channel_offset_hz(self) -> float:
        return 0.0 if self.dial_is_channel() else self.fm.fc

    def xit_hz(self) -> int:
        return -int(round(self.fm.fc)) if self.dial_is_channel() else 0

    def rit_hz(self) -> int:
        return -int(round(self.fm.fc)) if self.dial_is_channel() else 0

    def wants_daxiq(self) -> bool:
        return False
