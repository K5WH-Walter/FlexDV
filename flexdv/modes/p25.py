"""P25 Phase 1 (C4FM, 4800 sym/s, 12.5 kHz) over a DIGU slice, with the FM done in
software like the other modes.  Voice is IMBE full rate, encoded and decoded in software
(imbelib): AMBE-3000 sticks do not do P25 Phase 1.

RF TX: mic -> IMBE (88 bits / 20 ms) -> nine per LDU1/LDU2 (180 ms) with their FEC ->
       raised cosine 0.2 (MMDVM P25TX) -> +-1800/600 Hz -> FM at +5 kHz.
RF RX: FM discriminator -> one-symbol boxcar (MMDVM IO) -> sync + NID -> HDU / LDU / TDU.
Network: P25Reflector (P25Gateway's records), nine IMBE frames per LDU.
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from . import p25lib as P
from .base import ModeEngine
from .fsk4 import FskDemodulator, FskModulator

log = logging.getLogger("flexdv.p25")

SPS = 5
HZ_PER_UNIT = 1200.0           # FskModulator level 1.5 -> outer symbols +-1800 Hz (C4FM)
GATEWAY_TG = 9999              # P25Gateway: unlink, and the talkgroup of its announcements


def rc_taps(alpha: float = 0.2, sps: int = SPS, span: int = 8) -> np.ndarray:
    """Raised cosine (not root): MMDVM P25TX's rcosdesign(0.2, 8, 5, 'normal')."""
    n = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.sinc(n)
    den = 1 - (2 * alpha * n) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(np.abs(den) < 1e-9, np.pi / 4, np.cos(np.pi * alpha * n) / den)
    return (h * c).astype(np.float32)


TX_TAPS = rc_taps()
RX_TAPS = np.ones(SPS, dtype=np.float32) / SPS          # integrate and dump over one symbol


def _frame_len(sym: np.ndarray) -> int:
    """Payload symbols of the frame starting here (from its NID)."""
    bits = np.concatenate([np.zeros(48, dtype=np.uint8), P.symbols_to_bits(sym[:36])])
    nid = P.nid_decode(P.get(bits, *P.NID_REGION))
    return P.frame_payload_symbols(nid[1]) if nid else P.frame_payload_symbols(P.DUID_TDU)


class P25Engine(ModeEngine):
    short, name, config_key = "P25", "P25", "p25"
    underlying = "DIGU"
    symbol_rate = 4800
    rx_filter = (200, 10000)
    tx_filter = (100, 10000)
    needs_ambe = False
    default_mic_gain_db = 0.0

    def __init__(self, ctx):
        super().__init__(ctx)
        from ..dsp import FmSubcarrier
        self.fm = FmSubcarrier(fc=float(self._rf("offset_hz", 5000)), hz_per_unit=HZ_PER_UNIT, amp=0.7)
        sync = {0x5575F5FF77FF: P.SYNC_SYMBOLS}
        self.demods = {pol: FskDemodulator(RX_TAPS, SPS, sync, P.frame_payload_symbols(P.DUID_LDU1),
                                           threshold=0.85, invert=pol, frame_len=_frame_len)
                       for pol in (False, True)}
        self._pol: bool | None = None
        self._pol_time = 0.0
        self.mod = FskModulator(TX_TAPS, SPS, level=1.5)
        self._enc = self._dec = None
        self._tx_imbe: list[bytes] = []
        self._ldu2 = False
        self._lc: P.LinkControl | None = None
        self._net = None
        self._rx_lc: P.LinkControl | None = None
        self._rx_tg: int | None = None
        self._muted = False
        self._over_frames = 0
        self._last_frame = 0.0
        self._decq: "queue.Queue" = queue.Queue(maxsize=200)
        self._dec_thread: threading.Thread | None = None
        self._silence: bytes | None = None
        self.diag.update({"nid_ok": 0, "nid_bad": 0, "headers_ok": 0, "ldu": 0, "lc_ok": 0, "late_entry": 0,
                          "rx_polarity": "?", "last_nac": None, "imbe_fixes": 0, "late_drops": 0,
                          "vocoder": "not loaded"})

    def _rf(self, key, default=None):
        return self.ctx.config.get("p25", "rf", key, default=default)

    def implemented(self) -> dict:
        return {"rf_tx": True, "rf_rx": True, "net_tx": True, "net_rx": True}

    # ---- vocoder (software IMBE) -----------------------------------------------------
    def _vocoders(self) -> bool:
        if self._enc is not None:
            return True
        try:
            from .imbelib import Vocoder
            self._enc, self._dec = Vocoder(), Vocoder()
            self.diag["vocoder"] = "IMBE (software)"
            return True
        except OSError as e:
            self.diag["vocoder"] = f"unavailable: {e}"
            self.status.detail = f"P25 voice unavailable: {e}"
            if time.monotonic() - getattr(self, "_voc_warned", 0.0) > 60:
                self._voc_warned = time.monotonic()
                log.error("P25: IMBE vocoder unavailable: %s", e)
            return False

    def on_activate(self) -> None:
        # first use may build the library (about a minute on a Pi): not on the radio's loop
        threading.Thread(target=self._vocoders, name="p25-imbe-load", daemon=True).start()

    def _silence11(self) -> bytes:
        if self._silence is None and self._enc is not None:
            self._silence = self._enc.encode(np.zeros(160, dtype=np.float32))
        return self._silence or P.NULL_IMBE

    # ---- identities --------------------------------------------------------------------
    def _my_id(self) -> int:
        try:
            v = int(self._rf("p25_id", 0) or 0)
            if not v:
                v = int(self.ctx.config.get("station", "dmr_id", default=0) or 0)
            return v & 0xFFFFFF
        except (TypeError, ValueError):
            return 0

    def _follow(self) -> bool:
        return bool(self._rf("follow_heard", True)) and self._rf("learned_nac") is not None

    def _nac(self) -> int:
        try:
            if self._follow():
                return int(self._rf("learned_nac")) & 0xFFF
            return int(self._rf("nac", P.DEFAULT_NAC)) & 0xFFF
        except (TypeError, ValueError):
            return P.DEFAULT_NAC

    def _tg(self) -> int:
        try:
            return int(self._rf("talkgroup", 10200) or 0) & 0xFFFF
        except (TypeError, ValueError):
            return 10200

    def _hear(self, dst: int | None) -> bool:
        if dst is None or not self._rf("rx_tg_only", False):
            return True
        if dst == GATEWAY_TG and self._rf("hear_gateway", True):
            return True
        if self.network_mode:
            cli = self.ctx.net.client("P25") if getattr(self.ctx, "net", None) else None
            return cli is None or dst == getattr(cli, "tg", dst)
        return dst == self._tg()

    def tx_inverted(self) -> bool:
        mode = str(self._rf("tx_polarity", "auto")).lower()
        if mode in ("inverted", "normal"):
            return mode == "inverted"
        return self.learned_inverted()

    # ---- transmit ------------------------------------------------------------------------
    def on_tx_start(self) -> None:
        self._lc, self._net, self._tx_imbe, self._ldu2 = None, None, [], False
        if not self._vocoders():
            return
        if not self._my_id():
            self.status.detail = "Not transmitting: set your P25 ID (or DMR ID on the Station tab)"
            log.warning("P25: no P25 ID set; not transmitting")
            return
        if self.network_mode:
            cli = self.ctx.net.client("P25") if getattr(self.ctx, "net", None) else None
            if cli is None or not getattr(cli, "connected", False):
                state = getattr(cli, "state", "not started") if cli is not None else "not started"
                self.status.detail = f"Not transmitting: not linked to the P25 reflector ({state})"
                log.warning("P25 network transmit: not linked (%s)", state)
                return
            self._net = cli
            self._lc = P.LinkControl(src=self._my_id(), dst=cli.tg)
            self.status.detail = f"TX ID {self._lc.src} -> TG {self._lc.dst} (network)"
            self.tx_heard(self._lc.src, f"TG {self._lc.dst}")
            log.info("P25 network TX ID %d -> TG %d at %s:%d", self._lc.src, self._lc.dst, cli.host, cli.port)
            return
        self._lc = P.LinkControl(src=self._my_id(), dst=self._tg())
        self.mod = FskModulator(TX_TAPS, SPS, level=1.5 * 10 ** (float(self._rf("tx_level_db", 0.0)) / 20),
                                invert=self.tx_inverted())
        pre = int(max(400.0, float(self._rf("preamble_ms", 400))) * 1.2)      # bytes of 0x77, 1200/s
        hdu = P.hdu_frame(self._nac(), self._lc)
        self.modulator.write(self.mod(P.bytes_to_symbols(b"\x77" * pre + hdu)))
        self.status.detail = f"TX ID {self._lc.src} -> TG {self._lc.dst} (NAC {self._nac():03X})"
        self.tx_heard(self._lc.src, f"TG {self._lc.dst}")
        log.info("P25 TX header ID %d -> TG %d, NAC %03X, polarity %s%s", self._lc.src, self._lc.dst,
                 self._nac(), "inverted" if self.tx_inverted() else "normal",
                 " (following the station heard)" if self._follow() else "")

    def encode_voice(self, pcm8k: np.ndarray) -> None:
        if self._lc is None or self._enc is None:
            return
        self._tx_imbe.append(self._enc.encode(pcm8k))
        if len(self._tx_imbe) == 9:
            self._send_ldu()

    def _send_ldu(self, end: bool = False) -> None:
        imbe, self._tx_imbe = self._tx_imbe[:9], self._tx_imbe[9:]
        if self._net is not None:
            self._net.send_ldu(self._ldu2, imbe, self._lc.src, self._lc.dst, self._lc.group, end=end)
        else:
            duid = P.DUID_LDU2 if self._ldu2 else P.DUID_LDU1
            f = P.ldu_frame(duid, self._nac(), imbe, self._lc)
            self.modulator.write(self.mod(P.bytes_to_symbols(f)))
        self._ldu2 = not self._ldu2

    def on_tx_end(self) -> None:
        if self._lc is None:
            return
        if self._tx_imbe:
            self._tx_imbe += [self._silence11()] * (9 - len(self._tx_imbe))
            self._send_ldu(end=self._net is not None)
        elif self._net is not None:
            self._net.send_end()
        if self._net is not None:
            log.info("P25 network TX ended: %d packets sent", self._net.sent)
        else:
            self.modulator.write(self.mod(P.bytes_to_symbols(P.tdu_frame(self._nac()) * 2)))
            self.modulator.write(self.mod.flush())
        self._lc, self._net = None, None

    # ---- receive (RF) ------------------------------------------------------------------------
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
        if self.status.state == "rx" and time.monotonic() - self._last_frame > 1.0:
            self._end_over("lost")

    def _frame(self, pol: bool, sym: np.ndarray) -> None:
        d = self.diag
        bits = np.concatenate([np.zeros(48, dtype=np.uint8), P.symbols_to_bits(sym)])
        nacs = [n for n in (self._rf("learned_nac"), self._rf("nac", P.DEFAULT_NAC)) if n is not None]
        nid = P.nid_decode(P.get(bits, *P.NID_REGION), nacs=[int(n) for n in nacs])
        if nid is None:
            d["nid_bad"] += 1
            return
        nac, duid, _ = nid
        d["nid_ok"] += 1
        d["last_nac"] = f"{nac:03X}"
        self._good(pol, nac)
        self._last_frame = time.monotonic()
        if duid == P.DUID_HDU:
            tg = P.hdu_decode(bits)
            if tg is not None:
                d["headers_ok"] += 1
                if self.status.state != "rx":
                    self._start_over(None, tg)
        elif duid in (P.DUID_LDU1, P.DUID_LDU2):
            ldu = P.ldu_decode(bits, duid)
            d["ldu"] += 1
            d["imbe_fixes"] += ldu.fixes
            if self.status.state != "rx":
                d["late_entry"] += 1
                self._start_over(None, None)
            if ldu.lc is not None:
                d["lc_ok"] += 1
                if self._rx_lc is None or (ldu.lc.src, ldu.lc.dst) != (self._rx_lc.src, self._rx_lc.dst):
                    self._show(ldu.lc)
            self._over_frames += 1
            if not self._muted:
                for v in ldu.imbe:
                    self._queue_decode(v)
        elif duid in (P.DUID_TDU, P.DUID_TDULC):
            self._end_over("terminator")

    def _good(self, pol: bool, nac: int) -> None:
        if self._pol != pol:
            self.diag["rx_polarity"] = "inverted" if pol else "normal"
            log.info("P25 station received with %s polarity", self.diag["rx_polarity"])
        self._pol, self._pol_time = pol, time.monotonic()
        self.remember_polarity(bool(pol))
        if nac != self._rf("learned_nac"):
            self.ctx.config.update({"p25": {"rf": {"learned_nac": nac}}})
            log.info("P25: NAC %03X heard; transmitting with it (Follow station heard)", nac)

    # ---- network receive ---------------------------------------------------------------------
    def net_p25(self, src: int, dst: int, imbe11: bytes | None, end: bool) -> None:
        if not self.network_mode or self.transmitting:
            return
        if end:
            self._end_over("network end")
            return
        if self.status.state != "rx":
            self._start_over(None, dst or None)
        if src and (self._rx_lc is None or (src, dst) != (self._rx_lc.src, self._rx_lc.dst)):
            self._show(P.LinkControl(src=src, dst=dst))
        self._last_frame = time.monotonic()
        if imbe11 is not None and not self._muted:
            self._queue_decode(imbe11)

    def background(self) -> bool:
        # a network over that stops without its end record
        if self.network_mode and self.status.state == "rx" and time.monotonic() - self._last_frame > 1.5:
            self._end_over("network quiet")
        return False

    # ---- overs ----------------------------------------------------------------------------
    def _start_over(self, lc: P.LinkControl | None, tg: int | None) -> None:
        self.status.state = "rx"
        self._rx_lc, self._rx_tg = lc, tg
        self._over_frames = 0
        self._muted = not self._hear(tg)
        self._last_frame = time.monotonic()
        self.new_over()
        if tg is not None:
            log.info("P25 header: TG %d%s", tg, " (not played: Receive is set to the talkgroup only)"
                     if self._muted else "")

    def _show(self, lc: P.LinkControl) -> None:
        self._rx_lc = lc
        self._muted = not self._hear(lc.dst if lc.group else None)
        kind = "TG" if lc.group else "private"
        self.heard(str(lc.src), f"{kind} {lc.dst}")
        log.info("P25 ID %d -> %s %d%s", lc.src, kind, lc.dst,
                 " (not played: Receive is set to the talkgroup only)" if self._muted else "")

    def _end_over(self, why: str) -> None:
        if self.status.state != "rx":
            return
        log.info("P25 over ended (%s) from ID %s: %d voice frames, IMBE corrections %d", why,
                 self._rx_lc.src if self._rx_lc else "?", self._over_frames, self.diag["imbe_fixes"])
        self.status.state = "idle"
        self._over_frames = 0
        self._rx_lc = None
        self.new_over()

    # ---- IMBE decoding on its own thread -----------------------------------------------------
    MAX_DECODE_LAG = 0.4

    def _queue_decode(self, imbe11: bytes) -> None:
        if self._dec_thread is None or not self._dec_thread.is_alive():
            self._dec_thread = threading.Thread(target=self._decoder, name="p25-imbe-dec", daemon=True)
            self._dec_thread.start()
        try:
            self._decq.put_nowait((time.monotonic(), imbe11))
        except queue.Full:
            self.diag["late_drops"] += 1

    def _decoder(self) -> None:
        while True:
            queued, v = self._decq.get()
            if time.monotonic() - queued > self.MAX_DECODE_LAG:
                self.diag["late_drops"] += 1
                continue
            if not self._vocoders():
                continue
            self.play_voice(self._dec.decode(v))

    def flush_decoder(self, timeout: float = 2.0) -> None:
        end = time.monotonic() + timeout
        while self._decq.qsize() and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.02)

    # ---- software FM on the DIGU I/Q stream ----------------------------------------------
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
