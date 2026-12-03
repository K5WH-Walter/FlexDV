"""DMR Tier II direct mode (simplex) over a DIGU slice: 4FSK 4800 sym/s with the FM
done in software (as M17, D-STAR, Fusion and NXDN), AMBE+2 voice on the DVSI stick.

RF TX: mic -> DV3000 (AMBE+2 2450 + 1150 FEC = 72 bits) -> 3 per burst -> MS-sourced
       bursts every 60 ms with MMDVM's pseudo-random fill between them (as an MMDVM
       simplex hotspot) -> RRC 0.2 -> +-1944/648 Hz -> FM at +5 kHz.
RF RX: FM discriminator -> sync search -> burst flywheel (sync only every 6th voice
       burst) -> slot type / full LC / EMB / embedded LC -> AMBE on its own thread.
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from . import dmrlib as D
from . import ysflib as Y
from .ambe_base import AmbeEngine
from .fsk4 import FskModulator
from .ysf import rrc_taps
from ..dsp import StreamingFIR

log = logging.getLogger("flexdv.dmr")

SPS = 5
HZ_PER_UNIT = 1296.0           # FskModulator level 1.5 -> outer symbols +-1944 Hz (DMR)
RRC_DMR = rrc_taps(0.2, SPS, 8)
PRE_SYMS = 54                  # burst symbols before the centre sync / EMB
SYNC_SYMS = 24
VOICE_SYNC_SYMS = Y.bytes_to_symbols(D.bytes_msb(D.SYNC_BITS["ms_voice"]))


class DmrBurstDemod:
    """Finds MS-sourced sync words and then hands out every burst of the transmission,
    one per 60 ms, including the five voice bursts in each superframe that carry no sync.

    Symbols come out as received, scaled to +-1/+-3 with the 'normal' level mapping; the
    MS voice and data syncs are exact inverses of each other, so which one was seen (and
    the polarity of the station) is settled by the engine from the burst contents."""

    def __init__(self, taps=RRC_DMR, sps: int = SPS, threshold: float = 0.85, locked_threshold: float = 0.70,
                 max_missed: int = 7):
        self.fir = StreamingFIR(taps)
        self.sps = sps
        self.ref = VOICE_SYNC_SYMS.astype(np.float64)
        self.thr, self.lthr, self.max_missed = threshold, locked_threshold, max_missed
        self.buf = np.zeros(0, dtype=np.float32)
        self.next: int | None = None      # buffer index where the next burst's sync starts
        self.g = 1.0                      # |gain| of the last sync fit
        self.off = 0.0
        self.mu = 0.0
        self.missed = 0
        self._skip = 0

    @property
    def locked(self) -> bool:
        return self.next is not None

    def unlock(self) -> None:
        self.next, self.missed = None, 0

    def _rho(self, lo: int, hi: int) -> np.ndarray:
        n = SYNC_SYMS * self.sps
        win = np.lib.stride_tricks.sliding_window_view(self.buf[lo:hi + n], n)[:hi - lo, ::self.sps]
        cen = win - win.mean(axis=1, keepdims=True)
        return cen @ self.ref / ((np.linalg.norm(cen, axis=1) + 1e-12) * np.linalg.norm(self.ref))

    def _frac(self, start: int, sign: float) -> float:
        c = self._rho(start - 1, start + 2) * sign
        den = c[0] - 2 * c[1] + c[2]
        if den >= 0:
            return 0.0
        return float(np.clip(0.5 * (c[0] - c[2]) / den, -0.5, 0.5))

    def _burst(self, start: int, sync_sign: float | None) -> tuple[np.ndarray, float | None]:
        sps = self.sps
        idx = start - PRE_SYMS * sps + np.arange(D.BURST_SYMS) * sps
        if sync_sign is not None:
            seg = self.buf[start:start + SYNC_SYMS * sps:sps].astype(np.float64)
            a = np.vstack([self.ref * sync_sign, np.ones_like(self.ref)]).T
            (g, off), *_ = np.linalg.lstsq(a, seg, rcond=None)
            if g > 1e-9:
                self.g, self.off = float(g), float(off)
            self.mu = self._frac(start, sync_sign)
        x = np.clip(idx + self.mu, 0, len(self.buf) - 2)
        i0 = np.floor(x).astype(int)
        fr = x - i0
        pls = self.buf[i0] * (1 - fr) + self.buf[i0 + 1] * fr
        sym = (pls - self.off) / self.g
        # decision-directed refit over the whole burst (the flywheel bursts have no sync)
        dec = np.clip(2 * np.round((sym + 3) / 2) - 3, -3, 3)
        a = np.vstack([dec, np.ones_like(dec)]).T
        (g2, off2), *_ = np.linalg.lstsq(a, sym, rcond=None)
        if 0.6 < g2 < 1.6:
            sym = (sym - off2) / g2
            if sync_sign is None:
                self.g, self.off = self.g * float(g2), self.off + float(off2) * self.g
        return sym.astype(np.float32), sync_sign

    def process(self, disc: np.ndarray) -> list[tuple[np.ndarray, float | None]]:
        """-> list of (132 burst symbols, sync sign: +1 voice-sync-like, -1 data-sync-like,
        None for a flywheel burst without a sync)"""
        new = self.fir(disc)
        if self._skip:
            # samples between bursts that were dropped before they arrived
            n = min(self._skip, len(new))
            new, self._skip = new[n:], self._skip - n
        self.buf = np.concatenate([self.buf, new])
        sps = self.sps
        pre, post = PRE_SYMS * sps, (SYNC_SYMS + PRE_SYMS) * sps + 2 * sps
        out = []
        for _ in range(64):
            if self.next is None:
                if len(self.buf) < pre + post + 4:
                    break
                lo, hi = pre + 1, len(self.buf) - post
                r = self._rho(lo, hi)
                hits = np.flatnonzero(np.abs(r) > self.thr)
                if not len(hits):
                    self.buf = self.buf[max(0, hi - pre - 2):]
                    break
                j0 = int(hits[0])
                j = j0 + int(np.argmax(np.abs(r[j0:j0 + sps + 1])))
                start = lo + j
                sign = 1.0 if r[j] > 0 else -1.0
                out.append(self._burst(start, sign))
                self.missed = 0
            else:
                start = self.next
                if len(self.buf) < start + post:
                    break
                r = self._rho(start - 2, start + 3)
                j = int(np.argmax(np.abs(r)))
                if abs(r[j]) > self.lthr:
                    start = start - 2 + j
                    out.append(self._burst(start, 1.0 if r[j] > 0 else -1.0))
                    self.missed = 0
                else:
                    self.missed += 1
                    if self.missed > self.max_missed:
                        self.unlock()
                        continue
                    out.append(self._burst(start, None))
            # next burst one TDMA frame (60 ms) later; keep what it needs before it
            nxt = start + D.FRAME_SYMS * sps
            keep = nxt - pre - 4 * sps
            if keep > len(self.buf):
                self._skip = keep - len(self.buf)
            self.buf = self.buf[keep:]
            self.next = nxt - keep
        return out

    def reset(self) -> None:
        self.buf = np.zeros(0, dtype=np.float32)
        self._skip = 0
        self.unlock()


class DmrEngine(AmbeEngine):
    short, name, config_key, profile = "DMR", "DMR", "dmr", "DMR"
    underlying = "DIGU"
    symbol_rate = 4800
    rx_filter = (200, 10000)
    tx_filter = (100, 10000)
    default_mic_gain_db = -25.0      # AMBE+2 2450 like Fusion and NXDN (K5WH: -25 dB best)

    def __init__(self, ctx):
        super().__init__(ctx)
        from ..dsp import FmSubcarrier
        self.fm = FmSubcarrier(fc=float(self._rf("offset_hz", 5000)), hz_per_unit=HZ_PER_UNIT, amp=0.7)
        self.demod = DmrBurstDemod()
        self.mod = FskModulator(RRC_DMR, SPS, level=1.5)
        self._pol: bool | None = None          # True = station heard is inverted vs MMDVM levels
        self._pol_time = 0.0
        self._cand: bool | None = None         # polarity guess from a lone voice sync
        self._lc: D.LC | None = None
        self._netcli = None
        self._frags: list[np.ndarray] | None = None
        self._cc = 1
        self._tx_ambe: list[bytes] = []
        self._n = 0
        self._silence: bytes | None = None
        # receive state
        self._rx_lc: D.LC | None = None
        self._rx_n: int | None = None           # superframe position of the last voice burst
        self._rx_cc: int | None = None
        self._emb_frags: list[np.ndarray] = []
        self._last_good = 0.0
        self._bad_run = 0
        self._over_bursts = 0
        self._decq: "queue.Queue" = queue.Queue(maxsize=300)
        self._dec_thread: threading.Thread | None = None
        self._dec_times: list[float] = []
        self.diag.update({"headers_ok": 0, "terminators": 0, "voice_bursts": 0, "late_entry": 0,
                          "emb_lc_ok": 0, "emb_bad": 0, "rx_polarity": "?", "last_cc": None,
                          "ambe_missing": 0, "late_drops": 0})

    def _rf(self, key, default=None):
        return self.ctx.config.get("dmr", "rf", key, default=default)

    def implemented(self) -> dict:
        return {"rf_tx": True, "rf_rx": True, "net_tx": True, "net_rx": True}

    # ---- identities -------------------------------------------------------------------
    def _my_id(self) -> int:
        try:
            return int(self.ctx.config.get("station", "dmr_id", default=0) or 0) & 0xFFFFFF
        except (TypeError, ValueError):
            return 0

    def _follow(self) -> bool:
        """Answer with the colour code, talkgroup and call type of the last DMR station heard:
        a radio on another colour code, or a group not in its RX list, stays muted."""
        return bool(self._rf("follow_heard", True)) and self._rf("learned_cc") is not None

    def _cc_tx(self) -> int:
        try:
            if self._follow():
                return int(self._rf("learned_cc")) & 15
            return int(self._rf("color_code", 1)) & 15
        except (TypeError, ValueError):
            return 1

    def _target(self) -> tuple[int, bool]:
        """-> (talkgroup or ID, group call?)"""
        try:
            if self._follow() and self._rf("learned_tg") is not None:
                return int(self._rf("learned_tg")) & 0xFFFFFF, not bool(self._rf("learned_private", False))
            return (int(self._rf("talkgroup", 99) or 99) & 0xFFFFFF,
                    str(self._rf("call_type", "group")).lower() != "private")
        except (TypeError, ValueError):
            return 99, True

    def _learn(self, cc: int | None, lc: D.LC | None) -> None:
        upd = {}
        if cc is not None and cc != self._rf("learned_cc"):
            upd["learned_cc"] = cc
        if lc is not None:
            if lc.group:
                if lc.dst != self._rf("learned_tg") or self._rf("learned_private"):
                    upd["learned_tg"], upd["learned_private"] = lc.dst, False
            elif lc.dst == self._my_id() and lc.src:
                # a private call to us: answer the caller
                if lc.src != self._rf("learned_tg") or not self._rf("learned_private"):
                    upd["learned_tg"], upd["learned_private"] = lc.src, True
        if upd:
            self.ctx.config.update({"dmr": {"rf": upd}})
            log.info("DMR: learned from the station heard: %s", ", ".join(f"{k[8:]} {v}" for k, v in upd.items()))

    def tx_inverted(self) -> bool:
        mode = str(self._rf("tx_polarity", "auto")).lower()
        if mode in ("inverted", "normal"):
            return mode == "inverted"
        return self.learned_inverted()

    # ---- transmit ---------------------------------------------------------------------
    def _write(self, burst: bytes) -> None:
        # one TDMA frame: our burst, then MMDVM's DMO fill in the other slot
        self.modulator.write(self.mod(Y.bytes_to_symbols(burst + D.PR_FILL)))

    def on_tx_start(self) -> None:
        self._lc, self._netcli = None, None
        src = self._my_id()
        if not src:
            self.status.detail = "Not transmitting: set your DMR ID on the Station tab"
            log.warning("DMR: no DMR ID set (Station tab); not transmitting")
            return
        if self.network_mode:
            self._net_tx_start(src)
            return
        dst, group = self._target()
        self._lc = D.LC(src=src, dst=dst, flco=D.FLCO_GROUP if group else D.FLCO_PRIVATE)
        self._cc = self._cc_tx()
        self._frags = D.embedded_lc_encode(self._lc)
        self.mod = FskModulator(RRC_DMR, SPS, level=1.5 * 10 ** (float(self._rf("tx_level_db", 0.0)) / 20),
                                invert=self.tx_inverted())
        self._tx_ambe, self._n = [], 0
        pre = max(60, int(float(self._rf("preamble_ms", 200)) * 1.2))    # bytes of 0x5F, 1200/s
        self.modulator.write(self.mod(Y.bytes_to_symbols(bytes([0x5F]) * pre)))
        for _ in range(2):
            self._write(D.data_burst(self._lc, self._cc, D.DT_VOICE_LC_HEADER))
        kind = "TG" if group else "private call to"
        self.status.detail = f"TX {src} -> {kind} {dst} (CC {self._cc})"
        log.info("DMR TX ID %d -> %s %d, colour code %d, polarity %s%s", src, kind, dst, self._cc,
                 "inverted" if self.tx_inverted() else "normal",
                 " (following the station heard)" if self._follow() else "")

    def _net_tx_start(self, src: int) -> None:
        cli = self.ctx.net.client("DMR") if self.ctx.net else None
        net = self.ctx.config.get("dmr", "network", default={}) or {}
        if cli is None or not getattr(cli, "connected", False):
            state = getattr(cli, "state", "not started") if cli is not None else "not started"
            self.status.detail = f"Not transmitting: not logged in to the DMR network ({state})"
            log.warning("DMR network transmit: not logged in (%s)", state)
            return
        try:
            dst = int(net.get("talkgroup", 91)) & 0xFFFFFF
        except (TypeError, ValueError):
            dst = 91
        group = str(net.get("call_type", "group")).lower() != "private"
        self._lc = D.LC(src=src, dst=dst, flco=D.FLCO_GROUP if group else D.FLCO_PRIVATE)
        self._cc = int(self._rf("color_code", 1) or 1) & 15
        self._frags = D.embedded_lc_encode(self._lc)
        self._tx_ambe, self._n = [], 0
        self._netcli = cli
        cli.new_stream()
        for _ in range(2):
            cli.send_burst(src, dst, group, D.DT_VOICE_LC_HEADER, 0,
                           D.data_burst(self._lc, self._cc, D.DT_VOICE_LC_HEADER))
        kind = "TG" if group else "private call to"
        self.status.detail = f"TX {src} -> {kind} {dst} on {cli.network}"
        log.info("DMR network TX ID %d -> %s %d on %s %s, timeslot %d", src, kind, dst, cli.network,
                 cli.host, cli.slot)

    def _silence72(self) -> bytes:
        if self._silence is None:
            s = self._ambe("encode", np.zeros(160, dtype=np.float32))
            if s is not None and len(s) == 9:
                self._silence = s
        return self._silence or bytes(9)

    def encode_voice(self, pcm8k: np.ndarray) -> None:
        if self._lc is None:
            return
        a = self._ambe("encode", pcm8k)
        if a is None or len(a) != 9:
            self.diag["ambe_missing"] += 1
            a = self._silence72()
        self._tx_ambe.append(a)
        if len(self._tx_ambe) == 3:
            self._send_voice()

    def _send_voice(self) -> None:
        ambe, self._tx_ambe = self._tx_ambe[:3], self._tx_ambe[3:]
        burst = D.voice_burst(ambe, self._n, self._cc, self._frags)
        if self._netcli is not None:
            lc = self._lc
            self._netcli.send_burst(lc.src, lc.dst, lc.group, "sync" if self._n == 0 else "voice", self._n, burst)
        else:
            self._write(burst)
        self._n = (self._n + 1) % 6

    def on_tx_end(self) -> None:
        if self._lc is None:
            return
        if self._tx_ambe:
            self._tx_ambe += [self._silence72()] * (3 - len(self._tx_ambe))
            self._send_voice()
        if self._netcli is not None:
            lc = self._lc
            for _ in range(2):
                self._netcli.send_burst(lc.src, lc.dst, lc.group, D.DT_TERMINATOR_WITH_LC, 0,
                                        D.data_burst(lc, self._cc, D.DT_TERMINATOR_WITH_LC))
            log.info("DMR network TX ended: %d packets sent", self._netcli.sent)
            self._lc, self._netcli = None, None
            return
        for _ in range(2):
            self._write(D.data_burst(self._lc, self._cc, D.DT_TERMINATOR_WITH_LC))
        self.modulator.write(self.mod.flush())
        self._lc = None

    # ---- receive --------------------------------------------------------------------------
    def demodulate(self, disc: np.ndarray) -> None:
        if self.network_mode:
            return
        now = time.monotonic()
        if self._pol is not None and now - self._pol_time > 10 and self.status.state != "rx":
            self._pol = None
        for sym, sign in self.demod.process(disc):
            self._burst(sym, sign)
        if self.status.state == "rx" and now - self._last_good > 0.5:
            self._end_over("signal lost")

    def _bits(self, sym: np.ndarray, inverted: bool) -> np.ndarray:
        soft = Y.symbols_to_soft_bits(-sym if inverted else sym)
        return (soft > 0).astype(np.uint8)

    def _data_burst(self, bits: np.ndarray) -> tuple[int, int, D.LC | None] | None:
        cc, dt, dist = D.slot_type_decode(bits)
        if dist > 3 or dt not in (D.DT_VOICE_LC_HEADER, D.DT_TERMINATOR_WITH_LC):
            return None
        lc, _ = D.full_lc_decode(bits, dt)
        if lc is None:
            return None
        return cc, dt, lc

    def _burst(self, sym: np.ndarray, sign: float | None) -> None:
        d = self.diag
        if sign is not None:
            if self._pol is None:
                # polarity unknown: only a data burst with a good LC can settle it
                inv = sign > 0                       # voice-sync shape read inverted = data sync
                got = self._data_burst(self._bits(sym, inv))
                if got is None:
                    # perhaps voice burst A (joined mid-call): the next burst's EMB will tell
                    self._cand = not inv
                    return
                self._good(inv)
                self._data(*got)
                return
            voice = (sign > 0) != self._pol
            bits = self._bits(sym, self._pol)
            if not voice:
                got = self._data_burst(bits)
                if got is not None:
                    self._data(*got)
                return
            # voice burst A
            if self.status.state != "rx":
                d["late_entry"] += 1
                self._start_over(None, None)
            self._rx_n = 0
            self._voice(bits)
            return
        # flywheel burst: voice B..F of the current superframe
        if self._pol is None and self._cand is not None:
            bits = self._bits(sym, self._cand)
            if D.emb_decode(bits)[3] <= 1:            # burst B after an A: polarity found
                self._good(self._cand)
                self.diag["late_entry"] += 1
                self._start_over(None, None)
                self._rx_n = 0
            self._cand = None
        if self.status.state != "rx" or self._rx_n is None or self._pol is None:
            return
        bits = self._bits(sym, self._pol)
        if self._rx_n >= 5:
            # burst A whose sync we missed: still voice
            self._rx_n = 0
            self._voice(bits)
            return
        cc, pi, lcss, dist = D.emb_decode(bits)
        # QR(16,7) words lie close together: noise passes a 2-error check 1 time in 4,
        # so after the first good EMB the colour code must match too
        if self._rx_cc is None and dist <= 1:
            self._rx_cc = cc
        if dist > 2 or (self._rx_cc is not None and cc != self._rx_cc) or (self._rx_cc is None and dist > 1):
            d["emb_bad"] += 1
            self._bad_run += 1
            if self._bad_run >= 2:
                self.demod.unlock()
                self._end_over("lost the burst timing")
            return
        self._rx_n += 1
        d["last_cc"] = cc
        frag = bits[D.EMBSIG_POS]
        if lcss == 1:
            self._emb_frags = [frag]
        elif lcss in (2, 3) and self._emb_frags:
            self._emb_frags.append(frag)
            if lcss == 2:
                if len(self._emb_frags) == 4:
                    lc = D.embedded_lc_decode(self._emb_frags)
                    if lc is not None:
                        d["emb_lc_ok"] += 1
                        if self._rx_lc is None or (lc.src, lc.dst) != (self._rx_lc.src, self._rx_lc.dst):
                            self._rx_lc = lc
                            self._show(lc, "embedded LC")
                        self._learn(cc, lc)
                self._emb_frags = []
        self._voice(bits)

    def _data(self, cc: int, dt: int, lc: D.LC) -> None:
        self.diag["last_cc"] = cc
        if dt == D.DT_VOICE_LC_HEADER:
            self.diag["headers_ok"] += 1
            self._last_good = time.monotonic()
            if self.status.state != "rx":
                self._start_over(lc, cc)
            self._learn(cc, lc)
        else:
            self.diag["terminators"] += 1
            self._end_over("terminator")
            self.demod.unlock()

    def _voice(self, bits: np.ndarray) -> None:
        self._last_good = time.monotonic()
        self._bad_run = 0
        self.diag["voice_bursts"] += 1
        self._over_bursts += 1
        for a in D.voice_ambe(bits):
            self._queue_decode(a)

    def _good(self, inverted: bool) -> None:
        if self._pol != inverted:
            self.diag["rx_polarity"] = "inverted" if inverted else "normal"
            log.info("DMR station received with %s polarity", self.diag["rx_polarity"])
        self._pol, self._pol_time = inverted, time.monotonic()
        self.remember_polarity(bool(inverted))

    def _show(self, lc: D.LC, how: str) -> None:
        kind = "TG" if lc.group else "private"
        self.heard(str(lc.src), f"{kind} {lc.dst}")
        log.info("DMR %s: ID %d -> %s %d", how, lc.src, kind, lc.dst)

    def _start_over(self, lc: D.LC | None, cc: int | None) -> None:
        self.status.state = "rx"
        self._rx_lc = lc
        self._rx_cc = cc
        self._rx_n = None
        self._emb_frags = []
        self._bad_run = 0
        self._over_bursts = 0
        self._last_good = time.monotonic()
        if self._pol is not None:
            self._pol_time = time.monotonic()
        self.new_over()
        if lc is not None:
            self._show(lc, f"voice header (colour code {cc})")

    def _end_over(self, why: str) -> None:
        if self.status.state != "rx":
            return
        t = self._dec_times
        dev = self._dev()
        log.info("DMR over ended (%s) from ID %s: %d voice bursts%s, AMBE %s", why,
                 self._rx_lc.src if self._rx_lc else "?", self._over_bursts,
                 f", AMBE decode avg {1000 * sum(t) / len(t):.1f} ms" if t else "",
                 (getattr(dev, "rate_note", "") or "rate ?") if dev else "no stick")
        self.status.state = "idle"
        self._rx_n = None
        self._over_bursts, self._dec_times = 0, []
        self.new_over()

    # ---- AMBE decoding on its own thread ----------------------------------------------------
    MAX_DECODE_LAG = 0.3

    def _queue_decode(self, ambe9: bytes) -> None:
        if self._dec_thread is None or not self._dec_thread.is_alive():
            self._dec_thread = threading.Thread(target=self._decoder, name="dmr-ambe-dec", daemon=True)
            self._dec_thread.start()
        try:
            self._decq.put_nowait((time.monotonic(), ambe9))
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
