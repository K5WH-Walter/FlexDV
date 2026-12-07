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
import math
import queue
import threading
import time
from collections import deque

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
FS = 24000.0
PRE_SYMS = 54                  # burst symbols before the centre sync / EMB
FRAME_SAMPLES = D.FRAME_SYMS * SPS          # 1440: one TDMA frame (60 ms)
WAKEUP_BURSTS = 12             # BS_Dwn_Act CSBKs per wake-up press (60 ms each)
TIMING_VALID_S = 0.4           # repeater downlink heard this recently: its slot timing still holds
# (K5WH v0.18.7: keyed 1.0-1.6 s after the downlink was last heard, three overs never reached the
# repeater at all - it had already stopped transmitting.  Key straight on only while it is live.)
# (K5WH v0.18.3: keyed with the downlink 2.5 s old, the repeater had gone quiet before our first
# burst arrived - its transmitter stays up only about 3 s - and both such overs were not relayed)
CAL_STEP_MS = 2.5              # timing search step (MMDVM's inbound window is ~3.7 ms wide)
RAMP = 12                      # samples of RF ramp at each end of a repeater-mode burst


class _Timed(np.ndarray):
    """Radio audio packet carrying its arrival time (for repeater slot timing)."""
    t: float | None = None
SYNC_SYMS = 24
VOICE_SYNC_SYMS = Y.bytes_to_symbols(D.bytes_msb(D.SYNC_BITS["ms_voice"]))
BS_VOICE_SYNC_SYMS = Y.bytes_to_symbols(D.bytes_msb(D.SYNC_BITS["bs_voice"]))


class DmrBurstDemod:
    """Finds DMR sync words and then hands out every burst of the transmission, including
    the voice bursts that carry no sync (only every 6th voice burst of a slot has one).

    family "ms": a radio in direct mode (or our own simplex hotspot style): one burst
        every 60 ms.  family "bs": a repeater or duplex hotspot downlink: a burst every
        30 ms, alternating TS1/TS2, each preceded by a CACH that says which slot follows.

    Symbols come out as received, scaled to +-1/+-3 with the 'normal' level mapping; voice
    and data syncs are exact inverses of each other, so which one was seen (and the
    polarity of the station) is settled by the engine from the burst contents.  For "bs"
    the 12 CACH symbols come first.  Each burst also carries its absolute sample position
    (of burst symbol 0) so a transmission can be timed from it."""

    def __init__(self, taps=RRC_DMR, sps: int = SPS, threshold: float = 0.85, locked_threshold: float = 0.70,
                 max_missed: int | None = None, family: str = "ms"):
        self.fir = StreamingFIR(taps)
        self.sps = sps
        self.family = family
        self.ref = (BS_VOICE_SYNC_SYMS if family == "bs" else VOICE_SYNC_SYMS).astype(np.float64)
        self.period = D.SLOT_SYMS if family == "bs" else D.FRAME_SYMS
        self.lead = D.CACH_SYMS if family == "bs" else 0
        self.thr, self.lthr = threshold, locked_threshold
        self.max_missed = max_missed if max_missed is not None else (14 if family == "bs" else 7)
        self.buf = np.zeros(0, dtype=np.float32)
        self.abs0 = 0                     # absolute sample number of buf[0]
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

    def _burst(self, start: int, sync_sign: float | None) -> tuple[np.ndarray, float | None, float]:
        sps = self.sps
        first = start - (PRE_SYMS + self.lead) * sps
        idx = first + np.arange(D.BURST_SYMS + self.lead) * sps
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
        # decision-directed refit over the burst (the flywheel bursts have no sync)
        body = sym[self.lead:]
        dec = np.clip(2 * np.round((body + 3) / 2) - 3, -3, 3)
        a = np.vstack([dec, np.ones_like(dec)]).T
        (g2, off2), *_ = np.linalg.lstsq(a, body, rcond=None)
        if 0.6 < g2 < 1.6:
            sym = (sym - off2) / g2
            if sync_sign is None:
                self.g, self.off = self.g * float(g2), self.off + float(off2) * self.g
        at = self.abs0 + start - PRE_SYMS * sps + self.mu
        return sym.astype(np.float32), sync_sign, float(at)

    def process(self, disc: np.ndarray) -> list[tuple[np.ndarray, float | None, float]]:
        """-> list of (burst symbols [CACH first for "bs"], sync sign: +1 voice-sync-like,
        -1 data-sync-like, None for a flywheel burst without a sync, absolute position)"""
        new = self.fir(disc)
        if self._skip:
            # samples between bursts that were dropped before they arrived
            n = min(self._skip, len(new))
            new, self._skip = new[n:], self._skip - n
        self.buf = np.concatenate([self.buf, new])
        sps = self.sps
        pre = (PRE_SYMS + self.lead) * sps
        post = (SYNC_SYMS + PRE_SYMS) * sps + 2 * sps
        out = []
        for _ in range(64):
            if self.next is None:
                if len(self.buf) < pre + post + 4:
                    break
                lo, hi = pre + 1, len(self.buf) - post
                r = self._rho(lo, hi)
                hits = np.flatnonzero(np.abs(r) > self.thr)
                if not len(hits):
                    drop = max(0, hi - pre - 2)
                    self.buf, self.abs0 = self.buf[drop:], self.abs0 + drop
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
            # next burst one period later; keep what it needs before it
            nxt = start + self.period * sps
            keep = nxt - pre - 4 * sps
            if keep > len(self.buf):
                self._skip = keep - len(self.buf)
            self.buf = self.buf[keep:]
            self.abs0 += keep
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
        self._family = "ms"
        self.mod = FskModulator(RRC_DMR, SPS, level=1.5)
        # repeater mode: downlink timing and timed (TDMA) transmit
        self._rxlog: deque = deque(maxlen=600)     # (arrival time, sample count at packet end)
        self._demod_count = 0
        self._pkt_t: float | None = None
        self._slot_last: int | None = None
        self._t_ref: float | None = None           # time our timeslot's burst starts on the downlink
        self._t_ref_seen = 0.0
        self._tdma: dict | None = None
        self._cal: dict | None = None              # transmission waiting for proof the repeater heard it
        self._cal_fails = 0
        # repeater diagnostics: did the repeater relay each over, and can we see our own bursts
        # in the receive stream while transmitting (and when they really went out)?
        self._relays: list[tuple[float, bool]] = []     # (timing ms, relayed) this session
        self._relay_feat: list[tuple[bool, dict]] = []   # what each over's timing looked like
        self._mon: DmrBurstDemod | None = None
        self._mon_rms: list[float] = []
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
                          "ambe_missing": 0, "late_drops": 0, "downlink_bursts": 0, "rx_slot": None,
                          "tdma_bursts": 0, "tdma_underruns": 0})

    def _rf(self, key, default=None):
        return self.ctx.config.get("dmr", "rf", key, default=default)

    def implemented(self) -> dict:
        return {"rf_tx": True, "rf_rx": True, "net_tx": True, "net_rx": True}

    # ---- identities -------------------------------------------------------------------
    _muted = False

    def _hear(self, dst: int, group: bool) -> bool:
        """Receive filter: every call, or only the talkgroup chosen (plus private calls to
        your own ID when 'hear private calls' is on)."""
        if not self._rf("rx_tg_only", False):
            return True
        if not group:
            return bool(self._rf("hear_private", True)) and dst == self._my_id()
        key = "network" if self.network_mode else "rf"
        try:
            return dst == int(self.ctx.config.get("dmr", key, "talkgroup", default=0) or 0)
        except (TypeError, ValueError):
            return True

    def net_hear(self, src: int, dst: int) -> bool:
        # the Homebrew protocol's flags say group or private; the network sends us the
        # talkgroups we follow, and private calls are addressed to our own ID
        return self._hear(dst, dst != self._my_id())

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
            if self._repeater():
                # a repeater's colour code is fixed: the one set on the page, never one learned
                # from some station heard (a stale learned 1 silenced K5WH's CC 3 repeater)
                return int(self._rf("color_code", 1)) & 15
            if self._follow():
                return int(self._rf("learned_cc")) & 15
            return int(self._rf("color_code", 1)) & 15
        except (TypeError, ValueError):
            return 1

    def _target(self) -> tuple[int, bool]:
        """-> (talkgroup or ID, group call?)"""
        try:
            # on a repeater the talkgroup is the operator's choice (others talk on many);
            # only the colour code follows the station heard there
            if self._follow() and self._rf("learned_tg") is not None and not self._repeater():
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
        if self._repeater():
            self._repeater_tx_start(src)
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
        self.tx_heard(src, f"{'TG' if group else 'Private'} {dst}")
        log.info("DMR TX ID %d -> %s %d, colour code %d, polarity %s%s", src, kind, dst, self._cc,
                 "inverted" if self.tx_inverted() else "normal",
                 " (following the station heard)" if self._follow() else "")

    # ---- repeater / duplex hotspot ----------------------------------------------------------
    def _repeater(self) -> bool:
        return str(self._rf("access", "simplex")).lower() == "repeater"

    def _ts(self) -> int:
        try:
            return 1 if int(self._rf("timeslot", 2)) == 1 else 2
        except (TypeError, ValueError):
            return 2

    def _timing_ms(self) -> float:
        try:
            return float(self._rf("tx_timing_ms", 0.0)) % 60.0
        except (TypeError, ValueError):
            return 0.0

    rekey_when_up = False

    @property
    def echo_radio_ts(self) -> bool:
        """Experiment (dmr.rf.tx_radio_timestamps): answer each transmit packet with the radio's
        own timestamp, so the radio may play it out at a fixed delay (K5WH: the repeater
        timing moved between key-ups although everything measured on the Pi was steady)."""
        return self._repeater() and bool(self._rf("tx_radio_timestamps", False))

    def repeater_heard_since(self, t: float) -> bool:
        return self._t_ref is not None and self._t_ref_seen > t

    def _repeater_tx_start(self, src: int) -> None:
        self.rekey_when_up = False
        now = time.monotonic()
        cc = self._cc_tx()
        self.mod = FskModulator(RRC_DMR, SPS, level=1.5 * 10 ** (float(self._rf("tx_level_db", 0.0)) / 20),
                                invert=self.tx_inverted())
        if self._t_ref is None or now - self._t_ref_seen > TIMING_VALID_S:
            # The repeater is not transmitting, so there is no slot timing to follow.  Wake it
            # (BS_Dwn_Act CSBK, accepted at any timing); the next press follows its downlink.
            self._lc = None                   # no voice this press (an old call's LC would send some)
            # about 0.8 s, as radios do: a single slice has only just been retuned to the input,
            # and a wake-up of 0.3 s ended by an immediate unkey never reached K5WH's MMDVM
            self.modulator.write(self.mod(Y.bytes_to_symbols(bytes([0x5F]) * 60)))
            for _ in range(WAKEUP_BURSTS):
                self._write(D.wakeup_burst(src, cc))
            self.modulator.write(self.mod.flush())
            # silence behind it, so the radio has sent all of it before FlexDV unkeys
            self.modulator.write(np.zeros(int(0.3 * 24000), dtype=np.float32))
            self.status.detail = "Repeater wake-up sent: listening; FlexDV keys again when it is up"
            self._woke_at = now
            self.release_ptt = True           # one slice can't hear while keyed: let the radio unkey
            self.rekey_when_up = True         # ...and key it again when the repeater is heard
            log.info("DMR repeater: no downlink heard in the last %.1f s; sent a wake-up (ID %d, colour code %d). "
                     "FlexDV unkeys now to listen and keys again by itself when the repeater is up.", TIMING_VALID_S, src, cc)
            return
        dst, group = self._target()
        self._lc = D.LC(src=src, dst=dst, flco=D.FLCO_GROUP if group else D.FLCO_PRIVATE)
        self._cc = cc
        self._frags = D.embedded_lc_encode(self._lc)
        self._tx_ambe, self._n = [], 0
        off = self._timing_ms()
        self._tdma = {"q": deque(), "P": None, "p": 0, "b": [], "renders": [], "ending": False,
                      "t_ref": self._t_ref, "off": off, "level": self.mod.level, "inv": self.mod.invert,
                      "bursts0": self.diag.get("tdma_bursts", 0), "under0": self.diag.get("tdma_underruns", 0),
                      "t0": time.monotonic()}
        for _ in range(2):
            self._tdma["q"].append(D.data_burst(self._lc, cc, D.DT_VOICE_LC_HEADER))
        kind = "TG" if group else "private call to"
        self.status.detail = f"TX {src} -> {kind} {dst} via repeater TS{self._ts()} (CC {cc})"
        self.tx_heard(src, f"{'TG' if kind == 'TG' else 'Private'} {dst}")
        log.info("DMR repeater TX ID %d -> %s %d, timeslot %d, colour code %d, timing %.1f ms%s", src, kind, dst,
                 self._ts(), cc, off, " (locked)" if self._rf("tx_timing_locked") else " (searching)")

    def _render(self, burst: bytes) -> np.ndarray:
        """One burst as transmitted on a repeater input: RF only for its own 27.5 ms."""
        st = self._tdma
        sym = Y.bytes_to_symbols(burst) * (-1.0 if st["inv"] else 1.0)
        up = np.zeros(len(sym) * SPS, dtype=np.float32)
        up[::SPS] = sym
        bb = np.convolve(up, RRC_DMR) * (st["level"] / 3.0) * (SPS / float(np.sum(RRC_DMR)))
        env = np.ones(len(bb), dtype=np.float32)
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(RAMP) / RAMP)
        env[:RAMP], env[-RAMP:] = ramp, ramp[::-1]
        return (self.fm.modulate_iq(bb) * env).astype(np.complex64)

    def tx_packet(self, mic: np.ndarray) -> np.ndarray:
        st = self._tdma
        if st is None or self.network_mode:
            return super().tx_packet(mic)
        try:
            self._txq.put_nowait(mic)
        except queue.Full:
            pass
        self.diag["tx_packets"] += 1
        n = len(mic)
        now = time.monotonic()
        p = st["p"]
        st["p"] = p + n
        if getattr(self, "in_lead", False):
            # head start: these answers run ahead of the radio's packets, so they say nothing
            # about its clock; our samples still play out in order, one per sample
            st["lead"] = st.get("lead", 0) + n
        elif len(st["b"]) < 400:
            # earliest arrival ~ the radio's sample clock; the head start puts our samples
            # that far ahead of the packet that asked for them
            st["b"].append(now - (p - st.get("lead", 0)) / FS)
        out = np.zeros(n, dtype=np.complex64)
        d0 = (len(RRC_DMR) - 1) // 2
        if st["P"] is None:
            if len(st["b"]) < 20 or not st["q"]:
                return out                       # no RF until the burst timing is set
            bs = sorted(st["b"])
            if bs[len(bs) // 10] - bs[0] > 0.002 and st.setdefault("rebase", 0) < 3:
                # K5WH v0.18.3: one over had the earliest packet 10 ms ahead of the 10th and
                # 51 ms ahead of the median (the mic stream stalled at key-up) and was not
                # relayed.  Start the clock again from the packets after the stall.
                st["rebase"] += 1
                log.info("DMR repeater TX: transmit clock unsteady at key-up (earliest packet %.1f ms ahead of "
                         "the 10th): measuring it again", 1000 * (bs[len(bs) // 10] - bs[0]))
                st["b"] = []
                return out
            b = bs[0]
            log.info("DMR repeater TX timing basis: downlink reference %.0f ms old, transmit clock from %d "
                     "packets (earliest vs median arrival %.1f ms, vs 10th %.1f ms), first voice %.0f ms after key-up",
                     1000 * (now - st["t_ref"]), len(bs), 1000 * (bs[len(bs) // 2] - b),
                     1000 * (bs[len(bs) // 10] - b), 1000 * (now - st["t0"]))
            p0 = (st["t_ref"] + st["off"] / 1000.0 - b) * FS
            k = math.ceil((p + n + 2 * d0 - p0) / FRAME_SAMPLES)
            st["P"] = p0 + k * FRAME_SAMPLES
            st["b0"] = b
            # what could differ between key-ups that work and key-ups that don't (K5WH: a fixed
            # timing was relayed about half the time): where the burst falls in the radio's
            # transmit packets, and how the receive and transmit packet streams line up
            rxv = sorted(t - m / FS for t, m in self._rxlog)
            rxb = rxv[0] if rxv else None
            st["feat"] = {
                "tx_phase": float(st["P"] % n) if n else 0.0,
                "rx_tx_phase": float(((b - rxb) * FS) % n) if rxb is not None and n else None,
                "ref_rx_phase": float(((st["t_ref"] - rxb) * FS) % n) if rxb is not None and n else None,
                "pkt": n,
                "spread_ms": 1000 * (bs[len(bs) // 2] - b),
                "age_ms": 1000 * (now - st["t_ref"]),
                "first_ms": 1000 * (now - st["t0"]),
                # how well the receive clock (and so the repeater's slot timing) was pinned down
                "rx_n": len(rxv),
                "rx_spread_ms": 1000 * (rxv[len(rxv) // 10] - rxv[0]) if rxv else None,
                "rx_med_ms": 1000 * (rxv[len(rxv) // 2] - rxv[0]) if rxv else None,
                # how sure the slot was: bursts that voted, agreeing, disagreeing (relabelled)
                "votes": getattr(self, "_vote_state", (0, 0, 0))[0],
                "vote_against": getattr(self, "_vote_state", (0, 0, 0))[2],
            }
        while st["P"] - d0 < p + n + FRAME_SAMPLES:
            if st["q"]:
                arr = self._render(st["q"].popleft())
                st["renders"].append((int(round(st["P"])) - d0, arr))
                st.setdefault("sched", []).append(st["b0"] + st["P"] / FS)    # burst symbol 0 on air, Pi clock
                self.diag["tdma_bursts"] += 1
            elif st["ending"]:
                break
            else:
                self.diag["tdma_underruns"] += 1       # voice late: leave this frame empty
            st["P"] += FRAME_SAMPLES
        keep = []
        for start, arr in st["renders"]:
            a, z = max(start, p), min(start + len(arr), p + n)
            if z > a:
                out[a - p:z - p] += arr[a - start:z - start]
            if start + len(arr) > p + n:
                keep.append((start, arr))
        st["renders"] = keep
        return out

    def tx_finished(self) -> bool:
        st = self._tdma
        if st is None:
            return super().tx_finished()
        return st["ending"] and not st["q"] and not st["renders"] and \
            time.monotonic() - getattr(self, "_tx_end_time", 0) > 0.3

    def rx_resumed(self) -> None:
        super().rx_resumed()
        # our transmission broke the receive timeline: search afresh instead of waiting
        # for the old burst timing to time out
        self.demod.reset()
        self.demod.abs0 = self._demod_count
        self._slot_last = None
        if self._tdma is not None:
            d = self.diag
            log.info("DMR repeater TX: %d bursts sent on the repeater's timing, %d frames empty (voice late)",
                     d.get("tdma_bursts", 0) - self._tdma.get("bursts0", 0),
                     d.get("tdma_underruns", 0) - self._tdma.get("under0", 0))
            self._report_monitor()
            self._mon = None
            self._tdma = None
            if self._cal is not None:
                self._cal["end"] = time.monotonic()
                self._cal["downlink"] = 0

    def _report_monitor(self) -> None:
        """What the receive stream showed while we transmitted on the repeater's timing."""
        st = self._tdma
        sched, seen = st.get("sched", []), st.get("mon", [])
        rms = float(np.median(self._mon_rms)) if self._mon_rms else 0.0
        self._last_mon_delay = None
        if not seen:
            log.info("DMR self-monitor: none of our %d bursts showed in the receive stream while transmitting "
                     "(level %.3f): the radio mutes receive while keyed, so on-air timing can't be measured here",
                     len(sched), rms)
            self.diag["tx_monitor"] = "not visible"
            return
        # both our burst and the repeater's downlink pass the same receive path, so the receive
        # latency cancels: this is where our burst really landed on air against our timeslot
        ph = np.array([((ta - st["t_ref"]) * 1000.0 + 30.0) % 60.0 - 30.0 for ta in seen])
        ph = ph[0] + (ph - ph[0] + 30.0) % 60.0 - 30.0          # keep them together across the ±30 wrap
        st["mon_delay"] = float(np.median(ph))
        self._last_mon_delay = st["mon_delay"]
        log.info("DMR self-monitor: %d sync bursts of our %d bursts seen in the receive stream; on air they landed "
                 "%+.1f ms from the start of our timeslot on the downlink (spread %.1f ms). Compare with the "
                 "relay result below: the figure on overs the repeater relayed is the target.",
                 len(seen), len(sched), st["mon_delay"], float(np.std(ph)))
        self.diag["tx_monitor"] = f"{st['mon_delay']:+.1f} ms"
        # the monitor shows the real on-air error, so correct the timing straight to the
        # target instead of stepping through the search (only with a steady reading)
        try:
            target = float(self._rf("tx_monitor_target_ms", 0.0))
        except (TypeError, ValueError):
            target = 0.0
        err = st["mon_delay"] - target
        if bool(self._rf("tx_timing_auto", True)) and len(seen) >= 2 and float(np.std(ph)) < 2.0 \
                and abs(err) > 0.5:
            off = round((st["off"] - err) % 60.0, 2)
            self.ctx.config.update({"dmr": {"rf": {"tx_timing_ms": off}}})
            if self._cal is not None:
                self._cal["mon_fixed"] = off
            log.info("DMR self-monitor: %+.1f ms from the target %+.1f ms: timing corrected %.1f -> %.1f ms "
                     "for the next key-up", err, target, st["off"], off)

    def _relay_result(self, off: float, ok: bool, why: str = "", feat: dict | None = None) -> None:
        self._relays.append((off, ok))
        if feat:
            self._relay_feat.append((ok, feat))
            log.info("DMR over timing: burst at sample %.0f of the %d-sample transmit packet, receive/transmit "
                     "packet streams %s apart, downlink burst at sample %s of a receive packet, transmit clock "
                     "spread %.1f ms, downlink %.0f ms old, first voice %.0f ms after key-up; receive clock from %s "
                     "packets, earliest vs 10th %s ms, vs median %s ms; slot from %s downlink bursts, %s disagreed",
                     feat["tx_phase"], feat["pkt"],
                     "?" if feat["rx_tx_phase"] is None else f"{feat['rx_tx_phase']:.0f} samples",
                     "?" if feat["ref_rx_phase"] is None else f"{feat['ref_rx_phase']:.0f}",
                     feat["spread_ms"], feat["age_ms"], feat["first_ms"], feat.get("rx_n", "?"),
                     "?" if feat.get("rx_spread_ms") is None else f"{feat['rx_spread_ms']:.1f}",
                     "?" if feat.get("rx_med_ms") is None else f"{feat['rx_med_ms']:.1f}",
                     feat.get("votes", "?"), feat.get("vote_against", "?"))
            self._compare_features()
        n_ok = sum(1 for _, k in self._relays if k)
        same = [k for o, k in self._relays if abs(o - off) < 0.05]
        self.diag["relayed"] = f"{n_ok}/{len(self._relays)}"
        mon = getattr(self, "_last_mon_delay", None)
        log.info("DMR repeater relay: %s%s. This session: %d of %d overs relayed; at timing %.1f ms: %d of %d%s",
                 "YES, the repeater relayed us" if ok else "NO, the repeater did not decode us",
                 f" ({why})" if why and not ok else "", n_ok, len(self._relays), off, sum(same), len(same),
                 f"; self-monitor: landed {mon:+.1f} ms from our slot" if mon is not None else "")

    def _compare_features(self) -> None:
        """With both outcomes on record, show which measured quantity separates them."""
        yes = [f for k, f in self._relay_feat if k]
        no = [f for k, f in self._relay_feat if not k]
        if len(yes) < 2 or len(no) < 2:
            return
        parts = []
        for key, circ in (("tx_phase", True), ("rx_tx_phase", True), ("ref_rx_phase", True),
                          ("spread_ms", False), ("age_ms", False), ("first_ms", False),
                          ("rx_n", False), ("rx_spread_ms", False), ("rx_med_ms", False),
                          ("votes", False), ("vote_against", False)):
            a = [f[key] for f in yes if f.get(key) is not None]
            b = [f[key] for f in no if f.get(key) is not None]
            if not a or not b:
                continue
            fmt = (lambda v: ",".join(f"{x:.3g}" for x in v))
            parts.append(f"{key} relayed [{fmt(a[-8:])}] vs not [{fmt(b[-8:])}]")
        log.info("DMR relay comparison (%d relayed, %d not): %s", len(yes), len(no), "; ".join(parts))

    # timing search: did the repeater repeat us?
    def _cal_evidence(self, src: int, slot: int | None) -> None:
        c = self._cal
        if c is None or c.get("end") is None:
            return
        if src == c["src"]:
            if slot is not None and slot != self._ts() and not self._slot_move_ok(c["off"], slot):
                self._cal = None
                self._cal_fails = 0
                self._relay_result(c["off"], True, feat=c.get("feat"))
                return
            if slot is not None and slot != self._ts():
                # The first sign of us after unkey is the repeater's own RF repeat: it ends
                # about 0.2 s before the copy that K5WH's gateway sends back from the network
                # on the other slot (MMDVM log: RF slot 1 end 35.487, network slot 2 end
                # 35.717; RF slot 2 end 38.593, network slot 1 end 38.807).  So the first
                # slot we see it on is the slot it landed on.  (v0.18.4 waited for our own
                # slot instead, and the network copy then passed for a relay.)
                self._cal = None
                self._cal_fails = 0
                self._relay_result(c["off"], True, feat=c.get("feat"))
                off = (c["off"] + 30.0) % 60.0
                self.ctx.config.update({"dmr": {"rf": {"tx_timing_ms": round(off, 2)}}})
                log.info("DMR repeater took us on timeslot %d, not %d: timing moved by 30 ms to %.1f ms",
                         slot, self._ts(), off)
                return
            self._cal = None
            self._cal_fails = 0
            self._other_slot_seen = None
            self._relay_result(c["off"], True, feat=c.get("feat"))
            mon = getattr(self, "_last_mon_delay", None)
            if mon is not None:
                # it worked and we saw where it landed: that is the target from now on (and a
                # monitor correction made before the repeater answered is undone)
                self.ctx.config.update({"dmr": {"rf": {"tx_monitor_target_ms": round(mon, 2),
                                                       "tx_timing_ms": round(c["off"], 2)}}})
            if not self._rf("tx_timing_locked"):
                self.ctx.config.update({"dmr": {"rf": {"tx_timing_locked": True, "tx_timing_ms": round(c["off"], 2)}}})
            log.info("DMR repeater repeated our transmission: timing %.1f ms works, saved", c["off"])
        else:
            self._cal_fail(f"it repeated ID {src} instead")

    def _slot_move_ok(self, off: float, slot: int) -> bool:
        """K5WH v0.18.7: at 15 ms the repeater took every over on slot 2, but one RF repeat
        was lost mid-over and the gateway's network copy on slot 1 was then the first thing
        heard, so FlexDV moved to 45 ms.  Move only with automatic timing on, and only when
        two overs in a row at this timing pointed at the other slot."""
        prev = getattr(self, "_other_slot_seen", None)
        self._other_slot_seen = (round(off, 2), slot)
        if not bool(self._rf("tx_timing_auto", True)):
            log.info("DMR: our ID showed on timeslot %d after this over (the repeater's RF repeat or the "
                     "gateway's network copy); timing %.1f ms stays (automatic timing is off)", slot, off)
            return False
        if prev != (round(off, 2), slot):
            log.info("DMR: our ID showed on timeslot %d after this over; timing %.1f ms stays unless the "
                     "next over at it shows the same", slot, off)
            return False
        return True

    def _cal_fail(self, why: str) -> None:
        c, self._cal = self._cal, None
        if c is None:
            return
        self._relay_result(c["off"], False, why, feat=c.get("feat"))
        self._cal_fails += 1
        locked = bool(self._rf("tx_timing_locked"))
        same = [k for o, k in self._relays if abs(o - c["off"]) < 0.05]
        if locked and (sum(same) / len(same) >= 0.34 or len(same) < 4) and \
                (self._cal_fails < 2 or sum(same) > 0):
            # K5WH: a fixed timing was relayed about half the time; two misses in a row then
            # threw away a timing that works.  Keep it while it works on a third of the overs.
            log.info("DMR repeater did not repeat our transmission (%s); timing %.1f ms stays (locked: "
                     "relayed on %d of %d overs at it)", why, c["off"], sum(same), len(same))
            return
        if not bool(self._rf("tx_timing_auto", True)):
            log.info("DMR repeater did not repeat our transmission (%s); automatic timing is off", why)
            return
        if "mon_fixed" in c:
            log.info("DMR repeater did not repeat our transmission (%s); the self-monitor already set "
                     "timing %.1f ms for the next key-up", why, c["mon_fixed"])
            return
        off = (c["off"] + CAL_STEP_MS) % 60.0
        self.ctx.config.update({"dmr": {"rf": {"tx_timing_ms": round(off, 2), "tx_timing_locked": False}}})
        log.info("DMR repeater did not repeat our transmission (%s); next try with timing %.1f ms "
                 "(the search takes up to %d presses, once)", why, off, int(30 / CAL_STEP_MS))

    def _cal_tick(self) -> None:
        c = self._cal
        if c is None or c.get("end") is None:
            return
        if time.monotonic() - c["end"] > 4.0:
            if c.get("other_slot"):
                self._cal = None
                self._cal_fails = 0
                self._relay_result(c["off"], True, feat=c.get("feat"))
                off = (c["off"] + 30.0) % 60.0
                self.ctx.config.update({"dmr": {"rf": {"tx_timing_ms": round(off, 2)}}})
                log.info("DMR repeater relayed us only on timeslot %d: timing moved by 30 ms to %.1f ms",
                         c["other_slot"], off)
            elif c.get("downlink", 0) >= 20:
                self._cal_fail("only its own idle signal followed")
            else:
                # we only key voice while the repeater's downlink is fresh, so a repeater
                # that then went quiet did not take our bursts (K5WH: 'not judged' every
                # time kept the search on 0.0 ms forever)
                self._cal_fail("it went quiet during our transmission")

    # receive timing: radio packet arrival times -> when a downlink burst was on the air
    def rx_packet(self, samples: np.ndarray) -> np.ndarray:
        if self._repeater() and not self.network_mode:
            samples = samples.view(_Timed)
            samples.t = time.monotonic()
        return super().rx_packet(samples)

    def shape_rx(self, audio):
        self._pkt_t = getattr(audio, "t", None)
        return self.fm.demodulate(np.asarray(audio))

    def _rx_time(self, pos: float) -> float | None:
        if not self._rxlog:
            return None
        return min(t - n / FS for t, n in self._rxlog) + pos / FS

    def _vote_slot(self, t: float, slot: int) -> int:
        """K5WH v0.18.3: at one fixed timing the repeater took us on slot 2 on some key-ups and
        slot 1 on others - FlexDV had taken a burst of the wrong slot for ours (one CACH bit).
        The slots keep a fixed 60 ms rhythm while the downlink is up, so every burst votes
        where our slot is and a burst that disagrees with the majority is relabelled."""
        votes = self.__dict__.setdefault("_slot_votes", deque(maxlen=31))
        last = getattr(self, "_slot_vote_t", None)
        self._slot_vote_t = t
        if last is None or t - last > 0.5:
            votes.clear()                        # the repeater came up again: new rhythm
        ph = ((t if slot == self._ts() else t + 0.030) % 0.060)
        votes.append(ph)
        if len(votes) < 5:
            return slot

        def near(a, b):
            d = abs(a - b) % 0.060
            return min(d, 0.060 - d) < 0.006
        mine = sum(near(v, ph) for v in votes)
        other = sum(near(v, (ph + 0.030) % 0.060) for v in votes)
        self._vote_state = (len(votes), max(mine, other), min(mine, other))
        if other > mine:
            votes[-1] = (ph + 0.030) % 0.060
            d = self.diag
            d["slot_relabelled"] = d.get("slot_relabelled", 0) + 1
            return 3 - slot
        return slot

    def _bs_burst(self, sym: np.ndarray, sign: float | None, at: float) -> None:
        body = sym[D.CACH_SYMS:]
        if self._pol is None:
            if sign is not None:
                self._burst(body, sign)            # polarity from data bursts (idle, CSBK, LC)
            return
        if sign is not None:
            self._pol_time = time.monotonic()      # the downlink is up: keep the polarity
        tc, _, dist = D.cach_decode(self._bits(sym[:D.CACH_SYMS], self._pol))
        slot = tc + 1
        if self._slot_last is not None and slot == self._slot_last and dist > 0:
            slot = 3 - self._slot_last             # the slots alternate; trust that over a fixed bit
        self._slot_last = slot
        d = self.diag
        d["downlink_bursts"] += 1
        if self._cal is not None and self._cal.get("end") is not None:
            self._cal["downlink"] = self._cal.get("downlink", 0) + 1
        t = self._rx_time(at)
        if t is not None:
            slot = self._vote_slot(at / FS, slot)       # sample count: exact 60 ms rhythm
            self._t_ref = t if slot == self._ts() else t + 0.030
            self._t_ref_seen = time.monotonic()
            w = getattr(self, "_woke_at", None)
            if w is not None:
                self._woke_at = None
                if self._t_ref_seen - w < 15:
                    log.info("DMR repeater: up %.1f s after the wake-up: key now", self._t_ref_seen - w)
                    self.status.detail = "Repeater is up: key now"
        if slot != self._ts():
            if sign is not None and self._cal is not None:
                bits = self._bits(body, self._pol)
                if (sign > 0) == self._pol:                 # a data burst on the other slot
                    got = self._data_burst(bits)
                    if got is not None:
                        self._cal_evidence(got[2].src, slot)
            return
        d["rx_slot"] = slot
        self._burst(body, sign)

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
        self.tx_heard(src, f"{'TG' if kind == 'TG' else 'Private'} {dst}")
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
        if self._tdma is not None:
            self._tdma["q"].append(burst)
        elif self._netcli is not None:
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
        if self._tdma is not None:
            for _ in range(2):
                self._tdma["q"].append(D.data_burst(self._lc, self._cc, D.DT_TERMINATOR_WITH_LC))
            self._tdma["ending"] = True
            self._cal = {"src": self._lc.src, "off": self._tdma["off"], "end": None,
                         "feat": self._tdma.get("feat")}
            self._lc = None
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
        fam = "bs" if self._repeater() else "ms"
        if fam != self._family:
            self._family = fam
            self.demod = DmrBurstDemod(family=fam)
            self.demod.abs0 = self._demod_count
            self._slot_last = None
        t = self._pkt_t if self._pkt_t is not None else now
        self._pkt_t = None
        if self._rxlog and t - self._rxlog[-1][0] > 0.25:
            self._rxlog.clear()                    # a gap (we transmitted): start the clock fit again
        if self._tdma is not None:
            # transmitting on the repeater's timing: look for our own bursts in what the radio
            # still sends from the receiver (a monitor or leakage would show when they really
            # went out, which FlexDV can't otherwise see while keyed)
            if self._mon is None:
                self._mon = DmrBurstDemod(family="ms")
                self._mon.abs0 = self._demod_count
                self._mon_rms = []
                self._tdma["mon"] = []
            self._mon_rms.append(float(np.sqrt(np.mean(np.square(disc)))) if len(disc) else 0.0)
        self._demod_count += len(disc)
        self._rxlog.append((t, self._demod_count))
        if self._mon is not None and self._tdma is not None:
            for _sym, sign, at in self._mon.process(disc):
                if sign is not None:
                    ta = self._rx_time(at)
                    if ta is not None:
                        self._tdma["mon"].append(ta)
        if self._pol is not None and now - self._pol_time > 10 and self.status.state != "rx":
            self._pol = None
        for sym, sign, at in self.demod.process(disc):
            if self._family == "bs":
                self._bs_burst(sym, sign, at)
            else:
                self._burst(sym, sign)
        self._cal_tick()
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
                if self._family == "bs":
                    cc, dt, dist = D.slot_type_decode(self._bits(sym, inv))
                    if dist <= 1 and dt in (D.DT_CSBK, D.DT_IDLE):
                        self._good(inv)              # a repeater's idle or CSBK burst
                        return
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
                        if self._cal is not None:
                            self._cal_evidence(lc.src, self._ts() if self._family == "bs" else None)
                        if self._rx_lc is None or (lc.src, lc.dst) != (self._rx_lc.src, self._rx_lc.dst):
                            self._rx_lc = lc
                            self._show(lc, "embedded LC")
                        self._learn(cc, lc)
                self._emb_frags = []
        self._voice(bits)

    def _data(self, cc: int, dt: int, lc: D.LC) -> None:
        self.diag["last_cc"] = cc
        if self._cal is not None:
            self._cal_evidence(lc.src, self._ts() if self._family == "bs" else None)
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
        if self._muted:
            return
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
        self._muted = not self._hear(lc.dst, lc.group)
        self.heard(str(lc.src), f"{kind} {lc.dst}")
        log.info("DMR %s: ID %d -> %s %d%s", how, lc.src, kind, lc.dst,
                 " (not played: Receive is set to the talkgroup chosen only)" if self._muted else "")

    def _start_over(self, lc: D.LC | None, cc: int | None) -> None:
        self.status.state = "rx"
        self._rx_lc = lc
        self._rx_cc = cc
        self._rx_n = None
        self._emb_frags = []
        self._bad_run = 0
        self._over_bursts = 0
        self._muted = False                 # until the call's LC says otherwise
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
