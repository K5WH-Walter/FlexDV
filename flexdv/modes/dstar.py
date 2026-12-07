"""D-STAR over a DIGU slice: GMSK 4800 bps with the FM done in software
(same plan as M17), AMBE voice on the DVSI stick.

RF TX: mic -> DV3000 (D-STAR AMBE, 72 bits) -> voice frames + slow data ->
       GMSK -> FM at +5 kHz -> XIT -5 kHz puts it on the dial frequency.
RF RX: waveform stream -> FM discriminator -> GMSK receiver -> header /
       voice frames -> DV3000 -> speaker.
Network (DExtra: XRF / XLX reflectors): receive and transmit, the same AMBE frames
and slow data carried in DSVT packets.
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from . import dstarlib as D
from .ambe_base import AmbeEngine
from .gmsk import DStarReceiver, GmskModulator

log = logging.getLogger("flexdv.dstar")

HZ_PER_UNIT = 1200.0          # GMSK h = 0.5 at 4800 bps: +-1.2 kHz deviation


def _clean_call(s: str) -> str:
    return s.strip().upper()


def _rpt_field(v: str) -> str:
    """'W5HN B' / 'w5hn  b' -> 'W5HN   B': the module letter belongs in the 8th place."""
    v = (v or "").upper().rstrip()
    parts = v.split()
    if len(parts) == 2 and len(parts[1]) == 1 and len(parts[0]) <= 7:
        return parts[0].ljust(7) + parts[1]
    return v[:8]


class DstarEngine(AmbeEngine):
    short, name, config_key, profile = "DSTR", "D-STAR", "dstar", "DSTR"
    underlying = "DIGU"
    symbol_rate = 4800
    rx_filter = (200, 10000)         # slice filter: the channel sits at +5 kHz
    tx_filter = (100, 10000)         # radio's global transmit filter while D-STAR is selected

    def __init__(self, ctx):
        super().__init__(ctx)
        from ..dsp import FmSubcarrier
        self.fm = FmSubcarrier(fc=float(self._rf("offset_hz", 5000)), hz_per_unit=HZ_PER_UNIT, amp=0.7)
        self.rx = DStarReceiver()
        self.gmsk = GmskModulator()
        self.slow_rx = D.SlowDataRx()
        self._fidx = 0
        self._slow_tx: D.SlowDataTx | None = None
        self._rx_header: D.Header | None = None
        self._last_frame = 0.0
        self._heard_polarity = 1.0
        self._over_frames = 0
        # AMBE decoding runs on its own thread so the demodulator never waits on
        # the stick; if the stick can't keep up, late frames are dropped rather
        # than queued (queued audio plays stretched: "slow motion").
        self._decq: "queue.Queue" = queue.Queue(maxsize=200)
        self._dec_times: list[float] = []
        self._dec_thread: threading.Thread | None = None
        self.diag.update({"headers_ok": 0, "frames_rx": 0, "syncs_lost": 0, "late_entry": 0,
                          "ambe_missing": 0, "last_quality": 0.0})

    def _rf(self, key, default=None):
        return self.ctx.config.get("dstar", "rf", key, default=default)

    def implemented(self) -> dict:
        return {"rf_tx": True, "rf_rx": True, "net_tx": True, "net_rx": True}

    # ---- header from the configuration ----------------------------------
    def tx_header(self) -> D.Header:
        rpt1 = self._rf("rpt1", "") or ""
        rpt2 = self._rf("rpt2", "") or ""
        if not rpt1.strip() and self.access() == "duplex":
            # a repeater ignores a header addressed DIRECT (K5WH: heard fine, never repeated);
            # use the repeater heard on this frequency
            rpt1, rpt2 = self._rf("learned_rpt1", "") or "", self._rf("learned_rpt2", "") or ""
        rpt1, rpt2 = _rpt_field(rpt1), _rpt_field(rpt2)
        repeater = bool(rpt1.strip())
        return D.Header(flags=bytes((0x40 if repeater else 0x00, 0, 0)),
                        rpt2=rpt2 if repeater else "DIRECT",
                        rpt1=rpt1 if repeater else "DIRECT",
                        ur=self._rf("urcall", "CQCQCQ") or "CQCQCQ",
                        my1=self.ctx.callsign, my2=self._rf("my_suffix", "") or "")

    # ---- transmit -------------------------------------------------------------
    _net = None

    def on_tx_start(self) -> None:
        self._net = None
        if self.network_mode:
            self._slow_tx = None
            cli = self.ctx.net.client("DSTR") if getattr(self.ctx, "net", None) else None
            if cli is None or not getattr(cli, "connected", False):
                state = getattr(cli, "state", "not started") if cli is not None else "not started"
                self.status.detail = f"Not transmitting: not linked to the D-STAR reflector ({state})"
                log.warning("D-STAR network transmit: not linked (%s)", state)
                return
            rpt1, rpt2 = cli.rpt_fields()
            h = D.Header(flags=b"\x00\x00\x00", rpt2=rpt2, rpt1=rpt1, ur="CQCQCQ",
                         my1=self.ctx.callsign, my2=self._rf("my_suffix", "") or "")
            self._net, self._fidx = cli, 0
            self._slow_tx = D.SlowDataTx(h, self._rf("message", "") or "FlexDV")
            cli.send_header(h.to_bytes())
            self.status.detail = f"TX {h.my1} -> {rpt2.strip()} (network)"
            self.tx_heard(h.my1.strip(), rpt2.strip())
            log.info("D-STAR network TX MY %s UR %s RPT1 %s RPT2 %s to %s:%d", h.my1, h.ur, rpt1, rpt2,
                     cli.host, cli.port)
            return
        h = self.tx_header()
        self._slow_tx = D.SlowDataTx(h, self._rf("message", "") or "FlexDV")
        self._fidx = 0
        self.gmsk = GmskModulator(level=10 ** (float(self._rf("tx_level_db", 0.0)) / 20),
                                  invert=self.tx_inverted())
        pre = max(16, int(float(self._rf("preamble_ms", 300)) * 4.8 / 8))   # bytes of 0xAA
        bits = np.concatenate([D.preamble_bits(pre), D.frame_sync_bits(), D.encode_header(h)])
        self.modulator.write(self.gmsk(bits))
        self.status.detail = f"TX {h.my1}/{h.my2.strip() or '-'} -> {h.ur.strip()}"
        self.tx_heard(h.my1.strip(), h.ur.strip())
        log.info("D-STAR TX header MY %s/%s UR %s RPT1 %s RPT2 %s, polarity %s, preamble %d bytes",
                 h.my1, h.my2, h.ur, h.rpt1, h.rpt2, "inverted" if self.tx_inverted() else "normal", pre)
        if (self.ctx.ambe.dev if self.ctx.ambe else None) is None:     # no stick I/O on the radio loop
            self.status.detail += " (no AMBE stick: sending silence)"

    def encode_voice(self, pcm8k: np.ndarray) -> None:
        if self.network_mode and self._net is None:
            return
        ambe = self._ambe("encode", pcm8k)
        if ambe is None or len(ambe) != 9:
            self.diag["ambe_missing"] += 1
            ambe = D.NULL_AMBE
        self._send_frame(ambe)

    def tx_inverted(self) -> bool:
        """D-STAR radios and modems differ on which deviation is a 1 bit.  Our FM
        path is the same both ways, so in 'auto' transmit uses the polarity the
        last D-STAR station was received with (normal until one is heard)."""
        mode = str(self._rf("tx_polarity", "auto")).lower()
        if mode == "inverted":
            return True
        if mode == "normal":
            return False
        return self.learned_inverted()

    def _ambe(self, op: str, arg):
        """encode/decode on the stick; if the link to it drops (radio relay
        restarted, USB pulled), forget it and look again in the background."""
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

    def _send_frame(self, ambe9: bytes) -> None:
        sf, k = divmod(self._fidx, D.SUPERFRAME)
        slow = b""
        if k and self._slow_tx is not None:
            blk = self._slow_tx.block_for(sf)
            slow = blk[3 * (k - 1):3 * k]
        if self._net is not None:
            # the network carries the slow data as on the air: sync in frame 0, else scrambled
            air = D.DATA_SYNC if k == 0 else bytes(a ^ b for a, b in zip(slow or D.NULL_SLOW, D.SCRAMBLER))
            self._net.send_voice(ambe9, air, k)
        else:
            self.modulator.write(self.gmsk(D.voice_frame(ambe9, slow or D.NULL_SLOW, self._fidx)))
        self._fidx += 1

    def on_tx_end(self) -> None:
        if self._net is not None:
            self._net.send_voice(D.NULL_AMBE, D.END_SYNC[:3], self._fidx % D.SUPERFRAME, end=True)
            log.info("D-STAR network TX ended: %d packets sent", self._net.sent)
            self._net, self._slow_tx = None, None
            return
        if self.network_mode or self._slow_tx is None:
            return
        self.modulator.write(self.gmsk(D.end_bits()))
        self.modulator.write(self.gmsk.flush())
        self._slow_tx = None

    # ---- receive (RF) ---------------------------------------------------------
    def demodulate(self, disc: np.ndarray) -> None:
        if self.network_mode:
            return
        d = self.diag
        for ev in self.rx.process(disc):
            if ev.kind == "header":
                h = D.Header.from_bytes(ev.data)
                d["headers_ok"] += 1
                self._note_polarity()
                self._start_over(h)
            elif ev.kind == "voice":
                if self.status.state != "rx":                 # joined without a header
                    d["late_entry"] += 1
                    self._note_polarity()
                    self._start_over(None)
                d["frames_rx"] += 1
                self._over_frames += 1
                d["last_quality"] = round(ev.quality, 2)
                self.status.signal_quality = min(1.0, ev.quality)
                self.slow_rx.add(ev.slow, ev.index)
                self._late_heard()
                self._last_frame = time.monotonic()
                pcm = self._ambe("decode", ev.data)
                if pcm is None:
                    d["ambe_missing"] += 1
                    continue
                if pcm is not None:
                    self.play_voice(pcm)
            elif ev.kind in ("end", "lost"):
                if ev.kind == "lost":
                    d["syncs_lost"] += 1
                t = self._dec_times
                timing = (f", AMBE decode avg {1000 * sum(t) / len(t):.1f} ms max {1000 * max(t):.1f} ms"
                          if t else "")
                log.info("D-STAR over %s: %d voice frames received (%s)%s, late frames dropped %d",
                         "ended" if ev.kind == "end" else "lost", self._over_frames,
                         "no AMBE stick, no audio" if self._dev() is None else "decoded", timing,
                         d.get("late_drops", 0))
                msg = self.slow_rx.message()
                if msg:
                    # a repeater's reply to us carries its verdict here (MMDVMHost: "BER: 1.2%",
                    # or why it was refused)
                    log.info("D-STAR slow-data text: %r", msg)
                self._over_frames = 0
                self._dec_times = []
                self.status.state = "idle"
                self._rx_header = None
                self.new_over()

    MAX_DECODE_LAG = 0.3       # s: a frame waiting longer than this is dropped, not played late

    def _queue_decode(self, ambe9: bytes) -> None:
        if self._dec_thread is None or not self._dec_thread.is_alive():
            self._dec_thread = threading.Thread(target=self._decoder, name="dstar-ambe-dec", daemon=True)
            self._dec_thread.start()
        try:
            self._decq.put_nowait((time.monotonic(), ambe9))
        except queue.Full:
            self.diag["late_drops"] = self.diag.get("late_drops", 0) + 1

    def _decoder(self) -> None:
        while True:
            item = self._decq.get()
            if item is None:
                return
            queued, ambe = item
            if time.monotonic() - queued > self.MAX_DECODE_LAG:
                self.diag["late_drops"] = self.diag.get("late_drops", 0) + 1
                continue
            t0 = time.monotonic()
            pcm = self._ambe("decode", ambe)
            self._dec_times.append(time.monotonic() - t0)
            if pcm is None:
                self.diag["ambe_missing"] += 1
                continue
            self.play_voice(pcm)

    def flush_decoder(self, timeout: float = 2.0) -> None:
        """Tests: wait until queued frames are decoded."""
        end = time.monotonic() + timeout
        while self._decq.qsize() and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.02)

    def net_dstar_header(self, h: D.Header) -> None:
        """A header from the reflector (asyncio thread): who is talking."""
        if not self.network_mode or self.transmitting:
            return
        self.status.state = "net-rx"
        my = _clean_call(h.my1) + (("/" + _clean_call(h.my2)) if _clean_call(h.my2) else "")
        self.heard(my, _clean_call(h.rpt2) or _clean_call(h.ur))
        log.info("D-STAR network: MY %s/%s UR %s via %s", h.my1, h.my2, h.ur, h.rpt2)

    def _note_polarity(self) -> None:
        pol = self.rx.pol
        self.diag["rx_polarity"] = "inverted" if pol < 0 else "normal"
        if pol != self._heard_polarity:
            log.info("D-STAR station received with %s polarity", self.diag["rx_polarity"])
        self._heard_polarity = pol
        self.remember_polarity(pol < 0)

    def _start_over(self, h: D.Header | None) -> None:
        self.status.state = "rx"
        self.slow_rx.reset()
        self._rx_header = h
        self.new_over()
        if h is not None:
            self._heard_header(h)

    def _heard_header(self, h: D.Header) -> None:
        my = _clean_call(h.my1) + (("/" + _clean_call(h.my2)) if _clean_call(h.my2) else "")
        self.heard(my, _clean_call(h.ur))
        log.info("D-STAR header: MY %s/%s UR %s RPT1 %s RPT2 %s (rx polarity %s)", h.my1, h.my2, h.ur,
                 h.rpt1, h.rpt2, self.diag.get("rx_polarity", "?"))
        self._learn_repeater(h)

    def _learn_repeater(self, h: D.Header) -> None:
        """In duplex, remember the repeater from its own transmissions: the RPT field with a
        module letter (A-E) is the repeater, its gateway is the same callsign + G."""
        if self.access() != "duplex":
            return
        mod = next((f for f in (h.rpt1, h.rpt2) if len(f) == 8 and f[7] in "ABCDE"
                    and f.strip().upper() != "DIRECT" and f[:7].strip()), None)
        if mod is None:
            return
        mod = mod.upper()
        gw = mod[:7] + "G"
        if (mod, gw) != (self._rf("learned_rpt1", ""), self._rf("learned_rpt2", "")):
            self.ctx.config.update({"dstar": {"rf": {"learned_rpt1": mod, "learned_rpt2": gw}}})
            log.info("D-STAR duplex: repeater %r heard; transmitting with RPT1 %r RPT2 %r "
                     "(set RPT1/RPT2 on the D-STAR page to override)", mod, mod, gw)

    def _late_heard(self) -> None:
        if self._rx_header is None:
            h = self.slow_rx.header()
            if h is not None:
                self._rx_header = h
                self._heard_header(h)
        msg = self.slow_rx.message()
        if msg is not None and msg != self.status.detail:
            self.status.detail = msg

    # ---- software FM on the DIGU I/Q stream (as M17) ------------------------------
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
