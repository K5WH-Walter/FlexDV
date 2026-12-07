"""System Fusion (YSF) DN mode over a DIGU slice: C4FM 4800 sym/s with the FM
done in software (as M17 and D-STAR), AMBE+2 voice on the DVSI stick.

RF TX: mic -> DV3000 (AMBE+2 2450, 49 bits) -> 5 frames per 100 ms YSF frame
       -> C4FM (RRC 0.2, +-2.7/0.9 kHz) -> FM at +5 kHz -> XIT -5 kHz.
RF RX: waveform stream -> FM discriminator -> 4FSK sync/frames -> FICH ->
       header callsigns / DN voice -> DV3000 -> speaker.
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from . import ysflib as Y
from .ambe_base import AmbeEngine
from .fsk4 import FskDemodulator, FskModulator

log = logging.getLogger("flexdv.ysf")

HZ_PER_UNIT = 1800.0          # FskModulator level 1.5 -> outer symbols +-2.7 kHz (MMDVM YSF high deviation)
SYNC_WORD = 0xD471C9634D
FICH_ACCEPT = 60.0            # soft Viterbi metric (+CRC): good frames measured <= 62 at heavy noise, noise >= 67


def rrc_taps(alpha: float = 0.2, sps: int = 5, span: int = 9) -> np.ndarray:
    n = np.arange(-span * sps // 2, span * sps // 2 + 1) / sps
    h = np.zeros(len(n))
    for i, t in enumerate(n):
        if abs(t) < 1e-9:
            h[i] = 1 - alpha + 4 * alpha / np.pi
        elif abs(abs(t) - 1 / (4 * alpha)) < 1e-9:
            h[i] = alpha / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
                                          + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha)))
        else:
            h[i] = (np.sin(np.pi * t * (1 - alpha)) + 4 * alpha * t * np.cos(np.pi * t * (1 + alpha))) / \
                   (np.pi * t * (1 - (4 * alpha * t) ** 2))
    return (h / np.sqrt(np.sum(h ** 2))).astype(np.float32)


RRC_02 = rrc_taps()


class YsfEngine(AmbeEngine):
    short, name, config_key, profile = "YSF", "System Fusion", "ysf", "YSF"
    underlying = "DIGU"
    symbol_rate = 4800
    rx_filter = (200, 10000)
    tx_filter = (100, 10000)
    default_mic_gain_db = -25.0      # K5WH: far over-driven at 0 dB; -25 dB judged best on air

    def __init__(self, ctx):
        super().__init__(ctx)
        from ..dsp import FmSubcarrier
        self.fm = FmSubcarrier(fc=float(self._rf("offset_hz", 5000)), hz_per_unit=HZ_PER_UNIT, amp=0.7)
        sync = {SYNC_WORD: Y.SYNC_SYMBOLS_REF}
        self.demods = {pol: FskDemodulator(RRC_02, 5, sync, Y.FRAME_SYMBOLS - Y.SYNC_SYMBOLS,
                                           threshold=0.75, invert=pol) for pol in (False, True)}
        self._pol: bool | None = None          # receive polarity once a FICH has decoded
        self._pol_time = 0.0
        self.mod = FskModulator(RRC_02, 5, level=1.5)
        self._tx_ambe: list[bytes] = []
        self._fn = 0
        self._silence: bytes | None = None
        self._rx_src = ""
        self._over_frames = 0
        self._decq: "queue.Queue" = queue.Queue(maxsize=200)
        self._dec_thread: threading.Thread | None = None
        self._dec_times: list[float] = []
        self.diag.update({"fich_ok": 0, "fich_bad": 0, "headers_ok": 0, "voice_frames": 0, "late_entry": 0,
                          "rx_polarity": "?", "ambe_missing": 0, "late_drops": 0})

    def _rf(self, key, default=None):
        return self.ctx.config.get("ysf", "rf", key, default=default)

    def implemented(self) -> dict:
        return {"rf_tx": True, "rf_rx": True, "net_tx": True, "net_rx": True}

    # ---- transmit --------------------------------------------------------------
    def _fich(self, fi: int, fn: int = 0) -> Y.Fich:
        return Y.Fich(fi=fi, fn=fn, ft=6, dt=self._dt(), dgid=int(self._rf("dg_id_tx", 0) or 0) & 0x7F)

    # ---- VW (Voice Wide): IMBE full rate, the P25 vocoder, done in software -------------
    _vw_tx = False
    _imbe_enc = _imbe_dec = None
    _imbe_silence = None

    def _dt(self) -> int:
        return Y.DT_VW if self._vw_tx else Y.DT_VD2

    def _imbe(self) -> bool:
        if self._imbe_enc is not None:
            return True
        try:
            from .imbelib import Vocoder
            self._imbe_enc, self._imbe_dec = Vocoder(), Vocoder()
            return True
        except OSError as e:
            if time.monotonic() - getattr(self, "_imbe_warned", 0.0) > 60:
                self._imbe_warned = time.monotonic()
                log.error("Fusion VW: IMBE vocoder unavailable (%s); transmitting DN", e)
            return False

    def _vw_payload(self, imbe5: list[bytes]) -> bytes:
        """Five 20 ms IMBE frames, each with its FEC (18 bytes), as DroidStar and YSF2P25."""
        from . import p25lib as P
        return b"".join(Y.bytes_msb(P.imbe_encode(v)) for v in imbe5)

    def tx_inverted(self) -> bool:
        mode = str(self._rf("tx_polarity", "auto")).lower()
        if mode in ("inverted", "normal"):
            return mode == "inverted"
        # v0.5.3 used the receiver's lock, which is dropped after 10 s of silence:
        # the next transmission went out "normal" and the Yaesu stopped decoding.
        return self.learned_inverted()

    def _netcli(self):
        cli = self.ctx.net.client("YSF") if getattr(self.ctx, "net", None) else None
        return cli if cli is not None and getattr(cli, "connected", False) else None

    def on_tx_start(self) -> None:
        self._tx_ambe, self._fn = [], 0
        self._net, self._net_n = None, 0
        self._vw_tx = str(self.ctx.config.get("ysf", "voice_mode", default="dn")).lower() == "vw" and self._imbe()
        if self.network_mode:
            cli = self.ctx.net.client("YSF") if getattr(self.ctx, "net", None) else None
            if cli is None or not getattr(cli, "connected", False):
                state = getattr(cli, "state", "not started") if cli is not None else "not started"
                self.status.detail = f"Not transmitting: not linked to the Fusion reflector ({state})"
                log.warning("Fusion network transmit: not linked (%s)", state)
                return
            self._net = cli
            me = self.ctx.callsign
            self._net_send(Y.frame(Y.Fich(fi=Y.FI_HEADER, fn=0, ft=6, dt=self._dt(), dgid=0),
                                   Y.header_payload("ALL", me)))
            self.status.detail = f"TX {me} -> {self.ctx.config.get('ysf', 'network', 'reflector', default='')}"
            self.tx_heard(me, self.ctx.config.get('ysf', 'network', 'reflector', default=''))
            log.info("Fusion network TX %s -> reflector %s:%d", me, cli.host, cli.port)
            return
        me = self.ctx.callsign
        self.mod = FskModulator(RRC_02, 5, level=1.5 * 10 ** (float(self._rf("tx_level_db", 0.0)) / 20),
                                invert=self.tx_inverted())
        # at least 400 ms: frames only leave in 100 ms pieces, and microphone audio from the
        # radio arrives up to ~100 ms late; 200 ms ran dry and K5WH's MMDVM lost the frame spacing
        pre = int(max(400.0, float(self._rf("preamble_ms", 400))) * 1.2)       # bytes of 0x77, 1200/s
        hdr = Y.frame(self._fich(Y.FI_HEADER), Y.header_payload(self._dest(), me))
        self.modulator.write(self.mod(Y.bytes_to_symbols(b"\x77" * pre + hdr)))
        self.status.detail = f"TX {me} (DG-ID {self._rf('dg_id_tx', 0)})"
        self.tx_heard(me, f"DG-ID {self._rf('dg_id_tx', 0)}")
        log.info("Fusion TX header %s -> %s, DG-ID %s, polarity %s, voice %s", me, self._dest(),
                 self._rf("dg_id_tx", 0), "inverted" if self.tx_inverted() else "normal",
                 "VW (IMBE full rate)" if self._vw_tx else "DN")

    def _rid(self) -> str:
        return (str(self._rf("radio_id", "FLXDV")).upper() + "     ")[:5]

    def _dest(self) -> str:
        """What Yaesu radios put in the destination field: ***** plus their radio ID
        (seen from K5WH's radio as *****H5LBU; YSF2DMR does the same)."""
        return "*****" + self._rid()

    # DT1 as a Yaesu radio sends it in frame 6 (YSF2DMR's default, taken from a real radio)
    DT1 = bytes((1, 34, 97, 95, 43, 3, 17, 0, 0, 0))

    def _dch_for(self, fn: int) -> bytes:
        return {0: Y.callsign(self._dest()), 1: Y.callsign(self.ctx.callsign),
                5: ("     " + self._rid()).encode("ascii", "replace"), 6: self.DT1}.get(fn, Y.callsign(""))

    def _silence49(self) -> bytes:
        if self._vw_tx:
            if self._imbe_silence is None:
                self._imbe_silence = self._imbe_enc.encode(np.zeros(160, dtype=np.float32))
            return self._imbe_silence
        if self._silence is None:
            s = self._ambe("encode", np.zeros(160, dtype=np.float32))
            if s is not None and len(s) == 7:
                self._silence = s
        return self._silence or bytes(7)

    _net = None
    _net_n = 0

    def _net_send(self, frame120: bytes, end: bool = False) -> None:
        if self._net is not None:
            self._net.send_frame(frame120, self._net_n, end=end)
            self._net_n += 1

    def encode_voice(self, pcm8k: np.ndarray) -> None:
        if self.network_mode and self._net is None:
            return
        if self._vw_tx:
            a = self._imbe_enc.encode(pcm8k)
        else:
            a = self._ambe("encode", pcm8k)
            if a is None or len(a) != 7:
                self.diag["ambe_missing"] += 1
                a = self._silence49()
        self._tx_ambe.append(a)
        if len(self._tx_ambe) == 5:
            self._send_vd2()

    def _send_vd2(self) -> None:
        ambe, self._tx_ambe = self._tx_ambe[:5], self._tx_ambe[5:]
        if self._net is not None:
            fich = Y.Fich(fi=Y.FI_COMM, fn=self._fn, ft=6, dt=self._dt(), dgid=0)
            dch = {0: Y.callsign("ALL"), 1: Y.callsign(self.ctx.callsign)}.get(self._fn, self._dch_for(self._fn))
            self._net_send(Y.frame(fich, self._vw_payload(ambe) if self._vw_tx else Y.vd2_payload(dch, ambe)))
        else:
            payload = self._vw_payload(ambe) if self._vw_tx else Y.vd2_payload(self._dch_for(self._fn), ambe)
            f = Y.frame(self._fich(Y.FI_COMM, self._fn), payload)
            self.modulator.write(self.mod(Y.bytes_to_symbols(f)))
        self._fn = (self._fn + 1) % 7

    def on_tx_end(self) -> None:
        if self.network_mode:
            if self._net is not None:
                if self._tx_ambe:
                    self._tx_ambe += [self._silence49()] * (5 - len(self._tx_ambe))
                    self._send_vd2()
                self._net_send(Y.frame(Y.Fich(fi=Y.FI_TERM, fn=0, ft=6, dt=self._dt(), dgid=0),
                                       Y.header_payload("ALL", self.ctx.callsign)), end=True)
                log.info("Fusion network TX ended: %d frames sent", self._net_n)
                self._net = None
            return
        if self._tx_ambe:
            self._tx_ambe += [self._silence49()] * (5 - len(self._tx_ambe))
            self._send_vd2()
        term = Y.frame(self._fich(Y.FI_TERM), Y.header_payload(self._dest(), self.ctx.callsign))
        self.modulator.write(self.mod(Y.bytes_to_symbols(term)))
        self.modulator.write(self.mod.flush())

    # ---- receive ------------------------------------------------------------------
    def demodulate(self, disc: np.ndarray) -> None:
        if self.network_mode:
            return
        if self._pol is not None and time.monotonic() - self._pol_time > 10:
            self._pol = None                       # no frames for a while: try both again
        for pol, demod in self.demods.items():
            if self._pol is not None and pol != self._pol:
                continue
            for fr in demod.process(disc):
                self._frame(pol, fr.payload)

    def _frame(self, pol: bool, sym: np.ndarray) -> None:
        self._frame_soft(pol, Y.symbols_to_soft_bits(sym))   # 920 soft bits: FICH 200 + payload 720

    def net_ysf(self, frame120: bytes, src: str, end: bool) -> None:
        """A frame from the reflector (asyncio thread): the same decoding as a frame off the air."""
        if not self.network_mode or self.transmitting or len(frame120) < 120:
            return
        soft = Y.bits_msb(bytes(frame120[5:120])).astype(np.float32) * 2 - 1
        if self.status.state != "rx" and src:
            self._net_src = src
        self._frame_soft(None, soft)
        if end and self.status.state == "rx":
            self._end_over()

    _net_src = ""

    def _frame_soft(self, pol, soft: np.ndarray) -> None:
        d = self.diag
        fich, metric = Y.fich_decode(soft[:200])
        if fich is None or metric > FICH_ACCEPT:
            d["fich_bad"] += 1
            return
        d["fich_ok"] += 1
        if pol is not None:                        # off the air: learn the polarity
            if self._pol != pol:
                d["rx_polarity"] = "inverted" if pol else "normal"
                log.info("Fusion station received with %s polarity", d["rx_polarity"])
            self._pol, self._pol_time = pol, time.monotonic()
            self.remember_polarity(bool(pol))
            want = int(self._rf("dg_id_rx", 0) or 0)
            if want and fich.dgid != want:
                return
        payload = soft[200:]
        if fich.fi == Y.FI_HEADER:
            calls, _ = Y.header_decode(payload)
            d["headers_ok"] += 1
            self._start_over(calls[1] if calls else "", calls[0] if calls else "", fich.dgid)
        elif fich.fi == Y.FI_COMM and fich.dt == Y.DT_VD2:
            if self.status.state != "rx":
                d["late_entry"] += 1
                self._start_over("" if pol is not None else self._net_src, "", fich.dgid)
            dch, ambe, _ = Y.vd2_decode(payload)
            if dch is not None and fich.fn == 1 and not self._rx_src:
                self._rx_src = dch.decode("ascii", "replace").strip()
                if self._rx_src:
                    self.heard(self._rx_src, f"DG-ID {fich.dgid}")
            d["voice_frames"] += 1
            self._over_frames += 1
            self.status.signal_quality = 1.0
            for a in ambe:
                self._queue_decode(a)
        elif fich.fi == Y.FI_COMM and fich.dt == Y.DT_VW:
            self._vw_frame(fich, payload, pol)
        elif fich.fi == Y.FI_TERM:
            self._end_over()

    def _vw_frame(self, fich, payload: np.ndarray, pol) -> None:
        """VW: five IMBE frames (18 bytes each) - except the first frame of a 2-frame
        superframe (FN 0, FT 1), which carries data and two voice frames (MMDVMHost)."""
        from . import p25lib as P
        d = self.diag
        if self.status.state != "rx":
            d["late_entry"] += 1
            self._start_over("" if pol is not None else self._net_src, "", fich.dgid)
        bits = (np.asarray(payload) > 0).astype(np.uint8)
        first = 3 if (fich.fn == 0 and fich.ft == 1) else 0
        d["voice_frames"] += 1
        d["vw_frames"] = d.get("vw_frames", 0) + 1
        self._over_frames += 1
        self.status.signal_quality = 1.0
        for k in range(first, 5):
            v, _ = P.imbe_decode(bits[144 * k:144 * (k + 1)])
            self._queue_decode(v)

    def _end_over(self) -> None:
        d = self.diag
        t = self._dec_times
        dev = self._dev()
        log.info("Fusion over ended from %s: %d frames%s, AMBE %s, stick replies missing %d",
                 self._rx_src or "?", self._over_frames,
                 f", AMBE decode avg {1000 * sum(t) / len(t):.1f} ms" if t else "",
                 (getattr(dev, "rate_note", "") or "rate ?") if dev else "no stick", d["ambe_missing"])
        self.status.state = "idle"
        self._over_frames, self._dec_times = 0, []
        self.new_over()

    def _start_over(self, src: str, dest: str, dgid: int) -> None:
        self.status.state = "rx"
        self._rx_src = src
        self._over_frames = 0
        self.new_over()
        if dest.startswith("*****") or not dest:
            dest = f"DG-ID {dgid}"                 # Yaesu radios send ***** + their radio ID here
        if src:
            self.heard(src, dest)
            log.info("Fusion header: %s -> %s, DG-ID %d", src, dest, dgid)

    # ---- AMBE decoding on its own thread (as D-STAR) ------------------------------------
    MAX_DECODE_LAG = 0.3

    def _queue_decode(self, ambe7: bytes) -> None:
        if self._dec_thread is None or not self._dec_thread.is_alive():
            self._dec_thread = threading.Thread(target=self._decoder, name="ysf-ambe-dec", daemon=True)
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
            if len(ambe) == 11:                     # VW: IMBE, in software
                pcm = self._imbe_dec.decode(ambe) if self._imbe() else None
            else:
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
