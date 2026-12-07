"""M17 mode: Codec2 3200 voice, 4FSK 4800 sym/s, fully open.

RF:      Flex mic -> Codec2 -> libm17 framing -> 4FSK -> Q5 transverter
Network: Flex mic -> Codec2 -> M17 reflector (mrefd/URF) over UDP 17000
No AMBE stick needed.
"""
from __future__ import annotations

import logging
import random
import re
import time

import numpy as np

from . import m17lib
from .base import ModeEngine
from .codec2 import Codec2
from .fsk4 import FskDemodulator, FskModulator

log = logging.getLogger("flexdv.m17")

# Stream frames are accepted up to this Viterbi path metric (garbage is ~2 M+).
# v0.3.5/0.3.6 muted frames above 0.9/1.25 M: off the air that silenced ~14% of
# usable frames ("broken up"), so borderline frames are played again (as v0.3.4).
ACCEPT_METRIC = 1_400_000
# measured: good LSFs <= 2.2e6 at heavy noise, noise-only LSFs >= 2.27e6
LSF_ACCEPT_METRIC = 2_000_000
_CALL_RE = re.compile(r"^(?=[A-Z0-9/-]*[0-9])(?=[A-Z0-9/-]*[A-Z])[A-Z0-9]{1,3}/?[A-Z0-9]{2,7}(?:[-/ ][A-Z0-9]{1,3})?$")


def plausible_call(cs: str) -> bool:
    """Amateur callsign shape: letters and at least one digit, optional /P, -SSID or module."""
    cs = cs.strip().upper()
    return 3 <= len(cs) <= 9 and bool(_CALL_RE.match(cs))
# A frame lost in the middle of a transmission is concealed by replaying the
# previous 40 ms at half level, if the last good frame was this recent (s).
CONCEAL_WINDOW = 0.25


class M17Engine(ModeEngine):
    """M17 over a DIGU slice with the FM done in software.

    The waveform streams are complex I/Q at 24 kSPS.  The M17 FM signal is
    generated (and demodulated) here on an offset of `m17.rf.offset_hz`
    (default 5 kHz) above the slice frequency, so it fits inside the radio's
    one-sided ~10 kHz transmit passband.  Tune the slice that far BELOW the
    M17 channel.
    """
    short, name, config_key = "M17", "M17", "m17"
    underlying = "DIGU"
    symbol_rate = 4800
    rx_filter = (200, 10000)        # slice filter: covers channel at +5 kHz +/- 4.5 kHz
    tx_filter = (100, 10000)        # radio's global transmit filter while M17 is selected
    needs_ambe = False

    def __init__(self, ctx):
        super().__init__(ctx)
        self.c2tx, self.c2rx = Codec2(), Codec2()
        taps = m17lib.RRC_5 / np.sqrt(5)          # libm17 taps carry gain sqrt(sps)
        r = ctx.config.get("radio", default={})
        self.mod = FskModulator(m17lib.RRC_5, 5, level=1.5, invert=bool(r.get("tx_invert")))
        # Receive polarity of the Flex DFM path is not known in advance, and
        # M17's LSF and stream syncs are exact inverses, so run a demodulator
        # for each polarity and keep only frames that pass FEC/CRC checks.
        syncs = {m17lib.SYNC_LSF: m17lib.sync_symbols(m17lib.SYNC_LSF),
                 m17lib.SYNC_STR: m17lib.sync_symbols(m17lib.SYNC_STR)}
        self.demods = {pol: FskDemodulator(taps, 5, syncs, m17lib.SYM_PER_PLD, threshold=0.75, invert=pol)
                       for pol in (False, True)}
        self.diag.update({"sync_hits": 0, "lsf_ok": 0, "lsf_bad": 0, "frames_ok": 0, "frames_bad": 0,
                          "best_sync": 0.0, "rx_polarity": "?", "tx_level": self.mod.level})
        from ..dsp import FmSubcarrier
        self.fm = FmSubcarrier(fc=float(ctx.config.get("m17", "rf", "offset_hz", default=5000)),
                               hz_per_unit=1600.0, amp=0.7)
        self._pol_time = 0.0
        self._last_pcm: np.ndarray | None = None
        self._last_good = 0.0
        self._half: bytes | None = None
        self._fn = 0
        self._lsf = None
        self._stream_id = 0
        self._rx_lich: dict[int, bytes] = {}
        self._rx_lsf_ok = False

    def implemented(self) -> dict:
        return {"rf_tx": True, "rf_rx": True, "net_tx": True, "net_rx": True}

    def _client(self):
        return self.ctx.net.client("M17") if self.ctx.net else None

    # ---- transmit -----------------------------------------------------
    def on_tx_start(self) -> None:
        c = self.ctx.config.get("m17", default={})
        if self.network_mode:
            refl = c["network"]
            dst = f"{refl['reflector']} {refl['module']}".upper()
        else:
            dst = (c["rf"].get("destination") or "@ALL").upper()
        self._lsf = m17lib.make_lsf(self.ctx.callsign, dst, int(c["rf"].get("can", 0)))
        self._fn, self._half = 0, None
        self._stream_id = random.randint(1, 0xFFFF)
        self.status.detail = f"TX {self.ctx.callsign} -> {dst}"
        self.tx_heard(self.ctx.callsign, dst)
        if not self.network_mode:
            self.modulator.write(self.mod(np.concatenate([m17lib.preamble(), m17lib.lsf_frame(self._lsf)])))

    def encode_voice(self, pcm8k: np.ndarray) -> None:
        bits = self.c2tx.encode(pcm8k)
        if self._half is None:
            self._half = bits
            return
        self._send_frame(self._half + bits, last=False)
        self._half = None

    def _send_frame(self, payload16: bytes, last: bool) -> None:
        fn = self._fn | (0x8000 if last else 0)
        if self.network_mode:
            cli = self._client()
            if cli:
                cli.send_voice(self._stream_id, self._lsf, fn, payload16)
        else:
            sym = m17lib.stream_frame(payload16, self._lsf, self._fn % 6, fn)
            self.modulator.write(self.mod(sym))
        self._fn = (self._fn + 1) & 0x7FFF

    def on_tx_end(self) -> None:
        if self._lsf is None:
            return
        silence = self.c2tx.encode(np.zeros(160, dtype=np.float32))
        self._send_frame((self._half or silence) + silence, last=True)
        self._half = None
        if not self.network_mode:
            self.modulator.write(self.mod(m17lib.eot()))
            self.modulator.write(self.mod.flush())

    # ---- receive (RF) ---------------------------------------------------
    def demodulate(self, disc: np.ndarray) -> None:
        d = self.diag
        # Once a valid frame has shown the polarity, run only that demodulator
        # (halves the CPU); go back to trying both after 10 s without frames.
        locked = d["rx_polarity"] if time.monotonic() - self._pol_time < 10 else "?"
        for inverted, demod in self.demods.items():
            if locked != "?" and inverted != (locked == "inverted"):
                continue
            for fr in demod.process(disc):
                d["sync_hits"] += 1
                d["best_sync"] = max(0.99 * d["best_sync"], fr.score)
                if fr.sync == m17lib.SYNC_LSF:
                    lsf, err = m17lib.decode_lsf(fr.payload)
                    # weak sync, poor Viterbi path or an unlikely callsign = lucky CRC on noise
                    if (fr.score < 0.85 or err > LSF_ACCEPT_METRIC or not m17lib.lsf_crc_ok(lsf)
                            or not plausible_call(m17lib.callsign(lsf.src))):
                        d["lsf_bad"] += 1
                        continue
                    d["lsf_ok"] += 1
                    d["rx_polarity"] = "inverted" if inverted else "normal"
                    self._pol_time = time.monotonic()
                    self._rx_lsf_ok = True
                    self._rx_lich.clear()
                    self.new_over()
                    self.status.state = "rx"
                    self.heard(m17lib.callsign(lsf.src), m17lib.callsign(lsf.dst), fr.score)
                else:
                    data, lich, fn, cnt, err = m17lib.decode_stream(fr.payload)
                    # a valid LICH counter (0-5) happens by chance 3 times in 4 on noise,
                    # so the Viterbi path metric is the real test
                    if cnt > 5 or err > ACCEPT_METRIC:
                        d["frames_bad"] += 1
                        self._conceal()
                        continue
                    d["frames_ok"] += 1
                    d["rx_polarity"] = "inverted" if inverted else "normal"
                    self._pol_time = time.monotonic()
                    self.status.state = "rx"
                    self.status.signal_quality = fr.score
                    self._late_entry(cnt, lich)
                    d["last_metric"] = int(err)
                    pcm = np.concatenate([self.c2rx.decode(data[:8]), self.c2rx.decode(data[8:])])
                    self._last_pcm, self._last_good = pcm, time.monotonic()
                    self.play_voice(pcm)
                    if fn & 0x8000:
                        self.status.state = "idle"
                        self._rx_lsf_ok = False
                        demod.locked_phase = None
                        self.new_over()

    def _conceal(self) -> None:
        """Lost frame inside a transmission: repeat the last 40 ms at half level
        rather than leave a gap (simple packet-loss concealment)."""
        if self._last_pcm is not None and time.monotonic() - self._last_good < CONCEAL_WINDOW:
            self.diag["frames_concealed"] = self.diag.get("frames_concealed", 0) + 1
            self.play_voice(self._last_pcm * 0.5)
            self._last_pcm = self._last_pcm * 0.5        # fade further if several are lost

    def _late_entry(self, cnt: int, lich: bytes) -> None:
        """Rebuild the LSF from LICH chunks if we missed the header."""
        if self._rx_lsf_ok or cnt > 5:
            return
        self._rx_lich[cnt] = lich
        if len(self._rx_lich) == 6:
            lsf = m17lib.LSF.from_bytes(b"".join(self._rx_lich[i] for i in range(6)))
            if m17lib.lsf_crc_ok(lsf) and plausible_call(m17lib.callsign(lsf.src)):
                self._rx_lsf_ok = True
                self.heard(m17lib.callsign(lsf.src), m17lib.callsign(lsf.dst))
            self._rx_lich.clear()

    # ---- receive (network) ---------------------------------------------
    def net_voice(self, src: str, dst: str, fn: int, payload16: bytes) -> None:
        if not self.network_mode or self.transmitting:
            return
        self.status.state = "net-rx"
        self.heard(src, dst)
        self.play_voice(np.concatenate([self.c2rx.decode(payload16[:8]), self.c2rx.decode(payload16[8:])]))
        if fn & 0x8000:
            self.status.state = "idle"

    # ---- software FM on the DIGU I/Q stream --------------------------------
    def shape_tx(self, baseband):
        return self.fm.modulate_iq(baseband) if len(baseband) else baseband

    def shape_rx(self, audio):
        return self.fm.demodulate(audio)

    def channel_offset_hz(self) -> float:
        """Where the M17 channel sits relative to the slice (dial) frequency."""
        return 0.0 if self.dial_is_channel() else self.fm.fc

    def dial_is_channel(self) -> bool:
        return bool(self.ctx.config.get("m17", "rf", "dial_is_channel", default=True))

    def xit_hz(self) -> int:
        """Transmit offset that puts our +fc signal on the dial frequency (0 = leave XIT alone)."""
        return -int(round(self.fm.fc)) if self.dial_is_channel() else 0

    def rit_hz(self) -> int:
        """Receive offset for the waveform stream, which (like TX) needs the signal at
        +fc in its one-sided passband.  DAX IQ demodulates at the dial and needs none."""
        return -int(round(self.fm.fc)) if self.dial_is_channel() else 0

    def wants_daxiq(self) -> bool:
        c = self.ctx.config
        return (not self.network_mode and not self.ctx.extra.get("in_radio")
                and c.get("m17", "rf", "rx_source", default="daxiq") == "daxiq")
