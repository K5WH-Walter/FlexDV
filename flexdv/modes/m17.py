"""M17 mode: Codec2 3200 voice, 4FSK 4800 sym/s, fully open.

RF:      Flex mic -> Codec2 -> libm17 framing -> 4FSK -> Q5 transverter
Network: Flex mic -> Codec2 -> M17 reflector (mrefd/URF) over UDP 17000
No AMBE stick needed.
"""
from __future__ import annotations

import logging
import random

import numpy as np

from . import m17lib
from .base import ModeEngine
from .codec2 import Codec2
from .fsk4 import FskDemodulator, FskModulator

log = logging.getLogger("flexdv.m17")


class M17Engine(ModeEngine):
    short, name, config_key = "M17", "M17", "m17"
    symbol_rate = 4800
    rx_filter = (-6000, 6000)       # 9 kHz occupied bandwidth
    tx_filter = (0, 6000)
    needs_ambe = False

    def __init__(self, ctx):
        super().__init__(ctx)
        self.c2tx, self.c2rx = Codec2(), Codec2()
        taps = m17lib.RRC_5 / np.sqrt(5)          # libm17 taps carry gain sqrt(sps)
        r = ctx.config.get("radio", default={})
        self.mod = FskModulator(m17lib.RRC_5, 5, level=0.25, invert=bool(r.get("tx_invert")))
        self.demod = FskDemodulator(taps, 5, {
            m17lib.SYNC_LSF: m17lib.sync_symbols(m17lib.SYNC_LSF),
            m17lib.SYNC_STR: m17lib.sync_symbols(m17lib.SYNC_STR),
        }, m17lib.SYM_PER_PLD, threshold=0.85, invert=bool(r.get("rx_invert")))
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
        for fr in self.demod.process(disc):
            if fr.sync == m17lib.SYNC_LSF:
                lsf, err = m17lib.decode_lsf(fr.payload)
                if m17lib.lsf_crc_ok(lsf):
                    self._rx_lsf_ok = True
                    self._rx_lich.clear()
                    self.status.state = "rx"
                    self.heard(m17lib.callsign(lsf.src), m17lib.callsign(lsf.dst), fr.score)
            else:
                data, lich, fn, cnt, err = m17lib.decode_stream(fr.payload)
                if err > 2_000_000 and cnt > 5:   # bad Viterbi metric and no valid LICH: false sync
                    continue
                self.status.state = "rx"
                self.status.signal_quality = fr.score
                self._late_entry(cnt, lich)
                self.play_voice(np.concatenate([self.c2rx.decode(data[:8]), self.c2rx.decode(data[8:])]))
                if fn & 0x8000:
                    self.status.state = "idle"
                    self._rx_lsf_ok = False
                    self.demod.locked_phase = None

    def _late_entry(self, cnt: int, lich: bytes) -> None:
        """Rebuild the LSF from LICH chunks if we missed the header."""
        if self._rx_lsf_ok or cnt > 5:
            return
        self._rx_lich[cnt] = lich
        if len(self._rx_lich) == 6:
            lsf = m17lib.LSF.from_bytes(b"".join(self._rx_lich[i] for i in range(6)))
            if m17lib.lsf_crc_ok(lsf):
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
