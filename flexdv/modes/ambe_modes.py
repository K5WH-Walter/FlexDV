"""DMR, D-Star, Fusion (YSF) and NXDN engines: AMBE vocoder on the DVSI stick.

What works today
  * vocoder plumbing: mic -> DV3000 encode, network AMBE -> DV3000 decode -> speaker
  * DMR network receive (Brandmeister DMRD bursts)
  * D-Star network receive (DExtra / XLX DSVT voice)

Roadmap (README "Phase 2"): the RF air interfaces -
  D-Star GMSK + header FEC, DMR TDMA bursts + BPTC/embedded LC,
  YSF C4FM V/D mode 2, NXDN 4800 - and network transmit, which needs the
  same frame builders.  These are ports of well-known GPL code (MMDVM,
  the FlexRadio ThumbDV waveform) onto the ModeEngine interface below.
"""
from __future__ import annotations

import logging
import queue

import numpy as np

from .base import ModeEngine

log = logging.getLogger("flexdv.ambe")


class AmbeEngine(ModeEngine):
    profile = ""
    underlying = "DIGU"            # same software-FM-over-I/Q plan as M17 (Phase 2)

    def __init__(self, ctx):
        super().__init__(ctx)
        self._netq: "queue.Queue[bytes]" = queue.Queue(maxsize=200)

    def on_activate(self) -> None:
        dev = self.ctx.ambe.locate() if self.ctx.ambe else None
        if dev is None:
            self.status.state = "error"
            self.status.detail = "No AMBE stick found: plug the DVSI stick into the radio or set an AMBEserver"
            return
        dev.set_profile(self.profile)
        self.status.detail = f"Vocoder: {self.ctx.ambe.where}"

    def _dev(self):
        d = self.ctx.ambe.dev if self.ctx.ambe else None
        if d is not None and d.profile != self.profile:
            d.set_profile(self.profile)
        return d

    def encode_voice(self, pcm8k: np.ndarray) -> None:
        dev = self._dev()
        if dev is None:
            return
        ambe = dev.encode(pcm8k)
        if ambe is not None:
            self.send_ambe(ambe)

    def send_ambe(self, ambe: bytes) -> None:
        """Frame and modulate (RF) or send to the network.  Phase 2."""

    def demodulate(self, disc: np.ndarray) -> None:
        """RF air-interface receive.  Phase 2."""

    # network receive path, called from the asyncio thread
    def net_ambe(self, src: int, dst: int, frames: list[bytes], end: bool) -> None:
        if not self.network_mode or self.transmitting:
            return
        if end:
            self.status.state = "idle"
            return
        self.status.state = "net-rx"
        if src:
            self.heard(str(src), str(dst))
        for f in frames:
            try:
                self._netq.put_nowait(f)
            except queue.Full:
                pass

    def background(self) -> bool:
        try:
            f = self._netq.get_nowait()
        except queue.Empty:
            return False
        dev = self._dev()
        pcm = dev.decode(f) if dev else None
        if pcm is not None:
            self.play_voice(pcm)
        return True


class DmrEngine(AmbeEngine):
    short, name, config_key, profile = "DMR", "DMR", "dmr", "DMR"
    symbol_rate = 4800
    rx_filter, tx_filter = (-5000, 5000), (0, 5000)

    def implemented(self):
        return {"rf_tx": False, "rf_rx": False, "net_tx": False, "net_rx": True}


class DstarEngine(AmbeEngine):
    short, name, config_key, profile = "DSTR", "D-STAR", "dstar", "DSTR"
    symbol_rate = 4800
    rx_filter, tx_filter = (-3500, 3500), (0, 4800)     # same as the FlexRadio ThumbDV waveform

    def implemented(self):
        return {"rf_tx": False, "rf_rx": False, "net_tx": False, "net_rx": True}


class YsfEngine(AmbeEngine):
    short, name, config_key, profile = "YSF", "System Fusion", "ysf", "YSF"
    symbol_rate = 4800
    rx_filter, tx_filter = (-6000, 6000), (0, 6000)


class NxdnEngine(AmbeEngine):
    short, name, config_key, profile = "NXDN", "NXDN", "nxdn", "NXDN"
    symbol_rate = 2400                                   # NXDN 4800 bps / 6.25 kHz
    rx_filter, tx_filter = (-3000, 3000), (0, 3000)


ALL = [DmrEngine, DstarEngine, YsfEngine, NxdnEngine]
