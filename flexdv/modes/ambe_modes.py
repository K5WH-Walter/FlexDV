"""DMR, D-Star, Fusion (YSF) and NXDN engines: AMBE vocoder on the DVSI stick.

What works today
  * vocoder plumbing: mic -> DV3000 encode, network AMBE -> DV3000 decode -> speaker
  * DMR network receive (Brandmeister DMRD bursts)
  * D-Star network receive (DExtra / XLX DSVT voice)
  * D-Star RF transmit and receive (dstar.py: GMSK over software FM)

Roadmap (README "Phase 2"): the RF air interfaces -
  D-Star GMSK + header FEC, DMR TDMA bursts + BPTC/embedded LC,
  YSF C4FM V/D mode 2, NXDN 4800 - and network transmit, which needs the
  same frame builders.  These are ports of well-known GPL code (MMDVM,
  the FlexRadio ThumbDV waveform) onto the ModeEngine interface below.
"""
from __future__ import annotations

import logging

from .ambe_base import AmbeEngine

log = logging.getLogger("flexdv.ambe")


class DmrEngine(AmbeEngine):
    short, name, config_key, profile = "DMR", "DMR", "dmr", "DMR"
    symbol_rate = 4800
    rx_filter, tx_filter = (-5000, 5000), (0, 5000)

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


from .dstar import DstarEngine  # noqa: E402

ALL = [DmrEngine, DstarEngine, YsfEngine, NxdnEngine]
