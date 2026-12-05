"""Common base for the AMBE modes (DMR, D-STAR, Fusion, NXDN)."""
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
        # Finding the stick can take seconds over the network (UDP try, then the
        # relay tunnel); never do it on the radio's event loop.
        import threading

        def find():
            dev = self.ctx.ambe.locate() if self.ctx.ambe else None
            if dev is None:
                self.status.state = "error"
                self.status.detail = ("No AMBE stick found: plug it into this computer's USB, or set the "
                                      "radio's IP (stick in the radio) or an AMBEserver on the AMBE settings")
                return
            dev.set_profile(self.profile)
            if self.status.state == "error":
                self.status.state = "idle"
            self.status.detail = f"Vocoder: {self.ctx.ambe.where}"
        threading.Thread(target=find, name=f"ambe-find-{self.short}", daemon=True).start()

    def _dev(self):
        d = self.ctx.ambe.dev if self.ctx.ambe else None
        if d is None and self.ctx.ambe and self._running:
            # the stick was closed (settings change, USB hiccup): look again in the
            # background, at most every 5 s, instead of staying silent until restart
            import time
            now = time.monotonic()
            if now - getattr(self, "_relocate_at", 0.0) > 5:
                self._relocate_at = now
                self.on_activate()
            return None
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
        if not end and not self.net_hear(src, dst):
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

    def net_hear(self, src: int, dst: int) -> bool:
        """Receive filter for network calls (DMR: talkgroup chosen only)."""
        return True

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
