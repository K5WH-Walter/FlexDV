"""VITA-49 packet handling for SmartSDR waveform audio and meters.

Layout follows the FlexRadio waveform reference implementations
(smartsdr-dsp / freedv-integrations): 28-byte header, big-endian,
audio payload = interleaved stereo float32 at 24 kHz.
"""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 24_000
RADIO_VITA_PORT = 4993              # radio's waveform VITA port
DISCOVERY_PORT = 4992

PKT_IF_DATA_WITH_SID = 0x18
PKT_EXT_DATA_WITH_SID = 0x38

FLEX_OUI = 0x001C2D
AUDIO_CLASS_ID = (FLEX_OUI << 32) | 0x534C03E3
METER_CLASS_ID = (FLEX_OUI << 32) | 0x534C8002
DISCOVERY_CLASS_ID = (FLEX_OUI << 32) | 0x534CFFFF
DISCOVERY_STREAM_ID = 0x00000800
METER_STREAM_ID = 0x88000000

STREAM_BITS_IN = 0x80000000
STREAM_BITS_METER = 0x08000000
STREAM_BITS_WAVEFORM = 0x01000000
STREAM_BITS_MASK = STREAM_BITS_IN | STREAM_BITS_METER | STREAM_BITS_WAVEFORM

HEADER = struct.Struct(">BBHIQIQ")   # 28 bytes
HEADER_SIZE = HEADER.size


@dataclass
class VitaPacket:
    packet_type: int
    seq: int
    stream_id: int
    class_id: int
    payload: bytes
    ts_int: int = 0
    ts_frac: int = 0

    @property
    def is_waveform_in(self) -> bool:
        return (self.stream_id & STREAM_BITS_MASK) == (STREAM_BITS_WAVEFORM | STREAM_BITS_IN)

    @property
    def is_tx_audio(self) -> bool:
        """Bit 0 of the stream id set = microphone (transmit) audio."""
        return bool(self.stream_id & 1)

    def mono(self) -> np.ndarray:
        stereo = np.frombuffer(self.payload, dtype=">f4")
        return stereo[0::2].astype(np.float32)


def parse(data: bytes) -> VitaPacket | None:
    if len(data) < HEADER_SIZE:
        return None
    ptype, tstype, length, sid, cid, ti, tf = HEADER.unpack_from(data)
    if (cid >> 32) & 0xFFFFFF != FLEX_OUI:
        return None
    end = min(len(data), length * 4)
    return VitaPacket(ptype, tstype & 0x0F, sid, cid, bytes(data[HEADER_SIZE:end]), ti, tf)


class AudioPacketizer:
    """Builds outbound audio packets for one stream id."""

    def __init__(self, stream_id: int):
        self.stream_id = stream_id
        self.seq = 0

    def build(self, samples: np.ndarray, radio_ts: tuple[int, int] | None = None) -> bytes:
        """Waveform streams are complex I/Q at 24 kSPS (I in the first word of each
        pair, Q in the second).  Complex input goes out as I/Q; real input is
        duplicated into both words, as freedv-flex sends its audio."""
        x = np.asarray(samples)
        pairs = np.empty(len(x) * 2, dtype=np.float32)
        if np.iscomplexobj(x):
            pairs[0::2], pairs[1::2] = x.real, x.imag
        else:
            pairs[0::2] = pairs[1::2] = x
        stereo = np.clip(pairs, -1.0, 1.0).astype(">f4").tobytes()
        length_words = (HEADER_SIZE + len(stereo)) // 4
        if radio_ts is not None:
            # the radio's own format (TSI 1 = UTC seconds, TSF 2 = real-time picoseconds) and
            # the timestamp of the radio packet this one answers (DMR repeater experiment)
            tstype = (0x1 << 6) | (0x2 << 4) | (self.seq & 0x0F)
            ti, tf = int(radio_ts[0]) & 0xFFFFFFFF, int(radio_ts[1]) & 0xFFFFFFFFFFFFFFFF
        else:
            # as sent since v0.1 (the fields say TSI 2 / TSF 1, which doesn't match the Pi
            # time in them; left alone because every mode works with it)
            tstype = (((0x02 << 2) | 0x01) << 4) | (self.seq & 0x0F)
            now = time.time_ns()
            ti, tf = now // 1_000_000_000, (now % 1_000_000_000) * 1000
        self.seq = (self.seq + 1) & 0x0F
        hdr = HEADER.pack(PKT_IF_DATA_WITH_SID, tstype, length_words, self.stream_id,
                          AUDIO_CLASS_ID, ti, tf)
        return hdr + stereo


def build_meter(meter_id: int, value: float, scale: int = 128) -> bytes:
    """Waveform meter packet (e.g. signal quality / BER shown in SmartSDR)."""
    raw = int(round(value * scale)) & 0xFFFF
    payload = struct.pack(">HH", meter_id, raw)
    length_words = (HEADER_SIZE + len(payload)) // 4
    hdr = HEADER.pack(PKT_EXT_DATA_WITH_SID, 0, length_words, METER_STREAM_ID,
                      METER_CLASS_ID, 0, 0)
    return hdr + payload


def parse_discovery(pkt: VitaPacket) -> dict[str, str] | None:
    if pkt.stream_id != DISCOVERY_STREAM_ID or pkt.class_id != DISCOVERY_CLASS_ID:
        return None
    text = pkt.payload.split(b"\x00", 1)[0].decode("ascii", "replace")
    out = {}
    for tok in text.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out
