"""DVSI AMBE-3000 (DV3000U / ThumbDV / AMBE USB stick) driver.

One driver, two transports:
  * SerialTransport  - stick plugged into the radio's USB (or the host running us)
  * UdpTransport     - stick on another PC/Pi shared by AMBEserver (UDP, default 2460),
                       which carries the very same DV3000 packets in datagrams.

Packet format: 0x61, length(16-bit BE, excludes 4-byte header), type, fields.
"""
from __future__ import annotations

import glob
import logging
import socket
import struct
import threading
import time

import numpy as np

log = logging.getLogger("flexdv.ambe")

START = 0x61
TYPE_CTRL, TYPE_CHAN, TYPE_SPEECH = 0x00, 0x01, 0x02

# Control field IDs
F_RATET, F_RATEP, F_INIT, F_PRODID, F_VERSTRING = 0x09, 0x0A, 0x0B, 0x30, 0x31
F_RESET, F_READY, F_PARITYMODE = 0x33, 0x39, 0x3F
F_CHAND, F_SPCHD = 0x01, 0x00

# Vocoder rate per mode.  bits = channel bits per 20 ms frame.
PROFILES = {
    # D-Star: AMBE 2400 bps voice + 1200 bps FEC = 72 bits
    "DSTR": {"ratep": bytes.fromhex("0130 0763 4000 0000 0000 0048"), "bits": 72},
    # DMR: AMBE+2 2450 voice + 1150 FEC = 3600 bps, 72 bits
    "DMR": {"ratep": bytes.fromhex("0431 0754 2400 0000 0000 6F48"), "bits": 72},
    # Fusion DN / NXDN: AMBE+2 2450 without DVSI FEC (the mode applies its own) = 49 bits
    "YSF": {"ratet": 33, "bits": 49},
    "NXDN": {"ratet": 33, "bits": 49},
}

SERIAL_GLOBS = ("/dev/ttyUSB*", "/dev/ttyACM*", "/dev/serial/by-id/*")
BAUDS = (460800, 230400, 921600)


def packet(ptype: int, payload: bytes) -> bytes:
    return struct.pack(">BHB", START, len(payload), ptype) + payload


def speech_packet(pcm: np.ndarray) -> bytes:
    s = np.clip(np.asarray(pcm, dtype=np.float32) * 32767, -32768, 32767).astype(">i2")
    return packet(TYPE_SPEECH, bytes([F_SPCHD, len(s)]) + s.tobytes())


def channel_packet(bits: int, data: bytes) -> bytes:
    return packet(TYPE_CHAN, bytes([F_CHAND, bits]) + data)


def split_packets(buf: bytearray) -> list[bytes]:
    """Pull complete packets off the front of a serial byte buffer."""
    out = []
    while True:
        i = buf.find(bytes([START]))
        if i < 0:
            buf.clear()
            return out
        if i:
            del buf[:i]
        if len(buf) < 4:
            return out
        ln = struct.unpack_from(">H", buf, 1)[0]
        if ln > 400:                       # not a real header, resync
            del buf[:1]
            continue
        if len(buf) < 4 + ln:
            return out
        out.append(bytes(buf[:4 + ln]))
        del buf[:4 + ln]


class SerialTransport:
    kind = "usb"

    def __init__(self, port: str, baud: int):
        import serial  # pyserial
        self.port, self.baud = port, baud
        self.ser = serial.Serial(port, baud, timeout=0.05, rtscts=False)
        self.buf = bytearray()

    def write(self, data: bytes) -> None:
        self.ser.write(data)

    def read_packet(self, timeout: float) -> bytes | None:
        end = time.monotonic() + timeout
        while True:
            pk = split_packets(self.buf)
            if pk:
                # keep any extra packets for next call
                for extra in reversed(pk[1:]):
                    self.buf[0:0] = extra
                return pk[0]
            if time.monotonic() > end:
                return None
            chunk = self.ser.read(self.ser.in_waiting or 1)
            if chunk:
                self.buf.extend(chunk)

    def close(self) -> None:
        self.ser.close()

    def __str__(self) -> str:
        return f"USB {self.port} @ {self.baud}"


class UdpTransport:
    kind = "network"

    def __init__(self, host: str, port: int):
        self.addr = (socket.gethostbyname(host), port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def write(self, data: bytes) -> None:
        self.sock.sendto(data, self.addr)

    def read_packet(self, timeout: float) -> bytes | None:
        self.sock.settimeout(timeout)
        try:
            data, _ = self.sock.recvfrom(1024)
            return data
        except socket.timeout:
            return None

    def close(self) -> None:
        self.sock.close()

    def __str__(self) -> str:
        return f"AMBEserver {self.addr[0]}:{self.addr[1]}"


class DV3000:
    """Synchronous request/response vocoder.  Thread-safe."""

    def __init__(self, transport):
        self.t = transport
        self.lock = threading.Lock()
        self.profile: str | None = None
        self.product = ""
        self.version = ""

    def _xfer(self, data: bytes, timeout: float = 0.5) -> bytes | None:
        self.t.write(data)
        return self.t.read_packet(timeout)

    def _ctrl(self, payload: bytes, timeout: float = 0.5) -> bytes | None:
        return self._xfer(packet(TYPE_CTRL, payload), timeout)

    def open(self) -> bool:
        with self.lock:
            r = self._ctrl(bytes([F_RESET]), 1.5)
            if not r or r[4] != F_READY:
                return False
            self._ctrl(bytes([F_PARITYMODE, 0x00]))
            r = self._ctrl(bytes([F_PRODID]))
            self.product = r[5:].split(b"\x00")[0].decode(errors="replace") if r else ""
            r = self._ctrl(bytes([F_VERSTRING]))
            self.version = r[5:].split(b"\x00")[0].decode(errors="replace") if r else ""
        log.info("AMBE vocoder ready on %s: %s %s", self.t, self.product, self.version)
        return True

    def set_profile(self, mode: str) -> None:
        if mode == self.profile:
            return
        prof = PROFILES[mode]
        with self.lock:
            if "ratep" in prof:
                self._ctrl(bytes([F_RATEP]) + prof["ratep"])
            else:
                self._ctrl(bytes([F_RATET, prof["ratet"]]))
            self._ctrl(bytes([F_INIT, 0x07]))      # init encoder + decoder
        self.profile = mode
        log.info("AMBE rate set for %s", mode)

    @property
    def bits(self) -> int:
        return PROFILES[self.profile]["bits"] if self.profile else 72

    def encode(self, pcm8k: np.ndarray) -> bytes | None:
        """160 samples of 8 kHz audio -> AMBE channel bits (packed, MSB first)."""
        with self.lock:
            r = self._xfer(speech_packet(pcm8k), 0.1)
        if not r or r[3] != TYPE_CHAN:
            return None
        nbits = r[5]
        return r[6:6 + (nbits + 7) // 8]

    def decode(self, ambe: bytes) -> np.ndarray | None:
        with self.lock:
            r = self._xfer(channel_packet(self.bits, ambe), 0.1)
        if not r or r[3] != TYPE_SPEECH:
            return None
        n = r[5]
        return np.frombuffer(r[6:6 + 2 * n], dtype=">i2").astype(np.float32) / 32768.0

    def close(self) -> None:
        self.t.close()


def scan_serial(port: str = "", baud: int = 0) -> DV3000 | None:
    ports = [port] if port else sorted({p for g in SERIAL_GLOBS for p in glob.glob(g)})
    bauds = [baud] if baud else list(BAUDS)
    for p in ports:
        for b in bauds:
            try:
                dev = DV3000(SerialTransport(p, b))
            except Exception as e:      # permission, busy, not a tty...
                log.debug("skip %s: %s", p, e)
                break
            if dev.open():
                return dev
            dev.close()
    return None


def connect_network(host: str, port: int) -> DV3000 | None:
    if not host:
        return None
    try:
        dev = DV3000(UdpTransport(host, port))
    except OSError as e:
        log.warning("AMBEserver %s:%s unreachable: %s", host, port, e)
        return None
    return dev if dev.open() else None
