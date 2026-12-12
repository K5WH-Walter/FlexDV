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
    # Fusion DN / NXDN: AMBE+2 2450 without DVSI FEC (the mode applies its own) = 49 bits.
    # v0.5.0 used rate index 33, which on K5WH's ThumbDV gave no Fusion audio either
    # way; each candidate is now checked by encoding a test frame (see set_profile).
    # First choice: DroidStar's AMBE3000_2450_0000 rate words (proven with ThumbDVs on Fusion).
    "YSF": {"ratep_first": [bytes.fromhex("0431 0754 0000 0000 0000 7031")], "ratet_try": [34], "bits": 49},
    "NXDN": {"ratep_first": [bytes.fromhex("0431 0754 0000 0000 0000 7031")], "ratet_try": [34], "bits": 49},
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
        self.low_latency = self._low_latency()

    def _low_latency(self) -> bool:
        """FTDI sticks (ThumbDV) hold the tail of each reply for the 16 ms USB
        latency timer: decoding then runs slower than real time (slow-motion,
        raspy audio).  Ask for 1 ms."""
        try:
            self.ser.set_low_latency_mode(True)
            ok = True
        except (ValueError, AttributeError, OSError):
            ok = False
        import os
        sysfs = f"/sys/bus/usb-serial/devices/{os.path.basename(self.port)}/latency_timer"
        try:
            with open(sysfs) as f:
                ms = int(f.read().strip())
            if ms > 1:
                try:
                    with open(sysfs, "w") as f:
                        f.write("1")
                    ms = 1
                except OSError:
                    pass
            log.info("AMBE %s: USB latency timer %d ms%s", self.port, ms,
                     "" if ms <= 2 else " (slow: install's udev rule sets 1 ms)")
            return ms <= 2
        except (OSError, ValueError):
            return ok

    def write(self, data: bytes) -> None:
        self.ser.write(data)

    def flush_input(self) -> None:
        self.buf.clear()
        try:
            self.ser.reset_input_buffer()
        except Exception:
            pass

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

    def flush_input(self) -> None:
        self.sock.setblocking(False)
        try:
            while self.sock.recv(2048):
                pass
        except (BlockingIOError, OSError):
            pass
        self.sock.setblocking(True)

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


class TunnelTransport:
    """DV3000 packets over a TCP connection to another FlexDV's web port
    (GET /api/ambe-stream switches the connection to raw packets).  Used to
    reach a stick plugged into the radio, whose waveform container is known to
    pass the web port (8017) through to the LAN."""
    kind = "network"

    def __init__(self, host: str, port: int = 8017, timeout: float = 3.0):
        self.host, self.port = host, port
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.sendall(f"GET /api/ambe-stream HTTP/1.1\r\nHost: {host}\r\n"
                          "Upgrade: flexdv-ambe\r\nConnection: Upgrade\r\n\r\n".encode())
        head = b""
        while b"\r\n\r\n" not in head:
            chunk = self.sock.recv(1024)
            if not chunk:
                raise OSError("relay closed the connection")
            head += chunk
            if len(head) > 4096:
                raise OSError("bad relay reply")
        status, _, rest = head.partition(b"\r\n\r\n")
        if b" 101 " not in status.split(b"\r\n")[0]:
            raise OSError(status.split(b"\r\n")[0].decode(errors="replace") or "relay refused")
        self.buf = bytearray(rest)

    def write(self, data: bytes) -> None:
        self.buf.clear()                       # strictly request/response: drop late replies
        self.sock.setblocking(False)
        try:
            while self.sock.recv(4096):
                pass
        except (BlockingIOError, OSError):
            pass
        self.sock.setblocking(True)
        self.sock.sendall(data)

    def read_packet(self, timeout: float) -> bytes | None:
        end = time.monotonic() + timeout
        while True:
            pk = split_packets(self.buf)
            if pk:
                for extra in reversed(pk[1:]):
                    self.buf[0:0] = extra
                return pk[0]
            left = end - time.monotonic()
            if left <= 0:
                return None
            self.sock.settimeout(left)
            try:
                chunk = self.sock.recv(4096)
            except socket.timeout:
                return None
            if not chunk:
                raise OSError("relay closed the connection")
            self.buf.extend(chunk)

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass

    def __str__(self) -> str:
        return f"FlexDV relay {self.host}:{self.port} (stick in the radio)"


class DV3000:
    """Synchronous request/response vocoder.  Thread-safe."""

    def __init__(self, transport):
        self.t = transport
        self.lock = threading.Lock()
        self.profile: str | None = None
        self.product = ""
        self.version = ""
        self.fails = 0
        self.stale = 0
        self.rate_note = ""

    def _xfer(self, data: bytes, timeout: float = 0.5, want: int | None = None) -> bytes | None:
        """One request, one reply.  A reply that arrived after an earlier request
        timed out would otherwise be taken as the answer to this one, and every
        exchange after it would be off by one (v0.4.5: voice stopped both ways
        after a few minutes).  So: drop anything stale, and skip replies of the
        wrong type."""
        flush = getattr(self.t, "flush_input", None)
        if flush:
            flush()
        self.t.write(data)
        end = time.monotonic() + timeout
        while True:
            r = self.t.read_packet(max(0.0, end - time.monotonic()))
            if r is None:
                return None
            if want is None or (len(r) > 3 and r[3] == want):
                return r
            self.stale += 1

    def _ctrl(self, payload: bytes, timeout: float = 0.5) -> bytes | None:
        return self._xfer(packet(TYPE_CTRL, payload), timeout, TYPE_CTRL)

    def _result(self, ok: bool) -> None:
        """Count consecutive failures; after half a second of them, reset the chip."""
        if ok:
            self.fails = 0
            return
        self.fails += 1
        if self.fails == 25:
            log.warning("AMBE: %d failed exchanges in a row (stale replies skipped so far: %d); resetting the stick",
                        self.fails, self.stale)
            prof = self.profile
            self.profile = None
            if self.open() and prof:
                self.set_profile(prof)
            self.fails = 0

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

    def _probe_bits(self) -> int:
        """Encode 20 ms of silence and report how many channel bits came back."""
        r = self._xfer(speech_packet(np.zeros(160, dtype=np.float32)), 0.2, TYPE_CHAN)
        return r[5] if r and len(r) > 5 else 0

    def set_profile(self, mode: str) -> None:
        if mode == self.profile:
            return
        failed = getattr(self, "_rate_failed", None)
        if failed and failed[0] == mode and time.monotonic() - failed[1] < 30:
            return                                  # don't re-probe on every frame
        prof = PROFILES[mode]
        how = ""
        with self.lock:
            if "ratep" in prof or "ratet" in prof:
                if "ratep" in prof:
                    self._ctrl(bytes([F_RATEP]) + prof["ratep"])
                else:
                    self._ctrl(bytes([F_RATET, prof["ratet"]]))
                self._ctrl(bytes([F_INIT, 0x07]))      # init encoder + decoder
            else:
                # try each candidate until the stick really produces the frame size we need
                tries = [("rate words %s" % w.hex(" ", 2), bytes([F_RATEP]) + w) for w in prof.get("ratep_first", [])]
                tries += [("rate index %d" % t, bytes([F_RATET, t])) for t in prof.get("ratet_try", [])]
                got = []
                for label, cmd in tries:
                    self._ctrl(cmd)
                    self._ctrl(bytes([F_INIT, 0x07]))
                    n = self._probe_bits()
                    got.append(f"{label}: {n} bits")
                    if n == prof["bits"]:
                        how = label
                        break
                else:
                    log.error("AMBE: no rate gave %d-bit frames for %s (%s)", prof["bits"], mode, "; ".join(got))
                    self._rate_failed = (mode, time.monotonic())
                    return
        self.profile = mode
        self.rate_note = how
        log.info("AMBE rate set for %s%s", mode, f" ({how}, {prof['bits']}-bit frames)" if how else "")

    @property
    def bits(self) -> int:
        return PROFILES[self.profile]["bits"] if self.profile else 72

    def encode(self, pcm8k: np.ndarray) -> bytes | None:
        """160 samples of 8 kHz audio -> AMBE channel bits (packed, MSB first)."""
        with self.lock:
            r = self._xfer(speech_packet(pcm8k), 0.1, TYPE_CHAN)
        self._result(bool(r))
        if not r:
            return None
        nbits = r[5]
        return r[6:6 + (nbits + 7) // 8]

    def decode(self, ambe: bytes) -> np.ndarray | None:
        with self.lock:
            r = self._xfer(channel_packet(self.bits, ambe), 0.1, TYPE_SPEECH)
        self._result(bool(r))
        if not r:
            return None
        n = r[5]
        return np.frombuffer(r[6:6 + 2 * n], dtype=">i2").astype(np.float32) / 32768.0

    def close(self) -> None:
        self.t.close()


def usb_report() -> str:
    """What USB this host can see: the kernel's device list (/sys) and the serial
    device files (/dev). Inside a container these can differ: a stick shown in
    /sys but with no /dev file is plugged in but not passed through."""
    import os
    devs = []
    for d in sorted(glob.glob("/sys/bus/usb/devices/*")):
        def rd(n):
            try:
                with open(os.path.join(d, n)) as f:
                    return f.read().strip()
            except OSError:
                return ""
        vid, pid = rd("idVendor"), rd("idProduct")
        if not vid or rd("bDeviceClass") == "09":      # skip interfaces and hubs
            continue
        name = " ".join(x for x in (rd("manufacturer"), rd("product")) if x) or "?"
        devs.append(f"{vid}:{pid} {name}")
    nodes = sorted({p for g in SERIAL_GLOBS for p in glob.glob(g)})
    if not os.path.isdir("/sys/bus/usb/devices"):
        sysinfo = "USB device list not visible here"
    else:
        sysinfo = "USB devices: " + ("; ".join(devs) if devs else "none")
    return f"{sysinfo}. Serial ports: {', '.join(nodes) if nodes else 'none'}"


def scan_serial(port: str = "", baud: int = 0) -> DV3000 | None:
    ports = [port] if port else sorted({p for g in SERIAL_GLOBS for p in glob.glob(g)})
    bauds = [baud] if baud else list(BAUDS)
    for p in ports:
        for b in bauds:
            try:
                dev = DV3000(SerialTransport(p, b))
            except PermissionError as e:
                import grp
                import os
                try:
                    group = grp.getgrgid(os.stat(p).st_gid).gr_name
                except (KeyError, OSError):
                    group = "?"
                log.warning("AMBE: no permission to open %s (owned by group '%s'): %s. "
                            "Fix: sudo usermod -a -G %s flexdv && sudo systemctl restart flexdv",
                            p, group, e, group)
                break
            except Exception as e:      # busy, not a tty...
                log.info("AMBE: skip %s: %s", p, e)
                break
            if dev.open():
                return dev
            dev.close()
    log.info("AMBE: no stick answered on USB. %s", usb_report())
    return None


def connect_network(host: str, port: int, transport: str = "auto", tunnel_port: int = 8017) -> DV3000 | None:
    """AMBEserver-style UDP first, then the FlexDV relay tunnel on the web port."""
    if not host:
        return None
    if transport in ("auto", "udp"):
        try:
            dev = DV3000(UdpTransport(host, port))
            if dev.open():
                return dev
            dev.close()
            log.info("no AMBEserver answer on %s:%s/udp", host, port)
        except OSError as e:
            log.warning("AMBEserver %s:%s unreachable: %s", host, port, e)
    if transport in ("auto", "tunnel"):
        try:
            dev = DV3000(TunnelTransport(host, tunnel_port))
            if dev.open():
                return dev
            dev.close()
            log.warning("FlexDV relay at %s:%s answered but the stick did not", host, tunnel_port)
        except OSError as e:
            log.info("no FlexDV relay at %s:%s: %s", host, tunnel_port, e)
    return None
