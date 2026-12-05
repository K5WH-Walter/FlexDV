"""ctypes binding to the P25 IMBE vocoder (native/imbe, GPL-3.0-or-later).

160 samples of 8 kHz audio <-> 11 bytes (88 bits), the P25 network form of a voice
frame.  The library is found by $LIBIMBE, next to FlexDV (lib/libimbe.so), or built
on first use from native/imbe with g++ into the settings folder.
"""
from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("flexdv.imbe")

_SRC = Path(__file__).resolve().parents[2] / "native" / "imbe"
_lib = None
_lock = threading.Lock()
_error = ""


def _candidates() -> list[Path]:
    out = []
    if os.environ.get("LIBIMBE"):
        out.append(Path(os.environ["LIBIMBE"]))
    out.append(_SRC.parents[1] / "lib" / "libimbe.so")
    out.append(_build_dir() / "libimbe.so")
    return out


def _build_dir() -> Path:
    cfg = os.environ.get("FLEXDV_CONFIG")
    base = Path(cfg).parent if cfg else Path.home() / ".cache" / "flexdv"
    return base


def _build(target: Path) -> bool:
    gxx = shutil.which("g++") or shutil.which("c++")
    if not gxx or not (_SRC / "imbe_c.cc").exists():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.so")
    log.info("building the P25 IMBE vocoder (first use, about a minute on a Pi)")
    r = subprocess.run([gxx, "-O2", "-fPIC", "-shared", "-w", *sorted(str(p) for p in _SRC.glob("*.cc")),
                        "-o", str(tmp)], capture_output=True, text=True)
    if r.returncode != 0:
        log.error("IMBE vocoder build failed: %s", (r.stderr or r.stdout)[-400:])
        return False
    tmp.replace(target)
    return True


def lib():
    """The loaded library, or None (reason in error())."""
    global _lib, _error
    with _lock:
        if _lib is not None:
            return _lib
        paths = [p for p in _candidates() if p.exists()]
        if not paths and _build(_build_dir() / "libimbe.so"):
            paths = [_build_dir() / "libimbe.so"]
        for p in paths:
            try:
                L = ctypes.CDLL(str(p))
            except OSError as e:
                _error = f"{p}: {e}"
                continue
            L.imbe_new.restype = ctypes.c_void_p
            L.imbe_free.argtypes = [ctypes.c_void_p]
            L.imbe_encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            L.imbe_decode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            _lib = L
            log.info("P25 IMBE vocoder loaded from %s", p)
            return L
        if not _error:
            _error = "IMBE vocoder library not found and could not be built (install g++, or run the installer)"
        return None


def error() -> str:
    return _error


class Vocoder:
    """One IMBE encoder/decoder; keep one per direction (each holds its own state)."""

    def __init__(self):
        L = lib()
        if L is None:
            raise OSError(_error)
        self._L = L
        self._v = ctypes.c_void_p(L.imbe_new())

    def encode(self, pcm8k: np.ndarray) -> bytes:
        """160 float samples (+-1) -> 11 bytes."""
        s = np.clip(np.asarray(pcm8k, dtype=np.float32)[:160] * 32767.0, -32768, 32767).astype(np.int16)
        if len(s) < 160:
            s = np.concatenate([s, np.zeros(160 - len(s), dtype=np.int16)])
        out = (ctypes.c_uint8 * 11)()
        self._L.imbe_encode(self._v, s.ctypes.data, out)
        return bytes(out)

    def decode(self, imbe11: bytes) -> np.ndarray:
        """11 bytes -> 160 float samples."""
        buf = (ctypes.c_uint8 * 11).from_buffer_copy(bytes(imbe11)[:11].ljust(11, b"\0"))
        pcm = np.zeros(160, dtype=np.int16)
        self._L.imbe_decode(self._v, buf, pcm.ctypes.data)
        return pcm.astype(np.float32) / 32768.0

    def __del__(self):
        try:
            self._L.imbe_free(self._v)
        except Exception:
            pass
