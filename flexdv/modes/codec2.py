"""Minimal ctypes binding to libcodec2 (used by M17: Codec2 3200)."""
from __future__ import annotations

import ctypes
import ctypes.util
import os

import numpy as np

MODE_3200 = 0


def _load():
    for name in (os.environ.get("LIBCODEC2"), ctypes.util.find_library("codec2"),
                 "libcodec2.so.1.2", "libcodec2.so.1.0", "libcodec2.so"):
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("libcodec2 not found")


_lib = _load()
_lib.codec2_create.restype = ctypes.c_void_p
_lib.codec2_create.argtypes = [ctypes.c_int]
_lib.codec2_destroy.argtypes = [ctypes.c_void_p]
_lib.codec2_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_short)]
_lib.codec2_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_short), ctypes.c_char_p]
_lib.codec2_samples_per_frame.argtypes = [ctypes.c_void_p]
_lib.codec2_bytes_per_frame.argtypes = [ctypes.c_void_p]


class Codec2:
    def __init__(self, mode: int = MODE_3200):
        self._c = _lib.codec2_create(mode)
        self.samples = _lib.codec2_samples_per_frame(self._c)   # 160
        self.nbytes = _lib.codec2_bytes_per_frame(self._c)      # 8

    def encode(self, pcm: np.ndarray) -> bytes:
        s = np.clip(np.asarray(pcm, dtype=np.float32) * 32767, -32768, 32767).astype(np.int16)
        out = ctypes.create_string_buffer(self.nbytes)
        _lib.codec2_encode(self._c, out, s.ctypes.data_as(ctypes.POINTER(ctypes.c_short)))
        return out.raw

    def decode(self, bits: bytes) -> np.ndarray:
        s = np.zeros(self.samples, dtype=np.int16)
        _lib.codec2_decode(self._c, s.ctypes.data_as(ctypes.POINTER(ctypes.c_short)), bytes(bits))
        return s.astype(np.float32) / 32768.0

    def __del__(self):
        try:
            _lib.codec2_destroy(self._c)
        except Exception:
            pass
