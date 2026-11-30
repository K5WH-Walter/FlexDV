"""ctypes binding to the M17 Project reference library (libm17, GPL-2.0+).

Using the reference library keeps the air interface bit-exact with
other M17 radios: convolutional coding, puncturing, Golay LICH, the
interleaver, randomizer and soft Viterbi all come from libm17.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os

import numpy as np

SYM_PER_SWD, SYM_PER_PLD, SYM_PER_FRA = 8, 184, 192
FRAME_LSF, FRAME_STR, FRAME_PKT = 0, 1, 2
PREAM_LSF = 0
TYPE_STREAM, TYPE_VOICE = 1, 2 << 1
SYNC_LSF, SYNC_STR, SYNC_PKT, EOT_MRKR = 0x55F7, 0xFF5D, 0x75FF, 0x555D


class LSF(ctypes.Structure):
    _fields_ = [("dst", ctypes.c_uint8 * 6), ("src", ctypes.c_uint8 * 6),
                ("type", ctypes.c_uint8 * 2), ("meta", ctypes.c_uint8 * 14),
                ("crc", ctypes.c_uint8 * 2)]

    def to_bytes(self) -> bytes:
        return bytes(ctypes.string_at(ctypes.addressof(self), 30))

    @classmethod
    def from_bytes(cls, b: bytes) -> "LSF":
        lsf = cls()
        ctypes.memmove(ctypes.addressof(lsf), bytes(b[:30]).ljust(30, b"\0"), 30)
        return lsf


def _load():
    for name in (os.environ.get("LIBM17"), "libm17.so", "libm17.so.1.4", ctypes.util.find_library("m17")):
        if not name:
            continue
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("libm17 not found (set LIBM17=/path/to/libm17.so)")


_lib = _load()
F192 = ctypes.c_float * SYM_PER_FRA
F184 = ctypes.c_float * SYM_PER_PLD
U32 = ctypes.c_uint32

_lib.gen_frame.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_int,
                           ctypes.POINTER(LSF), ctypes.c_uint8, ctypes.c_uint16]
_lib.gen_frame.restype = ctypes.c_int8
_lib.gen_preamble.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(U32), ctypes.c_int]
_lib.gen_eot.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(U32)]
_lib.set_LSF.argtypes = [ctypes.POINTER(LSF), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint16, ctypes.c_char_p]
_lib.set_LSF.restype = ctypes.c_int8
_lib.update_LSF_CRC.argtypes = [ctypes.POINTER(LSF)]
_lib.LSF_CRC.argtypes = [ctypes.POINTER(LSF)]
_lib.LSF_CRC.restype = ctypes.c_uint16
_lib.CRC_M17.argtypes = [ctypes.c_char_p, ctypes.c_uint16]
_lib.CRC_M17.restype = ctypes.c_uint16
_lib.decode_LSF.argtypes = [ctypes.POINTER(LSF), ctypes.POINTER(ctypes.c_float)]
_lib.decode_LSF.restype = ctypes.c_uint32
_lib.decode_str_frame.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint16),
                                  ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float)]
_lib.decode_str_frame.restype = ctypes.c_uint32
_lib.decode_callsign_bytes.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.encode_callsign_bytes.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.encode_callsign_bytes.restype = ctypes.c_int8

RRC_5 = np.ctypeslib.as_array((ctypes.c_float * 41).in_dll(_lib, "rrc_taps_5")).copy()


def _arr(buf) -> np.ndarray:
    return np.ctypeslib.as_array(buf).astype(np.float32)


def make_lsf(src: str, dst: str, can: int = 0) -> LSF:
    lsf = LSF()
    typ = TYPE_STREAM | TYPE_VOICE | ((can & 0xF) << 7)
    if _lib.set_LSF(ctypes.byref(lsf), src.encode(), dst.encode(), typ, None):
        raise ValueError(f"cannot encode M17 callsign {src!r} or {dst!r}")
    _lib.update_LSF_CRC(ctypes.byref(lsf))
    return lsf


def lsf_crc_ok(lsf: LSF) -> bool:
    return _lib.LSF_CRC(ctypes.byref(lsf)) == (lsf.crc[0] << 8 | lsf.crc[1])


def callsign(b6) -> str:
    out = ctypes.create_string_buffer(12)
    _lib.decode_callsign_bytes(out, bytes(b6))
    return out.value.decode(errors="replace").strip()


def encode_callsign(cs: str) -> bytes:
    out = ctypes.create_string_buffer(6)
    if _lib.encode_callsign_bytes(out, cs.encode()):
        raise ValueError(cs)
    return out.raw


def crc(data: bytes) -> int:
    return _lib.CRC_M17(bytes(data), len(data))


def preamble() -> np.ndarray:
    buf, n = F192(), U32(0)
    _lib.gen_preamble(buf, ctypes.byref(n), PREAM_LSF)
    return _arr(buf)


def eot() -> np.ndarray:
    buf, n = F192(), U32(0)
    _lib.gen_eot(buf, ctypes.byref(n))
    return _arr(buf)


def lsf_frame(lsf: LSF) -> np.ndarray:
    buf = F192()
    _lib.gen_frame(buf, None, FRAME_LSF, ctypes.byref(lsf), 0, 0)
    return _arr(buf)


def stream_frame(payload16: bytes, lsf: LSF, lich_cnt: int, fn: int) -> np.ndarray:
    buf = F192()
    _lib.gen_frame(buf, bytes(payload16), FRAME_STR, ctypes.byref(lsf), lich_cnt % 6, fn & 0xFFFF)
    return _arr(buf)


def decode_lsf(pld: np.ndarray) -> tuple[LSF, int]:
    lsf = LSF()
    arr = F184(*np.asarray(pld, dtype=np.float32))
    err = _lib.decode_LSF(ctypes.byref(lsf), arr)
    return lsf, err


def decode_stream(pld: np.ndarray) -> tuple[bytes, bytes, int, int, int]:
    data = ctypes.create_string_buffer(16)
    lich = ctypes.create_string_buffer(5)
    fn, cnt = ctypes.c_uint16(0), ctypes.c_uint8(0)
    arr = F184(*np.asarray(pld, dtype=np.float32))
    err = _lib.decode_str_frame(data, lich, ctypes.byref(fn), ctypes.byref(cnt), arr)
    return data.raw, lich.raw, fn.value, cnt.value, err


def sync_symbols(word: int) -> np.ndarray:
    smap = (+1, +3, -1, -3)
    return np.array([smap[(word >> (14 - 2 * i)) & 3] for i in range(8)], dtype=np.float32)
