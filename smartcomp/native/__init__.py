"""Python ctypes binding to SmartComp's x86-64 AVX2 + C11 native engine."""

from __future__ import annotations

import atexit
import ctypes
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

_DIR = Path(__file__).resolve().parent
_SO_PATH = _DIR / "libsmartcomp_fast.so"


class PillBox(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int32), ("y", ctypes.c_int32),
        ("w", ctypes.c_int32), ("h", ctypes.c_int32),
        ("kind", ctypes.c_int32), ("area", ctypes.c_int32),
    ]


class OcrWord(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int32), ("y", ctypes.c_int32),
        ("w", ctypes.c_int32), ("h", ctypes.c_int32),
        ("conf", ctypes.c_float), ("text", ctypes.c_char * 128),
    ]


class ShmStepResult(ctypes.Structure):
    _fields_ = [
        ("native_w", ctypes.c_int32), ("native_h", ctypes.c_int32),
        ("small_w", ctypes.c_int32), ("small_h", ctypes.c_int32),
        ("ptr_x", ctypes.c_int32), ("ptr_y", ctypes.c_int32),
        ("ptr_b", ctypes.c_uint8), ("ptr_g", ctypes.c_uint8),
        ("ptr_r", ctypes.c_uint8), ("_pad", ctypes.c_uint8),
        ("changed_tiles", ctypes.c_int32),
        ("luma_sum", ctypes.c_int64), ("diff_px", ctypes.c_int64),
    ]


_PILL_KIND_NAMES = {1: "blue", 2: "light", 3: "green", 4: "outline"}
_LIB: ctypes.CDLL | None = None
_TRIED_LOAD = False


def _load() -> ctypes.CDLL | None:
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True
    if not _SO_PATH.exists():
        build_sh = _DIR / "build.sh"
        if build_sh.exists():
            try:
                subprocess.run(["bash", str(build_sh)], check=True, capture_output=True, timeout=20)
            except Exception:
                return None
    if not _SO_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_SO_PATH))
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i32p = ctypes.POINTER(ctypes.c_int32)
        vp = ctypes.c_void_p

        lib.fast_bgra_to_small_gray_avx2.argtypes = [u8p, u8p, u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.fast_bgra_to_small_gray_avx2.restype = None

        lib.fast_tile_diff_avx2.argtypes = [u8p, u8p, ctypes.c_int32, ctypes.c_int32, i32p, u8p]
        lib.fast_tile_diff_avx2.restype = ctypes.c_int32

        lib.fast_extract_pills.argtypes = [u8p, ctypes.c_int32, ctypes.c_int32, u8p, ctypes.POINTER(PillBox), ctypes.c_int32]
        lib.fast_extract_pills.restype = ctypes.c_int32

        lib.fast_extract_controls.argtypes = [u8p, u8p, ctypes.c_int32, ctypes.c_int32, u8p, ctypes.POINTER(PillBox), ctypes.c_int32]
        lib.fast_extract_controls.restype = ctypes.c_int32

        lib.sc_dot_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int32]
        lib.sc_dot_f32.restype = ctypes.c_float

        lib.sc_shm_open.argtypes = [ctypes.c_char_p]
        lib.sc_shm_open.restype = vp
        lib.sc_shm_close.argtypes = [vp]
        lib.sc_shm_close.restype = None
        lib.sc_shm_reset.argtypes = [vp]
        lib.sc_shm_reset.restype = None
        lib.sc_shm_size.argtypes = [vp, i32p, i32p]
        lib.sc_shm_size.restype = ctypes.c_int32
        lib.sc_shm_step.argtypes = [vp, u8p, u8p, u8p, i32p, u8p, ctypes.POINTER(ShmStepResult)]
        lib.sc_shm_step.restype = ctypes.c_int32

        lib.sc_x11_open.argtypes = [ctypes.c_char_p]
        lib.sc_x11_open.restype = vp
        lib.sc_x11_close.argtypes = [vp]
        lib.sc_x11_close.restype = None
        lib.sc_x11_pointer.argtypes = [vp, i32p, i32p]
        lib.sc_x11_pointer.restype = ctypes.c_int32
        lib.sc_x11_move.argtypes = [vp, ctypes.c_int32, ctypes.c_int32]
        lib.sc_x11_move.restype = ctypes.c_int32
        lib.sc_x11_smooth_move.argtypes = [vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.sc_x11_smooth_move.restype = ctypes.c_int32
        lib.sc_x11_click_burst.argtypes = [vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.sc_x11_click_burst.restype = ctypes.c_int32
        lib.sc_x11_scroll.argtypes = [vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.sc_x11_scroll.restype = ctypes.c_int32

        lib.sc_ocr_read_words.argtypes = [u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(OcrWord), ctypes.c_int32]
        lib.sc_ocr_read_words.restype = ctypes.c_int32
        lib.sc_ocr_close.argtypes = []
        lib.sc_ocr_close.restype = None

        atexit.register(lib.sc_ocr_close)
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def available() -> bool:
    return _load() is not None


def bgra_to_small_gray(src_bgra: np.ndarray, dst_bgr: np.ndarray, dst_gray: np.ndarray) -> bool:
    lib = _load()
    if lib is None or not src_bgra.flags["C_CONTIGUOUS"]:
        return False
    h, w = src_bgra.shape[:2]
    if (w >> 1) != dst_bgr.shape[1] or (h >> 1) != dst_bgr.shape[0]:
        return False
    lib.fast_bgra_to_small_gray_avx2(
        src_bgra.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        dst_bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        dst_gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(w), int(h), int(src_bgra.strides[0]),
    )
    return True


def tile_diff(cur_gray: np.ndarray, prev_gray: np.ndarray,
              cols: int, rows: int, pixel_delta: int, min_px: int,
              out_mask: np.ndarray) -> bool:
    lib = _load()
    if lib is None or not (cur_gray.flags["C_CONTIGUOUS"] and prev_gray.flags["C_CONTIGUOUS"]):
        return False
    h, w = cur_gray.shape[:2]
    params = (ctypes.c_int32 * 4)(int(cols), int(rows), int(pixel_delta), int(min_px))
    lib.fast_tile_diff_avx2(
        cur_gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        prev_gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(w), int(h), params,
        out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return True


def _boxes_to_list(boxes, n: int) -> list[dict[str, Any]]:
    return [{
        "b": [int(boxes[i].x), int(boxes[i].y), int(boxes[i].w), int(boxes[i].h)],
        "color": _PILL_KIND_NAMES.get(int(boxes[i].kind), "pill"),
        "area": int(boxes[i].area),
    } for i in range(n)]


def scan_action_pills(bgr: np.ndarray, max_boxes: int = 24) -> list[dict[str, Any]]:
    lib = _load()
    if lib is None or bgr is None or bgr.size == 0:
        return []
    if not bgr.flags["C_CONTIGUOUS"]:
        bgr = np.ascontiguousarray(bgr)
    h, w = bgr.shape[:2]
    grid = np.empty((h >> 3) * (w >> 3), dtype=np.uint8)
    boxes = (PillBox * max_boxes)()
    n = lib.fast_extract_pills(
        bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(w), int(h), grid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        boxes, int(max_boxes),
    )
    return _boxes_to_list(boxes, n)


def scan_action_controls(bgr: np.ndarray, gray: np.ndarray | None = None,
                         max_boxes: int = 28) -> list[dict[str, Any]]:
    """Detect colored CTA pills + Sobel-outlined buttons/inputs in < 0.6 ms via AVX2+C."""
    lib = _load()
    if lib is None or bgr is None or bgr.size == 0:
        return []
    if not bgr.flags["C_CONTIGUOUS"]:
        bgr = np.ascontiguousarray(bgr)
    if gray is not None and not gray.flags["C_CONTIGUOUS"]:
        gray = np.ascontiguousarray(gray)
    h, w = bgr.shape[:2]
    grid = np.empty((h >> 3) * (w >> 3), dtype=np.uint8)
    boxes = (PillBox * max_boxes)()
    gptr = gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if gray is not None else None
    n = lib.fast_extract_controls(
        bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), gptr,
        int(w), int(h), grid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        boxes, int(max_boxes),
    )
    return _boxes_to_list(boxes, n)


def dot_f32(a: np.ndarray, b: np.ndarray) -> float:
    lib = _load()
    if lib is None or len(a) != len(b):
        return float(np.dot(a, b))
    a32 = np.ascontiguousarray(a, dtype=np.float32)
    b32 = np.ascontiguousarray(b, dtype=np.float32)
    return float(lib.sc_dot_f32(
        a32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(a32.size),
    ))


def ocr_words(gray: np.ndarray, psm: int = 11, max_words: int = 512) -> list[tuple[int, int, int, int, float, str]] | None:
    """Resident C libtesseract OCR directly on grayscale buffer (zero fork/exec, zero PNG)."""
    lib = _load()
    if lib is None or gray is None or gray.size == 0:
        return None
    if gray.dtype != np.uint8 or not gray.flags["C_CONTIGUOUS"]:
        gray = np.ascontiguousarray(gray, dtype=np.uint8)
    h, w = gray.shape[:2]
    words = (OcrWord * max_words)()
    n = lib.sc_ocr_read_words(
        gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(w), int(h), int(gray.strides[0]), int(psm), words, int(max_words),
    )
    if n < 0:
        return None
    out = []
    for i in range(n):
        txt = words[i].text.decode("utf-8", "replace").strip()
        if txt:
            out.append((int(words[i].x), int(words[i].y), int(words[i].w), int(words[i].h),
                        float(words[i].conf), txt))
    return out


class ShmCapturer:
    """Zero-copy XShm + AVX2 screen capturer (~168 FPS @ 1080p)."""

    def __init__(self, display: str | None = None) -> None:
        lib = _load()
        self._lib = lib
        self._handle = None
        self.native_size = (0, 0)
        if lib is not None:
            dbytes = display.encode() if display else None
            self._handle = lib.sc_shm_open(dbytes)
            if self._handle:
                w, h = ctypes.c_int32(), ctypes.c_int32()
                lib.sc_shm_size(self._handle, ctypes.byref(w), ctypes.byref(h))
                self.native_size = (int(w.value), int(h.value))

    @property
    def available(self) -> bool:
        return bool(self._handle)

    def step(self, out_small_bgr: np.ndarray, out_small_gray: np.ndarray,
             out_native_bgr: np.ndarray | None, diff_params: tuple[int, int, int, int] | None,
             out_mask: np.ndarray | None) -> ShmStepResult | None:
        if not self._handle or not self._lib:
            return None
        res = ShmStepResult()
        p_arr = (ctypes.c_int32 * 4)(*diff_params) if diff_params else None
        nptr = out_native_bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if out_native_bgr is not None else None
        mptr = out_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if out_mask is not None else None
        rc = self._lib.sc_shm_step(
            self._handle,
            out_small_bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_small_gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            nptr, p_arr, mptr, ctypes.byref(res),
        )
        return res if rc == 0 else None

    def reset(self) -> None:
        if self._handle and self._lib:
            self._lib.sc_shm_reset(self._handle)

    def close(self) -> None:
        if self._handle and self._lib:
            self._lib.sc_shm_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class X11Input:
    """Direct C XTest pointer/click/scroll engine (100+ clicks/sec)."""

    def __init__(self, display: str | None = None) -> None:
        lib = _load()
        self._lib = lib
        self._handle = None
        if lib is not None:
            self._handle = lib.sc_x11_open(display.encode() if display else None)

    @property
    def available(self) -> bool:
        return bool(self._handle)

    def pointer(self) -> tuple[int, int] | None:
        if not self._handle or not self._lib:
            return None
        x, y = ctypes.c_int32(), ctypes.c_int32()
        if self._lib.sc_x11_pointer(self._handle, ctypes.byref(x), ctypes.byref(y)) != 0:
            return None
        return int(x.value), int(y.value)

    def move(self, x: int, y: int, duration_ms: int = 85) -> bool:
        if not self._handle or not self._lib:
            return False
        if duration_ms > 0:
            return self._lib.sc_x11_smooth_move(self._handle, int(x), int(y), int(duration_ms)) == 0
        return self._lib.sc_x11_move(self._handle, int(x), int(y)) == 0

    def click_burst(self, x: int, y: int, button: int = 1, count: int = 1, interval_us: int = 12000) -> bool:
        if not self._handle or not self._lib:
            return False
        return self._lib.sc_x11_click_burst(self._handle, int(x), int(y), int(button), int(count), int(interval_us)) >= 0

    def scroll(self, ticks: int, horiz: bool = False, x: int = -1, y: int = -1) -> bool:
        if not self._handle or not self._lib:
            return False
        return self._lib.sc_x11_scroll(self._handle, int(ticks), 1 if horiz else 0, int(x), int(y)) >= 0

    def close(self) -> None:
        if self._handle and self._lib:
            self._lib.sc_x11_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
