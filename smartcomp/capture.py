"""Screen capture and the tile-level change detector.

Capture and downscale happen in one pass through mss, which on this box costs
~12 ms for a 1920x1080 screen including the 144 tile hashes (see README).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import mss
import numpy as np

from . import config
from . import native as native_mod


@dataclass
class Frame:
    gray: np.ndarray  # LOGICAL_H x LOGICAL_W uint8 luma, for the diff
    bgr: np.ndarray  # LOGICAL_H x LOGICAL_W x 3 uint8, for the detector
    native: np.ndarray  # full resolution BGR, for OCR
    source_size: tuple[int, int]  # native screen size, for coordinate mapping
    capture_ms: float


@dataclass
class Diff:
    tiles: list[int] = field(default_factory=list)  # changed tile indices
    full: bool = False  # so much changed that the whole screen is new
    ms: float = 0.0


class Capturer:
    """Grabs the display, downscales it, and diffs consecutive frames."""

    def __init__(self, display: str | None = None) -> None:
        # Prefer zero-copy C XShm+AVX2 capturer (~168 FPS); fall back cleanly to mss.
        self._shm = native_mod.ShmCapturer(display)
        self._sct = None if self._shm.available else mss.mss(display=display)
        self._prev_gray: np.ndarray | None = None
        if self._shm.available:
            self.native_size = self._shm.native_size
        else:
            mon = self._sct.monitors[1]
            self.native_size = (mon["width"], mon["height"])
        self._cols, self._rows = config.GRID_COLS, config.GRID_ROWS
        self._tw = config.LOGICAL_W // self._cols
        self._th = config.LOGICAL_H // self._rows
        self._min_tile_px = int(config.TILE_CHANGED_PIXEL_FRACTION * self._tw * self._th) + 1
        # Ping-pong logical buffers so steady-state video-rate capture avoids heap churn.
        self._slot = 0
        self._bgr_slots = (
            np.empty((config.LOGICAL_H, config.LOGICAL_W, 3), dtype=np.uint8),
            np.empty((config.LOGICAL_H, config.LOGICAL_W, 3), dtype=np.uint8),
        )
        self._gray_slots = (
            np.empty((config.LOGICAL_H, config.LOGICAL_W), dtype=np.uint8),
            np.empty((config.LOGICAL_H, config.LOGICAL_W), dtype=np.uint8),
        )
        self._prev_buf = np.empty((config.LOGICAL_H, config.LOGICAL_W), dtype=np.uint8)
        self._tile_mask = np.empty(self._rows * self._cols, dtype=np.uint8)
        self._last_shm_mask: np.ndarray | None = None

    def capture(self, native: bool = True) -> Frame:
        """One grab, downscaled for reasoning."""
        t0 = time.perf_counter()
        shm = getattr(self, "_shm", None)
        nw, nh = self.native_size
        if (shm is not None and shm.available
                and (nw >> 1) == config.LOGICAL_W and (nh >> 1) == config.LOGICAL_H):
            slot = self._slot
            self._slot ^= 1
            small = self._bgr_slots[slot]
            gray = self._gray_slots[slot]
            full = np.empty((nh, nw, 3), dtype=np.uint8) if native else None
            params = (self._cols, self._rows, config.TILE_PIXEL_DELTA, self._min_tile_px)
            res = shm.step(small, gray, full, params, self._tile_mask)
            if res is not None:
                self._last_shm_mask = self._tile_mask.reshape((self._rows, self._cols)).astype(bool)
                return Frame(
                    gray=gray,
                    bgr=small,
                    native=full if full is not None else np.empty((0, 0, 3), dtype=np.uint8),
                    source_size=(nw, nh),
                    capture_ms=(time.perf_counter() - t0) * 1000.0,
                )
        self._last_shm_mask = None
        if self._sct is None:
            self._sct = mss.mss()
        raw = self._sct.grab(self._sct.monitors[1])
        bgra = np.asarray(raw, dtype=np.uint8)
        raw_w = int(getattr(raw, "width", bgra.shape[1]))
        raw_h = int(getattr(raw, "height", bgra.shape[0]))
        can_avx2 = (
            not native
            and bgra.ndim == 3 and bgra.shape[2] == 4
            and (raw_w >> 1) == config.LOGICAL_W
            and (raw_h >> 1) == config.LOGICAL_H
        )
        if can_avx2:
            slot = self._slot
            self._slot ^= 1
            small = self._bgr_slots[slot]
            gray = self._gray_slots[slot]
            if native_mod.bgra_to_small_gray(bgra, small, gray):
                return Frame(
                    gray=gray,
                    bgr=small,
                    native=np.empty((0, 0, 3), dtype=np.uint8),
                    source_size=(raw_w, raw_h),
                    capture_ms=(time.perf_counter() - t0) * 1000.0,
                )
        view = bgra[:, :, :3]
        if native:
            full = view.copy()
            if full.shape[1] != config.LOGICAL_W or full.shape[0] != config.LOGICAL_H:
                small = cv2.resize(
                    full, (config.LOGICAL_W, config.LOGICAL_H), interpolation=cv2.INTER_AREA
                )
            else:
                small = full
        else:
            full = np.empty((0, 0, 3), dtype=np.uint8)
            if view.shape[1] != config.LOGICAL_W or view.shape[0] != config.LOGICAL_H:
                small = cv2.resize(
                    view, (config.LOGICAL_W, config.LOGICAL_H), interpolation=cv2.INTER_AREA
                )
            else:
                small = view.copy()  # the mss buffer is reused next grab
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return Frame(
            gray=gray,
            bgr=small,
            native=full,
            source_size=(raw_w, raw_h),
            capture_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def grab_rect(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """Grab one screen rectangle at native resolution."""
        sw, sh = self.native_size
        left = max(0, min(int(x), sw - 1))
        top = max(0, min(int(y), sh - 1))
        width = max(1, min(int(w), sw - left))
        height = max(1, min(int(h), sh - top))
        if getattr(self, "_shm", None) is not None and self._shm.available:
            full = self.capture(native=True).native
            return full[top:top + height, left:left + width].copy()
        box = {
            "left": left,
            "top": top,
            "width": width,
            "height": height,
        }
        try:
            raw = self._sct.grab(box)
            return np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()
        except Exception:
            full = self.capture().native
            return full[top:top + height, left:left + width].copy()

    def tile_matrix(self, gray: np.ndarray) -> np.ndarray:
        """Mean absolute difference per tile against the previous frame."""
        prev_buf = getattr(self, "_prev_buf", None)
        tile_mask = getattr(self, "_tile_mask", None)
        min_px = getattr(self, "_min_tile_px", None)
        if min_px is None:
            min_px = int(config.TILE_CHANGED_PIXEL_FRACTION * self._tw * self._th) + 1
        if self._prev_gray is None:
            if prev_buf is not None and gray.shape == prev_buf.shape and gray.dtype == np.uint8:
                np.copyto(prev_buf, gray)
                self._prev_gray = prev_buf
            else:
                self._prev_gray = gray.copy()
            return np.ones((self._rows, self._cols), dtype=bool)
        if (tile_mask is not None
                and gray.shape == self._prev_gray.shape
                and gray.shape == (config.LOGICAL_H, config.LOGICAL_W)
                and gray.dtype == np.uint8 and self._prev_gray.dtype == np.uint8
                and native_mod.tile_diff(
                    gray, self._prev_gray, self._cols, self._rows,
                    config.TILE_PIXEL_DELTA, min_px, tile_mask)):
            if prev_buf is not None:
                np.copyto(prev_buf, gray)
                self._prev_gray = prev_buf
            else:
                self._prev_gray = gray.copy()
            return tile_mask.reshape((self._rows, self._cols)).astype(bool)
        delta = cv2.absdiff(gray, self._prev_gray)
        moved = (delta > config.TILE_PIXEL_DELTA).astype(np.uint8)
        h_used = self._rows * self._th
        w_used = self._cols * self._tw
        frac = moved[:h_used, :w_used].reshape(
            self._rows, self._th, self._cols, self._tw
        ).mean(axis=(1, 3))
        if prev_buf is not None and gray.shape == prev_buf.shape and gray.dtype == np.uint8:
            np.copyto(prev_buf, gray)
            self._prev_gray = prev_buf
        else:
            self._prev_gray = gray.copy()
        return frac > config.TILE_CHANGED_PIXEL_FRACTION

    def diff(self, frame: Frame) -> Diff:
        t0 = time.perf_counter()
        shm_mask = getattr(self, "_last_shm_mask", None)
        if shm_mask is not None:
            self._last_shm_mask = None
            changed = shm_mask
        else:
            changed = self.tile_matrix(frame.gray)
        idx = np.flatnonzero(changed.reshape(-1))
        full = changed.mean() >= config.FULL_FRAME_FRACTION
        return Diff(
            tiles=[int(i) for i in idx],
            full=bool(full),
            ms=(time.perf_counter() - t0) * 1000.0,
        )

    def reset(self) -> None:
        """Forget the previous frame so the next diff reports everything."""
        self._prev_gray = None
        self._last_shm_mask = None
        if getattr(self, "_shm", None) is not None:
            self._shm.reset()

    def tile_rect(self, index: int) -> tuple[int, int, int, int]:
        """Pixel rect (x, y, w, h) of a tile index in logical coordinates."""
        r, c = divmod(index, self._cols)
        return c * self._tw, r * self._th, self._tw, self._th
