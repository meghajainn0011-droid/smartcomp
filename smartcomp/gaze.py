"""Continuous 15 FPS screen attention: the eyes the agent was missing.

Every other perception path in smartcomp is pull-based: the daemon captures
only when a tool asks. That leaves gaps precisely where computer use fails --
between a click and its effect, during a page load, under an animation. An
agent then has to poll, and polling is both slow and blind to what happened
in between.

`Gaze` is a single background thread that watches the screen continuously:

* capture + tile diff at 15 FPS while work is active (`touch()` is called by
  every input action and by the brain's step loop), 2 FPS when idle so an
  unused daemon costs almost nothing;
* the pointer position and the colour under it are sampled every frame, so a
  click can be checked against the target rectangle and its colour/state
  changes;
* a bounded ring of the last ~60 s of compact samples (no images: pointer,
  colour hex, changed-tile count and bounding box) answers "what just
  happened" without a new capture;
* frames are released on every tick -- nothing is written to disk, so there
  is no screenshot backlog and memory stays flat.

`verify()` turns that stream into proof that an action landed: was the
pointer inside the target, did pixels change there, and did the target's
colour move (a button turning grey/disabled, a press highlight). That is the
difference between "clicked" and "worked".
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np

from . import config

log = logging.getLogger("smartcomp.gaze")

FPS_ACTIVE = 30.0
# Video-rate idle polling via C XShm+AVX2 (~0.4% CPU).
FPS_IDLE = 4.0
# ~60 s of attention at the active rate, ~60 bytes each: no image history.
MAX_SAMPLES = 900
# A click's effect can paint after the X round trip; verification polls the
# sample ring up to this long before reporting "no visible change".
VERIFY_TIMEOUT_S = 0.65
# Colour distance (0-255 per channel, summed) that counts as a state change.
COLOR_DELTA = 24


def _hex(bgr: np.ndarray) -> str:
    b, g, r = (int(v) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def _permille(value: int, span: int) -> int:
    return int(round(int(value) / max(1, span) * 1000))


def _rect_overlap(a: list[int] | None, b: list[int] | None) -> bool:
    if not a or not b:
        return False
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def _rgb_distance(a: str | None, b: str | None) -> int:
    if not a or not b:
        return 0
    try:
        return sum(abs(int(a[i:i + 2], 16) - int(b[i:i + 2], 16))
                   for i in (1, 3, 5))
    except ValueError:
        return 0


def rss_mb() -> float:
    """Resident set size of this process, MB (Linux /proc)."""
    try:
        with open("/proc/self/statm") as fh:
            pages = int(fh.read().split()[1])
        return round(pages * 4096 / (1024 * 1024), 1)
    except (OSError, ValueError, IndexError):
        return 0.0


class Gaze:
    """The continuous observer. One per daemon display."""

    def __init__(self, capturer=None, pointer=None, bus=None, elements=None) -> None:
        self._capturer = capturer
        self._pointer = pointer          # callable -> (x, y) in native pixels
        self._bus = bus
        self._elements = elements        # callable -> list[dict] (element snapshot)
        self._samples: deque[dict] = deque(maxlen=MAX_SAMPLES)
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._busy_until = 0.0
        self._last_change = 0.0
        self._settled = True
        self._emitted_settle = 0.0
        self._hover: dict | None = None
        self._hover_ts = 0.0
        self._hover_base_color: str | None = None
        self._hover_shifted = False
        self._changes: deque[str] = deque(maxlen=12)
        self._stamps: deque[float] = deque(maxlen=200)
        self.stats = {
            "frames": 0, "ticks": 0, "errors": 0, "fps": 0.0,
            "started": 0.0, "paused": False,
        }

    # -- lifecycle --------------------------------------------------------

    def attach(self, capturer=None, pointer=None, bus=None, elements=None) -> None:
        if capturer is not None:
            self._capturer = capturer
        if pointer is not None:
            self._pointer = pointer
        if bus is not None:
            self._bus = bus
        if elements is not None:
            self._elements = elements

    def start(self) -> dict:
        if not config.gaze_enabled():
            return {"ok": False, "reason": "SMARTCOMP_GAZE=0"}
        if self._thread is not None and self._thread.is_alive():
            return {"ok": True, "already": True}
        if self._capturer is None:
            try:
                from .capture import Capturer

                self._capturer = Capturer()
            except Exception as exc:  # no X display: report, never crash the daemon
                log.warning("gaze cannot capture: %s", exc)
                return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name="smartcomp-gaze")
        self._thread.start()
        self.stats["started"] = time.time()
        log.info("continuous attention started (%.0f fps active / %.0f idle)",
                 FPS_ACTIVE, FPS_IDLE)
        return {"ok": True, "fps": FPS_ACTIVE, "idle_fps": FPS_IDLE}

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def touch(self, seconds: float = 6.0) -> None:
        """Watch at full rate for a while: an action is in flight."""
        self._busy_until = max(self._busy_until, time.time() + max(0.0, seconds))

    def active(self) -> bool:
        return time.time() < self._busy_until

    # -- sampling ---------------------------------------------------------

    def _loop(self) -> None:
        from . import lock as lock_mod

        while not self._stop.is_set():
            if (not self.active()
                    and getattr(type(self._capturer), "__name__", "") == "Capturer"
                    and lock_mod.blocked_reason() is not None):
                self.stats["paused"] = True
                if self._stop.wait(0.5):
                    return
                continue
            self.stats["paused"] = False
            target = 1.0 / (FPS_ACTIVE if self.active() else FPS_IDLE)
            t0 = time.perf_counter()
            try:
                self._tick()
                self.stats["frames"] += 1
            except Exception as exc:  # one bad frame must not end attention
                self.stats["errors"] += 1
                log.debug("gaze tick failed: %s", exc)
            self.stats["ticks"] += 1
            self._stamps.append(time.time())
            self.stats["fps"] = self._measure_fps()
            now = time.perf_counter()
            if self._stop.wait(max(0.0, target - (now - t0))):
                return

    def _measure_fps(self, window: float = 3.0) -> float:
        """Measured rate over the last `window` seconds.

        An EMA seeded by the startup stutter reported ~24 FPS for half a
        minute on an idle daemon; a window is honest immediately.
        """
        now = time.time()
        while self._stamps and now - self._stamps[0] > window:
            self._stamps.popleft()
        if len(self._stamps) < 2:
            return round(self.stats.get("fps") or 0.0, 1)
        span = max(1e-3, self._stamps[-1] - self._stamps[0])
        return round((len(self._stamps) - 1) / span, 1)

    def _tick(self) -> None:
        # No native copy: this loop never OCRs, and 1080p frames 15x a second
        # are pure memory churn (see Capturer.capture).
        frame = self._capturer.capture(native=False)
        diff = self._capturer.diff(frame)
        capture_ms = round(frame.capture_ms, 1)
        tiles = len(diff.tiles)
        rect = self._changed_rect(diff.tiles) if tiles else None
        pointer = None
        color = None
        if self._pointer is not None:
            px, py = self._pointer()
            nw, nh = frame.source_size
            pointer = [_permille(px, nw), _permille(py, nh)]
            color = self._patch_color(frame.bgr, pointer)
        baseline = bool(getattr(self, "_baseline", True))
        sample = {
            "t": round(time.time(), 3),
            "tiles": tiles,
            "full": bool(diff.full),
            "rect": rect,
            "p": pointer,
            "c": color,
            "ms": capture_ms,
            "baseline": baseline,
        }
        with self._cond:
            self._samples.append(sample)
            self._cond.notify_all()
        # A frame is used for one tick and dropped: capture() returns fresh
        # arrays and nothing here keeps a reference, so no frame ever queues
        # up in memory and none is written to disk.
        del frame
        now = time.time()
        if baseline:
            # The first diff has no previous frame: every tile is "changed".
            # That is the baseline, not an event (same rule as events.py).
            self._baseline = False
            self._settled = True
        elif tiles or diff.full:
            self._last_change = now
            self._settled = False
        elif not self._settled and now - self._last_change >= 0.6:
            self._settled = True
            if now - self._emitted_settle >= 1.0:
                self._emitted_settle = now
                self._emit_settled(now)

    def _emit_settled(self, now: float) -> None:
        if self._bus is None:
            return
        try:
            last = self._samples[-1] if self._samples else {}
            self._bus.emit(
                "screen_settled",
                quiet_ms=int((now - self._last_change) * 1000),
                pointer=last.get("p"),
                color=last.get("c"),
            )
        except Exception:
            pass

    def _changed_rect(self, tiles: list[int]) -> list[int]:
        """Union bounding box of changed tiles, in permille."""
        cols = config.GRID_COLS
        rows = [i // cols for i in tiles]
        cs = [i % cols for i in tiles]
        x0, y0, tw, th = self._capturer.tile_rect(min(rows) * cols + min(cs))
        x1, y1, _, _ = self._capturer.tile_rect(max(rows) * cols + max(cs))
        return [x0, y0, x1 + tw - x0, y1 + th - y0]

    def _patch_color(self, bgr: np.ndarray, point: list[int]) -> str:
        h, w = bgr.shape[:2]
        x = min(w - 1, max(0, int(point[0] / 1000 * w)))
        y = min(h - 1, max(0, int(point[1] / 1000 * h)))
        patch = bgr[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        if patch.size == 0:
            return "#000000"
        return _hex(patch.reshape(-1, 3).mean(axis=0))

    def color_at(self, point: list[int]) -> str | None:
        """The colour under a permille point, grabbed fresh (not history)."""
        if self._capturer is None:
            return None
        try:
            nw, nh = self._capturer.native_size
            x = int(point[0] / 1000 * nw)
            y = int(point[1] / 1000 * nh)
            patch = self._capturer.grab_rect(max(0, x - 3), max(0, y - 3), 7, 7)
            if patch.size == 0:
                return None
            return _hex(patch.reshape(-1, 3).mean(axis=0))
        except Exception:
            return None

    # -- reads ------------------------------------------------------------

    def sample(self) -> dict | None:
        with self._cond:
            return dict(self._samples[-1]) if self._samples else None

    def since(self, t: float) -> list[dict]:
        with self._cond:
            return [s for s in self._samples if s["t"] >= t]

    def wait_for(self, predicate, timeout: float) -> dict | None:
        """Block until a sample matches `predicate`, or the timeout."""
        deadline = time.time() + max(0.0, timeout)
        with self._cond:
            while True:
                for s in self._samples:
                    if predicate(s):
                        return dict(s)
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cond.wait(min(remaining, 0.1))

    def hover(self) -> dict | None:
        """The innermost labelled element under the pointer (5 Hz at most)."""
        if self._elements is None:
            return self._hover
        now = time.time()
        if now - self._hover_ts < 0.2:
            return self._hover
        self._hover_ts = now
        last = self.sample()
        if not last or not last.get("p"):
            return self._hover
        x, y = last["p"]
        best = None
        try:
            elems = self._elements() or []
        except Exception:
            elems = []
        for el in elems:
            box = el.get("b") or [0, 0, 0, 0]
            if box[0] <= x <= box[0] + box[2] and box[1] <= y <= box[1] + box[3]:
                area = box[2] * box[3]
                if best is None or area < best[0]:
                    best = (area, el)
        if best is not None:
            el = best[1]
            from .elements import label_of

            ref = el.get("ref") or el.get("id")
            new_hover = {"id": el.get("id"), "ref": el.get("ref"),
                         "text": label_of(el)[:48], "k": el.get("k") or "a"}
            prev_id = self._hover.get("id") if self._hover else None
            if el.get("id") != prev_id:
                self._hover_base_color = last.get("c")
                self._hover_shifted = False
                self._changes.append(f"cursor entered {ref}")
            elif (not self._hover_shifted and self._hover_base_color and last.get("c")
                  and _rgb_distance(self._hover_base_color, last.get("c")) >= COLOR_DELTA):
                self._hover_shifted = True
                self._changes.append(f"visual/color hover response confirmed on {ref}")
            self._hover = new_hover
        return self._hover

    def recent_changes(self, limit: int = 6) -> list[str]:
        """Recent cursor-entry and hover visual-shift events (no images held)."""
        return list(self._changes)[-max(1, limit):]

    # -- click verification ----------------------------------------------

    def begin(self, box: list[int] | None = None,
              point: list[int] | None = None) -> dict:
        """Snapshot taken immediately before an action."""
        sample = self.sample() or {}
        point = point or (sample.get("p"))
        return {
            "t": time.time(),
            "box": box,
            "point": point,
            "color": self.color_at(point) if point else sample.get("c"),
            "tiles": sample.get("tiles", 0),
        }

    def verify(self, trace: dict, timeout: float = VERIFY_TIMEOUT_S) -> dict:
        """Did the action change anything, at the target, and how.

        `near` is the important field: something changing elsewhere on screen
        (a clock, a video) is not proof that the click landed. A change whose
        bbox overlaps the target box is.
        """
        deadline = time.time() + max(0.0, timeout)
        frames = 0
        first: dict | None = None       # first change anywhere
        near: dict | None = None        # first change overlapping the target
        while True:
            samples = self.since(trace["t"])
            frames = len(samples)
            for s in samples:
                if not (s["tiles"] or s["full"]):
                    continue
                if first is None:
                    first = s
                if s["full"] or _rect_overlap(s.get("rect"), trace.get("box")):
                    near = s
                    break
            if near is not None or time.time() >= deadline:
                break
            time.sleep(0.02)
        last = self.sample() or {}
        pointer = last.get("p")
        box = trace.get("box")
        inside = None
        if pointer and box:
            inside = (box[0] <= pointer[0] <= box[0] + box[2]
                      and box[1] <= pointer[1] <= box[1] + box[3])
        after = self.color_at(trace["point"]) if trace.get("point") else last.get("c")
        delta = _rgb_distance(trace.get("color"), after)
        hit = near or first
        verdict = {
            "changed": first is not None,
            "near_target": bool(near is not None or
                                (first is not None and not box)),
            "frames": frames,
            "pointer_inside": inside,
            "color_before": trace.get("color"),
            "color_after": after,
            "color_changed": delta >= COLOR_DELTA,
            "latency_ms": (round((hit["t"] - trace["t"]) * 1000)
                           if hit else None),
        }
        if not verdict["changed"]:
            verdict["note"] = ("no visible change in the target region -- the "
                               "click may have missed, the control may be "
                               "disabled, or the effect is not on screen yet")
        return verdict

    # -- status -----------------------------------------------------------

    def status(self) -> dict:
        sample = self.sample() or {}
        return {
            "running": self.running(),
            "fps": self.stats["fps"],
            "target_fps": FPS_ACTIVE if self.active() else FPS_IDLE,
            "active": self.active(),
            "frames": self.stats["frames"],
            "errors": self.stats["errors"],
            "samples": len(self._samples),
            "pointer": sample.get("p"),
            "color": sample.get("c"),
            "hover": self.hover(),
            "view": [config.LOGICAL_W, config.LOGICAL_H],
            "frames_on_disk": 0,
            "rss_mb": rss_mb(),
        }

    def pulse(self) -> dict:
        """What the eyes know right now: cheap, for an agent's next step."""
        now = time.time()
        sample = self.sample() or {}
        moving = bool(sample.get("tiles") and not sample.get("baseline")) \
            or (now - self._last_change < 0.4)
        return {
            "pointer": sample.get("p"),
            "color": sample.get("c"),
            "hover": self.hover(),
            "moving": moving,
            "last_change_ms": (int((now - self._last_change) * 1000)
                               if self._last_change else None),
            "fps": self.stats["fps"],
        }


_GAZE: Gaze | None = None


def shared() -> Gaze:
    global _GAZE
    if _GAZE is None:
        _GAZE = Gaze()
    return _GAZE


def configure(capturer=None, pointer=None, bus=None, elements=None) -> Gaze:
    gaze = shared()
    gaze.attach(capturer=capturer, pointer=pointer, bus=bus, elements=elements)
    return gaze


def reset() -> None:
    """Test hook: stop and drop the singleton."""
    global _GAZE
    if _GAZE is not None:
        _GAZE.stop()
    _GAZE = None
