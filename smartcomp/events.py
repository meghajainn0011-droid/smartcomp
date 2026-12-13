"""Self-reporting: the daemon watches the desktop and pushes what changed.

The failure this fixes is structural, not a bug: every smartcomp feature used
to be pull-only, so an agent could only learn about a popup, a new window or a
finished task by asking for it -- and an agent cannot guess when a save dialog
will appear, so in practice it never asked and the dialog sat there blocking
the whole flow. A subagent that has to be polled is not a subagent.

So the daemon now owns its own attention:

* a supervisor thread samples the cheap signals continuously (window census,
  new windows, popup heuristics, accessibility alerts, tile diff at a low
  rate) and turns transitions into events;
* events land in a bounded ring buffer with monotonic ids;
* every MCP tool response piggybacks the events the caller has not seen yet
  (`take()`), so noticing costs the agent zero extra calls;
* `next_event` blocks until something happens, for an agent that is waiting;
* the brain emits `needs_guidance` when it is stuck, which is the same
  channel, so an agent that is idle still gets told.

The watcher deliberately keeps its OWN window snapshot and its own Capturer:
reusing `popups.new_windows` or the perception capturer would consume the
delta/event state that action reports and perception depend on, and two
readers of one cursor is how a popup gets reported to nobody.

Signals are sampled, not subscribed, except AT-SPI, where polling a tree is
the expensive part. The cost is bounded on purpose: a window census is ~40 ms
and a tile-diff pass ~12 ms, at 0.7 s and 1.2 s respectively -- about 5% of
one core, against a 3.6 s full OCR pass for the same information.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque

from . import atspi as atspi_mod
from . import config
from . import popups as popups_mod

log = logging.getLogger("smartcomp.events")

MAX_EVENTS = 200
# Piggyback budget: an event block bigger than this stops being free context
# and starts being a second screen dump.
PIGGYBACK_MAX = 6


class Bus:
    """Bounded event ring with a cursor, plus the watcher that fills it."""

    def __init__(self, wins=None, perception=None) -> None:
        self._events: deque[dict] = deque(maxlen=MAX_EVENTS)
        self._cond = threading.Condition()
        self._seq = 0
        self._delivered = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._wins = wins
        self._perception = perception
        self._last_windows: dict[str, dict] = {}
        self._capturer = None
        self._last_focus: str | None = None
        self._last_screen_seq = 0
        self._suppress = 0
        # Tool calls the brain makes on the agent's behalf are internal: their
        # own event block would be consumed by the brain's step record and the
        # agent would never see it. They are counted here and the piggyback
        # wrapper skips them while the depth is non-zero.
        self._internal = threading.local()
        self.stats = {"emitted": 0, "polls": 0, "last_poll_ms": 0.0}
        self.poll_s = float(config.env_float("SMARTCOMP_EVENT_POLL", 0.7))
        self.screen_poll_s = float(config.env_float("SMARTCOMP_SCREEN_POLL", 1.2))

    # -- lifecycle --------------------------------------------------------
    def bind(self, wins, perception=None) -> None:
        self._wins = wins
        self._perception = perception

    def start(self) -> dict:
        if not config.events_enabled():
            return {"ok": False, "reason": "SMARTCOMP_EVENTS=0"}
        if self._thread is not None and self._thread.is_alive():
            return {"ok": True, "already": True}
        if self._wins is None:
            return {"ok": False, "reason": "no window manager bound"}
        self._stop.clear()
        self._thread = threading.Thread(target=self._watch, daemon=True,
                                        name="smartcomp-events")
        self._thread.start()
        log.info("event watcher started (%.2fs)", self.poll_s)
        return {"ok": True, "poll_s": self.poll_s}

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- publishing -------------------------------------------------------
    def emit(self, kind: str, urgent: bool = False, **data) -> dict:
        """Append an event and wake any waiter."""
        with self._cond:
            self._seq += 1
            event = {"id": self._seq, "ts": round(time.time(), 3), "kind": kind}
            event.update({k: v for k, v in data.items() if v is not None})
            event["urgent"] = bool(urgent)
            self._events.append(event)
            self.stats["emitted"] += 1
            self._cond.notify_all()
        return event

    def since(self, cursor: int = 0, limit: int = 20) -> list[dict]:
        with self._cond:
            return [e for e in self._events if e["id"] > cursor][-limit:]

    def take(self, limit: int = PIGGYBACK_MAX) -> tuple[list[dict], int]:
        """Undelivered events (piggybacked on a tool result) + new cursor.

        Global rather than per-session: smartcomp serves one agent per daemon
        in practice, and a per-session cursor would silently duplicate events
        across reconnects (the very thing the resilient-session handler
        exists to allow).
        """
        with self._cond:
            fresh = [e for e in self._events if e["id"] > self._delivered]
            if not fresh:
                return [], self._delivered
            self._delivered = fresh[-1]["id"]
            # Urgent events (a popup, a stuck task) come first when the block
            # is capped: a dropped screen flicker is noise, a dropped dialog
            # is the failure this whole module exists to prevent.
            ordered = ([e for e in fresh if e["urgent"]]
                       + [e for e in fresh if not e["urgent"]])
            return ordered[:limit], self._delivered

    def wait(self, cursor: int = 0, timeout: float = 20.0) -> dict | None:
        """Block until an event newer than `cursor` exists, or the timeout."""
        deadline = time.time() + max(0.0, timeout)
        with self._cond:
            while True:
                fresh = [e for e in self._events if e["id"] > cursor]
                if fresh:
                    return fresh[0]
                remaining = deadline - time.time()
                if remaining <= 0:
                    return None
                self._cond.wait(min(remaining, 1.0))

    def status(self) -> dict:
        with self._cond:
            return {"running": self.running(),
                    "cursor": self._delivered,
                    "buffered": len(self._events),
                    "poll_s": self.poll_s,
                    "atspi": atspi_mod.available(),
                    **self.stats}

    def enter_internal(self) -> None:
        self._internal.depth = getattr(self._internal, "depth", 0) + 1

    def exit_internal(self) -> None:
        self._internal.depth = max(0, getattr(self._internal, "depth", 0) - 1)

    def internal(self) -> bool:
        return getattr(self._internal, "depth", 0) > 0

    def mute(self, seconds: float = 0.0) -> None:
        """Suppress events we caused ourselves (a task's own clicks)."""
        self._suppress = time.time() + max(0.0, seconds)

    # -- the watcher ------------------------------------------------------
    def _watch(self) -> None:
        last_screen = 0.0
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                self._sample_windows()
                if time.perf_counter() - last_screen >= self.screen_poll_s:
                    self._sample_screen()
                    last_screen = time.perf_counter()
            except Exception as exc:  # the watcher must outlive any one probe
                log.debug("event probe failed: %s", exc)
            self.stats["polls"] += 1
            self.stats["last_poll_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            self._stop.wait(self.poll_s)

    def _suppressed(self) -> bool:
        return time.time() < self._suppress

    def _sample_windows(self) -> None:
        if self._wins is None:
            return
        windows = self._wins.list()
        current = {w["id"]: w for w in windows}
        now = time.time()
        if self._last_windows:
            for wid, win in current.items():
                if wid in self._last_windows:
                    continue
                title = (win.get("title") or "")[:80]
                self.emit("window_open", urgent=False, window=wid,
                          app=win.get("comm") or win.get("class") or "",
                          title=title)
                # A new window IS the popup signal an agent cannot predict:
                # OAuth windows, permission prompts and save dialogs all
                # arrive this way, with no title keywords to hunt for.
                if not self._suppressed():
                    popup = popups_mod.describe_new_windows([win])
                    self.emit("popup", urgent=True, source="new-window",
                              window=wid, title=title,
                              app=win.get("comm") or "",
                              buttons=self._popup_buttons(win))
            for wid, win in self._last_windows.items():
                if wid not in current:
                    self.emit("window_close", window=wid,
                              app=win.get("comm") or "",
                              title=(win.get("title") or "")[:80])
        active = next((w for w in windows if w.get("active")), None)
        focus = f'{active.get("comm") or active.get("class") or "?"}:{(active.get("title") or "")[:60]}' if active else None
        if focus and focus != self._last_focus:
            self.emit("focus", app=(active or {}).get("comm"),
                      title=(active or {}).get("title", "")[:80])
            self._last_focus = focus
        self._last_windows = current
        self._sample_alerts(active)

    def _popup_buttons(self, window: dict) -> list[dict]:
        """Buttons inside a brand-new window, from the accessibility tree.

        This is what makes a pushed popup actionable instead of merely
        announced: the agent gets ``[{"label": "Don't Save"}]`` with ids it
        can click, in the same event.
        """
        try:
            pid = int(window.get("pid") or 0)
            if not pid:
                return []
            nodes = atspi_mod.tree(pid=pid, max_nodes=80, max_depth=6,
                                   budget_s=0.4)
            return [{"id": n["id"], "label": n["n"],
                     "role": n.get("r")}
                    for n in nodes
                    if n.get("r") in ("push button", "toggle button",
                                      "menu item", "link")
                    and n.get("n")][:8]
        except Exception:
            return []

    def _sample_alerts(self, active: dict | None) -> None:
        """AT-SPI alert/dialog nodes in the focused app, when cheap enough."""
        if (not active or self._suppressed() or self.internal()
                or not atspi_mod.available()):
            return
        from . import lock as lock_mod

        if lock_mod.blocked_reason() is not None:
            return
        try:
            pid = int(active.get("pid") or 0)
            if not pid:
                return
            nodes = atspi_mod.tree(pid=pid, max_nodes=60, max_depth=6,
                                   budget_s=0.3)
        except Exception:
            return
        title = (active.get("title") or "")
        for node in nodes:
            if node.get("r") not in ("alert", "dialog") or not node.get("n"):
                continue
            key = f"alert:{active.get('comm')}:{node['n']}"
            if key in getattr(self, "_seen_alerts", {}):
                continue
            cache = getattr(self, "_seen_alerts", None)
            if cache is None:
                cache = self._seen_alerts = {}
            # Expire so the same dialog text can be reported again later.
            for k, ts in list(cache.items()):
                if time.time() - ts > 120:
                    cache.pop(k, None)
            cache[key] = time.time()
            self.emit("popup", urgent=True, source="atspi-alert",
                      title=node["n"][:100], app=active.get("comm") or "",
                      window=title[:60], element=node["id"])

    _saw_frame = False

    def _sample_screen(self) -> None:
        """Coalesced 'something moved' signal from the perception capturer.

        The tile diff is the cheapest true statement about the screen, but an
        animation would drown the ring in events, so consecutive changes are
        coalesced into one per poll interval and carry only the changed
        fraction. The agent uses this to know *when* to read, not what.
        """
        if self._suppressed():
            return
        from . import gaze as gaze_mod
        from . import lock as lock_mod

        if lock_mod.blocked_reason() is not None:
            return
        # When continuous 15 FPS gaze is running and no custom test capturer
        # was injected on the bus, reuse gaze's latest sample instead of
        # maintaining a duplicate Capturer and duplicate X11 1080p grabs.
        if self._capturer is None:
            g = gaze_mod.shared()
            if g.running():
                sample = g.sample()
                if sample is None:
                    return
                ts = sample.get("t", 0.0)
                if ts == getattr(self, "_last_gaze_t", 0.0):
                    return
                self._last_gaze_t = ts
                tiles = int(sample.get("tiles") or 0)
                full = bool(sample.get("full"))
                if not getattr(self, "_saw_frame", False):
                    self._saw_frame = True
                    return
                if not (full or tiles):
                    return
                self.emit("screen_change", full=full, tiles=tiles,
                          pct=round(tiles / 144 * 100),
                          seq=getattr(self._perception, "seq", None))
                return
            from .capture import Capturer

            self._capturer = Capturer()
        frame = self._capturer.capture(native=False)
        diff = self._capturer.diff(frame)
        del frame
        # The first diff after a (re)start is the baseline capture: every tile
        # "changed" because there was nothing to compare against. Reporting
        # it would greet every agent with a fake 100% screen change.
        if diff.full and not getattr(self, "_saw_frame", False):
            self._saw_frame = True
            return
        self._saw_frame = True
        if not (diff.full or diff.tiles):
            return
        # `seq` used to reference an undefined `perception`, so this whole
        # emit raised NameError inside the watcher's try block: the screen
        # signal was silently never published. Read the bound perception
        # instead, and stay correct when there is none (tests, sessions).
        self.emit("screen_change", full=bool(diff.full),
                  tiles=len(diff.tiles),
                  pct=round(len(diff.tiles) / 144 * 100),
                  seq=getattr(self._perception, "seq", None))


_BUS: Bus | None = None


def bus() -> Bus:
    global _BUS
    if _BUS is None:
        _BUS = Bus()
    return _BUS


def reset() -> None:
    """Test hook: drop the singleton so a fresh bus can be built."""
    global _BUS
    if _BUS is not None:
        _BUS.stop()
    _BUS = None
