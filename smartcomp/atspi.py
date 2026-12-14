"""Native UI structure from AT-SPI2, without looking at a single pixel.

OCR guesses what a button says by reading glyphs; the accessibility tree
*states* it: role ``push button``, name ``Save``, exact screen rectangle, and
usually the action itself. It is also an order of magnitude cheaper -- a
measured 55 ms for a 67-node panel walk against ~3.6 s for a full-screen
tesseract pass -- and it never misreads ``Sign in`` as ``Sign im``.

Two limits shape how this is used:

* Coverage is per toolkit. GTK/Qt/Electron apps expose rich trees; plain X11
  apps (xterm, some games) and anything drawn on a canvas expose nothing.
  So the tree is the FIRST source and OCR is the fallback, never the reverse.
* A tree read is a DBus round trip per node, and a browser document can hold
  thousands of nodes. Every read is therefore capped by node count, depth and
  a wall-clock budget, and only the frontmost app (or one requested pid) is
  walked for perception. A full-tree sweep stays available for debugging.

Nothing here sends input. An accessible's ``do_action`` is exposed as an
optional invoker because it is more reliable than a synthetic click on a
window that is not focused, but the caller decides.
"""

from __future__ import annotations

import functools
import os
import socket
import threading
import time
from pathlib import Path

from . import config
from . import elements as elements_mod

# AT-SPI calls are DBus round trips through PyGObject. The watcher and the
# brain both walk the tree, and a walk is hundreds of sequential calls whose
# replies must not interleave with another thread's, so walks are serialized.
# Re-entrant: tree() and invoke() both walk internally.
_LOCK = threading.RLock()


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _LOCK:
            return fn(*args, **kwargs)

    return wrapper

_MAX_NODES = 900
_MAX_DEPTH = 28
_BUDGET_S = 1.2

# Roles that carry no information for an agent: containers whose children
# are the real content, and leaf decorations that are never actionable.
_SKIP_ROLES = {
    "redundant object", "unknown", "filler", "separator", "scroll bar",
    "application", "desktop frame",
}
# Union roles worth reporting even with an empty name: the agent can act on
# them (click a list item, a tab, a menu entry) once a label or index exists.
_ACTIONABLE_ROLES = {
    "push button", "toggle button", "check box", "radio button", "menu item",
    "check menu item", "radio menu item", "link", "entry", "text", "password text",
    "combo box", "list item", "tab", "page tab", "tree item", "slider",
    "spin button", "menu", "menu bar", "tool bar", "dialog", "alert",
    "frame", "document web", "document frame", "table cell", "icon",
}

_backend = None
_backend_error = None


def _probe_atspi_bus() -> bool:
    """Verify an AT-SPI2 bus socket is reachable before Atspi.init() can g_error() abort."""
    addr = os.environ.get("AT_SPI_BUS_ADDRESS", "").strip()
    if not addr:
        rt = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
        sock = rt / "at-spi" / "bus"
        if sock.exists():
            addr = f"unix:path={sock}"
            os.environ["AT_SPI_BUS_ADDRESS"] = addr
    if addr.startswith("unix:path="):
        sock_path = addr.split("unix:path=", 1)[1].split(",", 1)[0]
        if not Path(sock_path).exists():
            return False
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                s.connect(sock_path)
            return True
        except OSError:
            return False
    return bool(addr or os.environ.get("DBUS_SESSION_BUS_ADDRESS"))


@_locked
def _load():
    """Import Atspi once; None when gi/typelib or the a11y bus is missing."""
    global _backend, _backend_error
    if _backend is not None or _backend_error is not None:
        return _backend
    try:
        if not _probe_atspi_bus():
            raise RuntimeError("AT-SPI2 accessibility bus socket unreachable")
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi

        Atspi.init()
        # A cheap probe: an uninitialised bus answers 0 children silently,
        # which would look like "every app has no UI" instead of "disabled".
        if Atspi.get_desktop(0).get_child_count() < 1:
            raise RuntimeError("accessibility bus reports no applications")
        _backend = Atspi
    except Exception as exc:  # pragma: no cover - environment dependent
        _backend_error = f"{type(exc).__name__}: {exc}"
        _backend = None
    return _backend


def available() -> bool:
    return _load() is not None


def status() -> dict:
    return {"available": available(), "error": _backend_error}


def _permille(v: int, span: int) -> int:
    return max(0, min(1000, int(round(v / max(1, span) * 1000))))


def _box(obj, native_w: int, native_h: int) -> list[int] | None:
    Atspi = _backend
    try:
        ext = obj.get_extents(Atspi.CoordType.SCREEN)
    except Exception:
        return None
    if ext is None or ext.width <= 0 or ext.height <= 0:
        return None
    # An unset extent comes back as INT32_MIN: an invisible node, not a
    # screen-size-away one.
    if ext.x <= -100000 or ext.y <= -100000:
        return None
    if ext.x + ext.width < 0 or ext.y + ext.height < 0:
        return None
    return [
        _permille(max(0, ext.x), native_w),
        _permille(max(0, ext.y), native_h),
        _permille(min(ext.width, native_w), native_w),
        _permille(min(ext.height, native_h), native_h),
    ]


def _states(obj) -> list[str]:
    Atspi = _backend
    try:
        sset = obj.get_state_set()
    except Exception:
        return []
    out = []
    for name in ("FOCUSED", "ENABLED", "EDITABLE", "CHECKED", "SELECTED",
                 "EXPANDED", "SENSITIVE", "SHOWING"):
        try:
            if sset.contains(getattr(Atspi.StateType, name)):
                out.append(name.lower())
        except Exception:
            continue
    return out


def _actions(obj) -> list[str]:
    try:
        iface = obj.get_action_iface()
    except Exception:
        return []
    if iface is None:
        return []
    try:
        n = iface.get_n_actions()
    except Exception:
        return []
    out = []
    for i in range(min(n, 6)):
        try:
            out.append(iface.get_action_name(i) or f"action-{i}")
        except Exception:
            continue
    return out


def _value(obj) -> str | None:
    """The text an editable/entry currently holds, when it has one."""
    try:
        tiface = obj.get_text_iface()
        if tiface is not None:
            text = tiface.get_text(0, -1)
            if text:
                return str(text)[:200]
    except Exception:
        pass
    return None


def _eid(role: str, name: str, box: list[int]) -> str:
    """AT-SPI ids use the shared element namespace (see elements.py).

    A separate hash here was the root of "unknown element id": the tree's
    ids never entered the store the click path consulted.
    """
    return elements_mod.element_id("a", box, name, role=role)


def apps() -> list[dict]:
    """Top-level accessible applications: name, pid, child count."""
    Atspi = _load()
    if Atspi is None:
        return []
    out = []
    with _LOCK:
        try:
            desktop = Atspi.get_desktop(0)
            for i in range(desktop.get_child_count()):
                app = desktop.get_child_at_index(i)
                if app is None:
                    continue
                try:
                    pid = app.get_process_id()
                except Exception:
                    pid = -1
                out.append({"name": app.get_name(), "pid": pid,
                            "children": app.get_child_count()})
        except Exception:
            return out
    return out


@_locked
def app_for_pid(pid: int):
    Atspi = _load()
    if Atspi is None:
        return None
    try:
        desktop = Atspi.get_desktop(0)
        for i in range(desktop.get_child_count()):
            app = desktop.get_child_at_index(i)
            if app is None:
                continue
            try:
                if app.get_process_id() == pid:
                    return app
            except Exception:
                continue
    except Exception:
        pass
    return None


@_locked
def tree(window: dict | None = None, pid: int | None = None,
         max_nodes: int = _MAX_NODES, max_depth: int = _MAX_DEPTH,
         native_size: tuple[int, int] | None = None,
         budget_s: float = _BUDGET_S) -> list[dict]:
    """Walk the accessibility tree of one app into flat element dicts.

    `window` is a `list_windows` entry (its pid selects the app); `pid` is
    the explicit alternative. No window and no pid walks every application,
    which is what a debug sweep wants and perception does not.

    Returns elements in the same permille box space as OCR/detector output so
    the two can be fused and addressed identically:
    ``{id, k:"a", r:role, n:name, b:, act:[...], st:[...], v:value?}``.
    """
    Atspi = _load()
    if Atspi is None:
        return []
    native_w, native_h = native_size or config.native_size()
    roots = []
    if window is not None:
        app = app_for_pid(int(window.get("pid") or -1))
        if app is None:
            # pid may be 0 on some WMs; fall back to matching the WM class
            # name against the application's accessible name.
            want = (window.get("comm") or window.get("class") or "").lower()
            for candidate in apps():
                if want and want.split(".")[0] in (candidate["name"] or "").lower():
                    app = app_for_pid(candidate["pid"])
                    break
        if app is not None:
            roots.append(app)
    elif pid is not None:
        app = app_for_pid(int(pid))
        if app is not None:
            roots.append(app)
    else:
        try:
            desktop = Atspi.get_desktop(0)
            roots = [desktop.get_child_at_index(i)
                     for i in range(desktop.get_child_count())]
        except Exception:
            roots = []

    deadline = time.perf_counter() + budget_s
    out: list[dict] = []
    for root in roots:
        if root is None:
            continue
        _walk(root, 0, out, native_w, native_h, max_nodes, max_depth, deadline)
        if len(out) >= max_nodes or time.perf_counter() > deadline:
            break
    return out


def _walk(obj, depth: int, out: list[dict], native_w: int, native_h: int,
          max_nodes: int, max_depth: int, deadline: float) -> None:
    Atspi = _backend
    if depth > max_depth or len(out) >= max_nodes or time.perf_counter() > deadline:
        return
    try:
        count = obj.get_child_count()
    except Exception:
        return
    for i in range(count):
        if len(out) >= max_nodes or time.perf_counter() > deadline:
            return
        try:
            child = obj.get_child_at_index(i)
        except Exception:
            continue
        if child is None:
            continue
        try:
            role = (child.get_role_name() or "").lower()
        except Exception:
            role = ""
        try:
            name = (child.get_name() or "").strip()
        except Exception:
            name = ""
        box = _box(child, native_w, native_h)
        if box is not None and role not in ("frame", "document web", "document frame", "panel", "scroll pane", "section", "grouping"):
            bx, by, bw, bh = box
            if by > 1060 or by + bh < -40 or bx > 1060 or bx + bw < -40:
                continue
        acts = _actions(child)
        states = _states(child)
        value = _value(child)
        informative = (
            (name or value or acts)
            and role not in _SKIP_ROLES
            and role in _ACTIONABLE_ROLES
        )
        if informative and box is not None:
            label = name or (value or "")
            el = {
                "id": _eid(role, label[:60], box),
                "k": "a",
                "r": role,
                "n": label[:120],
                "b": box,
            }
            if acts:
                el["act"] = acts[:3]
            useful_states = [s for s in states if s in ("focused", "editable",
                                                        "checked", "selected",
                                                        "expanded")]
            if useful_states:
                el["st"] = useful_states
            if value and value != name:
                el["v"] = value[:120]
            out.append(el)
        _walk(child, depth + 1, out, native_w, native_h, max_nodes, max_depth,
              deadline)


def find(needle: str, elements: list[dict], limit: int = 8) -> list[dict]:
    """Elements whose role/name/value contains `needle` (case-insensitive)."""
    low = (needle or "").lower().strip()
    if not low:
        return []
    hits = []
    for el in elements:
        hay = " ".join(str(el.get(k) or "") for k in ("n", "v", "r", "act"))
        if low in hay.lower():
            hits.append(el)
            if len(hits) >= limit:
                break
    return hits


@_locked
def invoke(element_id: str, elements: list[dict]) -> dict:
    """Fire an accessible's own action instead of synthesizing a click.

    Falls back to ``{"ok": False, "reason": "no accessible action"}`` so the
    caller can click the box center instead.
    """
    Atspi = _load()
    if Atspi is None:
        return {"ok": False, "reason": "AT-SPI unavailable"}
    target = next((el for el in elements if el.get("id") == element_id), None)
    if target is None:
        return {"ok": False, "reason": "unknown element"}
    # Elements carry no live object handle (they cross a JSON boundary), so
    # the tree is re-walked and the element matched by its stable id. A live
    # registry may have inherited an id across repaints, so the control's
    # identity is the fallback match -- otherwise invoke silently misses.
    for el, obj in _tree_with_objects():
        if el["id"] != element_id and not elements_mod.same_control(target, el):
            continue
        try:
            iface = obj.get_action_iface()
            if iface is None or iface.get_n_actions() < 1:
                return {"ok": False, "reason": "no accessible action"}
            iface.do_action(0)
            return {"ok": True, "action": iface.get_action_name(0)}
        except Exception as exc:
            return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
    return {"ok": False, "reason": "element not in a live tree"}


def _tree_with_objects():
    """Yield (element, live_accessible) for the frontmost-window walk."""
    Atspi = _load()
    if Atspi is None:
        return
    native_w, native_h = config.native_size()
    try:
        desktop = Atspi.get_desktop(0)
    except Exception:
        return
    deadline = time.perf_counter() + _BUDGET_S
    for i in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(i)
        if app is None:
            continue
        yield from _walk_objects(app, 0, native_w, native_h, deadline)


def _walk_objects(obj, depth, native_w, native_h, deadline):
    if depth > _MAX_DEPTH or time.perf_counter() > deadline:
        return
    try:
        count = obj.get_child_count()
    except Exception:
        return
    for i in range(count):
        try:
            child = obj.get_child_at_index(i)
        except Exception:
            continue
        if child is None:
            continue
        try:
            role = (child.get_role_name() or "").lower()
            name = (child.get_name() or "").strip()
        except Exception:
            role, name = "", ""
        box = _box(child, native_w, native_h)
        if box is not None and role in _ACTIONABLE_ROLES:
            yield {"id": _eid(role, (name or "")[:60], box), "r": role,
                   "n": name, "b": box}, child
        yield from _walk_objects(child, depth + 1, native_w, native_h, deadline)
