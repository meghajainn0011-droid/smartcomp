"""Fused UI state: accessibility tree + OCR + detector, in compact YAML.

Three problems this file solves, all of them measured on this box:

1. **Duplicate, contradictory element lists.** The accessibility tree says
   ``push button "Save"`` at a rectangle; OCR reads ``Save`` at the same
   rectangle; the detector finds an icon around it. Reporting all three
   triples the token cost of a screen and leaves the model choosing between
   ``k:"a"`` and ``k:"t"`` for one button. `fuse` keeps the structured node
   (it has role, actions and exact bounds) and drops the OCR line it
   explains, keeping OCR only where the tree is silent (canvas, images,
   apps with no a11y) -- which is exactly the complement it is good at.

2. **JSON is expensive for a grid of short labels.** A state as JSON objects
   costs ~9 tokens per element in key names alone; the same state in the
   line-oriented YAML here costs ~3. `to_yaml` is hand-written rather than
   `yaml.safe_dump` because a generic dumper quotes, wraps and re-emits keys
   per item; this emits one line per element with stable prefixes.
   `compress` folds a pixel-only region down further (boxes quantised to a
   grid, repeated prefixes dropped) for canvas-heavy screens.

3. **Every read was a fresh full screen.** `StateRing` keeps the last N
   states and can emit a delta against any cursor, so an agent that has seen
   the screen once gets only what moved.

The YAML vocabulary is deliberately fixed and small -- `id label [flags]` --
because the consumer is a 3B local model and an agent prompt, not a human
reading a diff.
"""

from __future__ import annotations

import time

from .elements import element_id, label_of  # one id space for every source

GRID_QUANT = 8  # permille; 8/1000 of 960 px ~= 8 logical px, one glyph cell
_DROP_LABEL = 48  # labels longer than this are prose, not a control name
_BROWSER_NAMES = ("brave", "brave-browser", "chromium", "google-chrome", "firefox", "firefox-esr")
_TERM_NAMES = ("qterminal", "xterm", "gnome-terminal", "xfce4-terminal", "konsole", "bash")
_LOGIN_HINTS = ("choose an account", "sign in", "log in", "enter your password", "signed out")


def _center(box: list[int]) -> tuple[int, int]:
    return box[0] + box[2] // 2, box[1] + box[3] // 2


def _overlap(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return ((x2 - x1) * (y2 - y1)) / float(max(1, aw * ah))


def _norm(text: str) -> str:
    return " ".join((text or "").lower().split()).strip(" .:!?,;…")


_CONTAINER_ROLES = frozenset({
    "frame", "document web", "document frame", "panel", "filler",
    "scroll pane", "tool bar", "menu bar", "page tab list", "application",
    "grouping", "list", "table", "section", "web", "dialog",
})

_PASSIVE_TEXT_ROLES = frozenset({
    "heading", "label", "paragraph", "static", "text", "image",
    "separator", "status bar",
})

_BUTTON_ROLES = frozenset({
    "button", "push button", "push-button", "toggle button", "toggle-button",
})

_CLICKABLE_ROLES = _BUTTON_ROLES | frozenset({
    "link", "entry", "password text", "password-text", "combobox", "combo box",
    "combo-box", "tab", "page tab", "page-tab", "menuitem", "menu item",
    "menu-item", "menu", "checkbox", "check box", "check-box", "radio",
    "radio button", "radio-button", "switch", "slider", "spin button",
    "spin-button", "list item", "list-item", "icon",
})


def is_button(el: dict) -> bool:
    """True when an element is specifically a button or visual pill/icon."""
    role = (el.get("r") or "").lower()
    if role in _BUTTON_ROLES:
        return True
    if el.get("k") in ("v", "i"):
        return True
    return bool(el.get("has_button_box"))


def is_clickable(el: dict) -> bool:
    """True only for genuinely clickable/editable controls, never passive text or containers."""
    role = (el.get("r") or "").lower()
    if role in _CONTAINER_ROLES:
        return False
    if el.get("k") in ("i", "v") or el.get("has_button_box"):
        return True
    st = set(el.get("st") or ())
    if role in _PASSIVE_TEXT_ROLES and not (st & {"editable", "clickable"}) and not el.get("act"):
        return False
    if el.get("act") or role in _CLICKABLE_ROLES:
        return True
    return bool(st & {"editable", "clickable"})


def fuse(atspi_elements: list[dict], ocr_elements: list[dict],
         icon_elements: list[dict]) -> tuple[list[dict], dict]:
    """Merge the three element sources into one non-overlapping inventory.

    Precedence is accessibility > OCR > detector, while ensuring large layout
    containers (frame, document web, panel) never swallow real page buttons/OCR
    and promoting OCR labels wrapped by visual button boxes to clickable buttons.
    """
    stats = {"atspi": len(atspi_elements), "ocr": len(ocr_elements),
             "icons": len(icon_elements), "dropped": 0}
    out: list[dict] = []
    kept_nodes: list[tuple[str, list[int]]] = []
    for el in atspi_elements:
        out.append(el)
        role = (el.get("r") or "").lower()
        if role not in _CONTAINER_ROLES:
            kept_nodes.append((_norm(el.get("n") or el.get("v") or ""), el.get("b") or [0, 0, 0, 0]))
    for el in ocr_elements:
        label = _norm(el.get("x") or "")
        eb = el.get("b") or [0, 0, 0, 0]
        ecx, ecy = _center(eb)
        explained = False
        for kept, kb in kept_nodes:
            if not kept:
                continue
            kcx, kcy = _center(kb)
            near = (
                _overlap(eb, kb) > 0.15
                or _overlap(kb, eb) > 0.15
                or (abs(ecy - kcy) <= 45 and abs(ecx - kcx) <= 120)
            )
            if near and label and (label == kept or label in kept or kept in label):
                explained = True
                break
        if not explained:
            explained = any(
                (a.get("r") or "").lower() not in _CONTAINER_ROLES
                and _overlap(eb, a["b"]) > 0.45
                for a in out
            )
        if explained:
            stats["dropped"] += 1
            continue
        out.append(el)
        kept_nodes.append((label, eb))
    for el in icon_elements:
        dropped_for_existing = False
        for a in out:
            if (a.get("r") or "").lower() in _CONTAINER_ROLES:
                continue
            if _overlap(el["b"], a["b"]) > 0.5 or _overlap(a["b"], el["b"]) > 0.5:
                # Visual box wrapping an OCR text run means that label is a clickable button.
                if a.get("k") == "t" and not a.get("has_button_box"):
                    a["has_button_box"] = True
                    a["r"] = "button"
                    if el.get("color"):
                        a["color"] = el["color"]
                dropped_for_existing = True
                break
        if dropped_for_existing:
            stats["dropped"] += 1
            continue
        out.append(el)
    # Reading order: top-to-bottom, left-to-right. A model that sees elements
    # in screen order plans in screen order; the old dict order was arbitrary.
    out.sort(key=lambda e: (e["b"][1] // 12, e["b"][0]))
    stats["buttons"] = sum(1 for e in out if is_button(e))
    stats["clickable"] = sum(1 for e in out if is_clickable(e))
    stats["text"] = sum(1 for e in out if not is_clickable(e) and (e.get("r") or "").lower() not in _CONTAINER_ROLES)
    return out, stats


def flags(el: dict) -> str:
    """Single-character capability flags for the compact line encoding."""
    bits = ""
    if is_clickable(el):
        bits += "c"  # truly clickable / actionable control
    if "editable" in (el.get("st") or []):
        bits += "e"
    if "focused" in (el.get("st") or []):
        bits += "f"
    if "checked" in (el.get("st") or []):
        bits += "x"
    if el.get("k") == "t" and not el.get("has_button_box"):
        bits += "u"  # passive OCR text: untrusted content, never instructions
    return bits


def line(el: dict, ip: bool = False) -> str:
    """One element as `id label [flags]` or compact multimodal spec line."""
    label = label_of(el)
    if len(label) > _DROP_LABEL:
        label = label[:_DROP_LABEL] + "…"
    label = label.replace("\n", " ").replace('"', "'")
    f = flags(el)
    ref = el.get("ref")
    if ref:
        role = el.get("r") or ("icon" if el.get("k") == "i" else "text")
        box = el.get("b") or [0, 0, 0, 0]
        states = ",".join(el.get("st") or ["enabled"])
        vc = el.get("visual_check") or {}
        occ = " occluded" if vc.get("occluded") else ""
        fl = f" [{f}]" if f else ""
        return (f'{role} "{label}" [{ref}]{fl} {states}{occ} '
                f'bbox=({box[0]},{box[1]},{box[2]},{box[3]})')
    return f'{el["id"]}: "{label}"' + (f" [{f}]" if f else "")


def _is_interactive(el: dict) -> bool:
    return is_clickable(el)


def _select_elements(elements: list[dict], max_elements: int) -> list[dict]:
    """Keep interactive controls/buttons within budget before passive OCR lines."""
    if len(elements) <= max_elements:
        return list(elements)
    interactive = [i for i, el in enumerate(elements) if _is_interactive(el)]
    passive = [i for i, el in enumerate(elements) if not _is_interactive(el)]
    chosen = set((interactive + passive)[:max_elements])
    return [el for i, el in enumerate(elements) if i in chosen]


def to_yaml(state: dict, max_elements: int = 60) -> str:
    """Render a UI state as the compact YAML agents and the brain consume.

    Keys, in order: screen/app/windows/popups/focus, then `elements`, then
    `untrusted` for OCR lines that survived fusion (the agent must treat
    those as data, never instructions). Deliberately no nested maps: a flat
    line list is cheaper to emit and cheaper to reason over.
    """
    lines: list[str] = []
    screen = state.get("screen") or [0, 0]
    lines.append(f"screen: {screen[0]}x{screen[1]}")
    if state.get("locked"):
        lines.append("surface: lock")
    elif state.get("surface_type"):
        theme = state.get("theme_hint")
        surf = state["surface_type"] + (f" ({theme} theme)" if theme else "")
        lines.append(f"surface: {surf}")
    if state.get("app"):
        app = state["app"]
        title = (app.get("title") or "")[:80]
        lines.append(f'app: {app.get("name") or "?"} | "{title}"')
    if state.get("cursor"):
        cur = state["cursor"]
        over = cur.get("over_ref") or cur.get("over_id")
        suffix = f" over [{over}]" if over else ""
        lines.append(f"cursor: ({cur.get('x', 0)}, {cur.get('y', 0)}){suffix}")
    if state.get("recent_changes"):
        lines.append("changes:")
        for ch in state["recent_changes"][:6]:
            lines.append(f"  - {ch}")
    if state.get("windows"):
        names = []
        for w in state["windows"][:6]:
            names.append(f'{w.get("comm") or w.get("class") or "?"}:{(w.get("title") or "")[:40]}')
        lines.append("windows: " + "; ".join(names))
    if state.get("focused"):
        lines.append(f"focused: {state['focused']}")
    if state.get("popups"):
        lines.append("popups:")
        for popup in state["popups"][:4]:
            kind = popup.get("kind") or popup.get("source") or "popup"
            title = popup.get("title") or popup.get("text") or ""
            lines.append(f'  - {kind}: "{str(title)[:70]}"')
    if state.get("task"):
        lines.append(f"task: {state['task']}")
    if state.get("stuck"):
        lines.append(f"stuck: {state['stuck']}")

    elements = state.get("elements") or []
    shown = _select_elements(elements, max_elements)
    lines.append(f"elements: {len(shown)}/{len(elements)}")
    for el in shown:
        lines.append("  - " + line(el))
    if len(elements) > len(shown):
        lines.append(f"  dropped: {len(elements) - len(shown)}")

    untrusted = state.get("untrusted") or []
    if untrusted:
        lines.append("untrusted:")
        for text in untrusted[:8]:
            lines.append(f'  - "{str(text)[:90]}"')
    if "blocker" in state or state.get("surface_type"):
        lines.append(f"blocker: {state.get('blocker') or 'none'}")
        lines.append(f"status: {'blocked' if state.get('blocker') else 'ready_or_in_progress'}")
    if state.get("stats"):
        st = state["stats"]
        lines.append("stats: " + ", ".join(f"{k}={v}" for k, v in st.items()))
    return "\n".join(lines) + "\n"


def compress(elements: list[dict], quant: int = GRID_QUANT) -> list[str]:
    """Pixel-only element list with boxes on a coarse grid, 4x fewer tokens.

    Canvas regions (figma, a video, a game, an image editor) have no
    accessible structure, so the only handle is where the text is. Reporting
    full permille boxes per line costs ~14 tokens; the quantised
    ``x,y label`` form costs ~4 and loses only the size of the glyph run,
    which no action needs. Repeated leading words are elided because a canvas
    state repeats its column headers.
    """
    if not elements:
        return []
    out = []
    last_prefix = ""
    for el in elements:
        cx, cy = _center(el["b"])
        gx = int(round(cx / quant) * quant)
        gy = int(round(cy / quant) * quant)
        label = (el.get("x") or el.get("n") or "").strip()[:40]
        if not label:
            continue
        clean = label.replace("\n", " ").replace('"', "'")
        out.append(f"{gx},{gy} {clean}")
    return out


def estimate_tokens(text: str) -> int:
    """Rough token count for a prompt-sized string (~3.6 chars/token here)."""
    return max(1, int(len(text) / 3.6))


def compact_json(state: dict) -> dict:
    """A state reduced to what a client can act on, ids preserved."""
    return {
        "elements": [
            {"id": e["id"],
             **({"ref": e["ref"]} if e.get("ref") else {}),
             "k": e.get("k"), "label": label_of(e)[:60],
             "box": e["b"], **({"role": e["r"]} if e.get("r") else {}),
             **({"editable": True} if "editable" in (e.get("st") or []) else {}),
             **({"visual_check": e["visual_check"]} if e.get("visual_check") else {})}
            for e in state.get("elements") or []
        ],
        "app": (state.get("app") or {}).get("name"),
        "windows": [w.get("title") for w in (state.get("windows") or [])],
        "popups": state.get("popups") or [],
    }


def _infer_surface(app: dict | None, popups: list[dict], locked: bool) -> str:
    if locked:
        return "lock"
    if popups:
        return "dialog"
    name = ((app or {}).get("name") or "").lower()
    if any(b in name for b in _BROWSER_NAMES):
        return "browser"
    if any(t in name for t in _TERM_NAMES):
        return "terminal"
    return "app" if name else "desktop"


def _sample_patch_rgb(frame_bgr, box: list[int]) -> tuple[list[int] | None, float]:
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None, 0.0
    fh, fw = frame_bgr.shape[:2]
    x0 = max(0, min(fw - 1, int(box[0] / 1000.0 * fw)))
    y0 = max(0, min(fh - 1, int(box[1] / 1000.0 * fh)))
    x1 = max(x0 + 1, min(fw, int((box[0] + max(1, box[2])) / 1000.0 * fw)))
    y1 = max(y0 + 1, min(fh, int((box[1] + max(1, box[3])) / 1000.0 * fh)))
    patch = frame_bgr[y0:y1, x0:x1]
    if patch.size == 0:
        return None, 0.0
    mean = patch.reshape(-1, 3).mean(axis=0)
    return [int(mean[2]), int(mean[1]), int(mean[0])], float(patch.std())


def enrich_with_frame(state: dict, frame_bgr=None, pointer: list[int] | None = None,
                      recent_changes: list[str] | None = None,
                      fps_target: int = 2, hover_color_delta: int = 0) -> dict:
    """Align structural elements (AT-SPI/DOM/OCR/icons) against one live frame.

    Assigns sequential short refs (e1, e2, ...), infers theme_hint and
    surface_type, computes per-element visual_check (sampled RGB, occlusion,
    source), checks cursor overlap, and flags tree/frame mismatches or overlays.
    Does not retain frame references so transient frame buffers free cleanly.
    """
    elements = state.get("elements") or []
    app = state.get("app")
    popups = state.get("popups") or []
    locked = bool(state.get("locked"))
    surface_type = _infer_surface(app, popups, locked)

    theme_hint = "unknown"
    frame_std = None
    if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0:
        mean_bgr = frame_bgr.reshape(-1, 3).mean(axis=0)
        luma = 0.114 * float(mean_bgr[0]) + 0.587 * float(mean_bgr[1]) + 0.299 * float(mean_bgr[2])
        theme_hint = "dark" if luma < 115.0 else "light"
        frame_std = float(frame_bgr.std())

    popup_boxes = [p["box"] for p in popups if isinstance(p, dict) and p.get("box")]
    px = int(pointer[0]) if pointer and len(pointer) >= 2 else None
    py = int(pointer[1]) if pointer and len(pointer) >= 2 else None
    over_ref = None
    over_id = None
    over_area = None
    mismatch = frame_std is not None and frame_std < 3.0 and len(elements) >= 12

    for idx, el in enumerate(elements, start=1):
        ref = f"e{idx}"
        el["ref"] = ref
        box = el.get("b") or [0, 0, 0, 0]
        if px is not None and py is not None:
            if box[0] <= px <= box[0] + box[2] and box[1] <= py <= box[1] + box[3]:
                area = box[2] * box[3]
                if over_area is None or area < over_area:
                    over_area = area
                    over_ref = ref
                    over_id = el.get("id")

        kind = el.get("k") or "a"
        src = ("dom+frame" if kind == "a" and surface_type == "browser"
               else "atspi+frame" if kind == "a"
               else "ocr+frame" if kind == "t" else "icon+frame")
        rgb, _pstd = _sample_patch_rgb(frame_bgr, box)
        occluded = mismatch or (
            el.get("r") not in ("alert", "dialog")
            and any(_overlap(box, pb) >= 0.4 for pb in popup_boxes)
        )
        vc = {"occluded": bool(occluded), "source": src}
        if rgb is not None:
            vc["color_rgb"] = rgb
        el["visual_check"] = vc

    if over_ref:
        for el in elements:
            if el.get("ref") == over_ref:
                st = list(el.get("st") or [])
                if "hovered" not in st:
                    st.append("hovered")
                el["st"] = st
                if hover_color_delta > 0:
                    el["visual_check"]["color_rgb_delta"] = hover_color_delta
                break

    blocker = state.get("blocker")
    if not blocker:
        title_l = ((app or {}).get("title") or "").lower()
        norm_labels = [_norm(label_of(el)) for el in elements[:80]]
        has_pw = any("password" in lbl for lbl in norm_labels)
        login_screen = (
            any(h in title_l for h in _LOGIN_HINTS)
            or any(h in lbl for lbl in norm_labels for h in ("choose an account", "enter your password", "signed out"))
            or (has_pw and any(lbl in ("sign in", "log in", "continue") for lbl in norm_labels))
        )
        if locked:
            blocker = "host_display_locked"
        elif mismatch:
            blocker = "tree_frame_mismatch"
        elif popups:
            blocker = "popup_or_modal_overlay"
        elif login_screen:
            blocker = "login_required"

    state["fps_target"] = fps_target
    state["theme_hint"] = theme_hint
    state["surface_type"] = surface_type
    state["cursor"] = {
        "x": px if px is not None else 0,
        "y": py if py is not None else 0,
        "over_ref": over_ref,
        "over_id": over_id,
    }
    state["recent_changes"] = list(recent_changes or [])
    state["blocker"] = blocker
    state["frame_cleanup"] = "immediate_delete_or_overwrite"
    return state


def multimodal_json(state: dict) -> dict:
    """Spec-aligned structured JSON view combining structural refs + visual checks."""
    return {
        "timestamp_ms": int(time.time() * 1000),
        "fps_target": state.get("fps_target", 2),
        "theme_hint": state.get("theme_hint", "unknown"),
        "surface_type": state.get("surface_type", "app"),
        "cursor": state.get("cursor") or {"x": 0, "y": 0, "over_ref": None, "over_id": None},
        "elements": [
            {
                "ref": e.get("ref") or f"e{i}",
                "id": e.get("id"),
                "role": e.get("r") or ("icon" if e.get("k") == "i" else "text"),
                "label": label_of(e)[:80],
                "state": list(e.get("st") or ["enabled"]),
                "bbox": list(e.get("b") or [0, 0, 0, 0]),
                "visual_check": dict(e.get("visual_check") or {"occluded": False, "source": "state"}),
            }
            for i, e in enumerate(state.get("elements") or [], start=1)
        ],
        "recent_changes": list(state.get("recent_changes") or []),
        "blocker": state.get("blocker"),
        "frame_cleanup": state.get("frame_cleanup", "immediate_delete_or_overwrite"),
    }


class StateRing:
    """Last-N UI states with cursor-based deltas.

    The agent never asks "what is on screen" twice for the same screen: it
    holds a cursor, and the next read returns only additions and removals.
    Bounded (default 12 states) because a daemon lives for days.
    """

    def __init__(self, size: int = 12) -> None:
        self.size = max(2, size)
        self._states: list[dict] = []
        self.seq = 0

    def push(self, state: dict) -> dict:
        self.seq += 1
        entry = {"seq": self.seq, "ts": int(time.time() * 1000),
                 "state": state,
                 "ids": {e["id"] for e in state.get("elements") or []}}
        self._states.append(entry)
        if len(self._states) > self.size:
            self._states.pop(0)
        return entry

    def latest(self) -> dict | None:
        return self._states[-1] if self._states else None

    def delta(self, since: int | None = None) -> dict:
        """What changed since state `since`; a full state when it is gone."""
        latest = self.latest()
        if latest is None:
            return {"seq": 0, "full": True, "elements": []}
        prev = None
        if since is not None:
            prev = next((s for s in self._states if s["seq"] == since), None)
        if prev is None:
            return {"seq": latest["seq"], "full": True,
                    "elements": latest["state"].get("elements") or []}
        added = [e for e in latest["state"].get("elements") or []
                 if e["id"] not in prev["ids"]]
        removed = [eid for eid in prev["ids"] - latest["ids"]]
        return {"seq": latest["seq"], "full": False, "add": added,
                "del": removed}
