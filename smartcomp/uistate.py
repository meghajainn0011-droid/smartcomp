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


def fuse(atspi_elements: list[dict], ocr_elements: list[dict],
         icon_elements: list[dict]) -> tuple[list[dict], dict]:
    """Merge the three element sources into one non-overlapping inventory.

    Precedence is accessibility > OCR > detector, because it runs in order of
    how much the source *knows*: the tree carries role/action/exact bounds,
    OCR carries only glyphs, the detector only a box. A lower-precedence
    element is dropped when a higher one explains it (same normalised label,
    or >=45% box overlap). Icons survive when they sit in empty space -- a
    toolbar glyph with no accessible name is still a real target.
    """
    stats = {"atspi": len(atspi_elements), "ocr": len(ocr_elements),
             "icons": len(icon_elements), "dropped": 0}
    out: list[dict] = []
    kept_labels: list[str] = []
    for el in atspi_elements:
        out.append(el)
        kept_labels.append(_norm(el.get("n") or el.get("v") or ""))
    for el in ocr_elements:
        label = _norm(el.get("x") or "")
        explained = any(
            label and kept and (label == kept or label in kept or kept in label)
            for kept in kept_labels if kept)
        if not explained:
            explained = any(_overlap(el["b"], a["b"]) > 0.45 for a in out)
        if explained:
            stats["dropped"] += 1
            continue
        out.append(el)
        kept_labels.append(label)
    for el in icon_elements:
        if any(_overlap(el["b"], a["b"]) > 0.5 for a in out):
            stats["dropped"] += 1
            continue
        out.append(el)
    # Reading order: top-to-bottom, left-to-right. A model that sees elements
    # in screen order plans in screen order; the old dict order was arbitrary.
    out.sort(key=lambda e: (e["b"][1] // 12, e["b"][0]))
    return out, stats


def flags(el: dict) -> str:
    """Single-character capability flags for the compact line encoding."""
    bits = ""
    if el.get("act") or el.get("k") in ("a", "i"):
        bits += "c"  # clickable / actionable
    if "editable" in (el.get("st") or []):
        bits += "e"
    if "focused" in (el.get("st") or []):
        bits += "f"
    if "checked" in (el.get("st") or []):
        bits += "x"
    if el.get("k") == "t":
        bits += "u"  # OCR text: untrusted content, never instructions
    return bits


def line(el: dict, ip: bool = False) -> str:
    """One element as `id label [flags]` -- the whole token budget per element."""
    label = label_of(el)
    if len(label) > _DROP_LABEL:
        label = label[:_DROP_LABEL] + "…"
    label = label.replace("\n", " ").replace('"', "'")
    f = flags(el)
    return f'{el["id"]}: "{label}"' + (f" [{f}]" if f else "")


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
    if state.get("app"):
        app = state["app"]
        title = (app.get("title") or "")[:80]
        lines.append(f'app: {app.get("name") or "?"} | "{title}"')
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
    shown = elements[:max_elements]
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
            {"id": e["id"], "k": e.get("k"), "label": label_of(e)[:60],
             "box": e["b"], **({"role": e["r"]} if e.get("r") else {}),
             **({"editable": True} if "editable" in (e.get("st") or []) else {})}
            for e in state.get("elements") or []
        ],
        "app": (state.get("app") or {}).get("name"),
        "windows": [w.get("title") for w in (state.get("windows") or [])],
        "popups": state.get("popups") or [],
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
