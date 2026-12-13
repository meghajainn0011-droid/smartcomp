"""One element registry shared by every perception source.

The old design had three independent id hashers -- AT-SPI in `atspi._eid`,
OCR/icons in `perception._eid`, and a third copy in `uistate.element_id` --
and only the OCR one was written into `perception.elements`. So an id an
agent legitimately read from `explain_screen` / `state_yaml` (which are built
from the accessibility tree) could not be clicked: `click_element` looked in
the OCR store, found nothing and returned "unknown element id". The same
geometry hash also changed id on every one-pixel repaint, so an id read one
call earlier died on the next.

This module is the single authority for element identity:

* `element_id()` is one deterministic function used by AT-SPI, OCR, the icon
  detector and the fused state. Same namespace, always resolvable.
* `ElementRegistry.register()` keeps an id **stable across repaints**: an
  element re-observed at a nearby position with the same kind/role/label
  inherits its previous id instead of a freshly hashed one.
* `ElementRegistry.resolve()` recovers a stale id: ids of elements that have
  been removed (or re-hashed by an older daemon) are kept briefly with their
  identity, and resolve to the live element that carries the same identity.
  This is what turns `unknown element id 8d8580` into the intended click.

Nothing here touches X, so it is fully unit-testable.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import MutableMapping

# A repaint, a focus ring or a one-row scroll moves an element by a few
# permille. A window move is hundreds. Matching within this radius is what
# distinguishes "the same control, redrawn" from "a different control".
MATCH_RADIUS = 60
# Deleted ids are remembered so the agent's next call still resolves; bounded
# because a daemon lives for days and every scroll deletes a screenful.
RECENT_LIMIT = 1024
RECENT_TTL_S = 300.0


def normalise(text: str) -> str:
    """Case/space/punctuation-insensitive form used for identity matching."""
    return " ".join(str(text or "").lower().split()).strip(" .:!?,;…\"'`")


def label_of(el: dict) -> str:
    """The visible name of an element, whichever source produced it.

    AT-SPI names live in `n`, OCR text in `x`, editable values in `v`. Every
    caller that matches a label must accept all three: matching only `x` is
    why clicking an accessibility button by label never worked.
    """
    return (el.get("n") or el.get("x") or el.get("v") or "").strip()


def kind_of(el: dict) -> str:
    return el.get("k") or "a"


def role_of(el: dict) -> str:
    return el.get("r") or ""


def center(box) -> tuple[int, int]:
    x, y, w, h = box
    return x + w // 2, y + h // 2


def identity(el: dict) -> tuple[str, str, str]:
    """What makes two observations the same control: kind, role and label."""
    return kind_of(el), role_of(el), normalise(label_of(el))


def _cell(box) -> tuple[int, int]:
    cx, cy = center(box)
    # A coarse cell keeps two same-labelled controls (list rows, toolbars)
    # apart while staying blind to repaint jitter; exact matching happens in
    # `register`, this only seeds the default hash.
    return cx // 64, cy // 64


def element_id(kind: str, box, label: str, role: str = "") -> str:
    """The one id function: deterministic for a control at a position.

    Kept for callers that only have raw fields (AT-SPI, OCR, icons). The
    registry will replace it with an inherited id when the control is already
    known, so ids also stay stable across repaints.
    """
    cx, cy = _cell(box)
    raw = f"{kind}|{role}|{normalise(label)}|{cx},{cy}".encode()
    return hashlib.blake2b(raw, digest_size=4).hexdigest()


def overlap(a, b) -> float:
    """Fraction of `a` covered by `b` (permille boxes)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return ((x2 - x1) * (y2 - y1)) / float(max(1, aw * ah))


def same_control(a: dict, b: dict, radius: int = MATCH_RADIUS) -> bool:
    """True when two elements describe the same on-screen control."""
    if identity(a) != identity(b):
        return False
    ax, ay = center(a.get("b") or [0, 0, 0, 0])
    bx, by = center(b.get("b") or [0, 0, 0, 0])
    return abs(ax - bx) <= radius and abs(ay - by) <= radius


class ElementRegistry(MutableMapping):
    """Live element inventory with stable ids and stale-id recovery.

    Implements the mapping interface the rest of the code already used as
    `perception.elements`, so every existing `.get()` / `.values()` / `pop()`
    keeps working while gaining identity-stable ids.
    """

    def __init__(self) -> None:
        self._items: dict[str, dict] = {}
        self._index: dict[tuple[str, str, str], set[str]] = {}
        # Short human-friendly multimodal refs ("e1", "e2", ...) -> element id.
        self._refs: dict[str, str] = {}
        # id -> (element, removed_at). An id the agent still holds resolves
        # here even after the element was deleted or re-hashed.
        self._recent: OrderedDict[str, tuple[dict, float]] = OrderedDict()
        # The continuous observer (gaze.py) reads this registry from its own
        # thread while perception rewrites it; an unlocked iteration would
        # raise "dictionary changed size during iteration" mid-capture.
        # Re-entrant because merge() calls register().
        self._lock = threading.RLock()

    # -- identity index ---------------------------------------------------

    @staticmethod
    def _key(el: dict) -> tuple[str, str, str]:
        return identity(el)

    def _index_add(self, key, eid: str) -> None:
        self._index.setdefault(key, set()).add(eid)

    def _index_discard(self, key, eid: str) -> None:
        ids = self._index.get(key)
        if not ids:
            return
        ids.discard(eid)
        if not ids:
            self._index.pop(key, None)

    # -- registration -----------------------------------------------------

    def _nearest(self, key, cx: int, cy: int, radius: int,
                 box: list[int] | None = None) -> dict | None:
        eff_radius = radius if key[2] else min(radius, 20)
        best, best_d = None, eff_radius * eff_radius * 2 + 1
        for eid in self._index.get(key, ()):
            cur = self._items.get(eid)
            if cur is None:
                continue
            cur_box = cur.get("b") or [0, 0, 0, 0]
            if not key[2] and box is not None and overlap(box, cur_box) < 0.45:
                continue
            bx, by = center(cur_box)
            d = (bx - cx) ** 2 + (by - cy) ** 2
            if abs(bx - cx) <= eff_radius and abs(by - cy) <= eff_radius and d < best_d:
                best, best_d = cur, d
        return best

    def _nearest_recent(self, key, cx: int, cy: int, radius: int,
                        box: list[int] | None = None) -> dict | None:
        eff_radius = radius if key[2] else min(radius, 20)
        now = time.time()
        for eid in list(self._recent):
            el, ts = self._recent[eid]
            if now - ts > RECENT_TTL_S:
                self._recent.pop(eid, None)
                continue
            if self._key(el) != key:
                continue
            el_box = el.get("b") or [0, 0, 0, 0]
            if not key[2] and box is not None and overlap(box, el_box) < 0.45:
                continue
            bx, by = center(el_box)
            if abs(bx - cx) <= eff_radius and abs(by - cy) <= eff_radius:
                return el
        return None

    def register(self, el: dict) -> dict:
        """Store `el`, giving it the id of the same control if it is known.

        Returns the stored element (which may not be the argument if a live
        record was updated in place), with `el["id"]` set to its stable id.
        """
        with self._lock:
            return self._register(el)

    def _register(self, el: dict) -> dict:
        key = self._key(el)
        box = el.get("b") or [0, 0, 0, 0]
        cx, cy = center(box)

        known = self._nearest(key, cx, cy, MATCH_RADIUS, box=box)
        if known is not None:
            eid = known["id"]
            el["id"] = eid
            self._items[eid] = el
            return el

        # A control that was just deleted (its region repainted) is the same
        # control re-added: resurrect its id instead of minting a new one.
        gone = self._nearest_recent(key, cx, cy, MATCH_RADIUS, box=box)
        if gone is not None:
            eid = gone.get("id") or element_id(kind_of(el), box,
                                              label_of(el), role_of(el))
            self._recent.pop(eid, None)
            el["id"] = eid
            self._items[eid] = el
            self._index_add(key, eid)
            return el

        eid = element_id(kind_of(el), box, label_of(el), role_of(el))
        base, n = eid, 2
        while eid in self._items:
            eid = f"{base}-{n}"
            n += 1
        el["id"] = eid
        self._items[eid] = el
        self._index_add(key, eid)
        return el

    # -- lookup -----------------------------------------------------------

    def peek(self, el: dict) -> dict | None:
        """The stored form of this observation, live or recently deleted."""
        key = self._key(el)
        box = el.get("b") or [0, 0, 0, 0]
        cx, cy = center(box)
        with self._lock:
            return self._nearest(key, cx, cy, MATCH_RADIUS, box=box) or \
                self._nearest_recent(key, cx, cy, MATCH_RADIUS, box=box)

    def resolve(self, eid: str) -> dict | None:
        """Live element for `eid` or short ref (e.g. 'e3'), recovering stale ids."""
        with self._lock:
            mapped = self._refs.get(eid)
            if mapped and mapped in self._items:
                return self._items[mapped]
            return self._resolve(eid)

    def set_refs(self, elements: list[dict]) -> None:
        """Update short ref aliases (e.g. 'e1' -> element id) from a fused state."""
        with self._lock:
            self._refs = {
                str(el["ref"]): str(el["id"])
                for el in elements
                if isinstance(el, dict) and el.get("ref") and el.get("id")
            }

    def _resolve(self, eid: str) -> dict | None:
        el = self._items.get(eid)
        if el is not None:
            return el
        entry = self._recent.get(eid)
        if entry is None:
            return None
        stale, _ts = entry
        cands = [self._items[i] for i in self._index.get(self._key(stale), ())
                 if i in self._items]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        sx, sy = center(stale.get("b") or [0, 0, 0, 0])
        return min(cands, key=lambda e: (
            (center(e["b"])[0] - sx) ** 2 + (center(e["b"])[1] - sy) ** 2))

    def resolve_label(self, label: str, limit: int = 8) -> tuple[list[dict], list[dict]]:
        """(exact, partial) live elements whose visible label matches."""
        needle = normalise(label)
        exact: list[dict] = []
        partial: list[dict] = []
        if not needle:
            return exact, partial
        with self._lock:
            items = list(self._items.values())
        for el in items:
            text = normalise(label_of(el))
            if not text:
                continue
            if text == needle:
                exact.append(el)
            elif needle in text:
                partial.append(el)
        return exact[:limit], partial[:limit]

    # -- inventory maintenance -------------------------------------------

    def merge(self, elements: list[dict], prune_rect: list[int] | None = None,
              prune_kinds: set[str] | None = None) -> int:
        """Register a fused observation and drop stale elements it supersedes.

        `prune_rect` is the region the observation covers (the window that
        was read). Elements inside it that were not observed are removed --
        otherwise a control that disappeared stays clickable at its old
        coordinates. Elements outside it belong to other windows and survive.

        `prune_kinds` limits pruning to sources that are authoritative for
        the observation: the accessibility walk prunes kind 'a' only, so an
        OCR-read popup the tree could not describe is not thrown away merely
        because it was filtered out by fusion.
        """
        with self._lock:
            return self._merge(elements, prune_rect, prune_kinds)

    def _merge(self, elements: list[dict], prune_rect: list[int] | None,
               prune_kinds: set[str] | None) -> int:
        seen: set[str] = set()
        for el in elements:
            if not isinstance(el, dict) or "b" not in el:
                continue
            seen.add(self.register(el)["id"])
        if prune_rect is None:
            return 0
        px, py, pw, ph = prune_rect
        observed = [self._items[eid] for eid in seen if eid in self._items]
        pruned = 0
        for eid, el in list(self._items.items()):
            if eid in seen:
                continue
            cx, cy = center(el.get("b") or [0, 0, 0, 0])
            if not (px <= cx <= px + pw and py <= cy <= py + ph):
                continue
            authoritative = prune_kinds is not None and kind_of(el) in prune_kinds
            # An OCR/icon element squarely under an observed node is the same
            # control seen twice; keeping both makes every label ambiguous.
            explained = any(
                overlap(el["b"], other["b"]) >
                (0.5 if identity(other) == identity(el) else 0.7)
                for other in observed)
            if not authoritative and not explained:
                continue
            del self._items[eid]
            self._index_discard(self._key(el), eid)
            self._remember(el)
            pruned += 1
        return pruned

    def _remember(self, el: dict) -> None:
        eid = el.get("id")
        if not eid:
            return
        self._recent[eid] = (dict(el), time.time())
        self._recent.move_to_end(eid)
        while len(self._recent) > RECENT_LIMIT:
            self._recent.popitem(last=False)

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self._items.values())

    # -- mapping interface -----------------------------------------------

    # Mapping semantics are the LIVE inventory only; a stale id is recovered
    # explicitly with `resolve()`. Mixing the two here would make `pop()` over
    # deleted ids delete the wrong entry and crash the delta pass.
    def __getitem__(self, eid: str) -> dict:
        el = self._items.get(eid)
        if el is None:
            raise KeyError(eid)
        return el

    def __setitem__(self, _eid: str, el: dict) -> None:
        self.register(el)

    def __delitem__(self, eid: str) -> None:
        with self._lock:
            el = self._items.pop(eid, None)
            if el is None:
                raise KeyError(eid)
            self._index_discard(self._key(el), eid)
            self._remember(el)

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, eid: object) -> bool:
        return eid in self._items

    def get(self, eid: str, default=None):
        el = self._items.get(eid)
        if el is not None:
            return el
        mapped = self._refs.get(eid)
        return self._items.get(mapped, default) if mapped else default
