"""The brain: a small local agent that owns the whole flow, not one click.

Before this, smartcomp was a toolbox and the *agent* had to be the driver: one
MCP call per click, one fresh perception pass per call, one model turn between
them. That is why it felt slow and why smartcomp looked dumb -- all the
judgement lived in the caller, and the caller had no cheap way to see the
screen.

The brain inverts that. `do("post the reel /home/damon/x.mp4 to instagram,
caption ...")` runs the entire flow inside the daemon:

    intent -> flow/reflex hint -> observe (AT-SPI + OCR fused, YAML)
           -> act -> verify progress -> repeat
           -> success: save a skill and update the weights
           -> stuck:   push `needs_guidance` to the agent with the exact
                       screen, then WAIT for guidance instead of guessing

Three tiers, cheapest first, because the LLM is the expensive part and this
box cold-loads a 3B model in ~53 s:

1. **Reflex** -- a matching flow milestone, a learned skill, or an obvious
   label from the goal text. No model call, milliseconds.
2. **Local model** -- a 135M GGUF loaded *in this process* by llama.cpp (no
   Ollama, no second daemon), given the compact state and asked for exactly
   one action. Its target enum is the on-screen label list, so an invented
   button cannot be generated. Only reached when the reflex has nothing.
3. **Agent** -- when neither tier can make progress, the task stops and
   reports. That is a feature: a wrong click on a logged-in site is worse
   than a question.

Everything it does is recorded as tool-call steps, so a successful run is
directly replayable by `run_skill`, and every outcome trains the weights in
weights.py. This is the "gets smarter with use" loop, with the honesty that
what improves is a learned policy + skill library, not transformer weights.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import threading
import time
import uuid

from . import atspi as atspi_mod
from . import config
from . import flows as flows_mod
from . import native as native_mod
from . import skillbook as skillbook_mod
from . import uistate
from . import weights as weights_mod

log = logging.getLogger("smartcomp.brain")

_SEMANTIC_GROUPS: dict[str, tuple[str, ...]] = {
    "next": (
        "next", "continue", "save and continue", "save & continue", "proceed",
        "forward", "move forward", "review", "review and submit", "review & submit",
        "submit", "submit application",
    ),
    "forward": ("forward", "next", "continue", "save and continue", "proceed"),
    "continue": ("continue", "next", "save and continue", "proceed", "submit"),
    "apply": ("apply", "apply now", "easy apply", "quick apply", "apply on company site", "submit application"),
    "submit": ("submit", "submit application", "send application", "finish", "complete", "confirm"),
    "save": ("save", "save changes", "save & close", "done", "update"),
    "accept": ("accept", "accept all", "i understand", "agree", "allow all", "consent", "got it", "ok"),
    "search": ("search", "find", "q search", "search input", "search jobs", "type to search", "filter"),
    "close": ("close", "dismiss", "cancel", "no thanks", "not now", "skip"),
}


def _expand_semantic_terms(terms: list[str]) -> list[str]:
    out: list[str] = []
    for raw in terms:
        low = _norm(raw)
        if not low:
            continue
        if low not in out:
            out.append(low)
        for key, syns in _SEMANTIC_GROUPS.items():
            if low == key or re.search(rf"\b{re.escape(key)}\b", low):
                for s in syns:
                    if s not in out:
                        out.append(s)
    return out

BROWSERS = ("firefox", "chromium", "brave")
STOP_WORDS = {"the", "a", "an", "to", "on", "in", "of", "and", "then", "please",
              "my", "me", "for", "with", "it", "is", "at", "by", "from"}

FILE_RE = re.compile(
    r"(?:~|/)[\w./\- ()]+\.(?:mp4|mov|mkv|webm|avi|jpg|jpeg|png|gif|webp|pdf|csv|txt|zip)\b", re.I)
URL_RE = re.compile(
    r"(https?://[^\s,;]+|www\.[^\s,;]+|"
    r"\b[\w-]+\.(?:com|org|net|io|in|co|ai|dev|app|me)\b[^\s,;]*)")
CAPTION_RE = re.compile(
    r"(?:caption|description|with text|saying|title)\s*[:\-]?\s*[\"']?([^\"'\n]+)", re.I)
QUOTED_RE = re.compile(r"[\"']([^\"'\n]{3,200})[\"']")


def norm_goal(goal: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (goal or "").lower()))


def slug(text: str, limit: int = 48) -> str:
    words = [w for w in norm_goal(text).split() if w not in STOP_WORDS]
    return "-".join(words)[:limit] or "task"


def parse_intent(goal: str) -> dict:
    """Pull the structured facts a flow needs out of one sentence.

    Deliberately not an LLM call: the verbs and nouns an agent uses are few
    and stable, and a parse that costs 0 ms is what lets the reflex tier
    answer most requests without touching the model.
    """
    text = goal or ""
    low = text.lower()
    file_match = FILE_RE.search(text)
    url_match = URL_RE.search(text)
    quoted = QUOTED_RE.search(text)
    caption_match = CAPTION_RE.search(text)
    site = None
    for name in flows_mod.SITES:
        if re.search(rf"\b{name}\b", low):
            site = name
            break
    verb = None
    for candidate, pattern in (
        ("post", r"\b(?:post|upload|publish|share)\b"),
        ("open", r"(?:^|[;,->\n]|\bthen\b|\band\b)\s*(?:open|launch|start|go\s+to|goto|visit|navigate)\b"),
        ("read", r"(?:^|[;,->\n]|\bthen\b|\band\b)\s*(?:read|what|tell\s+me|describe|explain|summarize)\b"),
        ("click", r"\b(?:click|press|tap|follow|submit|apply)\b"),
        ("type", r"\b(?:type|enter|write|fill|comment|reply)\b"),
        ("search", r"\b(?:search|find)\b"),
    ):
        if re.search(pattern, low):
            verb = candidate
            break
    caption = caption_match.group(1).strip() if caption_match else (
        quoted.group(1).strip() if quoted else "")
    return {
        "verb": verb,
        "site": site,
        "url": url_match.group(1) if url_match else None,
        "file": file_match.group(0).strip() if file_match else None,
        "caption": caption[:300],
        "app": next((b for b in BROWSERS if b in low), None),
    }


# -- local model -------------------------------------------------------------

class LLM:
    """Thin Ollama client. One JSON answer, a hard timeout, honest failure.

    `format: json` makes Ollama constrain decoding to valid JSON, which is
    the difference between parsing an action and regex-mining prose once in
    three calls. Nothing here retries on a timeout: a planning call that
    takes longer than the caller is willing to wait has already lost, and
    the brain escalates instead of blocking the task queue.
    """

    def __init__(self) -> None:
        from . import local_llm

        self._impl = local_llm.llm()
        self.model = self._impl.path.name
        self.url = "in-process"
        self.last_ms = 0.0

    def available(self) -> bool:
        return self._impl.available()

    def choose(self, goal: str, milestone: str, labels: list[str],
               history: list[str] | None = None,
               guidance: list[str] | None = None) -> dict | None:
        out = self._impl.choose(goal, milestone, labels, history=history,
                                guidance=guidance)
        self.last_ms = self._impl.last_ms
        return out

    def ask(self, prompt: str, system: str | None = None,
            max_tokens: int | None = None,
            schema: dict | None = None) -> dict | None:
        reply = self._impl.ask(prompt, system=system, max_tokens=max_tokens,
                               schema=schema)
        self.last_ms = self._impl.last_ms
        return reply

    def status(self) -> dict:
        out = self._impl.status()
        out["enabled"] = config.llm_enabled()
        out["last_ms"] = round(self.last_ms, 1)
        return out


def _first_json(text: str) -> dict | None:
    """The first JSON object in a reply (models still add prose sometimes)."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start:i + 1])
                        return parsed if isinstance(parsed, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


# The action vocabulary is enforced by the grammar built in local_llm.py, so
# there is no prose system prompt to drift out of sync with it.


# -- the brain ---------------------------------------------------------------

class Task:
    def __init__(self, goal: str, intent: dict) -> None:
        self.id = uuid.uuid4().hex[:10]
        self.goal = goal
        self.intent = intent
        self.steps: list[dict] = []
        self.status = "running"
        self.created = time.time()
        self.done = threading.Event()
        self.result: dict | None = None
        self.guidance: list[str] = []
        self.stuck: str | None = None
        self.state: dict | None = None
        self.milestone_index: int = 0


class Brain:
    def __init__(self, registry: dict, memory, wins, perception, bus=None) -> None:
        self.registry = registry
        self.memory = memory
        self.wins = wins
        self.perception = perception
        self.bus = bus
        self.llm = LLM()
        self.weights = weights_mod.Weights()
        self._lock = threading.Lock()
        self._pending: dict[str, Task] = {}
        self._last: dict | None = None
        self.stats = {"runs": 0, "ok": 0, "escalated": 0, "llm_calls": 0}

    # -- public -----------------------------------------------------------
    def do(self, goal: str, file: str | None = None, caption: str | None = None,
           url: str | None = None, app: str | None = None,
           profile: str | None = None, wait_s: float = 120.0,
           reuse: bool = True) -> dict:
        """Run a whole goal. One call in, one report out (or a question)."""
        intent = parse_intent(goal)
        if file:
            intent["file"] = file
        if caption:
            intent["caption"] = caption
        if url:
            intent["url"] = url
        if app:
            intent["app"] = app
        if profile:
            intent["profile"] = profile
        task = Task(goal, intent)
        if not self._lock.acquire(timeout=max(0.1, wait_s)):
            self._await_guidance(task, "another brain task is running")
            return {"ok": False, "busy": True, "task_id": task.id, "goal": goal}
        try:
            result = self._run(task)
        finally:
            self._lock.release()
            config.trim_heap()
        task.result = result
        task.done.set()
        self._last = {"task_id": task.id, "goal": goal,
                      "ok": bool(result.get("ok")),
                      "needs_guidance": bool(result.get("needs_guidance"))}
        return result

    def guide(self, task_id: str, instruction: str,
              wait_s: float = 120.0) -> dict:
        """Answer a stuck task and let it continue from where it stopped.

        The guidance is appended to the task's prompt context AND learned:
        a popup that needed "click Allow" becomes an observation keyed by
        the popup's own text, so the same dialog is handled reflexively next
        time without a round trip.
        """
        task = self._pending.pop(task_id, None)
        if task is None:
            return {"ok": False, "error": f"no task waiting for guidance: {task_id}",
                    "pending": list(self._pending)}
        task.guidance.append(instruction)
        if task.state and task.stuck:
            self._learn_guidance(task.goal, instruction, task.stuck,
                                 task.state)
        if not self._lock.acquire(timeout=max(0.1, wait_s)):
            self._pending[task.id] = task
            return {"ok": False, "busy": True, "task_id": task.id}
        try:
            result = self._run(task)
        finally:
            self._lock.release()
            config.trim_heap()
        task.result = result
        task.done.set()
        return result

    def status(self) -> dict:
        return {
            "ok": True,
            "llm": self.llm.status(),
            "weights": self.weights.snapshot(),
            "stats": self.stats,
            "pending": [{"task_id": t.id, "goal": t.goal, "stuck": t.stuck}
                        for t in self._pending.values()],
            "last": self._last,
            "atspi": atspi_mod.status(),
        }

    def teach(self, goal: str, steps: list[dict], note: str = "",
              success: bool = True) -> dict:
        """Let the agent hand the brain a verified answer.

        This is the "edit the weights with the big model" path: the agent
        states what worked, the brain stores it as a skill and moves the
        policy weights toward that strategy, so the next similar goal starts
        from the corrected behaviour.
        """
        clean = [s for s in steps if isinstance(s, dict) and s.get("tool")]
        if not clean:
            return {"ok": False, "error": "steps must be [{tool,args}]"}
        name = f"brain/{slug(goal)}"
        self.memory.learn_skill(name, clean, f"brain:{norm_goal(goal)}" +
                               (f" | {note}" if note else ""))
        upd = self.weights.observe(goal, note or name, success)
        return {"ok": True, "skill": name, "steps": len(clean), "weights": upd}

    # -- observation ------------------------------------------------------
    def observe(self, detect: bool = False,
                window_id: str | None = None,
                app: str | None = None) -> dict:
        """One fused, compact view of the screen: the brain's whole world.

        `window_id` or `app` scopes perception to that specific window instead
        of whatever other window happens to sit beside it, so callers never need
        to maximize windows to stay accurate.
        """
        windows = self.wins.list()
        active = next((w for w in windows if w.get("active")), None)
        if window_id:
            active = next((w for w in windows if w.get("id") == window_id),
                          active)
        elif app:
            active = self._window_for(app) or active
        nodes: list[dict] = []
        if active is not None and atspi_mod.available():
            try:
                nodes = atspi_mod.tree(window=active, max_nodes=160,
                                       max_depth=10)
            except Exception as exc:
                log.debug("atspi walk failed: %s", exc)
        # OCR is the expensive half (measured 0.5-8 s a pass on this box); the
        # accessibility tree is 0.1-0.25 s and already carries the labels and
        # boxes of everything it can see. So OCR only runs when the tree is
        # poor -- a canvas, a video, an app with accessibility off. This is
        # the single biggest speedup in the rewrite: a browser read drops
        # from seconds to ~0.2 s without losing a single actionable element.
        active_comm = ((active or {}).get("comm") or (active or {}).get("class") or "").lower()
        is_browser = any(b in active_comm for b in ("firefox", "brave", "chromium", "chrome"))
        doc_idx = next(
            (i for i, n in enumerate(nodes)
             if (n.get("r") or "").lower() in ("document web", "document frame")),
            None,
        )
        if doc_idx is not None:
            rich_tree = len([n for n in nodes[doc_idx + 1:] if n.get("n")]) >= 8
        elif is_browser:
            # Never skip page OCR/icons just because browser chrome top menus have 12+ labels.
            rich_tree = False
        else:
            rich_tree = len([n for n in nodes if n.get("n")]) >= 12
        ocr, icons = [], []
        payload: dict = {}
        if not rich_tree or detect:
            try:
                payload = self.perception.get_changes(detect=detect)
            except Exception:
                payload = {}
            rect = self._screen_rect(active)
            for el in self.perception.elements.values():
                if rect is not None and not _inside(el["b"], rect):
                    continue
                (ocr if el.get("k") == "t" else icons).append(el)
        fused, fstats = uistate.fuse(nodes, ocr, icons)
        self._enrich_unnamed_controls(fused)
        popups = self._popups_from_bus()
        frame_bgr = None
        frame_gray = None
        frame = None
        try:
            capturer = getattr(self.perception, "capturer", None)
            if capturer is not None and hasattr(capturer, "capture"):
                frame = capturer.capture(native=False)
                frame_bgr = getattr(frame, "bgr", None)
                frame_gray = getattr(frame, "gray", None)
        except Exception:
            frame_bgr = None
            frame_gray = None
        if frame_bgr is not None and getattr(frame_bgr, "size", 0):
            try:
                self._merge_visual_pills(fused, frame_bgr, clip_rect=self._screen_rect(active),
                                         frame_gray=frame_gray)
            except Exception:
                pass
        pointer = None
        changes: list[str] = []
        fps_target = 4
        try:
            from . import gaze as gaze_mod

            gz = gaze_mod.shared()
            fps_target = int(gaze_mod.FPS_ACTIVE if gz.active() else gaze_mod.FPS_IDLE)
            if hasattr(gz, "hover"):
                gz.hover()
            gs = gz.sample() or {}
            pointer = gs.get("p")
            changes = gz.recent_changes(limit=6)
        except Exception:
            pointer = None
        state = {
            "screen": [config.LOGICAL_W, config.LOGICAL_H],
            "app": ({"name": active.get("comm") or active.get("class") or "",
                     "title": active.get("title") or ""} if active else None),
            "windows": windows,
            "focused": (active or {}).get("title", "")[:80] or None,
            "popups": popups,
            "elements": fused,
            "seq": payload.get("seq"),
            "source": "atspi+frame" if rich_tree else "atspi+ocr+frame",
            "stats": {"els": len(fused), **fstats},
        }
        uistate.enrich_with_frame(
            state, frame_bgr=frame_bgr, pointer=pointer,
            recent_changes=changes, fps_target=fps_target,
        )
        del frame_bgr, frame
        store = getattr(self.perception, "elements", None)
        if hasattr(store, "merge"):
            store.merge(fused, prune_rect=self._screen_rect(active),
                        prune_kinds={"a"})
        if hasattr(store, "set_refs"):
            store.set_refs(fused)
        state["yaml"] = uistate.to_yaml(state, max_elements=48)
        if not rich_tree or detect:
            config.trim_heap()
        return state

    def _screen_rect(self, window: dict | None) -> list[int] | None:
        if not window:
            return None
        nw, nh = config.native_size()
        return [max(0, int(window["x"] / nw * 1000)),
                max(0, int(window["y"] / nh * 1000)),
                min(1000, int(window["w"] / nw * 1000)),
                min(1000, int(window["h"] / nh * 1000))]

    def _popups_from_bus(self) -> list[dict]:
        if self.bus is None:
            return []
        try:
            recent = self.bus.since(0, limit=200)
        except Exception:
            return []
        now = time.time()
        out = []
        for event in recent:
            if event.get("kind") != "popup":
                continue
            if now - float(event.get("ts") or 0) > 90:
                continue
            out.append({"kind": event.get("source"),
                        "title": event.get("title"),
                        "app": event.get("app"),
                        "window": event.get("window"),
                        "buttons": event.get("buttons") or [],
                        "element": event.get("element")})
        return out[-3:]

    def _effective_app(self, intent: dict) -> str:
        """Respect explicit app first, then any open browser window, else firefox."""
        if intent.get("app"):
            return str(intent["app"]).lower()
        try:
            wins = self.wins.list()
        except Exception:
            wins = []
        # Active browser window wins so SmartComp never switches Brave to Firefox.
        for active_only in (True, False):
            for win in wins:
                if active_only and not win.get("active"):
                    continue
                hay = " ".join(str(win.get(k) or "") for k in ("comm", "class", "instance")).lower()
                for browser in ("brave", "chromium", "firefox"):
                    if browser in hay:
                        return browser
        return "firefox"

    def _merge_visual_pills(self, fused: list[dict], frame_bgr,
                            clip_rect: list[int] | None = None,
                            frame_gray=None) -> None:
        """Tag fused UI nodes with AVX2 colored pill + Sobel outlined box controls."""
        if frame_gray is not None:
            pills = native_mod.scan_action_controls(frame_bgr, frame_gray, max_boxes=24)
        else:
            pills = native_mod.scan_action_pills(frame_bgr, max_boxes=16)
        if not pills:
            return
        fh, fw = frame_bgr.shape[:2]
        if fw <= 0 or fh <= 0:
            return
        next_idx = len(fused) + 1
        unlabelled: list[tuple[dict, list[int]]] = []
        for pill in pills:
            bx, by, bw, bh = pill["b"]
            box = [
                int(round(bx * 1000 / fw)),
                int(round(by * 1000 / fh)),
                max(1, int(round(bw * 1000 / fw))),
                max(1, int(round(bh * 1000 / fh))),
            ]
            if clip_rect is not None and not _inside(box, clip_rect):
                continue
            color = pill.get("color") or "button"
            matched = False
            for el in fused:
                eb = el.get("b") or [0, 0, 0, 0]
                if len(eb) == 4 and _iou(box, eb) >= 0.25:
                    el["color"] = color
                    el["has_button_box"] = True
                    if (el.get("n") or el.get("x") or "").strip():
                        matched = True
            if not matched:
                node = {
                    "id": f"v{next_idx}",
                    "k": "v",
                    "r": "button",
                    "n": f"{color} button",
                    "color": color,
                    "has_button_box": True,
                    "b": box,
                }
                fused.append(node)
                if 12 <= box[3] <= 70 and box[2] >= 18:
                    unlabelled.append((node, box))
                next_idx += 1

        # One composite OCR pass on <=8 unlabelled pills (~60 ms) reads crisp white-on-blue
        # or dark-on-light buttons ("Follow", "Next", "Publish") even when DOM AT-SPI is empty.
        if unlabelled:
            self._label_unlabelled_pills(unlabelled[:8])

    def _label_unlabelled_pills(self, items: list[tuple[dict, list[int]]]) -> None:
        capturer = getattr(self.perception, "capturer", None)
        ocr = getattr(self.perception, "ocr", None)
        if capturer is None or ocr is None or not hasattr(capturer, "grab_rect"):
            return
        try:
            import cv2
            import numpy as np

            nw, nh = getattr(capturer, "native_size", (0, 0))
            if nw <= 0 or nh <= 0:
                return
            strips: list[tuple[dict, np.ndarray]] = []
            max_w = 0
            for node, box in items:
                px_raw = int(box[0] / 1000 * nw)
                py_raw = int(box[1] / 1000 * nh)
                pw_raw = max(8, int(box[2] / 1000 * nw))
                ph_raw = max(8, int(box[3] / 1000 * nh))
                # Inset slightly inside pill borders so outer dark theme background
                # never skews Otsu threshold on colored/rounded buttons.
                ix = min(6, max(2, pw_raw // 20))
                iy = min(5, max(2, ph_raw // 8))
                px = max(0, px_raw + ix)
                py = max(0, py_raw + iy)
                pw = max(4, pw_raw - 2 * ix)
                ph = max(4, ph_raw - 2 * iy)
                crop = capturer.grab_rect(px, py, pw, ph)
                if crop is None or getattr(crop, "size", 0) == 0:
                    continue
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                if float(gray.mean()) < 140.0:
                    # Colored/dark pills carry white text where min(B,G,R) isolates
                    # bright white glyphs from saturated blue/green/red fills.
                    src = 255 - crop.min(axis=2)
                else:
                    src = gray
                big = cv2.resize(src, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                _, bw = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                strips.append((node, cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)))
                max_w = max(max_w, bw.shape[1])
            if not strips or max_w <= 0:
                return
            gap = 18
            total_h = sum(s[1].shape[0] for s in strips) + gap * max(0, len(strips) - 1) + 24
            canvas = np.full((total_h, max_w + 24, 3), 255, dtype=np.uint8)
            ranges: list[tuple[int, int, dict]] = []
            y_cur = 12
            for node, img in strips:
                h, w = img.shape[:2]
                canvas[y_cur:y_cur + h, 12:12 + w] = img
                ranges.append((y_cur - 6, y_cur + h + 6, node))
                y_cur += h + gap
            lines = ocr.read(canvas, deep=False)
            for line in lines:
                ly = line.y + line.h // 2
                txt = (line.text or "").strip(" .,:;|_©®™")
                if not txt or len(txt) < 2:
                    continue
                for y0, y1, node in ranges:
                    if y0 <= ly <= y1:
                        prev = "" if str(node.get("n", "")).endswith("button") else node.get("n", "")
                        merged = f"{prev} {txt}".strip() if prev else txt
                        node["n"] = merged[:48]
                        node["x"] = node["n"]
                        break
        except Exception:
            pass

    # -- execution --------------------------------------------------------
    def _run(self, task: Task) -> dict:
        t0 = time.time()
        self.stats["runs"] += 1
        intent = {**task.intent, "app": self._effective_app(task.intent)}
        goal_low = (task.goal or "").lower()
        explicit_steps = any(
            tok in goal_low for tok in ("find ", "click ", "->", ";", "below ", "above ", "left of ", "right of ")
        )
        flow = flows_mod.pipeline_for(task.goal, intent) if explicit_steps else None
        if flow is None:
            flow = flows_mod.flow_for(intent)
        if flow is None:
            flow = flows_mod.pipeline_for(task.goal, intent)
        strategy = flow["description"] if flow else f"{intent.get('verb')}:{intent.get('site') or intent.get('app') or 'desktop'}"
        history = list(task.guidance)
        recalled_guidance: list[str] = []
        if hasattr(self.memory, "recall"):
            try:
                rec = self.memory.recall(f"guide:{norm_goal(task.goal)[:80]}")
                if rec and not rec.get("stale") and rec.get("value"):
                    recalled_guidance.append(str(rec["value"]))
            except Exception:
                pass
        guidance_notes = list(dict.fromkeys([*recalled_guidance, *task.guidance]))
        stalls = 0
        last_fp = None
        last_action_key = None
        same_action_streak = 0
        handled_popups: set[str] = set()
        milestone_index = task.milestone_index if task.guidance else 0
        milestones = list(flow["milestones"]) if flow else []
        if flow:
            # The flow owns the destination: "post to instagram" names a site,
            # not a url, and every milestone below refers to {url}.
            intent = {**intent, "url": intent.get("url") or flow.get("url")}
        done_reason = None

        # A learned skill for this exact/parameterized goal short-circuits
        # planning cleanly: hydrate placeholders from this run's intent.
        raw_learned = self._learned_for(task.goal, intent) if not task.guidance else None
        learned = (
            skillbook_mod.fill_placeholders(raw_learned, intent)
            if raw_learned else None
        )
        cached_state: dict | None = None

        for step_no in range(config.BRAIN_MAX_STEPS):
            _obs_wid = (self._window_for(intent["app"]) or {}).get("id") if intent.get("app") else None
            # A task is active work: hold the eyes at 15 FPS so each step's
            # click is verified against frames taken during the press, not
            # inferred from a single before/after screenshot.
            try:
                from . import gaze as gaze_mod

                gaze_mod.shared().touch(5.0)
            except Exception:
                pass
            if cached_state is not None:
                state = cached_state
            else:
                state = self.observe(window_id=_obs_wid) if _obs_wid else self.observe()
            cached_state = None
            task.state = state
            blocker = state.get("blocker")
            if blocker == "host_display_locked":
                return self._escalate(task, "host display locked", state, strategy)
            if (blocker == "login_required" and not task.guidance
                    and not any(k in goal_low for k in ("log in", "login", "sign in"))):
                return self._escalate(task, "login required", state, strategy)
            # Auto-resolve previously learned popups before any step decision (once per task).
            if state.get("popups") and hasattr(self.memory, "recall"):
                sig = " ".join(str(p.get("title") or "") for p in state["popups"])[:120].strip()
                if sig and sig not in handled_popups:
                    try:
                        pop_rec = self.memory.recall(f"popup:{sig}")
                        if pop_rec and not pop_rec.get("stale") and pop_rec.get("value"):
                            pop_dec = self._guidance_decision(str(pop_rec["value"]), state)
                            if pop_dec is not None:
                                handled_popups.add(sig)
                                pop_out = self._act(pop_dec, state)
                                task.steps.append({"tool": pop_out.get("tool"), "args": pop_out.get("args") or {}, "ok": bool(pop_out.get("ok"))})
                                continue
                    except Exception:
                        pass
            fingerprint = _fingerprint(state)
            if last_fp is not None and fingerprint == last_fp:
                stalls += 1
            else:
                stalls = 0
            last_fp = fingerprint

            if learned and step_no >= len(learned) and task.steps and all(s.get("ok") for s in task.steps):
                done_reason = "replayed learned skill"
                break

            if milestones and milestone_index >= len(milestones):
                done_reason = f"flow '{flow['description']}' finished"
                break

            task.milestone_index = milestone_index
            decision = None
            if learned and step_no < len(learned):
                decision = self._decision_from_step(learned[step_no], state, intent)
            if decision is None and milestones and milestone_index < len(milestones):
                ms = milestones[milestone_index]
                if ms.get("if"):
                    cond_terms = ms["if"]
                    popup_txt = " ".join(str(p.get("title") or "") for p in (state.get("popups") or [])).lower()
                    cond_hit = (
                        any(t.lower() in popup_txt for t in cond_terms)
                        or self._find(state, cond_terms) is not None
                    )
                    if not cond_hit:
                        if ms.get("else"):
                            ms = {"name": ms.get("name"), "do": ms["else"], "until": ms.get("until")}
                        else:
                            milestone_index += 1
                            stalls = 0
                            continue
                # Guidance supplied via guide() takes priority over retrying the failing spec.
                if guidance_notes and (ms.get("do") or (None,))[0] in ("click_spec", "click", "upload_smart"):
                    decision = self._guidance_decision(guidance_notes[-1], state)
                if decision is None:
                    decision = self._milestone_decision(ms, state, intent, history=history)
                if decision is None and (ms.get("do") or (None,))[0] in ("click_spec", "click"):
                    spec = ms["do"][1] if isinstance(ms["do"][1], dict) else {"terms": ms["do"][1] if isinstance(ms["do"][1], list) else [str(ms["do"][1] or "")]}
                    retry_key = f"detect_retry:{milestone_index}"
                    if retry_key not in history:
                        history.append(retry_key)
                        cached_state = (self.observe(detect=True, window_id=_obs_wid)
                                        if _obs_wid else self.observe(detect=True))
                        state = cached_state
                        decision = self._milestone_decision(ms, cached_state, intent, history=history)
                        if hasattr(self.perception, "detector") and hasattr(self.perception.detector, "unload"):
                            try:
                                self.perception.detector.unload()
                                config.trim_heap()
                            except Exception:
                                pass
                    # Off-screen auto-scan: scroll down (up to 3 times) and watch live Gaze
                    # until offscreen buttons/fields come into view before ever giving up.
                    if decision is None:
                        scroll_tries = sum(1 for h in history if h == f"autoscroll:{milestone_index}")
                        has_scroll_surface = bool(_obs_wid or self._window_for(intent.get("app") or "firefox"))
                        if has_scroll_surface and scroll_tries < 3 and "scroll" in self.registry:
                            history.append(f"autoscroll:{milestone_index}")
                            self._tool("scroll", {"clicks": -7, "report": False})
                            self._wait_gaze_settle(timeout_s=0.6)
                            cached_state = (self.observe(detect=True, window_id=_obs_wid)
                                            if _obs_wid else self.observe(detect=True))
                            state = cached_state
                            decision = self._milestone_decision(ms, cached_state, intent, history=history)
                            if decision is not None:
                                cached_state = None
                    if decision is None:
                        target_desc = spec.get("raw") or ", ".join(spec.get("terms") or []) or ms.get("name")
                        return self._escalate(
                            task,
                            f"at step '{ms.get('name')}': could not find '{target_desc}'",
                            cached_state or state,
                            strategy,
                        )
            if decision is None and guidance_notes:
                decision = self._guidance_decision(guidance_notes[-1], state)
            if decision is None and not milestones:
                decision = self._simple_decision(task.goal, intent, state, history=history)
            if decision is None:
                decision = self._llm_decision(task, state, milestones,
                                              milestone_index, history,
                                              guidance_override=guidance_notes)

            if decision is None:
                step_ctx = (f"at step '{milestones[milestone_index].get('name')}' "
                            if milestones and milestone_index < len(milestones) else "")
                return self._escalate(
                    task, f"{step_ctx}no tier could decide the next action".strip(),
                    state, strategy)

            action = (decision.get("action") or "").lower()
            if action == "done":
                done_reason = decision.get("summary") or "goal reported complete"
                break
            if action == "stuck":
                return self._escalate(task, decision.get("reason") or "stuck",
                                      state, strategy)

            action_key = (action, str(decision.get("url") or decision.get("target") or decision.get("app") or ""))
            if action != "wait" and action_key == last_action_key:
                same_action_streak += 1
            else:
                same_action_streak = 0
            last_action_key = action_key
            if same_action_streak >= config.BRAIN_STALL_STEPS:
                return self._escalate(
                    task, f"repeated {action} without progress", state, strategy)

            outcome = self._act(decision, state)
            # Verified decisions become training traces -- this is where the
            # "weights get edited" data comes from (training.record).
            if decision.get("_labels") and (decision.get("from_llm")
                                            or decision.get("from_guidance")
                                            or decision.get("from_semantic")):
                from . import training as training_mod

                milestone_name = (milestones[milestone_index].get("name")
                                  if milestone_index < len(milestones) else "step")
                source = ("guidance" if decision.get("from_guidance")
                          else "llm" if decision.get("from_llm")
                          else "semantic")
                training_mod.record(task.goal, milestone_name,
                                    decision["_labels"], decision,
                                    bool(outcome.get("ok")),
                                    source=source)
            if outcome.get("ok") and decision.get("action") in ("click", "type", "write_and_select"):
                self.weights.observe(task.goal, f"{decision.get('action')}:{decision.get('target') or decision.get('into') or ''}", True)
            task.steps.append({
                "tool": outcome.get("tool"),
                "args": outcome.get("args") or {},
                "ok": bool(outcome.get("ok")),
                "why": outcome.get("why"),
            })
            history.append(f"{decision.get('action')} "
                           f"{decision.get('url') or decision.get('target') or decision.get('text') or ''}"
                           f" -> {'ok' if outcome.get('ok') else 'failed'}"
                           + (f" ({outcome.get('error')})" if outcome.get("error") else ""))
            if not outcome.get("ok"):
                stalls += 1
            time.sleep(0.15)
            # A flow milestone advances only when its "until" condition is
            # actually true on the next observation -- an action that
            # returned ok but painted nothing must not skip a step.
            if milestones and milestone_index < len(milestones):
                cached_state = self.observe(window_id=_obs_wid) if _obs_wid else self.observe()
                if self._milestone_done(milestones[milestone_index], cached_state,
                                        outcome=outcome, app=intent.get("app") or "firefox"):
                    milestone_index += 1
                    stalls = 0
            if stalls >= config.BRAIN_STALL_STEPS:
                return self._escalate(
                    task, "the screen did not change for "
                          f"{config.BRAIN_STALL_STEPS} steps", cached_state or state, strategy)
        else:
            return self._escalate(task, "step budget exhausted", task.state or {},
                                  strategy)

        state = self.observe(window_id=_obs_wid) if _obs_wid else self.observe()
        result = {
            "ok": True,
            "task_id": task.id,
            "goal": task.goal,
            "summary": done_reason,
            "steps": task.steps,
            "ms": round((time.time() - t0) * 1000),
            "screen": uistate.to_yaml(state, max_elements=24),
        }
        self.stats["ok"] += 1
        self._learn_success(task, strategy)
        if self.bus is not None:
            self.bus.emit("task_done", task_id=task.id, goal=task.goal[:80],
                          summary=(done_reason or "")[:120])
        return result

    def _escalate(self, task: Task, reason: str, state: dict,
                  strategy: str) -> dict:
        """Stop, report the exact screen, and wait for the agent.

        This is the behaviour the whole redesign is for: the daemon does not
        guess at a UI it cannot read, and the agent does not have to poll to
        discover there is a question.
        """
        self.stats["escalated"] += 1
        task.stuck = reason
        self._pending[task.id] = task
        self.weights.observe(task.goal, strategy, False)
        screen = uistate.to_yaml({**(state or {}), "task": task.goal,
                                  "stuck": reason}, max_elements=40)
        popups = (state or {}).get("popups") or []
        payload = {
            "ok": False,
            "needs_guidance": True,
            "task_id": task.id,
            "goal": task.goal,
            "reason": reason,
            "screen": screen,
            "popups": popups,
            "steps": task.steps,
            "hint": ("call guide(task_id, instruction) with what to do next; "
                     "the task continues where it stopped and the answer is "
                     "learned for next time"),
        }
        if self.bus is not None:
            self.bus.emit("needs_guidance", urgent=True, task_id=task.id,
                          goal=task.goal[:100], reason=reason[:200],
                          popups=popups[:2])
        return payload

    def _await_guidance(self, task: Task, reason: str) -> None:
        if self.bus is not None:
            self.bus.emit("needs_guidance", urgent=True, task_id=task.id,
                          goal=task.goal[:100], reason=reason)

    # -- decisions --------------------------------------------------------
    def _decision_from_step(self, step: dict, state: dict,
                            intent: dict | None = None) -> dict | None:
        tool, args = step.get("tool"), dict(step.get("args") or {})
        app = args.get("app") or self._effective_app(intent or {})
        if tool == "click_element":
            label = args.get("label") or args.get("element_id")
            if label and self._find(state, [str(label)]):
                return {"action": "click", "target": str(label), "learned": True}
            return None
        if tool == "type_text":
            return {"action": "type", "text": args.get("text", ""),
                    "learned": True}
        if tool == "key":
            return {"action": "key", "combo": args.get("combo", "Return"),
                    "learned": True}
        if tool == "goto":
            return {"action": "goto", "url": args.get("url", ""),
                    "app": app, "profile": args.get("profile") or "",
                    "learned": True}
        if tool == "launch_app":
            return {"action": "open", "app": args.get("name", app),
                    "profile": args.get("profile") or "", "learned": True}
        if tool == "upload":
            return {"action": "upload", "path": args.get("path", ""),
                    "learned": True}
        if tool == "scroll":
            return {"action": "scroll", "direction": args.get("direction", "down"),
                    "learned": True}
        return None

    def _milestone_decision(self, milestone: dict, state: dict,
                            intent: dict,
                            history: list[str] | None = None) -> dict | None:
        spec = milestone.get("do") or ()
        if not spec:
            return None
        kind, target = spec[0], (spec[1] if len(spec) > 1 else None)
        app = self._effective_app(intent)
        if kind == "open":
            return {"action": "open", "app": str(target or app),
                    "profile": intent.get("profile") or ""}
        if kind == "goto":
            url = self._fill(target, intent) if isinstance(target, str) else \
                (intent.get("url") or "")
            # Posting needs the user's sessions (logins), so the flow asks for
            # the copied real profile; a plain navigation does not.
            profile = intent.get("profile") or ("real" if intent.get("file") else "")
            return {"action": "goto", "url": url, "app": app, "profile": profile}
        if kind == "click":
            element = self._find(state, target or [], allow_semantic=True)
            if element is None:
                return None
            return {"action": "click", "target": element.get("n") or element.get("x"),
                    "element_id": element["id"], "from_semantic": True,
                    "_labels": [str(e.get("n") or e.get("x") or "")
                                for e in state.get("elements") or []][:24]}
        if kind == "click_spec":
            element = self._find_spec(state, target or {})
            if element is None:
                return None
            return {"action": "click", "target": element.get("n") or element.get("x"),
                    "element_id": element["id"], "from_semantic": True,
                    "_labels": [str(e.get("n") or e.get("x") or "")
                                for e in state.get("elements") or []][:24]}
        if kind == "write_and_select":
            return {"action": "write_and_select", "spec": target or {}}
        if kind == "upload_smart":
            fpath = self._fill(target, intent)
            if self._file_dialog() is not None:
                return {"action": "upload", "path": fpath}
            hist = history or []
            hint_spec = spec[2] if len(spec) > 2 and isinstance(spec[2], dict) else {}
            trigger_labels = [
                "select files", "select file", "choose file", "upload video",
                "upload file", "upload", "browse", "select from computer",
                "select from device", "add media", "attach",
            ]
            # Try explicit user button description first (unless it only says "upload <file>")
            trig_el = None
            raw_terms = [t for t in (hint_spec.get("terms") or []) if "/" not in t and "." not in t]
            if raw_terms or hint_spec.get("color") or hint_spec.get("spatial"):
                trig_el = self._find_spec(state, {**hint_spec, "terms": raw_terms or ["upload", "select"]})
            if trig_el is None:
                trig_el = self._find(state, trigger_labels)
            if trig_el is not None and not any(
                "click " in h and "-> ok" in h for h in hist[-2:]
            ):
                return {"action": "click", "target": trig_el.get("n") or trig_el.get("x"),
                        "element_id": trig_el["id"]}
            if any("click " in h and "-> ok" in h for h in hist[-2:]):
                # Trigger already clicked; wait once briefly or fail loudly rather than blind Ctrl+L
                return {"action": "stuck",
                        "reason": "clicked upload trigger but file picker dialog did not open"}
            return {"action": "upload", "path": fpath}
        if kind == "type":
            labels, text = target or [], (spec[2] if len(spec) > 2 else "")
            element = self._find(state, labels) if labels else None
            return {"action": "type", "text": self._fill(text, intent),
                    "into": (element.get("n") if element else None),
                    "element_id": element["id"] if element else None}
        if kind == "upload":
            return {"action": "upload", "path": self._fill(target, intent)}
        if kind == "scroll":
            return {"action": "scroll", "direction": str(target or "down")}
        if kind == "key":
            return {"action": "key", "combo": str(target or "Return")}
        if kind == "read":
            return {"action": "done", "summary": str(target or "verified final screen")}
        return None

    def _guidance_decision(self, guidance: str, state: dict) -> dict | None:
        """Turn the agent's sentence into one action, cheaply.

        Guidance is almost always imperative about a visible label ("click
        Allow", "type the caption then Share"), so it is parsed before any
        model call. Advice that names nothing on screen falls through to the
        LLM, which sees the same words plus the state.
        """
        low = (guidance or "").lower()
        for verb in ("click", "press", "tap"):
            match = re.search(rf"{verb}\s+(?:on\s+)?(?:the\s+)?[\"']?([\w .:+-]{{2,40}})",
                              low)
            if match:
                element = self._find(state, [match.group(1).strip(" .\"'")], allow_semantic=True)
                if element:
                    return {"action": "click",
                            "target": element.get("n") or element.get("x"),
                            "element_id": element["id"], "from_guidance": True,
                            "_labels": [str(e.get("n") or e.get("x") or "")
                                        for e in state.get("elements") or []][:24]}
        if low.startswith("type ") or " type " in low:
            text = re.sub(r"^.*?\btype\s+", "", guidance, flags=re.I).strip(" \"'")
            if text:
                return {"action": "type", "text": text[:300], "from_guidance": True}
        return None

    def _has_extra_actions(self, goal: str, intent: dict) -> bool:
        """True when a goal asks for in-page actions beyond merely opening an app/URL."""
        low = (goal or "").lower()
        if intent.get("file") or intent.get("caption"):
            return True
        # Strip literal URL substrings so words inside paths (e.g. /apply, /post) don't false-trigger.
        cleaned = URL_RE.sub(" ", low)
        return bool(re.search(
            r"\b(?:click|press|tap|follow|comment|reply|type|enter|write|fill|"
            r"search|scroll|upload|post|publish|submit|apply|like|find|select|"
            r"attach|close|check)\b",
            cleaned,
        ))

    def _simple_decision(self, goal: str, intent: dict,
                         state: dict,
                         history: list[str] | None = None) -> dict | None:
        """First-match rules for simple launch/goto goals.

        Never exits early with `done` when the goal still has post-load
        interactions (follow, click, type, comment, scroll, upload, etc.):
        after ensuring the app/URL is open, returns None so flows/SmolLM2 run.
        """
        verb = intent.get("verb")
        app = self._effective_app(intent)
        window = self._window_for(app)
        hist = history or []
        extra = self._has_extra_actions(goal, intent)
        click_m = re.search(r"click\s+(?:on\s+)?[\"']?([\w .:+/-]{2,40})", goal, re.I)
        if intent.get("url"):
            domain = (intent["url"].split("//")[-1].split("/")[0]
                      .replace("www.", "").lower())
            host = domain.split(".")[0]
            title_l = " ".join([
                state.get("focused") or "",
                (state.get("app") or {}).get("title") or "",
                (window or {}).get("title") or "",
            ]).lower()
            addr_l = " ".join(
                str(e.get("v") or (e.get("n") if e.get("r") in ("page tab", "document web", "entry") else "") or "")
                for e in state.get("elements") or []
            ).lower()
            hay_l = f"{title_l} {addr_l}"
            loaded = bool(
                domain and (
                    domain in hay_l
                    or (len(host) >= 2 and re.search(rf"\b{re.escape(host)}\b", hay_l))
                )
            )
            prof = {"profile": intent["profile"]} if intent.get("profile") else {}
            already_goto = any(
                h.startswith("goto ") and domain in h and "-> ok" in h for h in hist
            )
            if not loaded:
                if window is None and self._app_starting(app):
                    return {"action": "wait", "seconds": 1.0}
                if not already_goto:
                    return {"action": "goto", "url": intent["url"], "app": app, **prof}
            if click_m and not any(h.startswith("click ") and "-> ok" in h for h in hist):
                element = self._find(state, [click_m.group(1).strip(" .")])
                if element:
                    return {"action": "click",
                            "target": element.get("n") or element.get("x"),
                            "element_id": element["id"]}
            if extra and not self.llm.available():
                pass
            if extra:
                return None
            return {"action": "done", "summary": f"{domain} is loaded"}
        if verb == "open":
            if window is not None:
                if click_m and not any(h.startswith("click ") and "-> ok" in h for h in hist):
                    element = self._find(state, [click_m.group(1).strip(" .")])
                    if element:
                        return {"action": "click",
                                "target": element.get("n") or element.get("x"),
                                "element_id": element["id"]}
                if extra:
                    return None
                return {"action": "done", "summary": f"{app} is open"}
            if self._app_starting(app):
                return {"action": "wait", "seconds": 1.0}
            prof = {"profile": intent["profile"]} if intent.get("profile") else {}
            return {"action": "open", "app": app, **prof}
        if verb in ("read", None) and not extra:
            return {"action": "done", "summary": "report current screen"}
        if verb == "click" and click_m and not extra:
            element = self._find(state, [click_m.group(1).strip(" .")])
            if element:
                return {"action": "click",
                        "target": element.get("n") or element.get("x"),
                        "element_id": element["id"]}
        if verb == "click" and click_m and not hist:
            element = self._find(state, [click_m.group(1).strip(" .")])
            if element:
                return {"action": "click",
                        "target": element.get("n") or element.get("x"),
                        "element_id": element["id"]}
        return None

    def _llm_decision(self, task: Task, state: dict, milestones: list,
                      index: int, history: list[str],
                      guidance_override: list[str] | None = None) -> dict | None:
        if not self.llm.available():
            return None
        # Never hold both ONNX detector and SmolLM2-135M weights resident at once.
        if hasattr(self.perception, "detector") and hasattr(self.perception.detector, "unload"):
            try:
                self.perception.detector.unload()
            except Exception:
                pass
        milestone = milestones[index] if index < len(milestones) else None
        spec = (milestone or {}).get("do") or ()
        # Prioritize page interactive controls (buttons/inputs/in-page actions)
        # before browser chrome or static footer links so SmolLM2-135M always
        # sees real actionable targets within its 24-label context budget.
        goal_low = (task.goal or "").lower()
        wants_chrome = any(k in goal_low for k in ("menu", "file", "edit", "view", "history", "bookmarks", "tools", "help", "firefox view"))
        _FOOTER_NOISE = frozenset({
            "meta", "about", "blog", "jobs", "api", "privacy", "terms",
            "locations", "popular", "instagram lite", "meta ai", "muse",
            "threads", "contact uploading & non-users", "meta verified",
            "switch display language", "privacy policy", "cookie policy",
            "follow naukri.com on facebook", "follow naukri.com on",
            "fraudsters", "never pay anyone",
        })
        _CHROME_NOISE = frozenset({
            "search with google or enter address",
            "address and search bar",
            "firefox view",
            "from",
        })
        recently_clicked = {
            h.split("click ", 1)[1].split(" ->", 1)[0].strip().lower()
            for h in history[-4:]
            if h.startswith("click ")
        }
        ranked_els: list[tuple[int, dict]] = []
        for el in state.get("elements") or []:
            role = (el.get("r") or "").lower()
            by = (el.get("b") or [0, 0, 0, 0])[1]
            if not wants_chrome and role in ("menu", "menu bar", "menu item", "separator", "tool bar") and by < 110:
                continue
            text = str(el.get("n") or el.get("x") or "").strip()
            if not text or len(text) > 40:
                continue
            t_low = text.lower()
            if not wants_chrome and t_low in _CHROME_NOISE:
                continue
            if t_low in recently_clicked and "toggle" not in goal_low:
                continue
            is_footer = (
                t_low in _FOOTER_NOISE
                or t_low.startswith(("follow naukri", "follow us on"))
                or (by >= 880 and role == "link")
            )
            pri = (
                3 if is_footer
                else 0 if (uistate.is_button(el) or "editable" in (el.get("st") or ()) or role in ("entry", "combo box", "check box", "radio button"))
                else 1 if (uistate.is_clickable(el) and by >= 120)
                else 2
            )
            ranked_els.append((pri, el))
        step = f"{spec[0]} {spec[1]}" if spec else "decide the next action"
        g_tokens = set(re.findall(r"[a-z0-9]+", f"{task.goal} {step} {' '.join(guidance_override or [])}".lower()))
        def _rel_rank(item):
            pri, el = item
            lbl = str(el.get("n") or el.get("x") or "").strip().lower()
            ltoks = set(re.findall(r"[a-z0-9]+", lbl))
            overlap = len(g_tokens & ltoks)
            neg = 1 if lbl in ("cancel", "close", "dismiss", "back") and lbl not in g_tokens else 0
            return (-overlap, neg, pri)
        ranked_els.sort(key=_rel_rank)
        labels = []
        for _, el in ranked_els:
            text = str(el.get("n") or el.get("x") or "").strip()
            if text not in labels:
                labels.append(text)
        labels = labels[:16]
        if not labels:
            return None
        self.stats["llm_calls"] += 1
        app_info = state.get("app") or {}
        screen_ctx = f"{app_info.get('comm') or ''}: {app_info.get('title') or state.get('focused') or ''}".strip(": ")
        try:
            reply = self.llm.choose(
                task.goal, step, labels, history=history,
                guidance=(guidance_override if guidance_override is not None else task.guidance),
                screen_ctx=screen_ctx,
            )
        except TypeError:
            reply = self.llm.choose(
                task.goal, step, labels, history=history,
                guidance=(guidance_override if guidance_override is not None else task.guidance),
            )
        if not reply:
            return None
        action = str(reply.get("action") or "").lower()
        if action not in ("click", "type", "key", "open", "goto", "scroll",
                          "upload", "wait", "done", "stuck"):
            return None
        # Do not accept an empty 0-step "done" on a task requesting actions.
        if action == "done" and not task.steps and self._has_extra_actions(task.goal, task.intent):
            return {"action": "stuck",
                    "reason": "local model returned done before executing any action"}
        # A hallucinated label is the main failure mode of a small model.
        # Every click target must resolve on the current screen (with semantic fallback).
        if action == "click":
            element = self._find(state, [str(reply.get("target") or "")], allow_semantic=True)
            if element is None:
                return {"action": "stuck",
                        "reason": f"model proposed a label that is not on screen: "
                                  f"{reply.get('target')!r}"}
            reply["element_id"] = element["id"]
            reply["target"] = element.get("n") or element.get("x")
        elif action == "type":
            tgt = str(reply.get("target") or "").strip()
            if tgt:
                element = self._find(state, [tgt], allow_semantic=True)
                if element is not None:
                    reply["element_id"] = element["id"]
                    reply["into"] = element.get("n") or element.get("x")
        reply["from_llm"] = True
        reply["_labels"] = labels
        return reply

    # -- acting -----------------------------------------------------------
    def _wait_gaze_settle(self, timeout_s: float = 1.4, quiet_s: float = 0.25) -> None:
        """Watch continuous 30 FPS gaze diff stream until screen animation/dropdown settles."""
        t0 = time.time()
        try:
            from . import gaze as gaze_mod
            gz = gaze_mod.shared()
            if not gz.running():
                time.sleep(min(0.4, timeout_s))
                return
            gz.touch(max(3.0, timeout_s + 1.0))
            deadline = t0 + max(0.2, timeout_s)
            min_wait = t0 + 0.18
            while time.time() < deadline:
                now = time.time()
                quiet = now - getattr(gz, "_last_change", 0.0)
                if now >= min_wait and quiet >= quiet_s:
                    return
                time.sleep(0.05)
        except Exception:
            time.sleep(min(0.35, timeout_s))

    def _act(self, decision: dict, state: dict) -> dict:
        action = decision["action"]
        try:
            if action == "write_and_select":
                return self._write_and_select(decision.get("spec") or {}, state)
            if action == "click":
                return self._click(decision, state)
            if action == "type":
                return self._type(decision, state)
            if action == "key":
                combo = str(decision.get("combo") or "Return")
                self._tool("key", {"combo": combo, "report": False})
                return {"ok": True, "tool": "key", "args": {"combo": combo}}
            if action == "open":
                app = decision.get("app") or "firefox"
                # A flow that needs the user's sessions asks for "real" in its
                # own goto; a plain "open firefox" gets a normal launch.
                args = {"name": app}
                if decision.get("profile"):
                    args["profile"] = decision["profile"]
                out = self._tool("launch_app", args)
                if not out.get("error"):
                    deadline = time.time() + 8.0
                    while time.time() < deadline and self._window_for(app) is None:
                        time.sleep(0.3)
                return {"ok": not out.get("error"), "tool": "launch_app",
                        "args": {"name": app}, "error": out.get("error")}
            if action == "goto":
                url = decision.get("url") or ""
                return self._goto(url, decision.get("app") or "firefox",
                                  profile=decision.get("profile") or "")
            if action == "wait":
                time.sleep(min(5.0, float(decision.get("seconds") or 1)))
                return {"ok": True, "tool": "wait",
                        "args": {"seconds": decision.get("seconds") or 1}}
            if action == "scroll":
                direction = str(decision.get("direction") or "down").lower()
                clicks = 4 if direction == "up" else -4
                out = self._tool("scroll", {"clicks": clicks, "report": False})
                return {"ok": not (isinstance(out, dict) and out.get("error")),
                        "tool": "scroll", "args": {"direction": direction},
                        "error": out.get("error") if isinstance(out, dict) else None}
            if action == "upload":
                return self._upload(str(decision.get("path") or ""))
        except Exception as exc:
            return {"ok": False, "tool": action,
                    "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": False, "tool": action, "error": f"unsupported action {action}"}

    def _click(self, decision: dict, state: dict) -> dict:
        element = None
        if decision.get("element_id"):
            element = next((e for e in state["elements"]
                            if e["id"] == decision["element_id"]), None)
        if element is None:
            element = self._find(state, [str(decision.get("target") or "")])
        if element is None:
            return {"ok": False, "tool": "click_element",
                    "error": f"no element matches {decision.get('target')!r}"}
        label = element.get("n") or element.get("x") or element["id"]
        # An accessible action is the reliable path: it works on a partially
        # covered window and cannot miss the target rectangle.
        if element.get("k") == "a" and element.get("act"):
            invoked = atspi_mod.invoke(element["id"], state["elements"])
            if invoked.get("ok"):
                return {"ok": True, "tool": "click_element",
                        "args": {"label": label}, "via": "atspi-action"}
        out = self._tool("click_element", {"element_id": element["id"],
                                          "report": False})
        return {"ok": not out.get("error"), "tool": "click_element",
                "args": {"label": label}, "error": out.get("error")}

    def _type(self, decision: dict, state: dict) -> dict:
        text = str(decision.get("text") or "")
        element = None
        if decision.get("element_id"):
            element = next((e for e in state["elements"]
                            if e["id"] == decision["element_id"]), None)
        if element is None and decision.get("into"):
            element = self._find(state, [str(decision["into"])])
        args = {"text": text, "report": False}
        if element is not None:
            args["element_id"] = element["id"]
        out = self._tool("type_text", args)
        return {"ok": not out.get("error"), "tool": "type_text",
                "args": {"text": text[:60]}, "error": out.get("error")}

    def _goto(self, url: str, app: str = "firefox", profile: str = "") -> dict:
        if not url:
            return {"ok": False, "tool": "goto", "args": {"url": ""},
                    "error": "no url"}
        win = self._window_for(app)
        domain = url.split("//")[-1].split("/")[0].replace("www.", "").lower()
        host = domain.split(".")[0]
        nav_t0 = time.time()
        launched_with_url = False
        if win is None:
            launch_args: dict = {"name": app, "args": [url], "report": False}
            if profile:
                launch_args["profile"] = profile
            opened = self._tool("launch_app", launch_args)
            if opened.get("error"):
                return {"ok": False, "tool": "goto", "error": opened.get("error")}
            launched_with_url = bool(isinstance(opened, dict) and opened.get("ok"))
            deadline = time.time() + 12
            while time.time() < deadline and win is None:
                win = self._window_for(app)
                time.sleep(0.25)
        if launched_with_url and win is not None:
            # Verify the cold launch URL argument actually took effect before waiting for full paint.
            deadline = time.time() + 3.0
            while time.time() < deadline:
                cur = self._window_for(app) or win
                t_low = (cur.get("title") or "").lower()
                if t_low and (domain in t_low or (len(host) >= 2 and host in t_low)):
                    self._wait_page_ready(app, domain, host, nav_t0=nav_t0, timeout_s=20.0)
                    return {"ok": True, "tool": "goto",
                            "args": {"url": url, "app": app, "profile": profile}}
                time.sleep(0.25)
        if win is not None:
            self._tool("focus_window", {"window_id": win["id"]})
            if atspi_mod.available():
                try:
                    chrome = atspi_mod.tree(window=win, max_nodes=30, max_depth=6, budget_s=0.3)
                    addr = next(
                        (e for e in chrome if e.get("r") == "entry"
                         and any(k in (e.get("n") or "").lower() for k in ("address", "search"))),
                        None,
                    )
                    if addr is not None:
                        self._tool("click_element", {"label": addr["n"], "report": False})
                except Exception:
                    pass
        prev_title = ((win or {}).get("title") or "").lower()
        nav = self._tool("key", {"combo": "ctrl+l", "report": False})
        if isinstance(nav, dict) and nav.get("ok") is False:
            return {"ok": False, "tool": "goto", "args": {"url": url},
                    "error": nav.get("error") or "key failed"}
        time.sleep(0.15)
        if "clipboard_set" in self.registry:
            self._tool("clipboard_set", {"text": url})
            self._tool("key", {"combo": "ctrl+v", "report": False})
            time.sleep(0.1)
        else:
            typed = self._tool("type_text", {"text": url, "report": False})
            if isinstance(typed, dict) and typed.get("ok") is False:
                return {"ok": False, "tool": "goto", "args": {"url": url},
                        "error": typed.get("error") or "type_text failed"}
        nav_t0 = time.time()
        self._tool("key", {"combo": "Return", "report": False})
        self._wait_page_ready(app, domain, host, prev_title=prev_title,
                              nav_t0=nav_t0, timeout_s=20.0)
        return {"ok": True, "tool": "goto",
                "args": {"url": url, "app": app, "profile": profile}}

    def _wait_page_ready(self, app: str, domain: str, host: str,
                         prev_title: str = "", nav_t0: float | None = None,
                         timeout_s: float = 11.0) -> None:
        """Wait until title matches AND browser stops loading / screen paint settles.

        Title alone flips while X/FB/IG still show blank/loading spinners; checking
        both AT-SPI loading chrome ('Stop' button / 'Transferring data') and 15 FPS
        gaze quietness ensures a site visibly finishes loading before moving on.
        """
        t0 = nav_t0 or time.time()
        deadline = t0 + max(1.0, timeout_s)
        try:
            from . import gaze as gaze_mod
            gz = gaze_mod.shared()
            gaze_up = gz.running()
            gz.touch(max(4.0, timeout_s))
        except Exception:
            gz = None
            gaze_up = False
        a11y_up = atspi_mod.available()

        saw_title = False
        while time.time() < deadline:
            now = time.time()
            elapsed = now - t0
            current = self._window_for(app)
            cur_title = ((current or {}).get("title") or "").lower()
            loading_title = any(k in cur_title for k in ("connecting", "loading", "waiting", "untitled"))
            if cur_title and not loading_title and (
                domain in cur_title
                or (len(host) >= 2 and host in cur_title)
                or (prev_title and cur_title != prev_title)
            ):
                saw_title = True

            # Mock/headless unit tests (neither live gaze nor AT-SPI) return immediately on title match.
            if saw_title and not gaze_up and not a11y_up:
                return

            is_loading = False
            dom_ready = False
            if a11y_up and current is not None:
                try:
                    nodes = atspi_mod.tree(window=current, max_nodes=45, max_depth=7, budget_s=0.18)
                    doc_seen = False
                    doc_children = 0
                    for n in nodes:
                        role = (n.get("r") or "").lower()
                        name_l = (n.get("n") or "").lower()
                        if role in ("push button", "button") and name_l in ("stop", "stop loading", "stop loading this page"):
                            is_loading = True
                            break
                        if role in ("label", "status bar", "text") and any(
                            k in name_l for k in ("transferring data", "waiting for", "looking up", "connecting to")
                        ):
                            is_loading = True
                            break
                        if role in ("document web", "document frame"):
                            doc_seen = True
                            continue
                        if doc_seen and name_l and name_l not in ("from", "meta"):
                            doc_children += 1
                    if doc_children >= 6:
                        dom_ready = True
                except Exception:
                    pass

            if saw_title and not is_loading:
                if gaze_up and gz is not None:
                    quiet_for = now - getattr(gz, "_last_change", 0.0)
                    # Return swiftly once DOM children appear and paint settles; if DOM is still
                    # silent (Meta/X React splash), wait up to 15s before assuming settled.
                    if dom_ready and quiet_for >= 0.7 and elapsed >= 1.8:
                        return
                    if (not a11y_up or elapsed >= 15.0) and quiet_for >= 1.1 and elapsed >= 7.5:
                        return
                elif dom_ready or elapsed >= 12.0:
                    return
            time.sleep(0.3)

    def _upload(self, path: str) -> dict:
        """Fill the open file chooser via GTK/Portal location bar (`ctrl+l` or `/`)."""
        if not path:
            return {"ok": False, "tool": "upload", "error": "no file path"}
        dialog = self._file_dialog()
        if dialog is not None:
            self._tool("focus_window", {"window_id": dialog["id"]})
            time.sleep(0.15)
        # Try ctrl+l + clipboard paste first; fall back to GTK `/` path entry + type_text.
        self._tool("clipboard_set", {"text": path})
        self._tool("key", {"combo": "ctrl+l", "report": False})
        time.sleep(0.2)
        self._tool("key", {"combo": "ctrl+v", "report": False})
        time.sleep(0.25)
        self._tool("key", {"combo": "Return", "report": False})
        time.sleep(0.45)
        if self._file_dialog() is not None:
            self._tool("key", {"combo": "slash", "report": False})
            time.sleep(0.2)
            # Strip leading '/' since slash key already typed it inside GTK Location
            tail = path[1:] if path.startswith("/") else path
            self._tool("type_text", {"text": tail, "report": False})
            time.sleep(0.2)
            self._tool("key", {"combo": "Return", "report": False})
            time.sleep(0.45)
        if self._file_dialog() is not None:
            clicked = self._tool("click_element", {"label": "Open", "report": False})
            time.sleep(0.35)
            if self._file_dialog() is not None and not (isinstance(clicked, dict) and clicked.get("ok")):
                self._tool("key", {"combo": "Return", "report": False})
                time.sleep(0.35)
        still = self._file_dialog()
        return {"ok": still is None, "tool": "upload", "args": {"path": path},
                "error": None if still is None else "file dialog did not close"}

    def _file_dialog(self) -> dict | None:
        words = ("open", "upload", "choose", "select a file", "file picker")
        for win in self.wins.list():
            title = (win.get("title") or "").lower()
            klass = (win.get("class") or win.get("comm") or "").lower()
            if "portal" in klass or "filechooser" in klass.replace(" ", ""):
                return win
            if any(w in title for w in words) and win.get("w", 0) < 1600:
                return win
        return None

    def _window_for(self, app: str) -> dict | None:
        aliases = {"firefox": ("firefox", "navigator"),
                   "chromium": ("chromium", "chrome"),
                   "brave": ("brave",)}
        names = aliases.get(app.lower(), (app.lower(),))
        for win in self.wins.list():
            hay = " ".join(str(win.get(k) or "") for k in
                           ("comm", "class", "instance", "title")).lower()
            if any(n in hay for n in names):
                return win
        return None

    def _app_starting(self, app: str) -> bool:
        """True when an app's process is already running in this session before its window maps."""
        if "launch_app" not in self.registry or not app:
            return False
        try:
            from . import apps as apps_mod

            census = apps_mod.census(self.wins.list())
            want = app.lower()
            for entry in census:
                if want in (entry.get("name") or "").lower() or want in (entry.get("binary") or "").lower():
                    if entry.get("running", 0) > 0 and entry.get("windows", 0) == 0:
                        return True
        except Exception:
            pass
        return False

    # -- flow conditions --------------------------------------------------
    def _fill(self, value, intent: dict):
        if not isinstance(value, str):
            return value
        return (value.replace("{url}", intent.get("url") or "")
                .replace("{file}", intent.get("file") or "")
                .replace("{caption}", intent.get("caption") or "")
                .replace("{site}", intent.get("site") or ""))

    def _milestone_done(self, milestone: dict, state: dict,
                        outcome: dict | None = None, app: str = "firefox") -> bool:
        until = milestone.get("until")
        if not until:
            return True
        kind, arg = until[0], (until[1] if len(until) > 1 else None)
        if kind == "any_label":
            return self._find(state, arg or []) is not None
        if kind == "not_any_label":
            return self._find(state, arg or []) is None
        if kind == "file_dialog":
            return self._file_dialog() is not None
        if kind == "dialog_gone":
            return self._file_dialog() is None
        if kind == "dialog_gone_or_uploaded":
            return bool(outcome and outcome.get("tool") == "upload" and outcome.get("ok")
                        and self._file_dialog() is None)
        if kind == "window":
            return self._window_for(str(arg or app)) is not None
        if kind == "url_loaded":
            if outcome and outcome.get("tool") == "goto" and outcome.get("ok"):
                return True
            domain = str(arg or "").split("//")[-1].split("/")[0].replace("www.", "").lower()
            title_l = ((state.get("app") or {}).get("title") or state.get("focused") or "").lower()
            return bool(domain and domain in title_l)
        if kind == "step_ok":
            return bool(outcome and outcome.get("ok"))
        if kind in ("no_caption", "always"):
            return True
        return True

    def _enrich_unnamed_controls(self, fused: list[dict]) -> None:
        """Label empty checkboxes/radios/inputs from nearest same-row text so flows & SmolLM2 see them."""
        role_prefix = {
            "check box": "checkbox",
            "radio button": "radio",
            "entry": "input",
            "combo box": "select",
            "switch": "toggle",
            "toggle button": "toggle",
        }
        named = [
            e for e in fused
            if (e.get("n") or e.get("x") or "").strip() and len(e.get("b") or []) == 4
        ]
        for el in fused:
            role = (el.get("r") or "").lower()
            if role not in role_prefix or (el.get("n") or el.get("x") or "").strip():
                continue
            eb = el.get("b") or []
            if len(eb) != 4:
                continue
            ex, ey = eb[0] + eb[2] // 2, eb[1] + eb[3] // 2
            best = None
            best_score = 10**9
            for cand in named:
                cb = cand["b"]
                cx, cy = cb[0] + cb[2] // 2, cb[1] + cb[3] // 2
                dy = abs(cy - ey)
                if dy > 48:
                    continue
                dx = cb[0] - ex
                # Same-row text to the right wins strongly over distant labels.
                dist = dy * 4 + (abs(dx) if dx >= -25 else abs(dx) + 250)
                if dist < best_score:
                    best_score = dist
                    best = str(cand.get("n") or cand.get("x") or "").strip()
            if best:
                el["n"] = f"{role_prefix[role]} {best}"[:48]

    def _write_and_select(self, spec: dict, state: dict) -> dict:
        """Type each query into search/combobox, watch Gaze frames until options appear, click matches."""
        items = [str(x).strip() for x in (spec.get("items") or []) if str(x).strip()]
        if not items:
            return {"ok": False, "tool": "write_and_select", "error": "no items to select"}
        into = str(spec.get("into") or "").strip()
        max_per_item = int(spec.get("max_per_item") or 5)
        wants_save = bool(spec.get("save"))

        def _find_search_input(st: dict) -> dict | None:
            els = st.get("elements") or []
            cand = []
            for e in els:
                role = (e.get("r") or "").lower()
                lbl = _norm(e.get("n") or e.get("x") or e.get("v") or "")
                by = (e.get("b") or [0, 0, 0, 0])[1]
                if by < 120:
                    continue
                if role in ("entry", "combo box") and "address" not in lbl and "search with google" not in lbl:
                    cand.append((0 if "focused" in (e.get("st") or ()) else 1, e))
                elif lbl.startswith(("q ", "q")) or "select one or more" in lbl or "type " in lbl or "items selected" in lbl:
                    cand.append((2, e))
            if cand:
                cand.sort(key=lambda t: t[0])
                return cand[0][1]
            return self._find(st, [into] if into else ["search", "items selected", "select one or more", "skills"], allow_semantic=True)

        # Ensure combobox/search bar is open before iterating items.
        search_el = _find_search_input(state)
        if search_el is not None:
            self._tool("click_element", {"element_id": search_el["id"], "report": False})
            self._wait_gaze_settle(timeout_s=0.45)
            cur = self.observe(detect=True)
            opened = _find_search_input(cur)
            if opened is None or opened.get("id") == search_el.get("id"):
                # Accessible React multiselect toggles sometimes need Space when focused.
                if "selected" in _norm(search_el.get("n") or search_el.get("x") or ""):
                    self._tool("key", {"combo": "space", "report": False})
                    self._wait_gaze_settle(timeout_s=0.5)
                    cur = self.observe(detect=True)
        else:
            cur = state

        selected_total = 0
        chosen_labels: list[str] = []
        for item in items:
            s_el = _find_search_input(cur)
            s_y = (s_el.get("b") or [0, 220, 0, 0])[1] if s_el else 220
            if s_el is not None:
                self._tool("click_element", {"element_id": s_el["id"], "report": False})
            self._tool("key", {"combo": "ctrl+a", "report": False})
            self._tool("key", {"combo": "BackSpace", "report": False})
            self._tool("type_text", {"text": item, "report": False})
            self._wait_gaze_settle(timeout_s=1.5, quiet_s=0.3)
            cur = self.observe(detect=True)

            toks = [w for w in re.findall(r"[a-z0-9]+", item.lower()) if len(w) >= 2]
            matches: list[dict] = []
            for el in cur.get("elements") or []:
                lbl = (el.get("n") or el.get("x") or "").strip()
                low = lbl.lower()
                eb = el.get("b") or [0, 0, 0, 0]
                if not lbl or eb[1] <= s_y + 12 or eb[1] >= 940:
                    continue
                if low.startswith(("q ", "select ")) or low in ("cancel", "save", "education"):
                    continue
                role = (el.get("r") or "").lower()
                is_option = (
                    role in ("check box", "list item", "menu item", "option", "toggle button", "push button")
                    or bool(re.match(r"^[\{\[\(\|_]+", low))
                    or el.get("k") == "a"
                    or eb[1] > s_y + 20
                )
                if is_option and toks and any(t in low for t in toks):
                    matches.append(el)
            matches.sort(key=lambda e: (e.get("b") or [0, 0])[1])
            for opt in matches[:max_per_item]:
                lbl = (opt.get("n") or opt.get("x") or opt["id"]).strip()
                out = self._tool("click_element", {"element_id": opt["id"], "report": False})
                if isinstance(out, dict) and out.get("ok"):
                    selected_total += 1
                    chosen_labels.append(lbl[:40])
                    time.sleep(0.12)

        if wants_save:
            cur = self.observe(detect=True)
            save_el = self._find(cur, ["save", "save changes", "done"], allow_semantic=True)
            if save_el is not None:
                self._tool("click_element", {"element_id": save_el["id"], "report": False})
                self._wait_gaze_settle(timeout_s=0.7)

        return {
            "ok": selected_total > 0,
            "tool": "write_and_select",
            "args": {"items": items, "selected": chosen_labels, "count": selected_total},
            "error": None if selected_total > 0 else f"no matching options appeared for {items}",
        }

    def _find(self, state: dict, labels, allow_semantic: bool = False) -> dict | None:
        """Best element for a label list, with fuzzy OCR repair and optional semantic synonyms."""
        elements = state.get("elements") or []
        label_list = [str(l or "") for l in (labels or []) if str(l or "").strip()]
        if allow_semantic:
            # Prefer exact & direct hits first, then semantic synonym alternatives.
            pass_groups = [label_list, _expand_semantic_terms(label_list)]
        else:
            pass_groups = [label_list]

        for group_idx, group in enumerate(pass_groups):
            for label in group:
                want = " ".join(str(label or "").lower().split())
                if not want:
                    continue
                exact = [e for e in elements
                         if _norm(e.get("n") or e.get("x") or e.get("v")) == want]
                if exact:
                    return _prefer(exact)
                wb_pat = re.compile(rf"\b{re.escape(want)}\b")
                word_hits = [e for e in elements
                             if wb_pat.search(_norm(e.get("n") or e.get("x") or e.get("v")))]
                if word_hits:
                    if group_idx > 0:
                        btn_hits = [e for e in word_hits if uistate.is_button(e) or uistate.is_clickable(e)]
                        if btn_hits:
                            return _prefer(btn_hits)
                    return _prefer(word_hits)
                if len(want) >= 5 and " " in want:
                    loose = [e for e in elements
                             if want in _norm(e.get("n") or e.get("x") or e.get("v"))]
                    if loose:
                        return _prefer(loose)
                # OCR typo repair (e.g. Experlence vs Experience, Appllcation vs Application)
                if len(want) >= 5 and group_idx == 0:
                    fuzzy = []
                    for e in elements:
                        txt = _norm(e.get("n") or e.get("x") or e.get("v"))
                        if txt and difflib.SequenceMatcher(None, want, txt[:len(want) + 6]).ratio() >= 0.80:
                            fuzzy.append(e)
                    if fuzzy:
                        return _prefer(fuzzy)
        return None

    def _find_spec(self, state: dict, spec: dict) -> dict | None:
        """Match a target by label/terms, color pill, UI role/shape, and spatial relation."""
        if not isinstance(spec, dict):
            return self._find(state, [str(spec or "")])
        terms = [t for t in (spec.get("terms") or []) if t]
        color = (spec.get("color") or "").lower()
        shape = (spec.get("shape") or "").lower()
        spatial = (spec.get("spatial") or "").lower()
        anchor_text = (spec.get("anchor") or "").strip()
        elements = state.get("elements") or []
        if not elements:
            return None

        anchor_el = self._find(state, [anchor_text]) if anchor_text else None
        acx, acy = (_box_center(anchor_el["b"]) if anchor_el and anchor_el.get("b") else (None, None))

        scored: list[tuple[float, int, dict]] = []
        for el in elements:
            text = _norm(el.get("n") or el.get("x") or el.get("v"))
            role = (el.get("r") or "").lower()
            el_color = (el.get("color") or "").lower()
            bx, by, bw, bh = el.get("b") or [0, 0, 0, 0]
            cx, cy = bx + bw // 2, by + bh // 2
            score = 0.0
            matched_term = False
            for t in terms:
                tn = _norm(t)
                if not tn:
                    continue
                if text == tn:
                    score += 10.0
                    matched_term = True
                    break
                elif re.search(rf"\b{re.escape(tn)}\b", text):
                    score += 7.0
                    matched_term = True
                    break
                elif " " in tn and tn in text:
                    score += 5.0
                    matched_term = True
                    break
                else:
                    words = [w for w in tn.split() if len(w) >= 2]
                    if len(words) > 1 and all(re.search(rf"\b{re.escape(w)}\b", text) for w in words):
                        score += 5.0
                        matched_term = True
                        break
            if color:
                if el_color == color or color in text:
                    score += 3.5
                elif not terms:
                    continue
            if shape == "button":
                if uistate.is_button(el):
                    score += 3.0
                elif not uistate.is_clickable(el):
                    continue
            if spatial and anchor_el is not None and acx is not None and acy is not None:
                if spatial in ("below", "under") and cy > acy:
                    score += 4.0 - min(3.0, abs(cy - acy) / 400.0)
                elif spatial == "above" and cy < acy:
                    score += 4.0 - min(3.0, abs(acy - cy) / 400.0)
                elif spatial == "left" and cx < acx:
                    score += 4.0 - min(3.0, abs(acx - cx) / 400.0)
                elif spatial == "right" and cx > acx:
                    score += 4.0 - min(3.0, abs(cx - acx) / 400.0)
                else:
                    continue
            elif spatial == "top":
                score += 2.0 * (1.0 - min(1.0, cy / 1000.0))
            elif spatial == "bottom":
                score += 2.0 * min(1.0, cy / 1000.0)

            # Must match either a text term, an explicit color cue, or anchor geometry
            if not matched_term and not (color and (el_color == color or color in text) and not terms):
                if not (anchor_el is not None and spatial and (shape != "button" or "button" in role or el.get("k") == "v")):
                    continue
            if score > 0:
                ctrl_rank = (0 if uistate.is_button(el)
                             else 1 if uistate.is_clickable(el)
                             else 2)
                accessible = 0 if el.get("k") == "a" else (1 if el.get("k") == "v" else 2)
                area = max(1, bw * bh)
                scored.append((-score, ctrl_rank * 100_000_000 + accessible * 10_000_000 + area, el))

        if not scored:
            return self._find(state, terms, allow_semantic=True) if terms else None
        scored.sort(key=lambda item: (item[0], item[1]))
        return scored[0][2]

    # -- tool plumbing ----------------------------------------------------
    def _tool(self, name: str, args: dict) -> dict:
        fn = self.registry.get(name)
        if fn is None:
            return {"ok": False, "error": f"unknown tool {name}"}
        if self.bus is not None:
            # Our own clicks must not come back to the agent as "something
            # changed" events while the task is still running, and the step's
            # internal event block must not swallow the outer report's.
            self.bus.mute(0.8)
            self.bus.enter_internal()
        try:
            out = fn(**args)
        finally:
            if self.bus is not None:
                self.bus.exit_internal()
        return out if isinstance(out, dict) else {"ok": bool(out)}

    # -- learning ---------------------------------------------------------
    def _learned_for(self, goal: str, intent: dict | None = None) -> list[dict] | None:
        """The best learned plan for this goal, guarding URL/file arity on patterns."""
        want = norm_goal(goal)
        want_pat = _norm_pattern(goal, intent)
        want_urls = want_pat.split().count("urltoken")
        want_files = want_pat.split().count("filetoken")
        if not want:
            return None
        candidates = []
        for row in self.memory.skills():
            desc = str(row.get("description") or "")
            if not desc.startswith("brain:"):
                continue
            parts = desc[6:].split("|")
            stored = parts[0].strip()
            stored_pat = parts[1].strip() if len(parts) > 1 else ""
            overlap = _jaccard(stored, want)
            pat_overlap = 0.0
            if stored_pat and want_pat:
                st_urls = stored_pat.split().count("urltoken")
                st_files = stored_pat.split().count("filetoken")
                # Never collapse N-URL goals onto a 1-URL skill (set jaccard ignores repeats).
                if st_urls == want_urls and st_files == want_files and want_urls <= 1:
                    pat_overlap = _multiset_jaccard(stored_pat, want_pat)
            best_score = max(overlap, pat_overlap)
            if stored == want or (stored_pat and stored_pat == want_pat and want_urls <= 1) or best_score >= 0.85:
                candidates.append({**row, "score": best_score, "desc": stored})
        if not candidates:
            return None
        best = self.weights.rank(goal, candidates, key="desc")[0]
        skill = self.memory.skill(best["name"])
        if not skill:
            return None
        # Reject stale/poisoned learned skills whose click labels conflict with the goal target
        # (e.g. an old misclick on browser address bar / Firefox View).
        explicit_clicks = [
            m.group(1).strip(" \"'.").lower()
            for m in re.finditer(r"\b(?:click|follow|press|tap)\s+(?:on\s+)?(?:the\s+)?([a-z0-9_+.-]{3,32})", goal or "", re.I)
        ]
        for step in skill.get("steps") or []:
            if step.get("tool") == "click_element":
                lbl = str((step.get("args") or {}).get("label") or "").lower()
                if any(bad in lbl for bad in ("search with google", "enter address", "firefox view")):
                    return None
                if explicit_clicks and lbl and not any(t in lbl for t in explicit_clicks):
                    return None
        self.memory.record_skill_use(best["name"], True)
        return skill["steps"]

    def _learn_success(self, task: Task, strategy: str) -> None:
        raw_steps = [{"tool": s["tool"], "args": s["args"]}
                     for s in task.steps if s.get("tool")]
        self.weights.observe(task.goal, strategy, True)
        if not raw_steps:
            return
        url_count = len(URL_RE.findall(task.goal or ""))
        steps = (
            skillbook_mod.parameterize_steps(raw_steps, task.intent)
            if url_count <= 1 else raw_steps
        )
        pat = _norm_pattern(task.goal, task.intent)
        name = f"brain/{slug(task.goal if url_count > 1 else (pat or task.goal))}"
        try:
            self.memory.learn_skill(
                name, steps, f"brain:{norm_goal(task.goal)} | {pat}"
            )
        except Exception as exc:
            log.info("could not save skill: %s", exc)

    def _learn_guidance(self, goal: str, instruction: str, stuck: str,
                        state: dict) -> None:
        """Persist what the agent taught us, keyed by the situation.

        A popup is keyed by its own text, so the *same* dialog is recognised
        next time even for a different goal. Everything else is keyed by the
        goal, where it feeds the next run's prompt.
        """
        popups = state.get("popups") or []
        is_popup_stuck = bool(stuck and any(
            w in stuck.lower() for w in ("popup", "dialog", "modal", "alert", "save", "confirm", "permission")
        ))
        has_dialog_popup = any(p.get("kind") != "new-window" for p in popups)
        if popups and (is_popup_stuck or has_dialog_popup):
            signature = " ".join(str(p.get("title") or "") for p in popups)[:120]
            if signature.strip():
                self.memory.remember(f"popup:{signature}", instruction)
        self.memory.remember(f"guide:{norm_goal(goal)[:80]}", instruction)
        self.weights.observe(goal, instruction, True)


def _norm(text) -> str:
    return " ".join(str(text or "").lower().split()).strip(" .:!?,;…")


def _prefer(candidates: list[dict]) -> dict:
    def key(el: dict):
        # Buttons beat links/inputs, which beat passive static text/headings, so SmartComp
        # never clicks non-clickable text that shares a button's label.
        btn_rank = (0 if uistate.is_button(el)
                    else 1 if uistate.is_clickable(el)
                    else 2)
        in_page = 0 if (el.get("b") or [0, 0, 0, 0])[1] >= 120 else 1
        accessible = 0 if el.get("k") == "a" else (1 if el.get("k") == "v" else 2)
        area = el["b"][2] * el["b"][3]
        return (btn_rank, in_page, accessible, area)

    return sorted(candidates, key=key)[0]


def _inside(box: list[int], rect: list[int]) -> bool:
    cx, cy = box[0] + box[2] // 2, box[1] + box[3] // 2
    return rect[0] <= cx <= rect[0] + rect[2] and rect[1] <= cy <= rect[1] + rect[3]


def _box_center(box: list[int]) -> tuple[int, int]:
    return box[0] + box[2] // 2, box[1] + box[3] // 2


def _iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return inter / max(1, aw * ah + bw * bh - inter)


def _norm_pattern(goal: str, intent: dict | None = None) -> str:
    """Normalize a goal replacing concrete URLs/file paths/captions with tokens."""
    txt = goal or ""
    if intent:
        for key, token in (("url", "urltoken"), ("file", "filetoken"), ("caption", "captiontoken")):
            val = str(intent.get(key) or "").strip()
            if len(val) >= 4:
                txt = txt.replace(val, token)
    txt = FILE_RE.sub("filetoken", txt)
    txt = URL_RE.sub("urltoken", txt)
    return norm_goal(txt)


def _fingerprint(state: dict) -> tuple:
    ids = tuple(sorted(e["id"] for e in state.get("elements") or []))
    return (ids, (state.get("app") or {}).get("title"))


def _jaccard(a: str, b: str) -> float:
    wa = {w for w in a.split() if w not in STOP_WORDS}
    wb = {w for w in b.split() if w not in STOP_WORDS}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _multiset_jaccard(a: str, b: str) -> float:
    from collections import Counter

    ca = Counter(w for w in a.split() if w not in STOP_WORDS)
    cb = Counter(w for w in b.split() if w not in STOP_WORDS)
    if not ca or not cb:
        return 0.0
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return inter / max(1, union)


_BRAIN: Brain | None = None


def configure(registry: dict, memory, wins, perception, bus=None) -> Brain:
    global _BRAIN
    if _BRAIN is None or _BRAIN.registry is not registry:
        _BRAIN = Brain(registry, memory, wins, perception, bus)
    return _BRAIN


def brain() -> Brain | None:
    return _BRAIN
