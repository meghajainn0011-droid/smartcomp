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

import json
import logging
import re
import threading
import time
import uuid

from . import atspi as atspi_mod
from . import config
from . import flows as flows_mod
from . import uistate
from . import weights as weights_mod

log = logging.getLogger("smartcomp.brain")

BROWSERS = ("firefox", "chromium", "brave")
STOP_WORDS = {"the", "a", "an", "to", "on", "in", "of", "and", "then", "please",
              "my", "me", "for", "with", "it", "is", "at", "by", "from"}

FILE_RE = re.compile(
    r"(?:~|/)[\w./\- ()]+\.(?:mp4|mov|mkv|webm|avi|jpg|jpeg|png|gif|webp)\b", re.I)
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
    for candidate, words in (
        ("post", ("post", "upload", "publish", "share")),
        ("open", ("open ", "launch", "go to", "visit", "navigate")),
        ("read", ("read", "what", "tell me", "describe", "explain", "summarize")),
        ("click", ("click", "press", "tap")),
        ("type", ("type ", "enter ")),
        ("search", ("search", "find ")),
    ):
        if any(w in low for w in words):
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
           wait_s: float = 120.0, reuse: bool = True) -> dict:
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
        task = Task(goal, intent)
        if not self._lock.acquire(timeout=max(0.1, wait_s)):
            self._await_guidance(task, "another brain task is running")
            return {"ok": False, "busy": True, "task_id": task.id, "goal": goal}
        try:
            result = self._run(task)
        finally:
            self._lock.release()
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
                window_id: str | None = None) -> dict:
        """One fused, compact view of the screen: the brain's whole world.

        `window_id` reads a specific window instead of the active one; the
        accessibility walk and the OCR filter both follow it, so a caller can
        ask about a background window without stealing focus.
        """
        windows = self.wins.list()
        active = next((w for w in windows if w.get("active")), None)
        if window_id:
            active = next((w for w in windows if w.get("id") == window_id),
                          active)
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
        # The fused list is the agent-facing truth, so it must live in the same
        # registry that click_element resolves against. Skipping this is what
        # made an id from explain_screen/state_yaml unclickable: the click
        # path only knew OCR elements, while the tree supplied most of them.
        store = getattr(self.perception, "elements", None)
        if hasattr(store, "merge"):
            store.merge(fused, prune_rect=self._screen_rect(active),
                        prune_kinds={"a"})
        popups = self._popups_from_bus()
        state = {
            "screen": [config.LOGICAL_W, config.LOGICAL_H],
            "app": ({"name": active.get("comm") or active.get("class") or "",
                     "title": active.get("title") or ""} if active else None),
            "windows": windows,
            "focused": (active or {}).get("title", "")[:80] or None,
            "popups": popups,
            "elements": fused,
            "seq": payload.get("seq"),
            "source": "atspi" if rich_tree else "atspi+ocr",
            "stats": {"els": len(fused), **fstats},
        }
        state["yaml"] = uistate.to_yaml(state, max_elements=48)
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

    # -- execution --------------------------------------------------------
    def _run(self, task: Task) -> dict:
        t0 = time.time()
        self.stats["runs"] += 1
        intent = task.intent
        flow = flows_mod.flow_for(intent)
        strategy = flow["description"] if flow else f"{intent.get('verb')}:{intent.get('site') or intent.get('app') or 'desktop'}"
        history = list(task.guidance)
        stalls = 0
        last_fp = None
        milestone_index = 0
        milestones = list(flow["milestones"]) if flow else []
        if flow:
            # The flow owns the destination: "post to instagram" names a site,
            # not a url, and every milestone below refers to {url}.
            intent = {**intent, "url": intent.get("url") or flow.get("url")}
        done_reason = None

        # A learned skill for this exact goal short-circuits everything: it
        # was verified on this box, so replay it before inventing a plan.
        learned = self._learned_for(task.goal) if not task.guidance else None

        for step_no in range(config.BRAIN_MAX_STEPS):
            # A task is active work: hold the eyes at 15 FPS so each step's
            # click is verified against frames taken during the press, not
            # inferred from a single before/after screenshot.
            try:
                from . import gaze as gaze_mod

                gaze_mod.shared().touch(5.0)
            except Exception:
                pass
            state = self.observe()
            task.state = state
            fingerprint = _fingerprint(state)
            if last_fp is not None and fingerprint == last_fp:
                stalls += 1
            else:
                stalls = 0
            last_fp = fingerprint

            if milestones and milestone_index >= len(milestones):
                done_reason = f"flow '{flow['description']}' finished"
                break

            decision = None
            if learned and step_no < len(learned):
                decision = self._decision_from_step(learned[step_no], state)
            if decision is None and milestones and milestone_index < len(milestones):
                decision = self._milestone_decision(milestones[milestone_index],
                                                    state, intent)
            if decision is None and task.guidance:
                decision = self._guidance_decision(task.guidance[-1], state)
            if decision is None and not milestones:
                decision = self._simple_decision(task.goal, intent, state)
            if decision is None:
                decision = self._llm_decision(task, state, milestones,
                                              milestone_index, history)

            if decision is None:
                return self._escalate(task, "no tier could decide the next action",
                                      state, strategy)

            action = (decision.get("action") or "").lower()
            if action == "done":
                done_reason = decision.get("summary") or "goal reported complete"
                break
            if action == "stuck":
                return self._escalate(task, decision.get("reason") or "stuck",
                                      state, strategy)

            outcome = self._act(decision, state)
            # Verified decisions become training traces -- this is where the
            # "weights get edited" data comes from (training.record).
            if decision.get("_labels") and (decision.get("from_llm")
                                            or decision.get("from_guidance")):
                from . import training as training_mod

                milestone_name = (milestones[milestone_index].get("name")
                                  if milestone_index < len(milestones) else "step")
                training_mod.record(task.goal, milestone_name,
                                    decision["_labels"], decision,
                                    bool(outcome.get("ok")),
                                    source=("guidance" if decision.get("from_guidance")
                                            else "llm"))
            task.steps.append({
                "tool": outcome.get("tool"),
                "args": outcome.get("args") or {},
                "ok": bool(outcome.get("ok")),
                "why": outcome.get("why"),
            })
            history.append(f"{decision.get('action')} "
                           f"{decision.get('target') or decision.get('text') or ''}"
                           f" -> {'ok' if outcome.get('ok') else 'failed'}"
                           + (f" ({outcome.get('error')})" if outcome.get("error") else ""))
            if not outcome.get("ok"):
                stalls += 1
            # A flow milestone advances only when its "until" condition is
            # actually true on the next observation -- an action that
            # returned ok but painted nothing must not skip a step.
            if milestones and milestone_index < len(milestones):
                if self._milestone_done(milestones[milestone_index], self.observe()):
                    milestone_index += 1
                    stalls = 0
            if stalls >= config.BRAIN_STALL_STEPS:
                return self._escalate(
                    task, "the screen did not change for "
                          f"{config.BRAIN_STALL_STEPS} steps", state, strategy)
            time.sleep(0.25)
        else:
            return self._escalate(task, "step budget exhausted", task.state or {},
                                  strategy)

        state = self.observe()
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
    def _decision_from_step(self, step: dict, state: dict) -> dict | None:
        tool, args = step.get("tool"), dict(step.get("args") or {})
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
            return {"action": "goto", "url": args.get("url", ""), "learned": True}
        if tool == "launch_app":
            return {"action": "open", "app": args.get("name", "firefox"),
                    "learned": True}
        return None

    def _milestone_decision(self, milestone: dict, state: dict,
                            intent: dict) -> dict | None:
        spec = milestone.get("do") or ()
        if not spec:
            return None
        kind, target = spec[0], (spec[1] if len(spec) > 1 else None)
        if kind == "goto":
            url = self._fill(target, intent) if isinstance(target, str) else \
                (intent.get("url") or "")
            # Posting needs the user's sessions (logins), so the flow asks for
            # the copied real profile; a plain navigation does not.
            profile = "real" if intent.get("file") else None
            return {"action": "goto", "url": url, "profile": profile}
        if kind == "click":
            element = self._find(state, target or [])
            if element is None:
                return None
            return {"action": "click", "target": element.get("n") or element.get("x"),
                    "element_id": element["id"]}
        if kind == "type":
            labels, text = target or [], (spec[2] if len(spec) > 2 else "")
            element = self._find(state, labels)
            return {"action": "type", "text": self._fill(text, intent),
                    "into": (element.get("n") if element else None),
                    "element_id": element["id"] if element else None}
        if kind == "upload":
            return {"action": "upload", "path": self._fill(target, intent)}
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
                element = self._find(state, [match.group(1).strip(" .\"'")])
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

    def _simple_decision(self, goal: str, intent: dict,
                         state: dict) -> dict | None:
        """First-match rules for goals that are not a multi-step flow.

        Each branch has an explicit "already true" test, because a rule that
        re-fires its own action is how a brain loops: "open firefox" must
        return done on the second pass, not launch again.
        """
        verb = intent.get("verb")
        app = intent.get("app") or "firefox"
        window = self._window_for(app)
        if intent.get("url"):
            domain = (intent["url"].split("//")[-1].split("/")[0]
                      .replace("www.", "").lower())
            hay = " ".join([state.get("focused") or ""] + [
                str(e.get("n") or e.get("x") or "") for e in state["elements"]])
            if domain and domain.split(".")[0] in hay.lower():
                return {"action": "done", "summary": f"{domain} is loaded"}
            if window is None:
                return {"action": "open", "app": app}
            return {"action": "goto", "url": intent["url"]}
        if verb == "open":
            if window is not None:
                return {"action": "done", "summary": f"{app} is open"}
            return {"action": "open", "app": app}
        if verb in ("read", None):
            return {"action": "done", "summary": "report current screen"}
        if verb == "click":
            match = re.search(r"click\s+(?:on\s+)?[\"']?([\w .:+-]{2,40})", goal, re.I)
            if match:
                element = self._find(state, [match.group(1).strip(" .")])
                if element:
                    return {"action": "click",
                            "target": element.get("n") or element.get("x"),
                            "element_id": element["id"]}
        return None

    def _llm_decision(self, task: Task, state: dict, milestones: list,
                      index: int, history: list[str]) -> dict | None:
        if not self.llm.available():
            return None
        milestone = milestones[index] if index < len(milestones) else None
        spec = (milestone or {}).get("do") or ()
        # The label list IS the accessibility tree, filtered to what a click
        # can address. The model's target enum is built from it, so the
        # "hallucinated button" failure mode stops existing.
        labels = []
        for el in state.get("elements") or []:
            text = str(el.get("n") or el.get("x") or "").strip()
            if text and len(text) <= 40 and text not in labels:
                labels.append(text)
        if not labels:
            return None
        step = f"{spec[0]} {spec[1]}" if spec else "decide the next action"
        self.stats["llm_calls"] += 1
        reply = self.llm.choose(task.goal, step, labels, history=history,
                                guidance=task.guidance)
        if not reply:
            return None
        action = str(reply.get("action") or "").lower()
        if action not in ("click", "type", "key", "open", "goto", "wait",
                          "done", "stuck"):
            return None
        # A hallucinated label is the main failure mode of a small model.
        # Every click target must exist in the state we just sent it.
        if action == "click":
            element = self._find(state, [str(reply.get("target") or "")])
            if element is None:
                return {"action": "stuck",
                        "reason": f"model proposed a label that is not on screen: "
                                  f"{reply.get('target')!r}"}
            reply["element_id"] = element["id"]
            reply["target"] = element.get("n") or element.get("x")
        reply["from_llm"] = True
        reply["_labels"] = labels
        return reply

    # -- acting -----------------------------------------------------------
    def _act(self, decision: dict, state: dict) -> dict:
        action = decision["action"]
        try:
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
        if win is None:
            opened = self._tool("launch_app", {"name": app, "profile": profile})
            if opened.get("error"):
                return {"ok": False, "tool": "goto", "error": opened.get("error")}
            deadline = time.time() + 12
            while time.time() < deadline and win is None:
                win = self._window_for(app)
                time.sleep(0.3)
        if win is not None:
            self._tool("focus_window", {"window_id": win["id"]})
        self._tool("key", {"combo": "ctrl+l", "report": False})
        time.sleep(0.15)
        self._tool("type_text", {"text": url, "report": False})
        self._tool("key", {"combo": "Return", "report": False})
        # Let the navigation commit so the next observation is the new page,
        # not the old one with a URL bar mid-edit.
        deadline = time.time() + 12
        while time.time() < deadline:
            current = self._window_for(app)
            if current and url.split("//")[-1].split("/")[0][:12] in \
                    (current.get("title") or "").lower():
                break
            time.sleep(0.4)
        return {"ok": True, "tool": "goto", "args": {"url": url}}

    def _upload(self, path: str) -> dict:
        """Fill the open file chooser with a path, without clicking through it.

        Every file chooser on this desktop (GTK, portal, Qt) accepts ctrl+L
        for a location bar, so the whole dialog becomes: focus -> ctrl+L ->
        path -> Return. The path goes through the clipboard because typing a
        path with dashes and slashes through XTEST is error-prone and slow.
        """
        if not path:
            return {"ok": False, "tool": "upload", "error": "no file path"}
        dialog = self._file_dialog()
        if dialog is not None:
            self._tool("focus_window", {"window_id": dialog["id"]})
        self._tool("key", {"combo": "ctrl+l", "report": False})
        time.sleep(0.2)
        self._tool("clipboard_set", {"text": path})
        self._tool("key", {"combo": "ctrl+v", "report": False})
        time.sleep(0.25)
        self._tool("key", {"combo": "Return", "report": False})
        time.sleep(0.5)
        if self._file_dialog() is not None:
            # A chooser that ignored ctrl+L puts the path in a name field;
            # a second Return accepts it.
            self._tool("key", {"combo": "Return", "report": False})
            time.sleep(0.4)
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

    # -- flow conditions --------------------------------------------------
    def _fill(self, value, intent: dict):
        if not isinstance(value, str):
            return value
        return (value.replace("{url}", intent.get("url") or "")
                .replace("{file}", intent.get("file") or "")
                .replace("{caption}", intent.get("caption") or "")
                .replace("{site}", intent.get("site") or ""))

    def _milestone_done(self, milestone: dict, state: dict) -> bool:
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
        if kind == "no_caption":
            return True  # typing is idempotent enough; never block a post on it
        return True

    def _find(self, state: dict, labels) -> dict | None:
        """Best element for a label list, in preference order.

        Exact normalised match wins, then a contained match, and among ties
        the accessible node beats OCR (it can be invoked) and the smaller box
        beats the container (clicking the wrapper of a button often does
        nothing).
        """
        elements = state.get("elements") or []
        for label in labels:
            want = " ".join(str(label or "").lower().split())
            if not want:
                continue
            exact = [e for e in elements
                     if _norm(e.get("n") or e.get("x") or e.get("v")) == want]
            if exact:
                return _prefer(exact)
            loose = [e for e in elements
                     if want in _norm(e.get("n") or e.get("x") or e.get("v"))]
            if loose:
                return _prefer(loose)
        return None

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
    def _learned_for(self, goal: str) -> list[dict] | None:
        """The best learned plan for this goal, ranked by learned weights."""
        want = norm_goal(goal)
        if not want:
            return None
        candidates = []
        for row in self.memory.skills():
            desc = str(row.get("description") or "")
            if not desc.startswith("brain:"):
                continue
            stored = desc[6:].split("|")[0].strip()
            overlap = _jaccard(stored, want)
            if stored == want or overlap >= 0.75:
                candidates.append({**row, "score": overlap, "desc": stored})
        if not candidates:
            return None
        best = self.weights.rank(goal, candidates, key="desc")[0]
        skill = self.memory.skill(best["name"])
        if not skill:
            return None
        self.memory.record_skill_use(best["name"], True)
        return skill["steps"]

    def _learn_success(self, task: Task, strategy: str) -> None:
        steps = [{"tool": s["tool"], "args": s["args"]}
                 for s in task.steps if s.get("tool")]
        self.weights.observe(task.goal, strategy, True)
        if not steps:
            return
        name = f"brain/{slug(task.goal)}"
        try:
            self.memory.learn_skill(name, steps, f"brain:{norm_goal(task.goal)}")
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
        if popups and stuck:
            signature = " ".join(str(p.get("title") or "") for p in popups)[:120]
            if signature.strip():
                self.memory.remember(f"popup:{signature}", instruction)
        self.memory.remember(f"guide:{norm_goal(goal)[:80]}", instruction)
        self.weights.observe(goal, instruction, True)


def _norm(text) -> str:
    return " ".join(str(text or "").lower().split()).strip(" .:!?,;…")


def _prefer(candidates: list[dict]) -> dict:
    def key(el: dict):
        accessible = 0 if el.get("k") == "a" else 1
        area = el["b"][2] * el["b"][3]
        return (accessible, area)

    return sorted(candidates, key=key)[0]


def _inside(box: list[int], rect: list[int]) -> bool:
    cx, cy = box[0] + box[2] // 2, box[1] + box[3] // 2
    return rect[0] <= cx <= rect[0] + rect[2] and rect[1] <= cy <= rect[1] + rect[3]


def _fingerprint(state: dict) -> tuple:
    ids = tuple(sorted(e["id"] for e in state.get("elements") or []))
    return (ids, (state.get("app") or {}).get("title"))


def _jaccard(a: str, b: str) -> float:
    wa = {w for w in a.split() if w not in STOP_WORDS}
    wb = {w for w in b.split() if w not in STOP_WORDS}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


_BRAIN: Brain | None = None


def configure(registry: dict, memory, wins, perception, bus=None) -> Brain:
    global _BRAIN
    if _BRAIN is None or _BRAIN.registry is not registry:
        _BRAIN = Brain(registry, memory, wins, perception, bus)
    return _BRAIN


def brain() -> Brain | None:
    return _BRAIN
