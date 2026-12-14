"""The brain's model: a 135M GGUF loaded inside the daemon, not a service.

Ollama was the wrong shape for this. It is a second daemon to install, start,
keep resident and secure, it cold-loads a 3B model in ~53 s on this box, and
its RSS never comes back. This module loads the weights directly with
llama.cpp (``llama-cpp-python``) inside the smartcomp process:

* **Small.** SmolLM2-135M-Instruct Q4_K_M: 101 MB of weights, measured
  **157 MB RSS** with ``use_mmap=False`` (mmap made it 250 MB -- page-cache
  pages get counted, which is exactly the number the user cares about).
* **Fast to start.** 300-400 ms load, and it stays loaded while work is
  happening. An idle timer drops it after ``SMARTCOMP_BRAIN_IDLE`` seconds
  (default 120), so an unused daemon costs 0 MB again.
* **Grounded, not guessing.** Decoding is grammar-constrained to a JSON
  schema whose ``target`` enum is the labels actually on screen. A 135M model
  cannot be trusted to copy a label from a prompt, but it can be trusted to
  emit one of seven tokens it is *forced* to choose from. That is the
  "knows every button" requirement: the button vocabulary comes from the
  accessibility tree, and the model can only pick within it.
* **Editable.** llama.cpp loads LoRA adapters (``lora_path``), so weights can
  be trained offline on this daemon's own traces and swapped in without
  changing a line of runtime code. See training.py.

Measured on this box (i3-7100U, 4 threads, 1920x1080 desktop):

    load            327-401 ms
    choose (short)  380-570 ms
    choose (few-shot, 768 ctx)  ~1.7 s
    RSS while loaded 157 MB
    RSS after idle unload ~0 MB
"""

from __future__ import annotations

import json
import logging
import threading
import time

from . import config

log = logging.getLogger("smartcomp.llm")

# Every example costs context and latency on a 135M model, so the prompt is
# built to a budget: three one-line examples, the goal, the milestone, and the
# label list. Longer prompts measured 3x slower for no accuracy gain.
EXAMPLES = (
    'Buttons: Save, Cancel | Goal: keep the file | -> {"action":"click","target":"Save"}\n'
    'Buttons: Continue, Back | Goal: go next in application | -> {"action":"click","target":"Continue"}\n'
    'Buttons: Apply now, Description | Goal: click apply | -> {"action":"click","target":"Apply now"}\n'
    'Buttons: Question 1, Progress will be auto-saved | Goal: submit application | -> {"action":"scroll","direction":"down"}\n'
    'Buttons: Search input, Home | Goal: search kolkata | -> {"action":"type","target":"Search input","text":"kolkata"}\n'
    'Buttons: Python Programming, Cancel | Tried: type Python -> ok | Goal: write Python and select | -> {"action":"click","target":"Python Programming"}\n'
    'Buttons: Follow, Message | Goal: follow account | -> {"action":"click","target":"Follow"}\n'
    'Buttons: Following, Message | Tried: click Follow -> ok | Goal: follow account | -> {"action":"done","summary":"Followed"}'
)

ACTIONS = ["click", "type", "key", "open", "goto", "scroll", "upload", "wait", "done", "stuck"]


def build_prompt(goal: str, milestone: str, labels: list[str],
                 history: list[str] | None = None,
                 guidance: list[str] | None = None,
                 screen_ctx: str = "") -> str:
    """The exact prompt used at inference -- training reuses it verbatim.

    Ranked/bounded to fit safely inside SMARTCOMP_BRAIN_CTX without overflowing.
    """
    short_goal = (goal or "").strip()[:360]
    short_step = (milestone or "").strip()[:120]
    kept_labels = [str(l).strip()[:40] for l in labels if str(l).strip()][:18]
    lines = [f"Goal: {short_goal}", f"Step: {short_step}"]
    if screen_ctx:
        lines.append(f"Screen: {str(screen_ctx).strip()[:100]}")
    lines.append(f"Buttons: {', '.join(kept_labels)}")
    if guidance:
        lines.append("Agent guidance: " + " | ".join(str(g)[:120] for g in guidance[-2:]))
    if history:
        lines.append("Tried: " + "; ".join(str(h)[:60] for h in history[-3:]))
    return EXAMPLES + "\n" + "\n".join(lines) + "\nAnswer with one JSON object."


class LocalLLM:
    """Lazy, idle-unloading, grammar-constrained local model."""

    def __init__(self) -> None:
        self.path = config.BRAIN_MODEL_PATH
        self._model = None
        self._lock = threading.RLock()
        self._last_used = 0.0
        self._load_ms = 0.0
        self._lora = config.BRAIN_LORA or None
        self._lora_sig = ""
        self.loads = 0
        self.calls = 0
        self.last_ms = 0.0
        self.last_error: str | None = None
        self._reaper: threading.Thread | None = None

    # -- lifecycle --------------------------------------------------------
    def available(self) -> bool:
        return config.llm_enabled() and self.path.exists()

    def load(self) -> bool:
        if not self.available():
            return False
        with self._lock:
            if self._model is not None:
                return True
            try:
                from llama_cpp import Llama

                t0 = time.perf_counter()
                kwargs = dict(
                    model_path=str(self.path),
                    n_ctx=config.BRAIN_CTX,
                    n_batch=config.BRAIN_BATCH,
                    n_threads=config.BRAIN_THREADS,
                    # The single most important flag for the memory budget:
                    # with mmap the mapped pages count against RSS (250 MB
                    # measured), without it the weights are read once into
                    # anonymous memory (157 MB measured).
                    use_mmap=False,
                    verbose=False,
                )
                if self._lora:
                    kwargs["lora_path"] = self._lora
                self._model = Llama(**kwargs)
                self._load_ms = (time.perf_counter() - t0) * 1000
                self._last_used = time.time()
                self.loads += 1
                self.last_error = None
                self._start_reaper()
                log.info("local model loaded in %.0f ms (%s)", self._load_ms,
                         self.path.name)
                return True
            except Exception as exc:  # a missing/corrupt GGUF must not kill tools
                self._model = None
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.warning("local model unavailable: %s", self.last_error)
                return False

    def unload(self) -> None:
        with self._lock:
            if self._model is None:
                return
            self._model = None
            self._lora = config.BRAIN_LORA or None
            # llama.cpp frees on GC; the reaper thread must not hold the last
            # reference or the RSS drop never happens.
            config.trim_heap()

    def _start_reaper(self) -> None:
        if self._reaper is not None and self._reaper.is_alive():
            return
        idle = config.BRAIN_IDLE_S
        if idle <= 0:
            return

        def reap() -> None:
            while True:
                time.sleep(min(30.0, idle))
                if self._model is None:
                    return
                if time.time() - self._last_used >= idle:
                    log.info("unloading idle local model")
                    self.unload()
                    return

        self._reaper = threading.Thread(target=reap, daemon=True,
                                        name="smartcomp-llm-reaper")
        self._reaper.start()

    # -- inference --------------------------------------------------------
    def choose(self, goal: str, milestone: str, labels: list[str],
               history: list[str] | None = None,
               guidance: list[str] | None = None,
               screen_ctx: str = "") -> dict | None:
        """Pick one action, restricted to the labels the screen actually has.

        This is the grounded call the brain uses: the schema's ``target`` enum
        is built from the live accessibility tree, so an invented button is
        not merely rejected afterwards -- it cannot be generated.
        """
        if not self.load():
            return None
        labels = [label for label in labels if label][:24]
        if not labels:
            return None
        schema = {
            "type": "object",
            "properties": {
                "action": {"enum": ACTIONS},
                "target": {"enum": labels + [""]},
                "app": {"enum": ["firefox", "chromium", "brave", "terminal", ""]},
                "url": {"type": "string"},
                "text": {"type": "string"},
                "direction": {"enum": ["down", "up", ""]},
                "combo": {"type": "string"},
                "reason": {"type": "string"},
                "summary": {"type": "string"},
            },
            "required": ["action"],
        }
        prompt = build_prompt(goal, milestone, labels, history, guidance, screen_ctx=screen_ctx)
        return self._call(prompt, schema)

    def ask(self, prompt: str, system: str | None = None,
            max_tokens: int | None = None, schema: dict | None = None) -> dict | None:
        """Generic JSON reply (used by explain_screen and free-form helpers)."""
        if not self.load():
            return None
        if system:
            prompt = f"{system}\n\n{prompt}"
        return self._call(prompt, schema, max_tokens=max_tokens)

    def _call(self, prompt: str, schema: dict | None,
              max_tokens: int | None = None) -> dict | None:
        with self._lock:
            if self._model is None:
                return None
            t0 = time.perf_counter()
            try:
                kwargs = dict(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens or config.BRAIN_MAX_TOKENS,
                    temperature=0.0,
                )
                if schema is not None:
                    kwargs["response_format"] = {"type": "json_object",
                                                 "schema": schema}
                out = self._model.create_chat_completion(**kwargs)
                text = (out["choices"][0]["message"].get("content") or "").strip()
                self.last_ms = (time.perf_counter() - t0) * 1000
                self.calls += 1
                self._last_used = time.time()
                return _first_json(text)
            except Exception as exc:
                self.last_ms = (time.perf_counter() - t0) * 1000
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.info("local model call failed: %s", exc)
                return None

    def status(self) -> dict:
        return {"model": self.path.name, "loaded": self._model is not None,
                "available": self.available(), "rss_target_mb": 157,
                "ctx": config.BRAIN_CTX, "threads": config.BRAIN_THREADS,
                "idle_unload_s": config.BRAIN_IDLE_S,
                "load_ms": round(self._load_ms, 1), "last_ms": round(self.last_ms, 1),
                "loads": self.loads, "calls": self.calls,
                "lora": self._lora, "error": self.last_error,
                "enabled": config.llm_enabled()}


def _first_json(text: str) -> dict | None:
    """The first JSON object in a reply; grammar output is already clean."""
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


_LLM: LocalLLM | None = None


def llm() -> LocalLLM:
    global _LLM
    if _LLM is None:
        _LLM = LocalLLM()
    return _LLM
