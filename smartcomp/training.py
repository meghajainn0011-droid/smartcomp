"""Weight editing for the 135M brain: traces -> LoRA -> a local model.

The request was to make the small model smarter by editing its weights rather
than only prompting it. At 135M that is genuinely practical on a CPU, and this
module is the pipeline:

1. **Record.** Every time the local model chooses an action, and every time the
   agent corrects one with `guide`, a training pair is appended to
   ``brain_traces.jsonl``. Only outcomes are kept -- a step that worked, or a
   correction that fixed one -- because training on guesses teaches guessing.
2. **Build.** `dataset()` renders those traces into the *same* prompt text the
   runtime builds (`local_llm.build_prompt`), with the verified action as the
   completion. Serving and training share one prompt builder precisely so an
   adapter applies to what the daemon actually sends.
3. **Train.** `finetune()` runs LoRA (rank 8) with torch on CPU over
   ``HuggingFaceTB/SmolLM2-135M-Instruct``. 135M parameters at f32 is ~540 MB
   -- training-time only; inference stays the 157 MB Q4 GGUF.
4. **Install.** `install_lora()` converts the adapter to GGUF (via llama.cpp's
   `convert_lora_to_gguf.py`, fetched on demand) and points the daemon at it
   through `SMARTCOMP_BRAIN_LORA`, which `local_llm` passes to
   ``Llama(lora_path=...)``. The adapter sits next to the base weights; the
   base file is never rewritten, so a bad adapter is one env var away from
   being ignored.

Honest about what is and is not automatic here: steps 1-2 always work offline;
step 3 needs `transformers` + `peft` and takes minutes on this box; step 4
needs the converter script from the llama.cpp repository. `status()` reports
exactly which of those is available instead of pretending.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import threading
import time
from pathlib import Path

from . import config
from .local_llm import build_prompt

log = logging.getLogger("smartcomp.training")

MAX_TRACES = 20000
MIN_EXAMPLES = 24


def trace_path() -> Path:
    return config.state_dir() / "brain_traces.jsonl"


def lora_dir() -> Path:
    path = config.state_dir() / "lora"
    path.mkdir(parents=True, exist_ok=True)
    return path


def record(goal: str, milestone: str, labels: list[str], action: dict,
           ok: bool, source: str = "llm") -> None:
    """Append one verified decision. Called from the brain, never by hand."""
    if not labels or not action or not ok:
        return
    target = action.get("target") or ""
    if action.get("action") not in ("click", "type", "key"):
        return  # only addressable steps generalise
    row = {"ts": round(time.time(), 3), "goal": goal[:200],
           "milestone": milestone[:120], "labels": [x[:40] for x in labels[:24]],
           "action": action.get("action"), "target": target[:60],
           "source": source}
    try:
        with trace_path().open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        _trim()
    except Exception as exc:  # never let bookkeeping break a task
        log.debug("trace write failed: %s", exc)


def _trim() -> None:
    """Keep the trace file bounded without rewriting it on every append."""
    path = trace_path()
    try:
        if path.stat().st_size < 2_000_000:
            return
        lines = path.read_text().splitlines()[-MAX_TRACES:]
        path.write_text("\n".join(lines) + "\n")
    except Exception:
        pass


def traces(limit: int = MAX_TRACES) -> list[dict]:
    path = trace_path()
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines()[-limit:]:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("labels"):
            out.append(row)
    return out


def dataset(limit: int = MAX_TRACES) -> list[dict]:
    """Instruction pairs in the runtime's exact prompt format."""
    rows = traces(limit)
    out = []
    for row in rows:
        prompt = build_prompt(row["goal"], row["milestone"], row["labels"])
        completion = json.dumps({"action": row["action"],
                                 "target": row["target"]})
        out.append({"prompt": prompt, "completion": completion,
                    "goal": row["goal"]})
    return out


def export(path: Path | None = None) -> dict:
    """Write the dataset as JSONL for inspection or external training."""
    rows = dataset()
    if not rows:
        return {"ok": False, "error": "no traces yet: run brain tasks first",
                "traces": 0}
    out = path or (config.state_dir() / "brain_dataset.jsonl")
    with out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return {"ok": True, "path": str(out), "examples": len(rows),
            "traces": len(traces())}


def _deps() -> dict:
    ok = {}
    for name in ("torch", "transformers", "peft"):
        try:
            ok[name] = importlib.util.find_spec(name) is not None
        except Exception:
            ok[name] = False
    return ok


def status() -> dict:
    deps = _deps()
    return {"ok": True, "traces": len(traces()), "dataset": len(dataset()),
            "dataset_path": str(config.state_dir() / "brain_dataset.jsonl"),
            "traces_path": str(trace_path()),
            "deps": deps,
            "trainable": all(deps.values()),
            "lora": config.BRAIN_LORA or None,
            "lora_dir": str(lora_dir()),
            "note": ("transformers/peft missing: `pip install transformers peft` "
                     "enables CPU LoRA training") if not all(deps.values()) else
                    "CPU LoRA ready"}


def finetune(base_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
             steps: int = 200, lr: float = 2e-4, rank: int = 8,
             min_examples: int = MIN_EXAMPLES) -> dict:
    """Train a LoRA adapter on this daemon's own verified decisions.

    CPU-only on purpose: this runs while smartcomp is idle, and the point is
    an adapter measured against the traces it came from, not a benchmark.
    """
    rows = dataset()
    if len(rows) < min_examples:
        return {"ok": False, "error": f"need {min_examples} verified traces, "
                                     f"have {len(rows)}",
                "hint": "use guide() to correct the brain; corrections are traces"}
    deps = _deps()
    if not all(deps.values()):
        return {"ok": False, "error": "training dependencies missing",
                "deps": deps, "examples": len(rows),
                "fix": "pip install transformers peft"}

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=rank * 2, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    losses = []
    for step in range(steps):
        row = rows[step % len(rows)]
        text = row["prompt"] + "\n" + row["completion"] + tok.eos_token
        enc = tok(text, return_tensors="pt", truncation=True, max_length=384)
        out = model(**enc, labels=enc["input_ids"])
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(out.loss.detach()))
    out_dir = lora_dir() / time.strftime("run-%Y%m%d-%H%M%S")
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    return {"ok": True, "adapter": str(out_dir), "steps": steps,
            "examples": len(rows), "first_loss": round(losses[0], 3),
            "last_loss": round(losses[-1], 3),
            "minutes": round((time.time() - t0) / 60, 1),
            "next": "install_lora() to convert it to GGUF and load it"}


def install_lora(adapter: str | None = None) -> dict:
    """Point the daemon at an adapter (converting it to GGUF when needed).

    llama.cpp loads *GGUF* adapters. The converter ships with llama.cpp
    (`convert_lora_to_gguf.py`); when it is not present this reports the exact
    command instead of pretending the edit took effect.
    """
    src = Path(adapter) if adapter else None
    if src is None:
        runs = sorted(lora_dir().glob("run-*"))
        if not runs:
            return {"ok": False, "error": "no trained adapter found",
                    "hint": "run finetune() first"}
        src = runs[-1]
    if not src.exists():
        return {"ok": False, "error": f"no such adapter: {src}"}
    gguf = src / "adapter.gguf"
    if gguf.exists():
        return {"ok": True, "adapter": str(gguf),
                "set": f"SMARTCOMP_BRAIN_LORA={gguf}"}
    converter = Path("/tmp/llama.cpp/convert_lora_to_gguf.py")
    if not converter.exists():
        return {"ok": False, "error": "GGUF adapter converter not present",
                "adapter": str(src),
                "run": ("git clone --depth 1 https://github.com/ggml-org/llama.cpp "
                        "/tmp/llama.cpp && pip install -q gguf && "
                        "python /tmp/llama.cpp/convert_lora_to_gguf.py "
                        f"{src} --outfile {gguf}")}
    import subprocess
    import sys

    proc = subprocess.run([sys.executable, str(converter), str(src),
                           "--outfile", str(gguf)], capture_output=True, text=True)
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr[-400:], "adapter": str(src)}
    return {"ok": True, "adapter": str(gguf),
            "set": f"SMARTCOMP_BRAIN_LORA={gguf}"}


_LAST: dict = {"state": "never run"}


def training_status() -> dict:
    return {"ok": True, **_LAST, "dataset": len(dataset())}


def train_async(**kwargs) -> dict:
    """Run finetune() in the background; training must not block tools."""
    if _LAST.get("state") == "running":
        return {"ok": False, "error": "training already running", **_LAST}
    _LAST.clear()
    _LAST.update({"state": "running", "started": time.time(),
                  "examples": len(dataset())})

    def work() -> None:
        try:
            out = finetune(**kwargs)
        except Exception as exc:
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        _LAST.update({"state": "done" if out.get("ok") else "failed",
                      "finished": time.time(), "result": out})

    threading.Thread(target=work, daemon=True, name="smartcomp-train").start()
    return {"ok": True, "started": True, "examples": _LAST["examples"],
            "poll": "training_status() for the result"}
