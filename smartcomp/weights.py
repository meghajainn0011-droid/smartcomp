"""The brain's own weights -- a tiny model that is edited, not prompted.

The request was "make a small model smarter by editing its weights with a big
model". That is a real research direction, and it splits into two things that
are easy to confuse:

* **Transformer weight editing** (model editing: ROME/MEMIT-style, or
  distillation from a large teacher into a small student) rewrites billions
  of parameters. It needs a GPU, a training set and an evaluation harness.
  Doing it inside a desktop daemon on this 2-core box would be theatre.
* **A learned policy that sits next to the model** -- which strategy worked
  for which goal, which popup button the user actually wanted, which app
  sequence finishes a flow. Its weights are a few hundred floats, they update
  in microseconds from a single outcome, and they are *editable*: the local
  small model trains them from its own successes, and the big model (the
  agent) can edit them directly by saying "no, do it this way".

This module implements the second one for real, because it is the part that
makes smartcomp measurably better with use. The first one is exposed as a
hook (`Weights.edit`) and documented in the README as the next step when a
GPU is available -- not faked here.

Model: logistic regression over sparse features of a (goal, strategy) pair.
``p = sigmoid(w . x)``, and one observed outcome updates
``w += lr * (y - p) * x`` with L2 decay -- textbook online learning, so one
successful (or corrected) flow moves every relevant weight immediately.

Features are deliberately human-readable strings ("word:instagram",
"intent:post", "skill_win_rate", "site_match") so `top()` can say what the
model learned instead of printing an opaque vector.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

from . import config

STOP_WORDS = {
    "the", "a", "an", "to", "on", "in", "of", "and", "then", "please", "my",
    "me", "for", "with", "it", "is", "at", "by", "from", "this", "that",
    "into", "should", "would", "you", "can", "will", "there", "be", "do",
}

INTENT_WORDS = {
    "post": ("post", "upload", "publish", "share", "reel", "story"),
    "open": ("open", "launch", "start", "visit", "go"),
    "read": ("read", "what", "tell", "describe", "explain", "check", "summar"),
    "search": ("search", "find", "look"),
    "close": ("close", "quit", "exit", "dismiss"),
    "click": ("click", "press", "tap"),
    "type": ("type", "enter", "write", "fill"),
}
SITE_WORDS = ("instagram", "youtube", "twitter", "x.com", "facebook", "tiktok",
              "linkedin", "reddit", "github", "gmail", "whatsapp")


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if w not in STOP_WORDS and len(w) > 1]


def intent_tags(text: str) -> set[str]:
    low = (text or "").lower()
    tags = set()
    for name, words in INTENT_WORDS.items():
        if any(w in low for w in words):
            tags.add(f"intent:{name}")
    for site in SITE_WORDS:
        if site in low:
            tags.add(f"site:{site.replace('.com', '')}")
    if re.search(r"https?://|www\.", low):
        tags.add("has:url")
    if re.search(r"\.(mp4|mov|mkv|webm|jpg|jpeg|png|gif|webp)\b", low):
        tags.add("has:file")
    return tags


def features(goal: str, strategy: str = "", extra: dict | None = None) -> dict[str, float]:
    """Sparse feature vector for one (goal, candidate strategy) pair.

    Word features carry the goal; ``strat:`` features carry the candidate;
    the interaction terms are what let a general word ("post") learn that a
    particular strategy wins on one site and loses on another.
    """
    feats: dict[str, float] = {"bias": 1.0}
    goal_words = tokens(goal)
    for word in goal_words[:12]:
        feats[f"w:{word}"] = 1.0
    for tag in intent_tags(goal):
        feats[tag] = 1.0
    if strategy:
        for word in tokens(strategy)[:14]:
            feats[f"s:{word}"] = 1.0
        overlap = len(set(goal_words) & set(tokens(strategy)))
        if overlap:
            feats["overlap"] = min(3.0, overlap) / 3.0
        goal_sites = {t for t in intent_tags(goal) if t.startswith("site:")}
        strat_sites = {t for t in intent_tags(strategy) if t.startswith("site:")}
        if goal_sites and strat_sites:
            feats["site_match"] = 1.0 if goal_sites & strat_sites else -1.0
    for key, value in (extra or {}).items():
        try:
            feats[f"x:{key}"] = float(value)
        except (TypeError, ValueError):
            continue
    return feats


class Weights:
    """Persistent online-learned weights for strategy selection."""

    def __init__(self, path: Path | None = None, lr: float = 0.25,
                 decay: float = 0.0005) -> None:
        self.path = path or (config.state_dir() / "brain_weights.json")
        self.lr = lr
        self.decay = decay
        self.w: dict[str, float] = {}
        self.updates = 0
        self.created = time.time()
        self.load()

    # -- persistence ------------------------------------------------------
    def load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
        except Exception:
            return
        if isinstance(data, dict):
            self.w = {str(k): float(v) for k, v in (data.get("w") or {}).items()
                      if isinstance(v, (int, float))}
            self.updates = int(data.get("updates") or 0)
            self.created = float(data.get("created") or self.created)

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"w": self.w, "updates": self.updates,
                                   "created": self.created}, indent=0))
        os.replace(tmp, self.path)

    # -- inference --------------------------------------------------------
    def score(self, goal: str, strategy: str = "",
              extra: dict | None = None) -> float:
        x = features(goal, strategy, extra)
        z = sum(self.w.get(k, 0.0) * v for k, v in x.items())
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def rank(self, goal: str, candidates: list[dict],
             key: str = "description") -> list[dict]:
        """Sort candidates by predicted success; ties keep input order."""
        scored = []
        for i, cand in enumerate(candidates):
            extra = {"uses": min(1.0, (cand.get("uses") or 0) / 10.0),
                     "win_rate": (cand.get("wins") or 0) / max(1, cand.get("uses") or 1)}
            scored.append((self.score(goal, str(cand.get(key) or ""), extra), i, cand))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [c for _, _, c in scored]

    # -- learning ---------------------------------------------------------
    def observe(self, goal: str, strategy: str, success: bool,
                extra: dict | None = None) -> dict:
        """One outcome -> one gradient step on every active feature."""
        x = features(goal, strategy, extra)
        p = self.score(goal, strategy, extra)
        y = 1.0 if success else 0.0
        err = y - p
        for key, value in x.items():
            w = self.w.get(key, 0.0)
            self.w[key] = w + self.lr * err * value - self.decay * w
        self.updates += 1
        # Keep the table small: the feature space is a stream of words, and a
        # daemon that runs for months would otherwise accumulate every typo.
        if self.updates % 40 == 0 and len(self.w) > 4000:
            keep = sorted(self.w.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3000]
            self.w = dict(keep)
        self.save()
        return {"ok": True, "p": round(p, 3), "reward": y,
                "updates": self.updates, "features": len(x)}

    def edit(self, feature: str, value: float) -> dict:
        """Direct weight edit -- the hook a big model uses to correct us.

        ``edit("intent:post", 2.0)`` is a hard prior: posting flows are worth
        trying. ``edit("w:instagram", -1.5)`` suppresses a word that keeps
        appearing on failed plans. This is the honest version of "edit the
        weights with the big model": the agent sets the number, the next
        decision uses it.
        """
        self.w[feature] = float(value)
        self.save()
        return {"ok": True, "feature": feature, "value": self.w[feature]}

    def top(self, limit: int = 12) -> list[dict]:
        ranked = sorted(self.w.items(), key=lambda kv: abs(kv[1]), reverse=True)
        return [{"feature": k, "weight": round(v, 3)} for k, v in ranked[:limit]]

    def snapshot(self) -> dict:
        return {"features": len(self.w), "updates": self.updates,
                "path": str(self.path), "top": self.top(),
                "bytes": self.path.stat().st_size if self.path.exists() else 0}
