"""Screen explanation built from the fused UI state -- no image model.

History, because this file has now replaced two approaches and the reason
matters:

* Mirage (22 MB 2-bit VLM) read a screenshot and described it. It duplicated
  the OCR and the accessibility tree, cost ~200 MB of model stack, and could
  contradict both while sounding confident.
* The first replacement asked the local text model for a paragraph. That was
  fine with a 3B model and wrong with the 135M one that actually fits the
  memory budget: measured on a terminal window it answered
  ``qterminal qterminal qterminal`` in 4.5 s. A weak model writes weak prose;
  there is no prompt fix for that.

So explanation is deterministic now. The state already contains the facts an
explanation is made of -- which app, which window, what is focused, what
popped up, which controls exist -- and stating them costs no model time and
cannot hallucinate. `explain_screen` returns this plus the YAML; the model is
used only where it is good: choosing one action from an enumerated list.
"""

from __future__ import annotations

import time


def available() -> bool:
    """Always: this reads the state, not a model."""
    return True


def explain(state_yaml: str, goal: str = "", max_tokens: int = 120) -> dict:
    """A short, factual reading of a UI state (parsed from its own YAML)."""
    t0 = time.perf_counter()
    app = focused = None
    elements = 0
    popups: list[str] = []
    in_popups = False
    for line in (state_yaml or "").splitlines():
        if line.startswith("app: "):
            app = line[5:].strip()
        elif line.startswith("focused: "):
            focused = line[9:].strip()
        elif line.startswith("elements: "):
            try:
                elements = int(line.split()[1].split("/")[0])
            except (IndexError, ValueError):
                elements = 0
        elif line.startswith("popups:"):
            in_popups = True
        elif in_popups and line.startswith("  - "):
            popups.append(line[4:].strip())
        elif line and not line.startswith(" "):
            in_popups = False
    parts = []
    if app:
        parts.append(f"Frontmost application: {app}.")
    if focused:
        parts.append(f"Focused window: {focused}.")
    if popups:
        parts.append("A dialog is open: " + "; ".join(popups[:2]) + ".")
    if elements:
        parts.append(f"{elements} addressable controls on screen.")
    else:
        parts.append("No controls could be read from this window "
                     "(a canvas, a video, or an app without accessibility).")
    if goal:
        parts.append(f"Goal: {goal}.")
    return {"ok": True, "source": "state", "ms": round((time.perf_counter() - t0) * 1000, 1),
            "summary": " ".join(parts)[:800]}
