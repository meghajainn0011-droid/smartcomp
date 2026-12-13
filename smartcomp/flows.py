"""Multi-step desktop flows the brain knows before it has ever run them.

Each flow is a list of milestones, not a list of coordinates or a script of
exact selectors. A milestone says what to try and when it is finished; the
brain observes the real screen between milestones and decides whether the
"finished" condition holds. That is what makes one flow work across a
redesigned site: the label list is a preference order, and the loop re-reads
the screen instead of trusting a recorded click order.

The label lists are the union of what these surfaces have shipped over the
past few years (Instagram alone has used "Create", "New post", "Select from
computer" and "Select from device" in the last two UI revisions). When none
of them is on screen the milestone fails visibly, the brain escalates with
the screen it actually sees, and the agent's answer is learned -- see
brain.Brain._learn_guidance.

Only flows that were verified against the real surface belong here. A
plausible-looking flow that was never run is worse than no flow: the brain
would burn a minute clicking labels that do not exist before escalating.
`sites` maps intent -> milestone list.
"""

from __future__ import annotations

import re

# -- media posting -----------------------------------------------------------
# Shared by Instagram/TikTok/LinkedIn-style composers: open, create, pick a
# file, dismiss the picker, optional next, caption, publish.
_POST_COMMON = [
    {
        "name": "open-site",
        "do": ("goto", "{url}"),
        "until": ("any_label", ["create", "new post", "log in", "home",
                                "for you", "upload"]),
        "timeout_s": 40,
    },
    {
        "name": "create",
        "do": ("click", ["create", "new post", "new reel", "+",
                         "add new post"]),
        "until": ("any_label", ["select from computer", "select from device",
                                "post", "reel", "upload from computer",
                                "add photos"]),
        "timeout_s": 12,
    },
    {
        "name": "choose-file",
        "do": ("click", ["select files", "select from computer", "select from device",
                         "upload from computer", "upload video", "upload file",
                         "choose file", "choose files", "select file", "browse", "add media"]),
        "until": ("file_dialog", None),
        "timeout_s": 15,
    },
    {
        "name": "pick-file",
        "do": ("upload", "{file}"),
        "until": ("dialog_gone", None),
        "timeout_s": 25,
    },
    {
        "name": "advance",
        "do": ("click", ["next", "next step", "save and continue", "review", "ok", "continue"]),
        "until": ("not_any_label", ["next", "next step", "ok", "continue"]),
        "timeout_s": 20,
        "optional": True,
    },
    {
        "name": "caption",
        "do": ("type", ["write a caption", "add a caption", "caption",
                        "what's on your mind", "say something"],
                "{caption}"),
        "until": ("no_caption", None),
        "optional": True,
        "timeout_s": 12,
    },
    {
        "name": "publish",
        "do": ("click", ["share", "post", "publish", "upload"]),
        "until": ("any_label", ["your post has been shared", "post shared",
                                "shared", "published", "your reel has been"]),
        "timeout_s": 45,
    },
]

SITES: dict[str, str] = {
    "instagram": "https://www.instagram.com/",
    "youtube": "https://studio.youtube.com/",
    "tiktok": "https://www.tiktok.com/upload",
    "twitter": "https://x.com/compose/post",
    "x": "https://x.com/compose/post",
    "linkedin": "https://www.linkedin.com/feed/?shareActive=true",
    "facebook": "https://www.facebook.com/",
}

FLOWS: dict[str, dict] = {
    "media-post": {
        "description": "Post a local photo/video to a social site through its own composer.",
        "sites": SITES,
        "milestones": _POST_COMMON,
    },
}


def flow_for(intent: dict) -> dict | None:
    """The flow matching a parsed intent, or None.

    Matching is on shape, not on wording: posting a file to a known social
    site, or posting to an unknown site with an explicit url. Anything else
    falls back to the simple plan router in tasks.py.
    """
    if intent.get("verb") != "post":
        return None
    site = intent.get("site")
    if not site and not intent.get("url"):
        return None
    flow = dict(FLOWS["media-post"])
    flow["url"] = intent.get("url") or SITES.get(site or "", "")
    if not flow["url"]:
        return None
    return flow


_SPATIAL_RE = re.compile(
    r"\b(above|below|under|left of|right of|near|next to|top|bottom)\b"
    r"(?:\s+(?:the\s+)?([^,;]+))?",
    re.I,
)
_COLOR_WORDS = ("blue", "green", "light", "white", "primary")
_FILLER_WORDS = {
    "the", "a", "an", "to", "on", "in", "of", "button", "btn", "icon",
    "pill", "link", "tab", "field", "box", "and", "please", "with", "shape",
    "blue", "green", "light", "white", "red", "dark",
}
_URL_CLAUSE_RE = re.compile(
    r"(https?://[^\s,;]+|www\.[^\s,;]+|"
    r"\b[\w-]+\.(?:com|org|net|io|in|co|ai|dev|app|me)\b[^\s,;]*)",
    re.I,
)
_FILE_CLAUSE_RE = re.compile(
    r"(?:~|/)[\w./\- ()]+\.(?:mp4|mov|mkv|webm|avi|jpg|jpeg|png|gif|webp|pdf|csv|txt|zip)\b",
    re.I,
)


_VERB_BOUNDARY_RE = re.compile(
    r"\s*(?:->|;|\n|\bthen\b|,\s*(?=(?:open|launch|start|go\s+to|goto|visit|"
    r"navigate|browse|click|find|press|tap|select|hit|type|enter|write|fill|"
    r"search|follow|scroll|upload|attach|choose|pick|wait|post|publish|submit|"
    r"apply|close)\b)|\band\s+(?=(?:open|launch|start|go\s+to|goto|visit|"
    r"navigate|browse|click|find|press|tap|select|hit|type|enter|write|fill|"
    r"search|follow|scroll|upload|attach|choose|pick|wait|post|publish|submit|"
    r"apply|close)\b))\s*",
    re.I,
)


def _split_clauses(goal: str) -> list[str]:
    """Split a compound instruction on sequential steps without breaking entity lists or quotes."""
    if not goal:
        return []
    # Mask quoted substrings before splitting on sequential conjunctions/punctuation.
    quotes: list[str] = []

    def _keep_quote(m: re.Match) -> str:
        quotes.append(m.group(0))
        return f"__Q{len(quotes) - 1}__"

    masked = re.sub(r'"[^"]*"|\'[^\']*\'', _keep_quote, goal.strip())
    parts = _VERB_BOUNDARY_RE.split(masked)
    out: list[str] = []
    for part in parts:
        restored = re.sub(r"__Q(\d+)__", lambda m: quotes[int(m.group(1))], part).strip(" ,")
        if restored:
            out.append(restored)
    return out


def _parse_click_spec(raw: str) -> dict:
    """Turn 'blue upload button below header' into structured label/color/spatial hints."""
    low = raw.lower().strip()
    color = next((c for c in _COLOR_WORDS if re.search(rf"\b{c}\b", low)), None)
    shape = "button" if any(k in low for k in ("button", "btn", "pill", "submit")) else None
    spatial = None
    anchor = None
    m_sp = _SPATIAL_RE.search(low)
    base = low
    if m_sp:
        spatial = m_sp.group(1).lower().replace(" of", "")
        anchor = (m_sp.group(2) or "").strip(" .\"'")
        base = (low[:m_sp.start()] + " " + low[m_sp.end():]).strip()
    cleaned = re.sub(r"[\"']", "", base)
    words = [w for w in re.findall(r"[a-z0-9_+.-]+", cleaned) if w not in _FILLER_WORDS]
    terms: list[str] = []
    if words:
        joined = " ".join(words)
        terms.append(joined)
        if len(words) > 1:
            terms.extend(words)
    return {
        "terms": terms,
        "raw": raw.strip(),
        "color": color,
        "shape": shape,
        "spatial": spatial,
        "anchor": anchor,
    }


_OPEN_ENDED_RE = re.compile(
    r"\b(?:active|recent|each|every|all\b|eligible|matching|relevant|"
    r"check\s+if|see\s+if|explore|discover)\b",
    re.I,
)


def pipeline_for(goal: str, intent: dict) -> dict | None:
    """Parse one compound user goal into sequential executable milestones.

    Returns None for simple 1-step goals (so reflex/LLM tiers handle them)
    or open-ended exploratory goals that need iterative observation and
    decision making rather than fixed sequential clicks.
    """
    low_goal = (goal or "").lower()
    if _OPEN_ENDED_RE.search(low_goal):
        return None
    clauses = _split_clauses(goal)
    has_spatial = bool(_SPATIAL_RE.search(low_goal) or any(c in low_goal for c in _COLOR_WORDS))
    if len(clauses) < 2 and not has_spatial and not intent.get("file"):
        return None

    milestones: list[dict] = []
    pending_open_app: str | None = intent.get("app")
    unmatched = 0
    for idx, clause in enumerate(clauses):
        cl_low = clause.lower().strip()
        url_m = _URL_CLAUSE_RE.search(clause)
        file_m = _FILE_CLAUSE_RE.search(clause)

        # Open / launch app
        if re.match(r"^(?:open|launch|start)\b", cl_low) and not url_m:
            app_name = next(
                (b for b in ("brave", "chromium", "firefox", "terminal", "text-editor", "file-manager")
                 if b in cl_low),
                pending_open_app,
            )
            if app_name:
                pending_open_app = app_name
                # Skip explicit open milestone if next clause is goto (goto opens with URL directly).
                next_is_goto = (
                    idx + 1 < len(clauses)
                    and bool(_URL_CLAUSE_RE.search(clauses[idx + 1]))
                )
                if not next_is_goto:
                    milestones.append({
                        "name": f"open-{app_name}",
                        "do": ("open", app_name),
                        "until": ("window", app_name),
                        "timeout_s": 12,
                    })
            continue

        # Navigate / visit URL
        if url_m and any(k in cl_low for k in ("go to", "goto", "visit", "open", "navigate", "browse")):
            target_url = url_m.group(1)
            if not target_url.startswith(("http://", "https://")):
                target_url = "https://" + target_url
            milestones.append({
                "name": "open-site",
                "do": ("goto", target_url),
                "until": ("url_loaded", target_url),
                "timeout_s": 30,
            })
            continue

        # Upload / attach local file (must not steal 'find/click upload button' clauses)
        is_upload_cmd = bool(file_m) or (
            bool(intent.get("file"))
            and re.match(r"^(?:upload|attach|choose file|select file|pick file)\b", cl_low)
            and not any(w in cl_low for w in ("button", "btn", "icon", "pill"))
        )
        if is_upload_cmd and any(
            k in cl_low for k in ("upload", "attach", "select file", "choose file", "pick file")
        ):
            fpath = file_m.group(0).strip() if file_m else (intent.get("file") or "{file}")
            spec = _parse_click_spec(clause)
            milestones.append({
                "name": f"upload-{idx}",
                "do": ("upload_smart", fpath, spec),
                "until": ("dialog_gone_or_uploaded", None),
                "timeout_s": 25,
            })
            continue

        # Scroll
        if cl_low.startswith("scroll "):
            direction = "up" if "up" in cl_low else "down"
            milestones.append({
                "name": f"scroll-{idx}",
                "do": ("scroll", direction),
                "until": ("always", None),
                "timeout_s": 5,
            })
            continue

        # Key press
        m_key = re.match(r"^(?:press|hit)\s+(?:key\s+)?([\w+]+)$", cl_low)
        if m_key:
            milestones.append({
                "name": f"key-{idx}",
                "do": ("key", m_key.group(1)),
                "until": ("always", None),
                "timeout_s": 5,
            })
            continue

        # Type / enter / write text
        m_type = re.match(
            r"^(?:type|enter|write|fill)\s+[\"']?(.+?)[\"']?(?:\s+(?:into|in)\s+(.+))?$",
            clause.strip(), re.I,
        )
        if m_type:
            txt = m_type.group(1).strip(" \"'")
            fld = (m_type.group(2) or "").strip(" \"'")
            milestones.append({
                "name": f"type-{idx}",
                "do": ("type", [fld] if fld else [], txt),
                "until": ("always", None),
                "timeout_s": 10,
            })
            continue

        # Search inside a page input box
        m_search = re.match(
            r"^(?:search|look\s+up)\s+(?:for\s+)?[\"']?(.+?)[\"']?(?:\s+(?:into|in)\s+(.+))?$",
            clause.strip(), re.I,
        )
        if m_search:
            query = m_search.group(1).strip(" \"'")
            fld = (m_search.group(2) or "").strip(" \"'")
            fields = [fld] if fld else ["search input", "search"]
            milestones.append({
                "name": f"search-{idx}",
                "do": ("type", fields, query),
                "until": ("always", None),
                "timeout_s": 10,
            })
            milestones.append({
                "name": f"search-enter-{idx}",
                "do": ("key", "Return"),
                "until": ("always", None),
                "timeout_s": 6,
            })
            continue

        # Follow current profile / button
        if re.match(r"^follow(?:\s+the\s+(?:profile|account|creator))?$", cl_low):
            milestones.append({
                "name": f"follow-{idx}",
                "do": ("click_spec", _parse_click_spec("Follow")),
                "until": ("step_ok", f"follow-{idx}"),
                "timeout_s": 12,
            })
            continue

        # Find / click / press / tap / select target
        m_click = re.match(
            r"^(?:find|click|press|tap|select|hit)\s+(?:on\s+)?(?:the\s+)?(.+)$",
            clause.strip(), re.I,
        )
        if m_click:
            spec = _parse_click_spec(m_click.group(1))
            milestones.append({
                "name": f"click-{idx}",
                "do": ("click_spec", spec),
                "until": ("step_ok", f"click-{idx}"),
                "timeout_s": 12,
            })
            continue

        unmatched += 1

    # Never pretend a partial pipeline completed the whole instruction when custom clauses were unrecognized.
    if unmatched > 0:
        return None

    # Only intercept when we actually extracted a multi-step pipeline or visual upload/find task.
    if len(milestones) >= 2 or (
        len(milestones) == 1
        and (has_spatial or milestones[0]["do"][0] == "upload_smart")
    ):
        url_val = intent.get("url") or next(
            (m["do"][1] for m in milestones if m["do"][0] == "goto"), ""
        )
        return {
            "description": f"pipeline ({len(milestones)} steps)",
            "url": url_val,
            "milestones": milestones,
        }
    return None
