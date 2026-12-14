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


_COND_ACTION_VERBS = (
    r"(?:click|find|press|tap|select|hit|check|dismiss|close|type|enter|write|fill|"
    r"search|look\s+up|scroll|follow|upload|attach|choose\s+file|select\s+file|pick\s+file|"
    r"read|report|verify|inspect|open|launch|start|go\s+to|goto|visit|navigate|browse)\b"
)
_COND_THEN_RE = re.compile(
    r"^if\s+(.+?)\s+then\s+(.+?)(?:\s+else\s+(.+))?$",
    re.I,
)
_COND_RE = re.compile(
    rf"^if\s+(.+?)\s+(?={_COND_ACTION_VERBS})(.+?)(?:\s+else\s+(.+))?$",
    re.I,
)


def _match_cond(text: str) -> re.Match | None:
    s = (text or "").strip()
    return _COND_THEN_RE.match(s) or _COND_RE.match(s)


def _cond_terms(cond: str) -> list[str]:
    low = re.sub(r"\b(?:appears?|is\s+visible|present|shown|exists?)\b", " ", cond, flags=re.I)
    words = [w for w in re.findall(r"[a-z0-9_+.-]+", low.lower()) if w not in _FILLER_WORDS]
    out: list[str] = []
    if words:
        out.append(" ".join(words))
        if len(words) > 1:
            out.extend(words)
    return out or [cond.strip()]


_BATCH_SKILL_RE = re.compile(
    r"^(?:add|select|pick|choose|enter|type|write)\s+(?:all\s+|the\s+|up\s+to\s+\d+\s+)?"
    r"(?:skills?|options?|items?|tags?)(?:\s+(?:like|such\s+as|named|:))?\s+(.+)$",
    re.I,
)


def _split_items(raw: str) -> tuple[list[str], bool]:
    txt = (raw or "").strip()
    save = False
    m_save = re.search(r"(?:,|\s+and|\s+then)\s+(?:click\s+)?save\s*$", txt, re.I)
    if m_save:
        save = True
        txt = txt[:m_save.start()].strip()
    parts = [p.strip(" \"'.") for p in re.split(r"\s*,\s*|\s+\band\b\s+", txt) if p.strip(" \"'.")]
    # Ignore trailing generic qualifiers like "select all" if present
    cleaned = [p for p in parts if p.lower() not in ("select", "select all", "all", "matching", "options")]
    return cleaned, save


def _write_select_milestone(idx: int, items: list[str], into: str = "",
                            max_per_item: int = 5, save: bool = False) -> dict:
    return {
        "name": f"write-select-{idx}",
        "do": ("write_and_select", {
            "items": items,
            "into": (into or "").strip(" \"'"),
            "max_per_item": max_per_item,
            "save": save,
        }),
        "until": ("step_ok", f"write-select-{idx}"),
        "timeout_s": max(20, len(items) * 8 + 8),
    }


def _parse_single_clause(clause: str, idx: int, intent: dict,
                         clauses: list[str] | None = None,
                         pending_open_app: str | None = None) -> tuple[list[dict] | None, str | None]:
    """Parse one non-conditional action clause into milestones + updated app hint."""
    cl_low = clause.lower().strip()
    url_m = _URL_CLAUSE_RE.search(clause)
    file_m = _FILE_CLAUSE_RE.search(clause)

    if re.match(r"^(?:open|launch|start)\b", cl_low) and not url_m:
        app_name = next(
            (b for b in ("brave", "chromium", "firefox", "terminal", "text-editor", "file-manager")
             if b in cl_low),
            pending_open_app,
        )
        if app_name:
            next_is_goto = (
                clauses is not None
                and idx + 1 < len(clauses)
                and bool(_URL_CLAUSE_RE.search(clauses[idx + 1]))
            )
            if not next_is_goto:
                return ([{
                    "name": f"open-{app_name}",
                    "do": ("open", app_name),
                    "until": ("window", app_name),
                    "timeout_s": 12,
                }], app_name)
            return ([], app_name)
        return ([], pending_open_app)

    if url_m and any(k in cl_low for k in ("go to", "goto", "visit", "open", "navigate", "browse")):
        target_url = url_m.group(1)
        if not target_url.startswith(("http://", "https://")):
            target_url = "https://" + target_url
        return ([{
            "name": "open-site",
            "do": ("goto", target_url),
            "until": ("url_loaded", target_url),
            "timeout_s": 30,
        }], pending_open_app)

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
        return ([{
            "name": f"upload-{idx}",
            "do": ("upload_smart", fpath, spec),
            "until": ("dialog_gone_or_uploaded", None),
            "timeout_s": 25,
        }], pending_open_app)

    if cl_low.startswith("scroll "):
        direction = "up" if "up" in cl_low else "down"
        return ([{
            "name": f"scroll-{idx}",
            "do": ("scroll", direction),
            "until": ("always", None),
            "timeout_s": 5,
        }], pending_open_app)

    m_key = re.match(r"^(?:press|hit)\s+(?:key\s+)?([\w+]+)$", cl_low)
    if m_key:
        return ([{
            "name": f"key-{idx}",
            "do": ("key", m_key.group(1)),
            "until": ("always", None),
            "timeout_s": 5,
        }], pending_open_app)

    m_type = re.match(
        r"^(?:type|enter|write|fill)\s+[\"']?(.+?)[\"']?(?:\s+(?:into|in)\s+(.+))?$",
        clause.strip(), re.I,
    )
    if m_type:
        txt = m_type.group(1).strip(" \"'")
        fld = (m_type.group(2) or "").strip(" \"'")
        return ([{
            "name": f"type-{idx}",
            "do": ("type", [fld] if fld else [], txt),
            "until": ("always", None),
            "timeout_s": 10,
        }], pending_open_app)

    m_search = re.match(
        r"^(?:search|look\s+up)\s+(?:for\s+)?[\"']?(.+?)[\"']?(?:\s+(?:into|in)\s+(.+))?$",
        clause.strip(), re.I,
    )
    if m_search:
        query = m_search.group(1).strip(" \"'")
        fld = (m_search.group(2) or "").strip(" \"'")
        fields = [fld] if fld else ["search input", "search"]
        return ([
            {
                "name": f"search-{idx}",
                "do": ("type", fields, query),
                "until": ("always", None),
                "timeout_s": 10,
            },
            {
                "name": f"search-enter-{idx}",
                "do": ("key", "Return"),
                "until": ("always", None),
                "timeout_s": 6,
            },
        ], pending_open_app)

    m_batch = _BATCH_SKILL_RE.match(clause.strip())
    if m_batch:
        items, save = _split_items(m_batch.group(1))
        if items:
            return ([_write_select_milestone(idx, items, into="skills", max_per_item=5, save=save)], pending_open_app)

    if re.match(r"^(?:go\s+next|move\s+forward|forward|next|continue|proceed)$", cl_low):
        return ([{
            "name": f"next-{idx}",
            "do": ("click_spec", _parse_click_spec("next")),
            "until": ("step_ok", f"next-{idx}"),
            "timeout_s": 14,
        }], pending_open_app)

    if re.match(r"^(?:apply(?:\s+now)?|submit(?:\s+application)?|save(?:\s+changes)?)$", cl_low):
        spec = _parse_click_spec(cl_low)
        return ([{
            "name": f"cta-{idx}",
            "do": ("click_spec", spec),
            "until": ("step_ok", f"cta-{idx}"),
            "timeout_s": 14,
        }], pending_open_app)

    if re.match(r"^follow(?:\s+the\s+(?:profile|account|creator))?$", cl_low):
        return ([{
            "name": f"follow-{idx}",
            "do": ("click_spec", _parse_click_spec("Follow")),
            "until": ("step_ok", f"follow-{idx}"),
            "timeout_s": 12,
        }], pending_open_app)

    if re.match(r"^(?:read|report|verify|inspect)\b", cl_low):
        return ([{
            "name": f"read-{idx}",
            "do": ("read", clause.strip()),
            "until": ("always", None),
            "timeout_s": 5,
        }], pending_open_app)

    m_click = re.match(
        r"^(?:find|click|press|tap|select|hit|check|dismiss|close)\s+(?:on\s+)?(?:the\s+)?(.+)$",
        clause.strip(), re.I,
    )
    if m_click:
        raw_t = m_click.group(1)
        if cl_low.startswith(("dismiss ", "close ")) and "close" not in raw_t.lower():
            raw_t = f"Close {raw_t}"
        spec = _parse_click_spec(raw_t)
        return ([{
            "name": f"click-{idx}",
            "do": ("click_spec", spec),
            "until": ("step_ok", f"click-{idx}"),
            "timeout_s": 12,
        }], pending_open_app)

    return (None, pending_open_app)


def _is_select_followup(clause: str) -> tuple[bool, int]:
    low = (clause or "").strip().lower()
    if re.match(r"^(?:select|pick|choose|check)(?:\s+(?:it|them|all|matching|options?|results?|first\s+\d+|top\s+\d+|\d+))?(?:\s+(?:options?|results?|matches?|items?))?$", low):
        m_num = re.search(r"\b(\d+)\b", low)
        return True, (int(m_num.group(1)) if m_num else 5)
    return False, 5


def pipeline_for(goal: str, intent: dict) -> dict | None:
    """Parse one compound user goal (with optional if/else branches) into sequential milestones."""
    low_goal = (goal or "").lower()
    is_batch_goal = bool(_BATCH_SKILL_RE.search(goal or "")) or bool(
        re.search(r"\b(?:write|type|search|enter)\b.+\b(?:and|then)\s+(?:select|pick|choose)\b", low_goal)
    )
    if _OPEN_ENDED_RE.search(low_goal) and not any(t in low_goal for t in ("->", ";", "if ")) and not is_batch_goal:
        return None
    clauses = _split_clauses(goal)
    has_spatial = bool(_SPATIAL_RE.search(low_goal) or any(c in low_goal for c in _COLOR_WORDS))
    if len(clauses) < 2 and not has_spatial and not intent.get("file") and not _match_cond(goal) and not is_batch_goal:
        return None

    milestones: list[dict] = []
    pending_open_app: str | None = intent.get("app")
    unmatched = 0
    idx = 0
    while idx < len(clauses):
        clause = clauses[idx]
        m_cond = _match_cond(clause)
        if m_cond:
            cond_raw, then_raw, else_raw = m_cond.group(1), m_cond.group(2), m_cond.group(3)
            then_ms, pending_open_app = _parse_single_clause(then_raw, idx, intent, pending_open_app=pending_open_app)
            else_ms = None
            if else_raw:
                else_ms, pending_open_app = _parse_single_clause(else_raw, idx, intent, pending_open_app=pending_open_app)
            if then_ms:
                milestones.append({
                    "name": f"cond-{idx}",
                    "if": _cond_terms(cond_raw),
                    "do": then_ms[0]["do"],
                    "else": (else_ms[0]["do"] if else_ms else None),
                    "until": ("always", None),
                    "timeout_s": 10,
                })
                idx += 1
                continue
        parsed, pending_open_app = _parse_single_clause(
            clause, idx, intent, clauses=clauses, pending_open_app=pending_open_app
        )
        # Fuse "write/type/search X [into Y]; select [matching/all/top N]" (+ optional trailing "save")
        if parsed and len(parsed) >= 1 and parsed[0]["do"][0] == "type" and idx + 1 < len(clauses):
            is_sel, max_n = _is_select_followup(clauses[idx + 1])
            if is_sel:
                _, flds, raw_txt = parsed[0]["do"]
                items, save_tail = _split_items(raw_txt)
                if items:
                    into = flds[0] if flds else ""
                    if idx + 2 < len(clauses) and clauses[idx + 2].strip().lower() in ("save", "click save"):
                        save_tail = True
                        idx += 1
                    milestones.append(_write_select_milestone(idx, items, into=into, max_per_item=max_n, save=save_tail))
                    idx += 2
                    continue
        if parsed is None:
            unmatched += 1
        else:
            milestones.extend(parsed)
        idx += 1

    if unmatched > 0:
        return None

    if len(milestones) >= 2 or (
        len(milestones) == 1
        and (
            has_spatial
            or milestones[0].get("if")
            or milestones[0]["do"][0] in ("upload_smart", "write_and_select")
        )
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
