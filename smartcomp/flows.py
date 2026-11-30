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
        "do": ("click", ["select from computer", "select from device",
                         "upload from computer", "choose file", "browse"]),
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
        "do": ("click", ["next", "ok", "continue"]),
        "until": ("not_any_label", ["next", "ok", "continue"]),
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
