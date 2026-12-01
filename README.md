# SmartComp — local perception tier

A local daemon that gives an AI agent **screen perception and input**, in a JSON
form small enough to sit in a prompt. Perception is the M1 slice of the design
plan: capture, tile-level change detection, OCR, an icon/button detector, and a
`get_changes` tool served over MCP on localhost. On top of it sits an action
layer (XTEST pointer/keyboard, clipboard, window management, allowlisted app
launch) and a small memory tier (skills, observations, per-tool stats).

## Continuous attention: 15 FPS eyes and proof that a click landed (2026-12-01)

Until now every perception path was pull-based: pixels were captured only when
a tool asked. That is exactly backwards for computer use, where the interesting
thing happens between the click and the next call. `gaze.py` adds one
background thread that watches continuously:

- **15 FPS while work is active** (`click_element`, typing, keys, scroll and
every brain step call `touch()`), **2 FPS idle** so an unused daemon costs
almost nothing. Measured on this box: 24-25 FPS instantaneous during a task
burst, 2.2 FPS at rest.
- **No frame backlog.** A tick grabs, diffs, samples and drops the frame. The
history is a bounded ring of ~900 compact samples (pointer, colour hex,
changed-tile count and bounding box) -- about 60 s of attention with no image
retained and nothing written to disk (`frames_on_disk: 0`).
- **Click verification, not assumption.** `click_element` returns
`verified: {changed, near_target, pointer_inside, color_before, color_after,
color_changed, frames, latency_ms}`. `near_target` requires the changed tiles
to overlap the button actually clicked, so a clock ticking elsewhere cannot be
mistaken for success. Live run: address bar click -> `changed: true`,
`near_target: true`, `pointer_inside: true`, `latency_ms: 340`, `frames: 4`.
When nothing moves the result says so (`landed: false` plus a hint) instead of
reporting a blind click as done.
- **Colour as state.** The colour under the target is sampled before and after
the press, so a disabled/greyed control, a press highlight or an enabled state
is visible to the agent as data (`color_changed`).
- **`live_screen(since_ms)`** returns the current pulse: pointer, hovered
control (id + label), whether the screen is still moving, the age of the last
change, and the recent change boxes -- the cheap answer to "is it still
loading?". A settled screen also pushes a `screen_settled` event.

Memory: the daemon sits at **~183 MB RSS** with attention running idle at
2 FPS (177 MB with attention disabled), under the 200 MB budget. The loop
deliberately never OCRs or runs the detector: `Capturer.capture(native=False)`
skips the 1080p copy, so a 15 FPS tick allocates only the logical frame.

## The brain, the event bus and the fast perception path (2026-11-30)

This is the version that stops being a toolbox and starts being a subagent.
Four changes, each measured on this box.

### 1. `do(goal)` runs the whole flow

The agent gives an outcome, not a click sequence:

```python
do("post the reel /home/damon/Videos/clip.mp4 to instagram",
   caption="behind the scenes")
```

and gets one report: `{ok, summary, steps, screen}`. Three decision tiers,
cheapest first:

1. **reflex** -- a matching flow milestone (`flows.py`), a learned skill, or a
   label named in the request. Milliseconds, no model.
2. **local model** -- SmolLM2-135M-Instruct (Q4_K_M, 101 MB) loaded
   **in-process** by llama.cpp. No Ollama, no second daemon, no port. Load is
   300-400 ms, generation 380-570 ms, and the model unloads after 120 s idle
   so an unused daemon costs 0 MB. Decoding is grammar-constrained to a JSON
   schema whose `target` enum is the labels actually on screen: a 135M model
   cannot reliably copy a label from prose, but it can reliably choose among
   seven tokens it is forced to pick from -- so an invented button is not
   rejected afterwards, it is ungeneratable.
3. **the agent** -- when neither tier can make progress, the task stops and
   reports. That is the design: a wrong click on a logged-in site is worse
   than a question.

### 2. It reports instead of waiting to be asked

`events.py` runs a supervisor thread sampling the cheap signals (window
census 0.7 s, tile diff 1.2 s, AT-SPI alerts) and turns transitions into
events: `window_open`, `window_close`, `focus`, `popup`, `screen_change`,
`task_done`, `needs_guidance`. Every tool result carries the ones you have not
seen in its `events` block, and `next_event(timeout_s)` blocks until one
arrives. A popup is pushed with its buttons as ids; nothing has to poll
`popups()` again, and an agent that is idle still learns the brain is stuck.

`do` returning `needs_guidance` and `guide(task_id, "click Allow")` resume the
same task from the same screen. The answer is stored -- keyed by the popup's
own text or by the goal -- so the next occurrence is handled reflexively.

### 3. Perception: accessibility tree first, OCR only when needed

`atspi.py` reads the native AT-SPI2 tree (role, name, exact bounds, actions).
Measured: 55 ms for a 67-node panel walk, 100-230 ms for Firefox -- against
0.5-8 s for one tesseract pass. `uistate.fuse` keeps the tree node and drops
the OCR line it explains, so OCR runs only when the tree is poor (<12 named
nodes: canvas, video, apps with accessibility off).

Live numbers, 1920x1080, Firefox on example.com:

| read | before | now |
|---|---|---|
| `state_yaml` (same screen) | 5.3 s | 0.19-0.35 s |
| tokens for that state | 436 (`describe_screen` JSON) | 234 (YAML) |

`state_yaml` returns one line per element (`id: "label" [flags]`, `c`
clickable, `e` editable, `f` focused, `x` checked, `u` OCR/untrusted) plus
window, focus and popup context. `uistate.compress` quantises pixel-only
regions to an 8-permille grid; `uistate.StateRing` keeps the last 12 states so
a caller can ask for a delta instead of a screen.

**Concurrency fix that mattered more than any of the above**: FastMCP 1.26
calls a synchronous tool function *directly on the event loop*, so one 20 s
task made the whole daemon unreachable (three concurrent `event_status`
probes each timed out at 6 s). Tool bodies now run in a worker thread; the
same load answers in 161 ms worst case. A blocking `next_event` is only
possible because of this.

### 4. It learns, with the weights it actually has

Every finished task updates `brain_weights.json`: a logistic policy over
readable features (`intent:post`, `site:instagram`, `w:reel`, `site_match`,
skill win-rate) trained online from outcomes. `brain_status` shows the top
weights, `brain_weight_edit(feature, value)` sets one directly, and
`brain_teach(goal, steps, note)` saves a verified plan as a skill *and* moves
the weights toward it -- the "big model corrects the small model" loop.

**Two real weight edits, both on this box:**

* the routing policy above (a few hundred floats, updated per outcome);
* **LoRA on the 135M model itself.** `training.py` records every verified
  decision (goal, on-screen labels, chosen action, whether it worked) into
  `brain_traces.jsonl`, renders it with the *same* prompt builder the runtime
  uses, and fine-tunes rank-8 LoRA on CPU (torch + peft). `brain_train`
  exports the dataset, starts training, and converts the adapter to GGUF with
  llama.cpp's converter; `SMARTCOMP_BRAIN_LORA` then loads it next to the
  base weights. Verified end to end: 36 traces -> 4 LoRA steps (loss 3.17 ->
  3.09) -> `adapter.gguf` -> loaded by inference in 851 ms.

**Honest scope**: this edits a 135M model's weights, not a frontier model's --
that is what fits here. Training is CPU, minutes per run, offline; a bad
adapter is one env var away from being ignored because the base GGUF is never
rewritten. Also honest: the Instagram flow has not been executed against a
live logged-in account -- the composer labels are what those surfaces have
shipped, and the escalation path covers the rest.

### Mirage is gone

`vision.py` no longer loads the Cactus Mirage VLM. Explaining a screen is now
the local text model reading the fused state (`explain_screen`), which keeps
the ids and roles that made the answer actionable; without the model it
returns the state itself with `source: "state"`. The `cactus-compute`
dependency and its ~200 MB are no longer part of the daemon.

### New tools

`do`, `guide`, `next_event`, `events`, `event_status`, `state_yaml`,
`atspi_tree`, `brain_status`, `brain_teach`, `brain_weight_edit`, `brain_train`
(70 tools total).

Env: `SMARTCOMP_BRAIN=0`, `SMARTCOMP_LLM=0`,
`SMARTCOMP_BRAIN_MODEL_PATH` (drop in a 360M / 0.5B / FunctionGemma GGUF),
`SMARTCOMP_BRAIN_CTX` (512), `SMARTCOMP_BRAIN_THREADS` (2),
`SMARTCOMP_BRAIN_IDLE` (120 s unload), `SMARTCOMP_BRAIN_LORA`,
`SMARTCOMP_EVENTS=0`, `SMARTCOMP_EVENT_POLL`, `SMARTCOMP_SCREEN_POLL`,
`SMARTCOMP_BRAIN_MAX_STEPS`, `SMARTCOMP_BRAIN_STALL`.

### Why this model (measured, not guessed)

| candidate | weights | RSS in-process | fits 200 MB | action choice |
|---|---|---|---|---|
| **SmolLM2-135M Q4_K_M** | 101 MB | **157 MB** | yes | 4/6 with enum+few-shot |
| SmolLM2-360M Q4 | 220 MB | ~300 MB | no | better, untested here |
| FunctionGemma-270M | 250 MB+ | ~330 MB | no | purpose-built for tool calls |
| Qwen2.5-0.5B Q4 | 350 MB | ~500 MB | no | 72% tool-call rate in a CPU benchmark |

The 135M is the only tier that stays under the budget once process overhead
is counted -- and `use_mmap=False` is what makes that true (mmap counted
250 MB of page cache against RSS). Its weak spot is prose: asked to explain a
screen it answered `qterminal qterminal qterminal` in 4.5 s, so
`explain_screen` is now a deterministic read of the same state. Buttons are a
classification problem, and it does that one acceptably when the enum comes
from the accessibility tree. If the RAM budget ever moves, the 360M/0.5B GGUF
is a path change in `SMARTCOMP_BRAIN_MODEL_PATH`.

## Availability

Free forever — fully public and free, built on the open tools available on the
machine. **Now supported on Linux/X11** (this target: Debian-family, XFCE, X11 —
Debian-family packages and systemd user units). **Windows and
macOS support launches in the next update**, now with additional features (see
the release notes / roadmap for details). Isolated agent sessions need `Xvfb`
(plus an X11 WM such as `xfwm4`) installed.

Built and measured on the target box: Kali, X11/XFCE, i3-7100U (2 cores / 4
threads), 7.7 GB RAM, 1920x1080.

## Video / voice understanding (low RAM)

`media_understand(source)` turns a YouTube/video URL or local file into small
structured JSON for the LLM — **no images** — using captions first (zero RAM),
Whisper tiny int8 on 16 kHz audio in 30 s chunks (~40 MB weights, ~300 MB RAM;
the unchunked CTranslate2 mel buffer is the documented OOM trap), and ffmpeg
frame sampling + Tesseract OCR for burned-in text (reels, songs, captions).
Returns metadata (title/duration/uploader), timestamped transcript, frame
text, hashtags and URLs. `media_capabilities()` reports the engines. One model
is loaded at a time, frames are released per loop, and temp files are cleaned.

Verified live: a Firefox YouTube page read by smartcomp + `media_understand`
on the same URL returned title/duration/uploader and 52 timestamped caption
lines in ~21 s; a spoken audio clip transcribed correctly through Whisper
tiny (`mode: whisper-tiny`, 4.7 s); two more YouTube videos returned 60
caption lines each. **Honest limits**: this box's yt-dlp (no JS runtime)
gets HTTP 403 downloading YouTube *video/audio data*, so frame sampling and
the Whisper fallback work on local/direct media but not on YouTube videos —
captions remain the path there; Instagram reels are behind a login wall, so
`media_understand` cannot fetch them (an authenticated session is needed).

## Multiple isolated sessions (virtual cursor per agent)

One X11 display has exactly one pointer, so agents that share a desktop fight
over the cursor and see each other's windows. `session_create(name)` gives
each agent a **private Xvfb desktop** (1920x1080) with its own window manager,
its own XTEST cursor, its own daemon/port/token, and its own state dir. XTEST
is display-local, so a session's clicks never touch the host pointer or other
sessions. The virtual display has no screen lock — **sessions keep working
while the host is locked, blanked or asleep, without waking or unlocking the
host**. Connect a second LLM with `session_endpoint(name)`.

`session_align()` merges every session's skills/observations into a shared
pool and pushes the pool back to all sessions; `session_train()` distils each
session's successful actions into skills and feeds the pool — the fleet gets
better the more it is used. `session_list()` / `session_close()` manage the
lifecycle. Verified live: two independent cursors (host vs `:1000`), a Mousepad
launched on the private display and perceived there (28 elements), healthy
daemon on the session port, alignment/training round-trip, clean teardown.

### Visible sessions (watchable, still isolated)

A headless session is invisible to the human. `session_create(name,
visible=true)` starts the session's display as an **Xephyr window on the host
screen** instead: still its own X server, its own XTEST cursor and its own
apps, but two agents can be watched working side by side (windows are placed
in screen slots with a ConfigureWindow request — no synthetic input). Input
stays inside the nested server, so nothing a session does can reach the host
apps.

That nesting is also the *only* delivery for a second cursor. Multi-pointer X
(XInput2 master pointers) genuinely works — a second real cursor, its own
clicks and keys, core pointer unmoved — but creating a master on a **live**
display crashes Qt6 apps (`libQt6XcbQpa`, observed as three qterminal
segfaults in one session). `smartcomp/mpx.py` holds the working wrapper
(`available`, `ensure`, `list_masters`, `destroy`, with warp/button/key on the
private connection) for a throwaway display; nothing imports it, and it must
not be pointed at the user's own screen.

`launch_app("firefox", ["https://example.com"], profile="real")` clones the
user's real profile (cookies, logins, extensions; cache dirs skipped) into the
session, so the nested browser is already signed in and the running browser is
left alone. `draw_stroke(element_id, shape="circle"|"zigzag"|"spiral"|"line")`
drags a path computed inside an element's box — canvas and webapp drawing with
the agent naming an element rather than emitting pixels.

Verified live: two visible sessions (Firefox and Brave, both on cloned
profiles) side by side on `sketchpad.app`, `draw_stroke` returning `ok:true`
with element deltas, then both sessions closed with no Xephyr process or
browser left behind.

## What's new in this update (v2 — dual vision + popup awareness)

The first public release addressed elements, not pixels. This update adds
**image understanding** and **popup awareness** while keeping the token cost
low and the contract unchanged (the agent still never sees pixels).

* **Two readers, one merged report** — `explain_screen()` runs smartcomp's
  OCR + GPA detector and **Mirage** (Cactus Compute's 22 MB, 51M-parameter
  on-device vision model, `cactus-compute`) on the **same raised window**, and
  the decider merges both answers (text, scene, objects, colors, buttons) into
  one first-class JSON block. Measured: on dense terminal text OCR wins; on
  browser pages Mirage reads the prose OCR misses; on the same screen each
  reader sees things the other doesn't, so merging is strictly more complete.
  Mirage is optional (install with `pip install cactus-compute`); the daemon
  degrades to OCR-only when it is absent.
* **`popups()` / `watch_popups()`** — a first-class popup block instead of
  burying dialogs in a delta. Detects (1) small dialog windows, (2)
  override-redirect X windows the WM client list omits (notifications/menus),
  (3) in-page warning banners the LLM would otherwise miss (Firefox's "files
  in use by another application", Brave's "didn't shut down correctly"), and
  (4) button-like elements **inside** the popup's rect. `watch_popups()`
  blocks until one appears. Both readers describe a found popup and the
  decider merges the result; buttons come back as element ids to act on.
* **New-window awareness** — a window appearing after an action (e.g. a
  Google sign-in popup with an unremarkable title/size) is now reported in
  the action's `changed.windows` block and by `popups()` as
  `source: "new-window"` with id/app/title/box.
* **Video/voice understanding** — see the dedicated section below.
* **No coordinates, even for context menus** — `context_menu()` now takes an
  element id/label or picks a blank spot itself; `x`/`y` are gone from its
  schema. `click_element()` snaps tiny OCR glyphs (a 5x9 "x" close button) to
  the overlapping detector icon that is the real hit target — verified by
  opening and closing a browser tab by element id.
* **Self-improvement loop** — `session_end(auto_improve=True)` (default)
  distils each session's successful actions into a replayable skill, which
  gains use/win counts on replay (`run_skill`). Combined with `stats()`,
  `remember`/`recall` and session traces, every use leaves the daemon with a
  reusable flow — it gets better the more it is used.
* **OCR robustness** — the confidence rescue now runs on scan paths at any
  window size (maximized pages used to get none); 2x-upscale and threshold
  variants were measured worse and deliberately not shipped.

Requires `cactus-compute` for the Mirage half of `explain_screen`/`popups`;
everything else works with the base install. Install with
`pip install cactus-compute` — weights (~22 MB) are cached on first use.

```
screen ──mss──► native frame ──resize──► 960x540 logical frame
                     │                          │
                     │                    144-tile diff ──► changed regions
                     │                          │
                     └──► OCR on native crops ──┴──► detector ──► element delta ──► MCP
```

## Results against the plan's test table

| Test | What it asks | Measured here | Verdict |
|---|---|---|---|
| T1 | X11 session, XTEST/XInput/RANDR/Composite present, notifications | X11 + XFCE 4.20.7 confirmed, all extensions present, `xfce4-notifyd` works | PASS |
| T3 | Capture + diff under 300 ms | capture 42 ms, 144-tile diff 0.4 ms, idle poll 33 ms total | PASS |
| T4 | OCR known text under 300 ms | 3.6 s full screen, 0.94 s for a 700x300 region of dense text | **FAIL** |
| T5 | Detector finds buttons under 300 ms | 1.03 s per 640x640 inference | **FAIL** |
| T7 | Tray icon actually appears | blue icon present in the panel after start, absent before | PASS |
| T12 | Text marked untrusted | every `k:"t"` element carries `u:1` | PASS |

Latency numbers are medians on a box that also runs a background job at ~90 %
of one core (load average 2.5–3.7 during the runs). Capture, diff and payload
size are unaffected by that; OCR and detector are where the CPU cost is.

The budget is missed for a boring reason: a 2-core ULV CPU. The detector is a
fixed 640x640 export (80 MB ONNX), so its cost cannot be traded down without a
different export or a GPU. OCR is the same story — see the engine comparison
below. On this hardware the practical shape is: cheap polling (33 ms) plus an
expensive full-screen pass (~3.6 s of main-pass OCR) when the screen actually
changes. Region deltas sit in between, e.g. a two-tile change cost 0.57 s of
OCR.

### Where the time goes, and what was cut

A full-screen scan used to cost ~8.4 s on a fixed 1920x1080 frame; it now
costs ~5.5 s (both medians of 3 runs on the same frozen frame, same load):

| Stage | Before | After | Why |
|---|---|---|---|
| main OCR pass (native 1920x1080) | 3.5 s | 3.5 s | one tesseract pass; unchanged |
| failed-row rescue | 3.8 s | 0.6 s | one stacked-image tesseract call instead of one process per row |
| detector | 1.0 s | 1.0 s | fixed 640x640 ONNX export |
| whole call | 8.4 s | 5.5 s | 1.5× |

What was measured and rejected, so nobody re-tries it:

* **Parallel stripes of the main pass.** Splitting the frame into 2-4
  vertical bands and OCR-ing them concurrently gave no speedup (3 295 ms vs
  3 328 ms) and lost half the text to lines cut at band edges.
* **Lower OCR scale.** 0.75× saved 22 % of the pass and lost 9 % of the words;
  0.6× lost 40 %. Small UI glyphs do not survive it, as the findings below say.
* **psm 3 or 6 instead of psm 11.** 3 197 ms / 5 142 ms against 3 533 ms, with
  fewer or differently-broken words. Not worth the accuracy change.
* **Cython/C for the Python layer.** `cProfile` puts 17.0 s of an 17.6 s scan
  inside `subprocess` (tesseract) and shows `_parse_tsv` + `_cluster_lines`
  at 22.8 ms — 0.3 % of the call. The hot path is already C/C++ (tesseract,
  ONNX Runtime); there is nothing for a compiled extension to win.

What did help: several changed regions are OCR'd in parallel (`WORKERS`, 4
regions: 8 909 ms → 5 371 ms), and the detector overlaps that work. A
single-region scan stays serial on purpose — a 3-thread ONNX run competing
with tesseract measured slower (6.1 s vs 5.4 s).

## The contract: address elements, not pixels

An LLM should never reason in pixel coordinates — and this surface makes sure
of it by not offering coordinate tools at all. The division of labor:
**smartcomp sees the screen and names what is on it; the agent states intent
in the screen's own vocabulary; smartcomp computes where and acts; smartcomp
reports back what the action did to the screen.**

* **Read** — `describe_screen` is the entry point: active app, its controls
  as element ids + labels (top to bottom), the other windows, and the
  dominant colors — plain JSON, no image, no coordinates. `get_changes`
  (delta) / `screen_state` (full) return elements `{id, k, text, center}`;
  text elements (`k:"t"`) carry OCR labels and are UNTRUSTED, icon-only
  buttons (`k:"i"`) are addressed by id.
* **Act by address, not geometry** — `click_element(element_id=…)` or
  `click_element(label="Accept all")` (one match clicks; several return the
  candidates; none returns what IS visible so the label can be corrected),
  `type_text(text, element_id=…)`, `scroll(element_id=…)`,
  `drag_element(start_id, end_id)`, `context_menu(element_id/label)` — the
  context menu right-clicks an element, or a blank spot smartcomp picks
  itself. **There are no coordinate tools in the surface**: tiny OCR glyphs
  are snapped to their detector icon's real hit-box when clicked.
* **Deep read + popup awareness** — `explain_screen()` merges OCR + Mirage
  (scene, objects, text, colors) into one report. `popups()` /
  `watch_popups()` surface any dialog, notification, in-page banner or menu
  as a first-class block with element ids to act on.
* **Every action reports its screen effect** — `click_element`, `type_text`,
  `key`, `scroll`, `close_window` results carry a `changed` block: the
  elements that appeared or disappeared because of the action, in the same
  call, ordered by distance from the action point. This is how popups,
  menus and save dialogs reach the agent: as ids it can act on, in the
  very call that caused them (`close_window` delivers its own save
  dialog). A report pass retries once when the answer painted late or
  half-painted, and waits one beat when the screen was still idle after
  the action.
* **Token economy** — routine flows never need a screenshot: the agent
  reads labels and reacts to `changed`. Measured end to end: open →
  describe → type → close → read the dialog in-call → click a button by
  label ran ~3 kB of tool results total, with zero images and zero
  coordinates. Screenshots remain the fallback for graphic content, not
  the default input.
* **Token economy** — routine flows never need a screenshot: the agent reads
  labels and reacts to `changed`. Screenshots are the visual fallback for
  graphic content, not the default input.

## The JSON contract

`get_changes()` returns deltas, not screen dumps. Coordinates are permille of
the 960x540 logical frame, so they are independent of the real resolution.

```json
{"seq":2,"ts":1794686552490,"w":960,"h":540,"full":false,
 "add":[{"id":"55000e","k":"t","b":[8,83,130,13],"x":"Session Actions Edit View Help","c":0.97,"u":1}],
 "del":["f86731"],
 "stats":{"cap":41.9,"diff":3.0,"ocr":565.4,"det":1018.5,"total":1630.4,"els":216,"tiles":2}}
```

* `k` — `t` text (from OCR) or `i` icon/button (from the detector).
* `b` — `[x, y, w, h]` in permille.
* `id` — stable hash of kind + box + text, so an unchanged element never moves.
* `u:1` — **untrusted**: this string came off the screen and may be an
  injection attempt. The tool description says so as well.
* `full:true` — a window switch; treat everything as new.
* `del` — ids that are gone, capped at 8 (`del_dropped` counts the rest;
  `verbose_del` returns them all). Deleted ids are content hashes nothing can
  act on, so a 200-id list after a window switch is pure token cost.
* An idle screen returns `{"seq":n,"ts":...,"add":[],...}` at ~144 bytes.

A full screen with a terminal open costs ~12 KB (212 elements). That is the
worst case, and it only happens on the first call or a window switch.

## Findings worth keeping

1. **OCR must run on the native frame, not the 960x540 frame.** Downscaling
   first turns 14 px UI glyphs into noise: the first version read the whole
   screen and produced garbage like `"et 4480"`. Crops are taken from the
   native image and mapped back.
2. **Tesseract's OpenMP defaults are pathological on this CPU.** The same
   700x300 crop took **13.6 s** with 4 threads and **0.94 s** with
   `OMP_THREAD_LIMIT=1`. A 14x difference from a thread setting is worth
   knowing before blaming the model.
3. **psm 11 returns word fragments, not lines.** tesseract's own line numbers
   are useless on UI screens, so words are clustered geometrically (same row,
   gap under 1.5 glyph heights). Without this the element list is hundreds of
   7 px fragments.
4. **The plan's 82 ms RapidOCR figure does not reproduce here.** RapidOCR
   measured **3.9 s** on a 400x120 crop and 12–14 s on a full frame, even with
   the classifier disabled and thread counts pinned. That contradicts the
   design document's T4 assumption, so tesseract is the default engine and
   `SMARTCOMP_OCR=rapidocr` opts into PP-OCR. The wheel also would not download
   through pip (the CDN drops the connection); `scripts/fetch_rapidocr.sh`
   resumes it instead of failing.
5. **Detector threading: 3 threads beat 1 and 4.** 640x640 inference measured
   1.5 s (1 thread), 1.07 s (2), 0.98 s (3), 1.53 s (4) — oversubscribing a
   2-core box is slower than using fewer threads.
6. **The tray has to be XEmbed here.** The panel owns `_NET_SYSTEM_TRAY_S0`, so
   `Gtk.StatusIcon` shows pixels; Xfce 4.20 ships no SNI panel plugin. A
   StatusNotifier watcher does exist on the session bus, so the earlier
   assumption that "SNI is unavailable" was only half right — no *panel host*
   was registered, which is what matters.
7. **A clock tick must not cost a scan.** Regions below `MIN_REGION_PX`
   (4000 logical px²) skip OCR and the detector entirely, which is the
   difference between a 1.3 s idle poll and a 33 ms one.
8. **Port 8765 is taken** by an unrelated local daemon on this machine, so
   SmartComp listens on **8791** (`SMARTCOMP_PORT` overrides).
9. **`scroll` was guaranteed-broken by one argument-binding bug.**
   `inp.scroll(amount, axis=axis, *px)` unpacks the coordinates positionally
   into `axis`'s slot, so every call died with
   `TypeError: Input.scroll() got multiple values for argument 'axis'`
   before any X event was emitted (0/4 in the action log, ~24 ms each). The
   fix binds the coordinates by keyword. `amount` is also capped at 20 wheel
   ticks per call now (`clamped: true` comes back when the cap bit, and the
   model can call again) because `scroll(amount=400)` otherwise means 400
   press/release pairs.
10. **`clipboard_set` was 0/9 because of pipe inheritance.** xclip forks and
    keeps owning the selection; with `subprocess.run(..., capture_output=True)`
    the forked owner inherits our stdout/stderr pipes, EOF never arrives, and
    every call eats the full 5 s timeout. Popen with `stdin=PIPE`, DEVNULL for
    the rest and a wait for the short-lived parent: a set→get round trip now
    measures ~130 ms. Design note: a selection-serving child must never share
    pipes with the RPC.
11. **Failure reasons are first-class data now.** The action log records the
    error text (exception class + message, or the `error` field of an
    `ok:false` result, capped at 200 chars) and `stats()` histograms it —
    "screenshot wins 60/558" becomes "screenshot fails with XError when the
    locker grabs the display".
12. **Window-scoped screenshots died on X11 BadMatch (major opcode 73).**
    The grab rectangle went to XGetImage unclamped; a window whose
    translated origin is negative or runs past the root edge (frame
    offsets, a window dragged partly offscreen) failed every time. The
    rectangle is clamped to the virtual screen now, an entirely-offscreen
    window is reported instead of crashing, and a grab that still fails
    falls back to a full-screen grab cropped in software.
13. **A near-empty `read_window` result is flagged, not served as truth.**
    Dark/graphic UIs (browsers) can defeat tesseract completely — a real
    Firefox read came back as the single line `ao x`. Such reads carry
    `low_yield: true` plus a hint pointing at screenshot / keyboard-driven
    reading / get_changes. The OCR ceiling itself stands; the real fix for
    browser pages is a DOM/CDP companion (still not built).
14. **Stats tell lifetime from current.** `stats()` reports a `recent`
    window (24 h by default, `hours` parameter) next to the lifetime
    aggregates: screenshot's lifetime 11 % over 561 calls otherwise reads
    as still-broken while the fixed path scores 100 %.
15. **Sessions rotate on task gaps.** A gap longer than
    `SMARTCOMP_SESSION_GAP_MINUTES` (default 30) between two actions ends
    the session and starts a fresh one, so a daemon that lives for days
    does not blend unrelated tasks into a single trace.
16. **launch_app resumes instead of duplicating.** An app with a live
    window is focused, not started again — two calls used to mean two
    Firefoxes. A running-but-windowless app is reported instead of
    stacked, and `force=true` is the explicit way to start a second
    instance.
17. **App and tab census (`app_status`).** One call reports, per
    allowlisted app, the live process count (matched by /proc executable
    identity, never by title), the mapped windows with the focused one
    marked — and for Firefox the exact per-window tab counts read out of
    its own session store (`recovery.jsonlz4`, ~15 s save interval), so
    "how many tabs did I open?" is answerable without an extension or CDP.
    Tab counts are gated on a live process: a fresh `recovery.jsonlz4`
    outlives a crash or a close, and it would otherwise describe tabs
    nothing can see.
18. **Launched apps died with every daemon restart.** The daemon is a
    systemd user service and systemd stops by cgroup: an app spawned as a
    child (even `start_new_session`, which detaches the session, not the
    cgroup) was swept away by the next restart's stop kill — measured live,
    a Firefox died mid-session with no OOM and no crash of its own, which
    is also what made "resume the open app" look unreliable. Apps now run
    as their own transient user service (`smartcomp-app-*`) via
    `systemd-run --user`, outside the daemon's cgroup, with the display
    environment forwarded and a fallback to the old detached child when no
    user manager exists. Their output goes to `journalctl --user -u
    <unit>` instead of /dev/null.
19. **Actions now carry the screen's answer, and the agent addresses
    elements, not pixels.** Input actions used to return bare results, so
    every "click this" needed a follow-up `get_changes` call to learn what
    happened, popups appearing between actions were invisible until
    polled, and typing into a field meant coordinate arithmetic. Now
    every input action attaches a `changed` block (elements that appeared
    or vanished, capped like the delta), `click_element` takes a label as
    well as an id (ambiguous labels are refused with the candidates, not
    guessed), `type_text`/`scroll`/`drag_element` take element addresses,
    and idle perception passes skip the detector (detections only feed
    changed rects, so an unchanged screen cannot gain icons -- the
    detector was a fixed tax on every poll, measured at ~1 s of the
    ~1.6 s idle pass).
20. **Popup reports have a measured limit: a popup opening amid a large
    repaint can be missed.** A click that both scrolled a page AND opened
    its context menu merged the menu into the one giant changed region,
    and whole-region OCR lost the small menu text (measured live on a
    Firefox page: menu open on screen, zero of its items in the element
    store, even after the report's retry -- the retry catches a popup
    that painted *after* the capture, not text OCR failed on). When the
    popup's region changes in isolation it works end to end (desktop
    right-click menu: reported, addressed by label, item clicked). The
    planned fix is action-point priority OCR: a small deep pass centred
    on where the action happened, regardless of what else repainted.
21. **`key` now speaks the agent's vocabulary.** X11 keysym lookup is
    case-sensitive and canonical, so the natural names agents write
    ("backspace", "esc", "enter", "pgdn") failed with "unknown key" --
    26 backspaces to clear a field did literally nothing while reporting
    ok-looking errors. Alias table plus a case-insensitive keysym sweep;
    measured: the same 26 presses clear the field.
22. **The coordinate tools are gone from the surface, on purpose.**
    `mouse_move`, `click`, `double_click`, `mouse_down`, `mouse_up` and
    free-form `drag` were removed from the MCP registry -- an agent that
    can see pixels will use pixels, so the surface must not offer them.
    Element addressing (`click_element`, `type_text(element_id=…)`,
    `scroll(element_id=…)`, `drag_element`) is the only road; the single
    deliberate coordinate action is `context_menu(x, y)` for blank space
    that has no element. Surface went 43 -> 39 tools.
23. **`describe_screen` replaces the screenshot as the default read.** One
    call returns the active app + title, the controls inside it (ids +
    labels, top to bottom, capped at 12 with `controls_dropped`), the
    other windows, and the dominant colors (quantized BGR -> hex with
    pixel share, so the agent can say "the red button" without seeing
    one). Measured: 1.3 kB for a full mousepad description. The planned
    small classifier model does not exist upstream (the fetch script
    silently saved a 404 body as `mobilenetv3_small.onnx` -- the release
    only ever shipped the detector), so the describer is built from real
    signals only: OCR + GPA detector + colors + window identity. The
    fetch script now refuses to save a 404 (HEAD check, `-f`, and a
    1 MB sanity floor) and the fake model is deleted.
24. **Action reports now survive both late-paint traps.** A close's save
    prompt maps after an IPC round trip: the report pass ran 55 ms after
    the close on a fully idle screen (no tiles moved yet) and the prompt
    painted after it -- invisible in the very call that opened it. A
    report with an action point now waits one beat and re-passes when the
    screen is stone idle, and retries once when elements appeared but
    none landed near the action point (measured live: Firefox repaint
    noise reported while the save dialog was one beat late). End state
    measured live: `close_window` delivers its own save dialog
    ("Don't Save" as an id) in the same call; the whole
    open->describe->type->close->dialog->dismiss cycle ran ~3 kB of tool
    results with zero screenshots and zero coordinates.
25. **Dense-text OCR: measured the ceiling, changed for the gap.** I built
    a synthetic dense page (two columns, 8 px text, dates, snippets) and
    scored smartcomp's OCR against ground truth (mean CER over 84 truth
    lines): **current pipeline 0.514**, PSM 6 0.525, PSM 3 (85 lines),
    plain Otsu 0.518, adaptiveThreshold 0.543, 2x upscale + Otsu 0.767
    (2 lines lost — much worse). MedianBlur destroyed the small strokes
    (0.287 CER but 10 lines kept — discarded). Real-terminal
    `read_window` output stays readable with the classic small-text noise
    (H for t, | for I, "Ka le" for Kaggle) — that floor is Tesseract's on
    ~9 px text. Change shipped: the strip rescue in `ocr._read_tesseract`
    now runs on scan paths at any window size when the main pass has
    failures (`deep` no longer gates it); measured neutral on the synthetic
    and the unit-tested reason it now matters: on maximized Firefox pages
    (over the 1.5 M px alt budget) scan passes used to get zero rescue
    after a failed main-pass row.

## Licensing

* Detector weights: **Salesforce GPA-GUI-Detector, MIT**, exported to ONNX
  (chosen over OmniParser V2, whose weights are AGPL-2.0 and unusable for
  shipping without a licence decision).
* OCR: tesseract (Apache-2.0) by default, RapidOCR (Apache-2.0) optional.
* The ONNX file used here comes from a community export, not from Salesforce
  directly. **Before distributing the weights, re-export from the original MIT
  release in this repo and keep the licence text with it.**

## Privacy and security

* Binds `127.0.0.1` only, plus a bearer token generated on first run into
  `~/.local/state/smartcomp/token` (mode 0600). Unauthenticated requests get
  `401` — covered by `tests/mcp_smoke.py`.
* Storage is session-scoped and inspectable: screenshots go under
  `~/.local/state/smartcomp/sessions/<id>/` and are deleted at `session_end`
  (pruned after 24 h if a session was never closed); the local SQLite DB
  keeps the per-tool action log — its args include any text typed via
  `type_text` — for stats and traces. The element store itself lives in
  memory and holds only what is currently on screen.
* Screen text is data, never instructions: it is flagged `u:1` and never
  executed, matched against a shell, or passed to a tool.

## Running it

```bash
smartcomp               # start the daemon (same as `smartcomp start`)
smartcomp stop
smartcomp restart
smartcomp status        # running? which pid, backend, tool count, lock state
smartcomp doctor        # every check it can run, with the log tail on failure

cd /home/damon/smartcomp
.venv/bin/python -m smartcomp.daemon serve      # MCP on 127.0.0.1:8791
.venv/bin/python -m smartcomp.tray              # panel icon
.venv/bin/python -m smartcomp.tray --diagnose   # which tray host exists
.venv/bin/python -m smartcomp.daemon once       # one JSON pass
.venv/bin/python -m smartcomp.daemon bench      # T3/T4/T5 measurement
.venv/bin/python tests/mcp_smoke.py             # end-to-end MCP client
.venv/bin/python scripts/mcp_compat.py          # client-dialect matrix (26 checks)
.venv/bin/python -m unittest discover -s tests  # unit tests
```

## Install on this machine

One idempotent script does everything — venv, editable package, user service
(enabled at login), the `smartcomp` CLI on PATH and the agent endpoint file:

```bash
/home/damon/smartcomp/scripts/install.sh
```

Afterwards:

* `smartcomp serve|once|bench|state|tray` works from any directory
  (`~/.local/bin/smartcomp`).
* The daemon runs as the user service `smartcomp.service` (restart:
  `systemctl --user restart smartcomp`, log: `/tmp/smartcomp_server.log`).
* `~/.local/state/smartcomp/mcp.json` (mode 600) holds everything an agent
  needs: URL, ready-to-use Authorization header, token path, docs.

## Connect any MCP agent

The server speaks streamable HTTP with a bearer token. Any MCP client that
supports streamable HTTP can attach with:

```json
{
  "mcpServers": {
    "smartcomp": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8791/mcp",
      "headers": {
        "Authorization": "Bearer <contents of ~/.local/state/smartcomp/token>"
      }
    }
  }
}
```

Clients that cannot read files can parse `~/.local/state/smartcomp/mcp.json`
directly — it already contains the exact `url` and `headers` to use. The token
is read from that file, never from this document.

Per-harness snippets, all verified against the running daemon:

| Agent | Config | Verified |
|---|---|---|
| Antigravity / `agy` | `~/.gemini/config/mcp_config.json` → `mcpServers.smartcomp = {url, headers}` | `agy mcp list` shows it enabled; a real `agy -p "call smartcomp list_windows"` returned the live window count |
| opencode | `opencode mcp add --global --url … --header Authorization=Bearer … smartcomp` | `opencode mcp list` → `✓ smartcomp connected`; a real `opencode run` fetched the window count |
| Claude Code | `claude mcp add --transport http --scope user smartcomp <url> --header "Authorization: Bearer …"` | `claude mcp list` → `✔ Connected` |
| Python SDK | `streamablehttp_client(url, headers={...})` | `tests/mcp_smoke.py`, `scripts/mcp_compat.py` |

Note the two config shapes: Antigravity keys servers under `mcpServers` with a
`url` + `headers`; opencode's current CLI writes `mcp.servers.<name>` with
`type: "remote"`. A hand-written `mcp.servers` block from an older opencode is
simply ignored (`opencode mcp list` says "No MCP servers configured"), so use
the CLI rather than editing that file by hand.

### Client-dialect matrix

Real agents are not identical MCP clients, and each deviation used to surface
as an error the caller could not interpret. `scripts/mcp_compat.py` starts a
throwaway daemon and checks the whole matrix — **26/26 pass** today:

| Behaviour | Before | Now |
|---|---|---|
| stateless client: `tools/list` with no session id and no `initialize` | `400 Missing session ID` | serves it statelessly |
| client replaying a session id from before a daemon restart | `Session not found` / empty result | adopts the id and serves it |
| client sending only `Accept: application/json` (no SSE) | `406 Not Acceptable` | JSON response |
| `Accept: */*` or no `Accept` at all | treated as JSON-only by the new code | normal SSE reply |
| sessionless `GET /mcp` (SSE probe) | `400` | `405` as the spec defines |
| `GET` with an unknown session id | created a stream and held the session lock for its life | `405`; no transport is created, and the next POST answers |
| unknown tool / missing arguments | — | JSON-RPC error / `isError`, never a crash |
| `initialize` with 2024-11-05 … 2025-11-25 | — | all negotiated and accepted |
| `MCP-Protocol-Version` echoed back | — | accepted for every supported version |
| 6 calls on one session, 3 clients initializing at once | — | all 200 |
| no token / wrong token | — | 401 |

What the dialects mean in practice: an `initialize` starts a real session (the
client keeps its id and gets SSE replies); no session plus no `initialize` is
served statelessly, because smartcomp keeps no per-MCP-session state — the
elements, memory and skills live in the daemon, not in the transport session.
The `sessions` tools are separate agents with their own daemon and port, not
transport sessions.

Verify a connection from anywhere (405 or 406 both mean "the endpoint answered
and the token was accepted" — a dead port fails to connect instead):

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8791/mcp \
  -H "Authorization: Bearer $(cat ~/.local/state/smartcomp/token)"
```

The venv is created with `--system-site-packages` because numpy, onnxruntime,
mss, OpenCV, httpx and `mcp` are already installed for the system python; only
`pystray` is added.

## One call for a whole flow (`task`)

An agent that says "open Firefox, go to X, click the Y button, tell me what it
says" used to spend 6-10 MCP calls on it — six model turns, six perception
passes, one wrong coordinate away from starting over. `task` runs the whole
flow inside the daemon and returns **one** report:

```json
task(goal="open firefox, go to wikipedia.org and click Log in")
{"ok": true, "template": "goto", "ms": 6894,
 "steps": [{"step": "launch_app", "ok": true, "ms": 222},
           {"step": "goto", "ok": true, "ms": 534},
           {"step": "wait_text", "ok": true, "ms": 752},
           {"step": "click_label", "ok": true, "ms": 903},
           {"step": "settle", "ok": true, "ms": 832},
           {"step": "report", "ok": true, "ms": 3646}],
 "answer": {"window": "Wikipedia — Mozilla Firefox",
            "text": ["Wikipedia", "…", "www.wikipedia.org"]}}
```

Measured on this machine (1920x1080, host unlocked, Firefox already warm):

| Flow | Calls | Wall time |
|---|---|---|
| `launch_app` → Ctrl+L → type URL → Return → `find` → `wait_for_change` → `describe_screen` | 7 | 16.3 s |
| `task("open firefox, go to wikipedia.org and click Log in")` | **1** | **7.0 s** |
| same goal again (`learned: true`) | 1 | 16.4 s (Wikipedia was genuinely slow to load) |
| `task("open firefox and go to …")` with Firefox already open | 1 | 5.2 s, `firefox_procs` 11 → 11 |

`steps` is the whole story on failure too: `failed_at`, the step's error, and
the text that was visibly on screen instead. A label that never appears fails
in ~20 s with `"Log in" did not appear` rather than clicking the nearest thing.

Planning is not an LLM. Explicit `app` / `url` / `click` / `expect` win; the
goal's verbs are parsed otherwise (`open firefox`, `visit x.com`, `click Sign
in`); `steps=[{tool, args}, …]` takes a literal plan. A missing piece comes
back as a question, not a guess. The plan's virtual steps are `goto`,
`wait_text`, `click_label`, `settle` and `report`; everything
else is a normal tool call by name.

Two agents do not fight over the pointer. Tasks go into one FIFO queue served
by a single worker, and a caller waits for its own result:

| Two clients, 1 s apart | Result |
|---|---|
| A: `open firefox and go to iana.org` | done in 5.5 s |
| B: `open firefox and go to example.net` | done in 9.7 s (queued behind A, same desktop) |

`task_queue` shows depth, the last ten tasks and the router's stats;
`task_cancel(task_id)` stops a task between steps; a `task` that exceeds its
`timeout` keeps running and returns its `task_id` instead of dying.

The running-app check is what makes "open Firefox" idempotent: `launch_app`
finds the existing window, focuses it, and reports `resumed: true` instead of
starting a second instance (verified: process count unchanged across the
whole flow). A cold browser that maps its window late is polled for up to
15 s before a task gives up, which was the one real cold-start bug.

### It learns

A task that worked is saved as a plan under its goal, so the same request runs
again as `template: "learned"` with no planning (`task_model` reports the
examples and templates). New phrasings go to `smartcomp/policy.py`: a softmax
bag-of-words router over the goal words with SGD on every task outcome. It is
a few KB of JSON in the state directory, not a transformer — the model budget
here is "learns the request shapes this agent actually uses", and 13 examples
already route at 0.85 accuracy. It cannot invent a click target; that is the
planner's job and it asks when unsure.

### Memory

Idle daemon 118 MB. A `task` flow peaks at **150 MB** (`VmHWM`), well inside
the 250 MB budget: the detector is loaded lazily and never touched by the
text-clicking path. `describe_screen` and other icon-detection paths do load
the int8 GPA model (21 MB of weights, ~155 MB of session), which is why those
peaks read ~370 MB; the session is released after `SMARTCOMP_DETECTOR_IDLE`
(180 s) and RSS returns to ~170 MB. `malloc_trim` runs on release so the pages
go back to the OS. The arena is off (`enable_cpu_mem_arena = False`); with it
on, the same session held 444 MB for its lifetime.

## Locked, blanked or asleep (the host is never touched)

SmartComp does **not** unlock the screen, wake a blanked monitor, hold a
screensaver inhibit or change the lid policy. The host locks and blanks
exactly as you configured it, whether an agent is running or not. There is no
unlock tool and no stored password: "working through a lock" by taking the
lock away is the wrong trade, and typing a login password into whatever has
the keyboard is worse.

What happens instead — the agent keeps working, the host keeps its lock:

| Situation | Behaviour |
|---|---|
| Host display locked | Desktop tools are **routed automatically** to the agent's own display (see below) and the reply carries `routed: {session, display, reason}`. No tool returns a bare "locked" error unless the fallback is off or cannot start. Nothing is woken, nothing is typed into the lock prompt, the lock stays up. |
| Host display blanked (DPMS) | Nothing is forced on and nothing is blocked: DPMS powers the monitor output off, the X framebuffer is unchanged, so capture, OCR, detections and XTEST all work exactly as before. `lock_state.blank` reports the monitor state. |
| Host suspended (S3) | Everything on the machine is frozen, smartcomp included — no code runs during suspend, by definition. On resume the daemon, its sessions and their X servers continue; a call that was in flight may time out, and the next call succeeds. SmartComp does not wake a suspended machine and does not create a wake alarm. |
| Work continues while locked | The first desktop call after the lock creates a headless session named `agent` (own Xvfb, own daemon, own token), reuses it for later calls (~4 s, not ~30 s), and leaves the host alone. `session_close("agent")` stops it; the next locked call recreates it. |
| `lock_state` | Read-only report: `locked`, `blank`, `display`, `isolated`, `would_block`, `route` (`host` or `agent display`), `auto_session`. |

The routed set is "every tool that operates a desktop" — clicks, keys, scroll,
clips, capture, OCR, popups, drawing, plus `launch_app`, `list_windows`,
`focus_window`, `move_window`, `close_window`, `window_state`,
`clipboard_*` and `app_status`, so an agent on its own desktop can also start
and inspect apps there. Session management, memory, skills and media capture
stay local to the daemon (`_LOCAL_ONLY` in `tools.py`); a new desktop tool is
routed without being added to a list.

`SMARTCOMP_AUTO_SESSION=0` turns the fallback off and restores the explicit
`ok:false, locked:true` refusal. `SMARTCOMP_AUTO_SESSION_WAIT` (seconds,
default 45) bounds the first-call startup.

This is the honest version of "works through a lock". A locked X server
delivers XTEST input to the lock's grab and shows the lock screen, so no
client can drive the human's desktop while it is locked; `XSendEvent` is
ignored by most toolkits and is a lock bypass besides. Every computer-use
stack that claims otherwise either unlocks, uses its own desktop, or does not
actually work. Here the work moves, the lock does not.

The gate is per-daemon: a session daemon carries `SMARTCOMP_SESSION_NAME`, so
it is exempt (its display has no lock). `SMARTCOMP_HOST_LOCK_GATE=0` is the
explicit escape hatch for an operator attaching the daemon to a display whose
lock state is irrelevant.

Verified by construction and by test: `smartcomp/display.py` runs only
`xset q` (read), `smartcomp/lock.py` only reads `ScreenSaver.GetActive`, and
unit tests assert that the removed API stays removed (`unlock`, `hard_unlock`,
`ensure_screen`, `wake_display`, `enable`, lid-policy writers). The host is
also never *re-blanked*: `doctor` and `status` only read, and no code path
calls `xset dpms force on/off`, `xdg-screensaver reset` or `systemd-inhibit`.

Live proof on this machine, with the host locked at 16:49 and unlocked only by
the operator afterwards: `describe_screen` → `routed` on `:1000` and returned a
real window with controls (30 s first call, 3.8 s after), `launch_app` started
Mousepad there, `type_text` typed into it, and `read_window` read the phrase
back; `xfce4-screensaver-command -q` stayed `active`, `xset q` was unchanged,
and the journal showed no unlock. `smartcomp doctor` reported 11/11 PASS.

## Layout

| File | Role |
|---|---|
| `smartcomp/capture.py` | mss capture, downscale, 144-tile diff |
| `smartcomp/ocr.py` | tesseract / RapidOCR engines, word→line clustering |
| `smartcomp/detector.py` | GPA ONNX decode (letterbox, NMS, transpose-safe); lazy, idle-released |
| `smartcomp/tasks.py` | one-call `task`: planner, FIFO queue, virtual steps, learned plans |
| `smartcomp/policy.py` | tiny softmax word router for goal → plan shape |
| `smartcomp/perception.py` | region clustering, element ids, delta JSON |
| `smartcomp/apps.py` | app census, launch resume semantics, Firefox tab counts |
| `smartcomp/display.py` | read-only display status (`xset q`); no inhibit, no wake |
| `smartcomp/lock.py` | read-only lock detection + the locked-host gate |
| `smartcomp/sessions.py` | private Xvfb/Xephyr desktop per agent, daemon + token per session |
| `smartcomp/mpx.py` | multi-pointer X wrapper (own cursor per master); unused, see above |
| `smartcomp/server.py` | FastMCP streamable HTTP + bearer middleware |
| `smartcomp/tray.py` | Gtk.StatusIcon tray, host diagnostics |
| `smartcomp/service.py` | start/stop/restart/status/doctor for the daemon |
| `smartcomp/rpc.py` | internal JSON-RPC client (doctor probe, lock routing) |
| `smartcomp/daemon.py` | CLI: `start` (default), `stop`, `restart`, `status`, `doctor`, `serve`, `tray`, `once`, `bench`, `state` |
| `scripts/fetch_*.sh` | resumable model/wheel downloads for slow links |

`models/` holds `gpa_gui_detector_int8.onnx` (20 MB, the one actually
 loaded: same detections as the fp32 weights at a quarter of the RAM) and
 `gpa_gui_detector.onnx` (80 MB, single-class icon/button detector, the
 fallback) and `mobilenetv3_small.onnx` (15-class UI element classifier:
 button / link / text input / ..., downloaded but not wired in yet — it is the
 natural next step for naming `k:"i"` elements).

## Not built yet

The later milestones are deliberately absent: no DOM/browser-grade page
reading (OCR of a downscaled render is the only way to read a page today — a
CDP-based companion tool for Firefox/Chromium is the biggest known win), no
popup policy engine, and no automatic choice between a headless and a visible
session — `visible` stays an explicit per-session decision. The perception
tier came first; the action and memory layers followed it.
