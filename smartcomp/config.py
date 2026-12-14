"""Process-wide configuration for the SmartComp perception daemon."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "smartcomp"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

# The logical frame the model reasons about. Everything the MCP client sees is
# normalized against this, so a 4K screen and a 1024x768 screen produce the same
# coordinate space.
LOGICAL_W = 960
LOGICAL_H = 540

# Tile grid used for the change detector. 16x9 = 144 tiles of 60x60 px at the
# logical resolution; the plan measured this grid at 12.4 ms including capture.
GRID_COLS = 16
GRID_ROWS = 9

# A tile counts as changed when more than this fraction of its pixels moved.
TILE_CHANGED_PIXEL_FRACTION = 0.012
TILE_PIXEL_DELTA = 18  # per-channel 0-255 difference that counts as a move
FULL_FRAME_FRACTION = 0.5  # enough of the screen changed => treat as a new screen
# Changed regions smaller than this (logical px^2) are not worth OCR: a clock
# tick or a cursor blink would otherwise cost a whole tesseract process.
MIN_REGION_PX = 4000

DETECTOR_MODEL = MODEL_DIR / "gpa_gui_detector.onnx"
# The int8 build of the same weights (21 MB vs 80 MB, 527 ms vs 1.2 s per
# 1080p frame on this 2-core box). Same boxes within 90% at IoU 0.5; the fp32
# file stays as the fallback and for re-exporting.
DETECTOR_MODEL_INT8 = MODEL_DIR / "gpa_gui_detector_int8.onnx"
DETECTOR_INPUT = 640
DETECTOR_CONF = 0.25
DETECTOR_IOU = 0.45
# Two threads is the measured optimum for the int8 model on 2 cores (3 and 4
# oversubscribe and are slower); fp32 wants 2 as well.
DETECTOR_THREADS = int(os.environ.get("SMARTCOMP_DET_THREADS", "2"))
# A loaded session costs ~90 MB plus a transient allocation on its first run.
# Drop it after this long without a detection: text-only work (waits, typing,
# OCR) then never pays for the icon model, and an idle daemon stays small.
DETECTOR_IDLE_S = float(os.environ.get("SMARTCOMP_DETECTOR_IDLE", "12"))


def detector_enabled() -> bool:
    """SMARTCOMP_DETECTOR=0 runs OCR-only: ~120 MB, no icon/button boxes."""
    return os.environ.get("SMARTCOMP_DETECTOR", "1") not in ("0", "false", "no")


def detector_model() -> Path:
    override = os.environ.get("SMARTCOMP_DETECTOR_MODEL")
    if override:
        return Path(override)
    if DETECTOR_MODEL_INT8.exists():
        return DETECTOR_MODEL_INT8
    return DETECTOR_MODEL

OCR_MIN_CONFIDENCE = 55.0

# Failed rows are rescued by re-OCR at 2x on the inverted image. Those strips
# are stacked into one image and read by a single tesseract process: a busy
# screen fails ~25 rows, and one process per row cost 3.8 s for a handful of
# recovered words, versus ~0.6 s for one composite pass. The cap bounds the
# composite (and tesseract's memory) on a pathological screen.
OCR_STRIP_BATCH = int(os.environ.get("SMARTCOMP_OCR_STRIP_BATCH", "16"))
# White separation between stacked strips, in scaled pixels: enough that word
# boxes never span two strips.
OCR_STRIP_GAP = 12

# OCR jobs and the detector run in a small thread pool. Both are C extensions
# that release the GIL (a tesseract subprocess, an ONNX session run), so a
# delta with several changed regions now overlaps its own OCR work instead of
# paying for it one region at a time. Tesseract is pinned to one thread each
# (OMP_THREAD_LIMIT), so workers are the parallelism knob.
WORKERS = max(1, int(os.environ.get("SMARTCOMP_WORKERS", "3")))

# A crop over this many (scaled) pixels skips the whole-image 2x rescue pass
# on perception scans -- it would cost seconds. read_window overrides the
# budget with the strip-based rescue (see ocr.Ocr._strip_rescue).
OCR_ALT_PASS_MAX_PIXELS = 1_500_000
# Crops are taken at native resolution (14px UI glyphs survive there) so the
# tesseract fallback does not need to upscale; the PP-OCR path resizes itself.
OCR_SCALE = 1.0

MCP_HOST = "127.0.0.1"
# 8791 rather than the usual 8765: that port belongs to the user's browserd here.
MCP_PORT = int(os.environ.get("SMARTCOMP_PORT", "8791"))

# The host's lock/blank policy belongs to the user. SmartComp never unlocks
# the screen, never wakes a blanked monitor, never holds a screensaver
# inhibit and never changes the lid policy -- not at startup, not before an
# action, not as a fallback. A locked host display is REPORTED (see
# lock.blocked_reason) and left alone: perception and XTEST input would land
# on the lock screen, and typing there can put a password into the wrong
# field. Work that must continue while the host is locked runs on a session
# display, which has its own X server.
#
# SMARTCOMP_HOST_LOCK_GATE=0 disables the refusal for a daemon attached to a
# display whose lock state is irrelevant. Session daemons are detected by
# SMARTCOMP_SESSION_NAME and never need this flag.
def host_lock_gate_enabled() -> bool:
    return os.environ.get("SMARTCOMP_HOST_LOCK_GATE", "1") not in ("0", "false", "no")


# A locked host display cannot accept XTEST input (the lock owns the grab) and
# its pixels are the lock screen, but work does not have to stop: screen tools
# are re-run on the agent's own display while the lock is up, and the host is
# left exactly as the user left it. This is the "uninterrupted through lock"
# behaviour, implemented without unlocking anything.
#
# The session is created lazily on the first screen call that arrives while
# locked (name "agent", headless Xvfb) and kept afterwards, so a later call
# does not pay the ~10-20 s start cost again. session_close("agent") stops it;
# the next locked call recreates it.
AUTO_SESSION_NAME = "agent"

# How long a screen tool may wait for the agent display to become ready on its
# first locked call. The session daemon loads the detector after the port
# opens, which is the slow part (measured 8-20 s on this 2-core box).
AUTO_SESSION_WAIT = float(os.environ.get("SMARTCOMP_AUTO_SESSION_WAIT", "75"))


def auto_session_enabled() -> bool:
    return os.environ.get("SMARTCOMP_AUTO_SESSION", "1") not in ("0", "false", "no")


# The CLI waits this long for a freshly started daemon to answer tools/list.
START_TIMEOUT = float(os.environ.get("SMARTCOMP_START_TIMEOUT", "90"))


def env_float(name: str, default: float) -> float:
    """Float from the environment, tolerating junk (a typo must not crash)."""
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def smartcomp_on(name: str, default: bool = True) -> bool:
    """A boolean feature switch, off for 0/false/no."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def events_enabled() -> bool:
    """SMARTCOMP_EVENTS=0 turns off the background watcher (battery/CPU)."""
    return smartcomp_on("SMARTCOMP_EVENTS", True)


def gaze_enabled() -> bool:
    """SMARTCOMP_GAZE=0 stops the continuous 15 FPS observer (battery/CPU)."""
    return smartcomp_on("SMARTCOMP_GAZE", True)


# -- the brain ---------------------------------------------------------------
# The model is loaded in-process by llama.cpp (local_llm.py). No Ollama, no
# second daemon, no port: a 135M Q4 GGUF is 101 MB of weights and measured
# 157 MB RSS with use_mmap=False, loading in ~0.4 s. That is what makes a
# per-task model affordable on a 4-thread box.
BRAIN_MODEL_PATH = Path(os.environ.get(
    "SMARTCOMP_BRAIN_MODEL_PATH",
    str(MODEL_DIR / "llm" / "smollm2-135m-instruct-q4_k_m.gguf")))
# SMALL COMPANION MODELS (drop-in, same API): a 360M/0.5B/FunctionGemma GGUF
# can be pointed at here when more RAM is acceptable; 135M is the default
# because it is the only tier that stays under the 200 MB budget with the
# process overhead included.
BRAIN_CTX = env_int("SMARTCOMP_BRAIN_CTX", 2048)
BRAIN_BATCH = env_int("SMARTCOMP_BRAIN_BATCH", 512)
BRAIN_THREADS = env_int("SMARTCOMP_BRAIN_THREADS", 2)
BRAIN_MAX_TOKENS = env_int("SMARTCOMP_BRAIN_MAX_TOKENS", 64)
# Keep loaded across multi-step flows (60s idle drop returns RSS to ~0 MB).
BRAIN_IDLE_S = env_float("SMARTCOMP_BRAIN_IDLE", 60.0)


def trim_heap() -> None:
    """Ask glibc to return freed arena memory to the OS after model/buffer unloads."""
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
def _default_lora() -> str:
    env_val = os.environ.get("SMARTCOMP_BRAIN_LORA", "").strip()
    if env_val:
        return env_val
    lora_root = Path(os.environ.get("SMARTCOMP_STATE_DIR", Path.home() / ".local" / "state" / APP_NAME)) / "lora"
    if lora_root.is_dir():
        ggufs = sorted(lora_root.glob("run-*/adapter.gguf"))
        if ggufs:
            return str(ggufs[-1])
    return ""


# A LoRA adapter trained by training.py is loaded next to the base weights;
# this is how "edited weights" reach the running daemon.
BRAIN_LORA = _default_lora()
# Steps a brain task may take before it stops and reports instead of looping.
BRAIN_MAX_STEPS = env_int("SMARTCOMP_BRAIN_MAX_STEPS", 25)
# Consecutive steps with no observable progress before the brain escalates.
BRAIN_STALL_STEPS = env_int("SMARTCOMP_BRAIN_STALL", 3)


def brain_enabled() -> bool:
    return smartcomp_on("SMARTCOMP_BRAIN", True)


def llm_enabled() -> bool:
    """SMARTCOMP_LLM=0 keeps the reflex brain but never calls the model."""
    return smartcomp_on("SMARTCOMP_LLM", True) and brain_enabled()


_NATIVE_SIZE: tuple[int, int] | None = None


def native_size() -> tuple[int, int]:
    """The physical screen size, cached -- used by cheap AT-SPI walks.

    A perception pass already knows its size; callers that only need to
    convert accessible coordinates (the tree reader, the event watcher) must
    not pay for a full Capturer just to ask how big the screen is.
    """
    global _NATIVE_SIZE
    if _NATIVE_SIZE is None:
        try:
            import mss

            with mss.mss() as sct:
                monitor = sct.monitors[1]
                _NATIVE_SIZE = (int(monitor["width"]), int(monitor["height"]))
        except Exception:
            _NATIVE_SIZE = (LOGICAL_W, LOGICAL_H)
    return _NATIVE_SIZE


def state_dir() -> Path:
    """Directory holding the local token, the SQLite store and logs."""
    base = Path(os.environ.get("SMARTCOMP_STATE_DIR", Path.home() / ".local" / "state" / APP_NAME))
    base.mkdir(parents=True, exist_ok=True)
    return base


def token_path() -> Path:
    return state_dir() / "token"


def read_token() -> str:
    """Local MCP token; created on first use, readable only by the owner."""
    path = token_path()
    if not path.exists():
        import secrets

        path.write_text(secrets.token_urlsafe(32))
        path.chmod(0o600)
    return path.read_text().strip()
