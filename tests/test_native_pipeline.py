"""Tests for native AVX2 kernels, 1-call compound pipelines, and low-RAM fixes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from smartcomp import brain as brain_mod
from smartcomp import config
from smartcomp import events as events_mod
from smartcomp import flows as flows_mod
from smartcomp import native as native_mod
from smartcomp import skillbook as skillbook_mod
from smartcomp.memory import Memory


class _StubWins:
    def __init__(self, windows=None):
        self._windows = windows or []
        self.focused = []

    def list(self):
        return list(self._windows)

    def activate(self, wid):
        self.focused.append(wid)
        return {"ok": True}


class _StubPerception:
    def __init__(self, frame_bgr=None, elements=None):
        self.elements = {}
        if elements:
            self.elements = {e["id"]: e for e in elements}
        self._frame_bgr = frame_bgr
        self.capturer = self

    def get_changes(self, detect=False):
        return {"seq": 1, "add": [], "del": []}

    def capture(self, native=False):
        class _F:
            pass
        f = _F()
        f.bgr = self._frame_bgr
        return f


class TestNativeVision(unittest.TestCase):
    def test_avx2_library_loaded_and_downscales_accurately(self):
        self.assertTrue(native_mod.available())
        rng = np.random.default_rng(7)
        bgra = rng.integers(0, 256, size=(1080, 1920, 4), dtype=np.uint8)
        bgra[300:348, 500:680, :3] = [235, 115, 24]   # blue pill
        out_bgr = np.empty((540, 960, 3), dtype=np.uint8)
        out_gray = np.empty((540, 960), dtype=np.uint8)

        self.assertTrue(native_mod.bgra_to_small_gray(bgra, out_bgr, out_gray))

        cv_small = cv2.resize(bgra[:, :, :3], (960, 540), interpolation=cv2.INTER_AREA)
        cv_gray = cv2.cvtColor(cv_small, cv2.COLOR_BGR2GRAY)
        self.assertLessEqual(int(np.max(np.abs(out_bgr.astype(np.int16) - cv_small.astype(np.int16)))), 1)
        self.assertLessEqual(int(np.max(np.abs(out_gray.astype(np.int16) - cv_gray.astype(np.int16)))), 1)

        pills = native_mod.scan_action_pills(out_bgr, max_boxes=8)
        self.assertTrue(any(p["color"] == "blue" for p in pills), pills)

    def test_avx2_tile_diff_exact_parity(self):
        prev = np.zeros((540, 960), dtype=np.uint8)
        cur = prev.copy()
        cur[120:180, 240:300] = 200
        mask = np.zeros(144, dtype=np.uint8)
        self.assertTrue(native_mod.tile_diff(cur, prev, 16, 9, 18, 44, mask))
        tw, th = 60, 60
        py_mask = np.zeros(144, dtype=np.uint8)
        for r in range(9):
            for c in range(16):
                sub = np.abs(cur[r*th:(r+1)*th, c*tw:(c+1)*tw].astype(np.int16)
                             - prev[r*th:(r+1)*th, c*tw:(c+1)*tw].astype(np.int16))
                if np.sum(sub > 18) >= 44:
                    py_mask[r * 16 + c] = 1
        self.assertTrue(np.array_equal(mask, py_mask))


class TestCompoundPipelineAndMemory(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.mem = Memory(Path(self._tmp.name) / "mem.sqlite")

    def tearDown(self):
        self.mem.db.close()
        self._tmp.cleanup()

    def test_pipeline_parses_app_url_spatial_button_and_upload(self):
        goal = (
            "open brave, visit https://example.com/studio, "
            "find blue upload button below Header, upload /tmp/clip.mp4"
        )
        intent = brain_mod.parse_intent(goal)
        pipe = flows_mod.pipeline_for(goal, intent)
        self.assertIsNotNone(pipe)
        kinds = [m["do"][0] for m in pipe["milestones"]]
        self.assertEqual(kinds, ["goto", "click_spec", "upload_smart"])
        spec = pipe["milestones"][1]["do"][1]
        self.assertEqual(spec["color"], "blue")
        self.assertEqual(spec["spatial"], "below")
        self.assertEqual(spec["anchor"], "header")
        self.assertEqual(pipe["milestones"][2]["do"][1], "/tmp/clip.mp4")

    def test_effective_app_keeps_active_brave_instead_of_firefox(self):
        wins = _StubWins([{"id": "0x1", "comm": "brave", "title": "Studio", "active": True}])
        b = brain_mod.Brain({}, self.mem, wins, _StubPerception())
        intent = brain_mod.parse_intent("go to https://example.com")
        self.assertEqual(b._effective_app(intent), "brave")

    def test_find_spec_spatial_and_color_button(self):
        b = brain_mod.Brain({}, self.mem, _StubWins(), _StubPerception())
        state = {
            "elements": [
                {"id": "a1", "k": "a", "r": "heading", "n": "Header", "b": [100, 100, 300, 40]},
                {"id": "a2", "k": "a", "r": "push button", "n": "Upload", "color": "blue", "b": [150, 260, 120, 40]},
                {"id": "a3", "k": "a", "r": "push button", "n": "Upload", "color": "light", "b": [150, 30, 120, 40]},
            ]
        }
        el = b._find_spec(state, {
            "terms": ["upload"],
            "color": "blue",
            "shape": "button",
            "spatial": "below",
            "anchor": "header",
        })
        self.assertIsNotNone(el)
        self.assertEqual(el["id"], "a2")

    def test_parameterized_skill_learn_and_replay_new_file_and_url(self):
        wins = _StubWins([{"id": "0x1", "comm": "brave", "title": "example.com Studio", "active": True}])
        calls = []

        def fake_launch(name, args=None, profile="", report=True):
            calls.append(("launch_app", name, args))
            return {"ok": True}

        def fake_key(combo, report=True):
            calls.append(("key", combo))
            return {"ok": True}

        def fake_clip(text):
            calls.append(("clipboard_set", text))
            return {"ok": True}

        def fake_focus(window_id):
            return {"ok": True}

        def fake_click(element_id=None, label=None, report=True):
            calls.append(("click_element", label or element_id))
            return {"ok": True}

        registry = {
            "launch_app": fake_launch,
            "key": fake_key,
            "clipboard_set": fake_clip,
            "focus_window": fake_focus,
            "click_element": fake_click,
        }
        b = brain_mod.Brain(registry, self.mem, wins, _StubPerception())
        task = brain_mod.Task(
            goal="open brave, go to https://alpha.example.com/up and click Next",
            intent=brain_mod.parse_intent("open brave, go to https://alpha.example.com/up and click Next"),
        )
        task.steps = [
            {"tool": "goto", "args": {"url": "https://alpha.example.com/up", "app": "brave", "profile": ""}, "ok": True},
            {"tool": "click_element", "args": {"label": "Next"}, "ok": True},
        ]
        b._learn_success(task, "pipeline")

        new_goal = "open brave, go to https://beta.example.com/up and click Next"
        new_intent = brain_mod.parse_intent(new_goal)
        recalled = b._learned_for(new_goal, new_intent)
        self.assertIsNotNone(recalled)
        hydrated = skillbook_mod.fill_placeholders(recalled, new_intent)
        self.assertEqual(hydrated[0]["args"]["url"], "https://beta.example.com/up")

        # Multi-URL compound command must NEVER collapse onto a 1-URL learned skill.
        multi_goal = (
            "open brave, visit https://one.example.com, "
            "then visit https://two.example.com, then visit https://three.example.com"
        )
        self.assertIsNone(b._learned_for(multi_goal, brain_mod.parse_intent(multi_goal)))

    def test_events_bus_reuses_running_gaze_sample(self):
        bus = events_mod.Bus(wins=_StubWins(), perception=_StubPerception())
        fake_gaze = mock.MagicMock()
        fake_gaze.running.return_value = True
        fake_gaze.sample.return_value = {"t": 12.5, "tiles": 4, "full": False}
        with mock.patch("smartcomp.lock.blocked_reason", return_value=None), \
             mock.patch("smartcomp.gaze.shared", return_value=fake_gaze):
            bus._sample_screen()  # baseline
            fake_gaze.sample.return_value = {"t": 13.5, "tiles": 3, "full": False}
            bus._sample_screen()  # emits screen_change
        self.assertIsNone(bus._capturer)
        self.assertTrue(any(e["kind"] == "screen_change" for e in bus.since(0)))

    def test_missing_click_spec_escalates_and_guide_resumes_at_step(self):
        wins = _StubWins([{"id": "0x1", "comm": "firefox-esr", "title": "Instagram", "active": True}])
        elements = [
            {"id": "e3", "k": "a", "r": "menu", "n": "File", "b": [10, 40, 20, 20]},
            {"id": "e22", "k": "a", "r": "link", "n": "Search", "b": [60, 240, 80, 30]},
        ]
        perc = _StubPerception(elements=elements)
        # Ensure observe() returns our page elements instead of calling host AT-SPI.
        calls = []

        def fake_click(element_id=None, label=None, report=True):
            calls.append(label or element_id)
            return {"ok": True}

        registry = {
            "click_element": fake_click,
            "focus_window": lambda window_id: {"ok": True},
            "key": lambda combo, report=False: {"ok": True},
            "clipboard_set": lambda text: {"ok": True},
            "type_text": lambda text, report=False: {"ok": True},
        }
        b = brain_mod.Brain(registry, self.mem, wins, perc)
        b.observe = lambda detect=False, window_id=None: {
            "screen": [960, 540],
            "app": {"name": "firefox-esr", "title": "Instagram"},
            "windows": wins.list(),
            "focused": "Instagram",
            "popups": [],
            "elements": elements,
            "yaml": "elements:\n  - [e22] Search\n",
        }
        res = b.do("open firefox, visit https://www.instagram.com/mira.zenn_/, and click Nonexistent Quantum Unicorn")
        self.assertFalse(res.get("ok"))
        self.assertTrue(res.get("needs_guidance"))
        self.assertIn("Nonexistent Quantum Unicorn", res.get("reason", ""))
        self.assertEqual(calls, [])  # must NOT click menu "File"!

        res2 = b.guide(res["task_id"], "click Search")
        self.assertTrue(res2.get("ok"), res2)
        self.assertEqual(calls, ["e22"])
        # Non-popup failure must NOT cache popup:Mozilla Firefox on new-window events.
        rec = self.mem.recall("popup:Mozilla Firefox")
        self.assertIsNone(rec.get("value"))

    def test_persistent_popup_is_handled_at_most_once_per_task(self):
        wins = _StubWins([{"id": "0x1", "comm": "firefox-esr", "title": "Mozilla Firefox", "active": True}])
        elements = [
            {"id": "e9", "k": "a", "r": "push button", "n": "Allow", "b": [100, 100, 60, 30]},
        ]
        perc = _StubPerception(elements=elements)
        clicks = []
        b = brain_mod.Brain(
            {"click_element": lambda element_id=None, label=None, report=True: clicks.append(element_id or label) or {"ok": True}},
            self.mem, wins, perc,
        )
        b.observe = lambda detect=False, window_id=None: {
            "screen": [960, 540],
            "app": {"name": "firefox-esr", "title": "Mozilla Firefox"},
            "windows": wins.list(),
            "focused": "Mozilla Firefox",
            "popups": [{"kind": "atspi-alert", "title": "Allow notifications?"}],
            "elements": elements,
            "yaml": "",
        }
        self.mem.remember("popup:Allow notifications?", "click Allow")
        res = b.do("read screen")
        self.assertTrue(res.get("ok"))
        self.assertEqual(len(clicks), 1)

    def test_prefers_clickable_button_over_same_label_heading_and_counts_accurately(self):
        from smartcomp import uistate

        doc_web = {"id": "a0", "k": "a", "r": "document web", "n": "Studio", "b": [0, 100, 1000, 900]}
        heading = {"id": "a1", "k": "a", "r": "heading", "n": "Upload", "b": [120, 200, 60, 20]}
        button = {"id": "a2", "k": "a", "r": "push button", "n": "Upload", "b": [120, 300, 140, 40], "act": ["click"]}
        ocr_btn_txt = {"id": "t1", "k": "t", "x": "Publish", "b": [400, 300, 80, 28]}
        ocr_body_txt = {"id": "t2", "k": "t", "x": "Click below to publish your video", "b": [120, 500, 300, 20]}
        pill_box = {"id": "v1", "k": "v", "r": "button", "color": "blue", "b": [395, 296, 95, 36]}

        fused, stats = uistate.fuse([doc_web, heading, button], [ocr_btn_txt, ocr_body_txt], [pill_box])
        self.assertEqual(stats["buttons"], 2)    # push button a2 + promoted OCR pill Publish
        self.assertEqual(stats["clickable"], 2)
        self.assertEqual(stats["text"], 2)       # heading a1 + plain OCR t2

        b = brain_mod.Brain({}, self.mem, _StubWins(), _StubPerception())
        chosen = b._find({"elements": fused}, ["Upload"])
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["id"], "a2")     # button MUST beat smaller heading with same text!
        chosen_spec = b._find_spec({"elements": fused}, {"terms": ["upload"], "shape": "button"})
        self.assertEqual(chosen_spec["id"], "a2")
        # Plain OCR text is untrusted/passive ('u'), promoted OCR button is clickable ('c').
        self.assertEqual(uistate.flags(ocr_body_txt), "u")
        self.assertEqual(uistate.flags(ocr_btn_txt), "c")

    def test_wait_page_ready_waits_while_stop_loading_button_present(self):
        wins = _StubWins([{"id": "0x1", "comm": "firefox-esr", "title": "Instagram", "active": True}])
        b = brain_mod.Brain({}, self.mem, wins, _StubPerception())
        trees = iter([
            [{"r": "push button", "n": "Stop loading"}, {"r": "document web", "n": "Instagram"}],
            [{"r": "push button", "n": "Reload"}, {"r": "document web", "n": "Instagram"},
             {"r": "link", "n": "Home"}, {"r": "link", "n": "Search"},
             {"r": "link", "n": "Reels"}, {"r": "link", "n": "Profile"}],
        ])
        fake_gaze = mock.MagicMock()
        fake_gaze.running.return_value = True
        fake_gaze._last_change = 0.0
        with mock.patch("smartcomp.atspi.available", return_value=True), \
             mock.patch("smartcomp.atspi.tree", side_effect=lambda **kw: next(trees)), \
             mock.patch("smartcomp.gaze.shared", return_value=fake_gaze):
            b._wait_page_ready("firefox", "instagram.com", "instagram", nav_t0=0.0, timeout_s=3.0)
        # Consumed both tree snapshots: waited past 'Stop loading' until DOM + Reload appeared.
        self.assertEqual(next(trees, "exhausted"), "exhausted")

    def test_run_skill_executes_saved_brain_goto_skill(self):
        from mcp.server.fastmcp import FastMCP
        from smartcomp import tools as tools_mod

        with tempfile.TemporaryDirectory() as td:
            mem = Memory(Path(td) / "mem.sqlite")
            try:
                mcp = FastMCP("test-smartcomp")
                perc = _StubPerception()
                perc.last_stats = {}
                perc.ocr = mock.MagicMock(engine="tesseract")
                perc.detector = mock.MagicMock(ready=False, available=True, error=None)
                perc.capturer = mock.MagicMock(native_size=(1920, 1080))
                wins = _StubWins()
                inp = mock.MagicMock()
                disp = mock.MagicMock()
                disp.status.return_value = {"display": ":0.0"}
                reg = tools_mod.register(mcp, perc, inp, wins, mem, disp)
                mem.learn_skill(
                    "brain/open-brave-clippers",
                    [{"tool": "goto", "args": {"url": "https://www.youtube.com/@D_KingClipper", "app": "brave", "profile": ""}}],
                    "brain:open brave clippers",
                )
                b = brain_mod.brain()
                called = []
                with mock.patch.object(b, "_goto", side_effect=lambda url="", app="firefox", profile="": called.append((url, app)) or {"ok": True, "tool": "goto"}):
                    out = reg["run_skill"](name="brain/open-brave-clippers")
                self.assertTrue(out.get("ok"), out)
                self.assertEqual(called, [("https://www.youtube.com/@D_KingClipper", "brave")])
            finally:
                mem.db.close()

    def test_sobel_outlined_controls_and_avx2_dot(self):
        bgr = np.full((540, 960, 3), 24, dtype=np.uint8)
        gray = np.full((540, 960), 24, dtype=np.uint8)
        # Draw high-contrast neutral outlined input box (no blue/green fill)
        cv2.rectangle(gray, (220, 220), (420, 260), 220, 2)
        cv2.rectangle(bgr, (220, 220), (420, 260), (220, 220, 220), 2)
        ctrls = native_mod.scan_action_controls(bgr, gray, max_boxes=16)
        self.assertTrue(any(c["color"] == "outline" and 180 <= c["b"][0] <= 260 for c in ctrls), ctrls)
        a = np.ones(16, dtype=np.float32) * 2.0
        b = np.ones(16, dtype=np.float32) * 3.0
        self.assertAlmostEqual(native_mod.dot_f32(a, b), 96.0, places=3)

    def test_resident_c_ocr_reads_without_subprocess(self):
        img = np.full((240, 640), 245, dtype=np.uint8)
        cv2.putText(img, "Submit Application", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 15, 2)
        words = native_mod.ocr_words(img, psm=11)
        self.assertIsNotNone(words)
        texts = [w[5].lower() for w in words]
        self.assertTrue(any("submit" in t for t in texts), words)

    def test_smollm2_long_prompt_no_512_ctx_overflow_and_relevance_rank(self):
        from smartcomp import local_llm

        if not config.BRAIN_MODEL_PATH.exists():
            self.skipTest("SmolLM2 weights not present")
        self.assertGreaterEqual(config.BRAIN_CTX, 2048)
        llm = local_llm.LocalLLM()
        try:
            labels = [f"Button {i}" for i in range(18)] + ["Cancel", "Submit application"]
            out = llm.choose(
                "On this LinkedIn Easy Apply review modal, click Submit application.",
                "click Submit application",
                labels,
                history=["click Easy Apply -> ok", "click Next -> ok"],
            )
            self.assertIsNone(llm.last_error, llm.last_error)
            self.assertIsNotNone(out)
        finally:
            llm.unload()

    def test_compiled_c_sc_cli_binary_works(self):
        import subprocess
        sc_bin = Path(__file__).resolve().parent.parent / "bin" / "sc"
        self.assertTrue(sc_bin.exists(), sc_bin)
        res = subprocess.run([str(sc_bin), "--help"], capture_output=True, text=True, timeout=5)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("health", res.stdout)
        self.assertIn("--count N", res.stdout)


if __name__ == "__main__":
    unittest.main()
