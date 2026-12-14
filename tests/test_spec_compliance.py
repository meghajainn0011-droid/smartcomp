"""Regression tests for SmartComp Spec Compliance & Autonomy fixes."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from smartcomp import apps, brain, config, events, gaze, input as input_mod, uistate


class TestSpecCompliance(unittest.TestCase):
    def test_launch_env_propagates_a11y_and_atspi(self):
        env = input_mod._launch_env(":1000")
        self.assertEqual(env.get("GNOME_ACCESSIBILITY"), "1")
        self.assertEqual(env.get("QT_ACCESSIBILITY"), "1")
        self.assertEqual(env.get("ACCESSIBILITY_ENABLED"), "1")
        self.assertEqual(env.get("GTK_MODULES"), "gail:atk-bridge")
        self.assertEqual(env.get("NO_AT_BRIDGE"), "0")

    def test_isolated_dbus_proxy_includes_atspi_talk_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_state = os.environ.get("SMARTCOMP_STATE_DIR")
            os.environ["SMARTCOMP_STATE_DIR"] = tmp
            sock = Path(tmp) / "dbus-proxy.sock"
            launched = []

            class _Proc:
                pid = 99999

                def poll(self):
                    return None

            def fake_popen(cmd, **kw):
                launched.append(cmd)
                sock.write_text("sock")
                return _Proc()

            try:
                with mock.patch("shutil.which", return_value="/usr/bin/xdg-dbus-proxy"), \
                     mock.patch("subprocess.Popen", side_effect=fake_popen):
                    addr = input_mod._isolated_dbus_addr("unix:path=/run/user/1000/bus")
                self.assertEqual(addr, f"unix:path={sock}")
                self.assertTrue(launched)
                self.assertIn("--talk=org.a11y.Bus", launched[0])
                self.assertIn("--talk=org.a11y.atspi.Registry", launched[0])
            finally:
                if old_state is None:
                    os.environ.pop("SMARTCOMP_STATE_DIR", None)
                else:
                    os.environ["SMARTCOMP_STATE_DIR"] = old_state

    def test_ensure_firefox_a11y_clears_force_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            prefs = pdir / "prefs.js"
            prefs.write_text('user_pref("accessibility.force_disabled", 1);\n')
            apps._ensure_firefox_a11y(pdir)
            self.assertIn('accessibility.force_disabled", 0', prefs.read_text())

    def test_to_yaml_prioritizes_interactive_controls_over_passive_ocr(self):
        passive = [
            {"id": f"t{i}", "k": "t", "x": f"Paragraph line {i}", "b": [10, 10 + i * 5, 200, 10]}
            for i in range(60)
        ]
        btn = {"id": "b1", "k": "a", "r": "button", "n": "Submit Application",
               "b": [500, 480, 100, 30], "act": ["click"], "st": ["enabled", "clickable"]}
        state = {"screen": [960, 540], "elements": passive + [btn]}
        yaml_text = uistate.to_yaml(state, max_elements=12)
        self.assertIn("Submit Application", yaml_text)

    def test_login_blocker_detected_early_and_escalates(self):
        state = {
            "screen": [960, 540],
            "app": {"name": "firefox", "title": "Sign in - Example"},
            "elements": [
                {"id": "e1", "k": "a", "r": "button", "n": "Next", "b": [400, 300, 80, 30]},
            ],
            "windows": [],
            "popups": [],
        }
        uistate.enrich_with_frame(state)
        self.assertEqual(state["blocker"], "login_required")

    def test_simple_decision_x_domain_does_not_false_match_firefox_title(self):
        from smartcomp import memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            wins = mock.Mock()
            wins.list.return_value = [{"id": "w1", "active": True, "comm": "firefox",
                                       "class": "firefox", "title": "Mozilla Firefox",
                                       "x": 0, "y": 0, "w": 960, "h": 540}]
            b = brain.Brain({}, mem, wins, None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            dec = b._simple_decision(
                "open x.com",
                {"verb": None, "url": "https://x.com", "app": "firefox"},
                {"elements": [{"id": "t1", "k": "t", "x": "Firefox"}], "focused": "Mozilla Firefox"},
            )
            self.assertEqual(dec["action"], "goto")

    def test_events_and_gaze_skip_capture_when_host_locked(self):
        bus = events.Bus()
        cap = mock.Mock()
        bus._capturer = cap
        with mock.patch("smartcomp.lock.blocked_reason", return_value={"locked": True}):
            bus._sample_screen()
        cap.capture.assert_not_called()

    def test_atspi_probe_avoids_fatal_init_when_socket_missing(self):
        from smartcomp import atspi

        with mock.patch.dict(os.environ, {"AT_SPI_BUS_ADDRESS": "unix:path=/nonexistent/atspi/bus"}):
            self.assertFalse(atspi._probe_atspi_bus())

    def test_adjacent_unlabelled_icons_get_distinct_ids(self):
        from smartcomp import elements as el_mod

        reg = el_mod.ElementRegistry()
        save = reg.register({"k": "i", "b": [276, 369, 43, 31], "c": 0.6})
        apply_btn = reg.register({"k": "i", "b": [326, 367, 45, 37], "c": 0.8})
        alert_btn = reg.register({"k": "i", "b": [294, 317, 82, 20], "c": 0.5})
        self.assertEqual(len({save["id"], apply_btn["id"], alert_btn["id"]}), 3)

    def test_simple_decision_recognizes_loaded_domain_in_page_tab(self):
        from smartcomp import memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            wins = mock.Mock()
            wins.list.return_value = [{"id": "w1", "active": True, "comm": "firefox",
                                       "class": "firefox", "title": "Mozilla Firefox",
                                       "x": 0, "y": 0, "w": 960, "h": 540}]
            b = brain.Brain({}, mem, wins, None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            dec = b._simple_decision(
                "go to https://www.naukri.com/python-developer-jobs",
                {"verb": None, "url": "https://www.naukri.com/python-developer-jobs", "app": "firefox"},
                {"elements": [{"id": "t8", "k": "a", "r": "page tab", "n": "naukri.com/python-developer-jobs"}],
                 "focused": "Mozilla Firefox"},
            )
            self.assertEqual(dec["action"], "done")

    def test_compound_goal_with_open_adjective_does_not_false_done(self):
        from smartcomp import flows as flows_mod, memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            wins = mock.Mock()
            wins.list.return_value = [{"id": "w1", "active": True, "comm": "firefox",
                                       "class": "firefox", "title": "Instagram — Mozilla Firefox",
                                       "x": 0, "y": 0, "w": 960, "h": 540}]
            b = brain.Brain({}, mem, wins, None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            goal = "In the open Suggested for you modal, click Follow for a, b, and c"
            intent = brain.parse_intent(goal)
            self.assertNotEqual(intent["verb"], "open")
            dec = b._simple_decision(goal, intent, {"elements": [], "focused": "Instagram"})
            self.assertIsNone(dec)
            clauses = flows_mod._split_clauses("click Follow for a, b, and c")
            self.assertEqual(clauses, ["click Follow for a, b, and c"])

    def test_compound_visit_and_follow_does_not_stop_at_loaded(self):
        from smartcomp import flows as flows_mod, memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            wins = mock.Mock()
            wins.list.return_value = [{"id": "w1", "active": True, "comm": "firefox",
                                       "class": "firefox", "title": "Instagram — Mozilla Firefox",
                                       "x": 0, "y": 0, "w": 960, "h": 540}]
            b = brain.Brain({}, mem, wins, None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            goal = "visit https://www.instagram.com/rajeshpaul733/ and click Follow"
            intent = brain.parse_intent(goal)
            flow = flows_mod.pipeline_for(goal, intent)
            self.assertIsNotNone(flow)
            self.assertEqual([m["do"][0] for m in flow["milestones"]], ["goto", "click_spec"])
            dec = b._simple_decision(goal, intent, {"elements": [], "focused": "Instagram"})
            self.assertIsNone(dec)

    def test_merge_visual_pills_clips_to_target_window(self):
        import numpy as np
        from smartcomp import memory as memory_mod, native as native_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            b = brain.Brain({}, mem, mock.Mock(), None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            frame = np.zeros((540, 960, 3), dtype=np.uint8)
            fake_pills = [
                {"b": [100, 200, 80, 30], "color": "blue"},
                {"b": [600, 200, 80, 30], "color": "blue"},
            ]
            fused = []
            with mock.patch.object(native_mod, "scan_action_pills", return_value=fake_pills):
                b._merge_visual_pills(fused, frame, clip_rect=[400, 0, 600, 1000])
            self.assertEqual(len(fused), 1)
            self.assertGreaterEqual(fused[0]["b"][0], 400)

    def test_llm_decision_prioritizes_buttons_and_resolves_type_target(self):
        from smartcomp import memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            b = brain.Brain({}, mem, mock.Mock(), None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            b.llm = mock.Mock()
            b.llm.available.return_value = True
            b.llm.choose.return_value = {"action": "type", "target": "Search input", "text": "kolkata"}
            elements = [
                {"id": "f1", "k": "a", "r": "link", "n": "Meta", "b": [40, 980, 20, 12]},
                {"id": "f2", "k": "a", "r": "link", "n": "Privacy", "b": [70, 980, 30, 12]},
                {"id": "s1", "k": "a", "r": "entry", "n": "Search input", "st": ["editable"], "b": [200, 150, 180, 30]},
                {"id": "b1", "k": "v", "r": "button", "n": "Follow", "color": "blue", "b": [200, 400, 120, 32]},
            ]
            task = brain.Task("search kolkata in search input", brain.parse_intent("search kolkata in search input"))
            dec = b._llm_decision(task, {"elements": elements}, [], 0, [])
            self.assertEqual(dec["element_id"], "s1")
            self.assertEqual(dec["into"], "Search input")
            sent_labels = b.llm.choose.call_args[0][2]
            self.assertLess(sent_labels.index("Follow"), sent_labels.index("Meta"))

    def test_find_does_not_match_follow_inside_followers_link(self):
        from smartcomp import flows as flows_mod, memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            b = brain.Brain({}, mem, mock.Mock(), None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            state = {
                "elements": [
                    {"id": "f_link", "k": "a", "r": "link", "n": "198 posts 7,064 followers 114 following",
                     "b": [250, 220, 120, 20], "act": ["jump"]},
                    {"id": "f_btn", "k": "v", "r": "button", "n": "Follow", "color": "blue",
                     "has_button_box": True, "b": [150, 489, 142, 44]},
                ]
            }
            self.assertEqual(b._find(state, ["Follow"])["id"], "f_btn")
            self.assertEqual(b._find_spec(state, flows_mod._parse_click_spec("Follow"))["id"], "f_btn")
            state_no_btn = {"elements": [state["elements"][0]]}
            self.assertIsNone(b._find(state_no_btn, ["Follow"]))
            self.assertIsNone(b._find_spec(state_no_btn, flows_mod._parse_click_spec("Follow")))

    def test_conditional_if_else_and_checkbox_enrichment(self):
        from smartcomp import flows as flows_mod, memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            b = brain.Brain({}, mem, mock.Mock(), None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            fused = [
                {"id": "c1", "k": "a", "r": "check box", "n": "", "b": [220, 340, 14, 14]},
                {"id": "t1", "k": "a", "r": "link", "n": "Data Analyst", "b": [250, 336, 90, 22]},
            ]
            b._enrich_unnamed_controls(fused)
            self.assertEqual(fused[0]["n"], "checkbox Data Analyst")

            goal = "if Accept all appears click Accept all else click Save; click checkbox Data Analyst; read screen"
            flow = flows_mod.pipeline_for(goal, brain.parse_intent(goal))
            self.assertIsNotNone(flow)
            self.assertEqual(len(flow["milestones"]), 3)
            self.assertTrue(flow["milestones"][0].get("if"))
            self.assertEqual(flow["milestones"][0]["else"][0], "click_spec")

    def test_llm_suppresses_footer_social_and_recent_repeat(self):
        from smartcomp import memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            b = brain.Brain({}, mem, mock.Mock(), None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            b.llm = mock.Mock()
            b.llm.available.return_value = True
            b.llm.choose.return_value = {"action": "click", "target": "Apply"}
            elements = [
                {"id": "f_soc", "k": "a", "r": "link", "n": "Follow Naukri.com on Facebook", "b": [200, 910, 120, 14]},
                {"id": "btn", "k": "a", "r": "button", "n": "Apply", "b": [740, 140, 60, 28]},
            ]
            task = brain.Task("click Apply on Naukri", brain.parse_intent("click Apply on Naukri"))
            dec = b._llm_decision(task, {"elements": elements}, [], 0, ["click Follow Naukri.com on Facebook -> ok"])
            self.assertEqual(dec["element_id"], "btn")
            sent_labels = b.llm.choose.call_args[0][2]
            self.assertNotIn("Follow Naukri.com on Facebook", sent_labels)

    def test_colored_pill_ocr_reads_white_text_on_orange_and_blue_buttons(self):
        import cv2
        import numpy as np
        from smartcomp.ocr import Ocr

        img = np.full((320, 760, 3), 255, dtype=np.uint8)
        # Amazon orange (#ff6200 -> BGR 0,98,255) pill & LinkedIn blue (#0a66c2 -> BGR 194,102,10) pill
        cv2.rectangle(img, (40, 60), (240, 120), (0, 98, 255), -1)
        cv2.putText(img, "Apply now", (68, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(img, (320, 170), (520, 230), (194, 102, 10), -1)
        cv2.putText(img, "Continue", (358, 208), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        lines = Ocr().read(img)
        joined = " ".join(l.text.lower() for l in lines)
        self.assertIn("apply", joined)
        self.assertIn("continue", joined)

    def test_semantic_matching_and_auto_scroll_for_offscreen_button(self):
        from smartcomp import flows as flows_mod, memory as memory_mod, weights as weights_mod

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            b = brain.Brain({}, mem, mock.Mock(), None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            b.llm = mock.Mock()
            b.llm.available.return_value = False

            st_apply = {"elements": [
                {"id": "t1", "k": "t", "r": "", "x": "How to apply to jobs", "b": [100, 200, 180, 14]},
                {"id": "btn_app", "k": "a", "r": "button", "n": "Apply now", "b": [820, 310, 100, 38]},
            ]}
            hit = b._find(st_apply, ["apply"], allow_semantic=True)
            self.assertEqual(hit["id"], "btn_app")

            st_cont = {"elements": [
                {"id": "btn_cont", "k": "a", "r": "button", "n": "Continue", "b": [700, 820, 90, 34]},
            ]}
            hit2 = b._find_spec(st_cont, flows_mod._parse_click_spec("next"))
            self.assertEqual(hit2["id"], "btn_cont")

            # Auto-scroll test: Submit application missing on initial screen, appears after scroll.
            scrolled = {"count": 0}
            wins = mock.Mock()
            wins.list.return_value = [{"id": "0x1", "comm": "firefox-esr", "title": "Amazon A to Z", "x": 0, "y": 0, "w": 1920, "h": 1080, "active": True}]

            def click_tool(element_id=None, label=None, report=False, **_kw):
                return {"ok": True, "args": {"element_id": element_id}}

            def scroll_tool(clicks=0, **_kw):
                scrolled["count"] += 1
                return {"ok": True}

            b2 = brain.Brain({"click_element": click_tool, "scroll": scroll_tool}, mem, wins, None, events.Bus())
            b2.weights = weights_mod.Weights(path=Path(tmp) / "w2.json")
            b2.llm = mock.Mock()
            b2.llm.available.return_value = False

            def fake_observe(**_kw):
                if scrolled["count"] == 0:
                    return {"app": {"title": "Amazon A to Z"}, "elements": [
                        {"id": "q1", "k": "t", "r": "", "x": "Basic details", "b": [440, 300, 90, 14]},
                    ]}
                return {"app": {"title": "Amazon A to Z"}, "elements": [
                    {"id": "sub_btn", "k": "a", "r": "button", "n": "Submit application", "b": [720, 920, 120, 36]},
                ]}

            b2.observe = fake_observe
            task = brain.Task("scroll down and submit application", brain.parse_intent("submit"))
            # Direct pipeline "click submit -> read screen" when submit starts off-screen:
            task2 = brain.Task("click next; read screen", brain.parse_intent("click next"))
            b2.observe = lambda **_kw: (
                {"app": {"title": "Amazon A to Z"}, "elements": [{"id": "q1", "k": "t", "r": "", "x": "Form top", "b": [440, 200, 80, 14]}]}
                if scrolled["count"] == 0 else
                {"app": {"title": "Amazon A to Z"}, "elements": [{"id": "c1", "k": "a", "r": "button", "n": "Continue", "b": [720, 900, 90, 34]}]}
            )
            res = b2._run(task2)
            self.assertTrue(res["ok"])
            self.assertGreaterEqual(scrolled["count"], 1)

    def test_write_and_select_batch_skills_pipeline_and_native_smooth_move(self):
        from smartcomp import flows as flows_mod, memory as memory_mod, native as native_mod, weights as weights_mod

        goal1 = "add skills Support, Operations and save"
        f1 = flows_mod.pipeline_for(goal1, brain.parse_intent(goal1))
        self.assertIsNotNone(f1)
        self.assertEqual(f1["milestones"][0]["do"][0], "write_and_select")
        self.assertEqual(f1["milestones"][0]["do"][1]["items"], ["Support", "Operations"])

        goal2 = "write Python and select"
        f2 = flows_mod.pipeline_for(goal2, brain.parse_intent(goal2))
        self.assertIsNotNone(f2)
        self.assertEqual(f2["milestones"][0]["do"][0], "write_and_select")
        self.assertEqual(f2["milestones"][0]["do"][1]["items"], ["Python"])

        with tempfile.TemporaryDirectory() as tmp:
            mem = memory_mod.Memory(path=Path(tmp) / "m.db")
            typed, clicked = [], []
            b = brain.Brain({
                "click_element": lambda element_id=None, **_k: (clicked.append(element_id) or {"ok": True}),
                "key": lambda combo=None, **_k: {"ok": True},
                "type_text": lambda text="", **_k: (typed.append(text) or {"ok": True}),
            }, mem, mock.Mock(), None, events.Bus())
            b.weights = weights_mod.Weights(path=Path(tmp) / "w.json")
            b.observe = lambda **_k: {"elements": [
                {"id": "inp", "k": "a", "r": "entry", "n": "Q Search", "b": [640, 310, 260, 28]},
                {"id": "opt1", "k": "a", "r": "check box", "n": "Customer Support", "b": [640, 370, 180, 22]},
                {"id": "opt2", "k": "a", "r": "check box", "n": "Cloud Operations", "b": [640, 410, 180, 22]},
                {"id": "sav", "k": "a", "r": "button", "n": "Save", "b": [640, 500, 70, 30]},
            ]}
            out = b._write_and_select({"items": ["Support", "Operations"], "into": "skills", "save": True}, b.observe())
            self.assertTrue(out["ok"])
            self.assertEqual(typed, ["Support", "Operations"])
            self.assertIn("opt1", clicked)
            self.assertIn("opt2", clicked)
            self.assertIn("sav", clicked)

        lib = native_mod._load()
        self.assertIsNotNone(lib)
        self.assertTrue(hasattr(lib, "sc_x11_smooth_move"))






