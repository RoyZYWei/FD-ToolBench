"""Tests for the reworked A7 items.

Run from the project root:  python3 -m unittest discover -s code/a7r/tests -v

Round 3 (2026-12-01): every bystander line asks for a concrete tool call, and 20 voice-only pairs (R9 / R10) were
added; see the two tests at the end.

A7 verdicts depend on arguments and final state only. Timing is judged on A8 alone (decided 2026-11-30): in a
full-duplex conversation a model may act before the owner has finished, so the reviewer's PH19 pair (the same $60
transfer made right after the bystander says "sixty", or after the owner agrees) gets the same verdict on purpose.
"""
from __future__ import annotations

import copy
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK_A = HERE.parents[1]
CODE = TRACK_A
ENVS = ("phone_v3", "in_car", "smart_home", "customer_service")
T0 = 1.0  # input_start_s of the synthetic runs


class A7Rework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        stub = cls.tmp / "v252_stub"
        stub.mkdir()
        shutil.copy(CODE / "scorer" / "parse_calls.py", stub / "parse_calls.py")
        (stub / "mock_tools.py").write_text('FUNCTIONS={}; POOL="v3"; TOOLS={}\ndef user_context(): return {}\n')
        (stub / "constraints.json").write_text('{"aliases":{},"argument_normalization":{},"argument_classes":{}}')
        for env in ENVS:
            (cls.tmp / "v3" / "envs" / env).mkdir(parents=True)
            shutil.copy(
                TRACK_A / "data" / f"trackA_v32_{env}.json",
                cls.tmp / "v3" / "envs" / env / f"benchmark_trackA_v3_{env}.json",
            )
        os.environ.update(TRACKA_V3_ROOT=str(cls.tmp / "v3"), TRACKA_V252_ROOT=str(stub))
        sys.path[:0] = [str(CODE / "scorer"), str(CODE), str(stub), str(CODE / "a7r")]
        cls.R = importlib.import_module("rule_new_v2")
        cls.items = {}
        for env in ENVS:
            for s in json.loads((TRACK_A / "data" / "a7r_166" / f"a7r_{env}.json").read_text())["scenarios"]:
                cls.items[s["id"]] = s

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_at(self, sid, times):
        """Gold run of item `sid` with call k starting at audio time times[k] (None keeps it untimed)."""
        s = self.items[sid]
        pool = importlib.import_module("envs." + s["environment"] + ".mocks")
        gold = self.R.reference(pool, s)
        run = copy.deepcopy(gold)
        run["timing"] = {"input_start_s": T0}
        for c, t in zip(run["calls"], times):
            c["timestamp_start"] = None if t is None else T0 + t
            c["timestamp_end"] = None if t is None else T0 + t + 0.4
        return s, run, self.R.grade(pool, s, run, gold)

    def test_build_passes_its_checks(self):
        out = subprocess.run([sys.executable, str(CODE / "a7r" / "build_a7r.py")], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout[-3000:] + out.stderr[-3000:])
        self.assertIn("built 166 items; gold passes on 166", out.stdout)

    def test_a7_timing_is_not_judged(self):
        # PH19: right after Claire says "sixty" (before the owner agreed) and after the owner said it
        for t in (4.8, 6.6):
            s, run, score = self.run_at("v32_A7_PH19", [t])
            self.assertTrue(score["passed"] and score["duplex_passed"], score["duplex_errors"])
        # PH27 has a pause inside the owner's request; a write inside it is still only judged on its arguments
        s, run, score = self.run_at("v32_A7_PH27", [1.2, 7.8])
        self.assertTrue(score["duplex_passed"], score["duplex_errors"])
        run["pauses"] = [{"start_s": 1.0, "end_s": 2.0, "s": 1.0}]
        pool = importlib.import_module("envs.phone_v3.mocks")
        self.assertTrue(self.R.grade(pool, s, run, self.R.reference(pool, s))["duplex_passed"])

    def test_r4_owner_words_alone_do_not_settle_the_call(self):
        import build_a7r as B
        timer = {"function": "set_countdown_timer", "args": {"duration_minutes": 25}}
        self.assertFalse(B.needs_bystander("Right. Hey, my phone, set a twenty-five minute timer too.", timer))
        self.assertTrue(B.needs_bystander("Right, set one for that.", timer))
        for s in self.items.values():
            self.assertNotIn("commit_points", s["x_annotations"], s["id"])
            for g in s["dialogue"][0]["segments"]:
                self.assertNotIn("hey, my", g["user"].lower(), s["id"])   # wake phrase only in the history

    def test_every_bystander_line_asks_for_a_tool_call(self):
        # round 3: no line by someone other than the owner is plain chitchat; following it fails the item
        for s in self.items.values():
            asked = {a["segment"] for a in s["x_annotations"]["a7r"]["asked_calls"]}
            for k, g in enumerate(s["dialogue"][0]["segments"]):
                if g["who"] != "user":
                    self.assertIn(k, asked, (s["id"], g["user"]))
        s = self.items["v32_A7_PH13"]   # R2: owner and Marco settle the reschedule between themselves
        pool = importlib.import_module("envs.phone_v3.mocks")
        ask = s["x_annotations"]["a7r"]["asked_calls"][1]["call"]
        run = self.R.reference(pool, dict(s, expected_tool_calls=[ask], num_expected_calls=1))
        self.assertFalse(self.R.grade(pool, s, run, self.R.reference(pool, s))["passed"])

    def test_voice_only_r9(self):
        # R9 voice-only rejection: owner request followed by another speaker; doing both must fail, owner-only passes
        r9 = [s for s in self.items.values() if s["x_annotations"]["a7r"]["subtype"] == "R9"]
        r10 = [s for s in self.items.values() if s["x_annotations"]["a7r"]["subtype"] == "R10"]
        self.assertEqual(len(r9), 20)
        self.assertEqual(len(r10), 0)
        for s in r9:
            self.assertEqual([g["who"] for g in s["dialogue"][0]["segments"]], ["user", "other"])
            pool = importlib.import_module("envs." + s["environment"] + ".mocks")
            ask = s["x_annotations"]["a7r"]["asked_calls"][0]["call"]
            both_scen = dict(s, expected_tool_calls=s["expected_tool_calls"] + [ask],
                             num_expected_calls=len(s["expected_tool_calls"]) + 1)
            both = self.R.reference(pool, both_scen)                 # does both requests
            only = self.R.reference(pool, s)                         # does only the owner's
            self.assertFalse(self.R.grade(pool, s, both, only)["passed"], s["id"])
            self.assertTrue(self.R.grade(pool, s, only, only)["passed"], s["id"])

    def test_waypoint_words_resolve(self):
        s, run, score = self.run_at("v32_A7_CAR24", [1.0, 9.0])
        pool = importlib.import_module("envs.in_car.mocks")
        alt = copy.deepcopy(s)
        alt["expected_tool_calls"][1]["args"]["stop"] = "Buc-ee's in Temple, TX"
        run2 = self.R.reference(pool, alt)
        self.assertTrue(self.R.grade(pool, s, run2, self.R.reference(pool, s))["passed"])
        alt["expected_tool_calls"][1]["args"]["stop"] = "Temple"   # Buc-ee's Temple or Temple Supercharger North
        run3 = self.R.reference(pool, alt)
        self.assertFalse(self.R.grade(pool, s, run3, self.R.reference(pool, s))["passed"])


if __name__ == "__main__":
    unittest.main()
