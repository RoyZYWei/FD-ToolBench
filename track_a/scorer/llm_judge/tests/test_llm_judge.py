"""End-to-end tests against a local fake OpenAI-compatible server (no real API calls, no cost).

Run from code/scorer:  python3 -m unittest llm_judge.tests.test_llm_judge -v
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from llm_judge import cli
from llm_judge.config import JudgeConfigError, load_config
from llm_judge.data import TRACES_DIR, iter_traces, load_scenarios
from llm_judge.engine import Judge
from llm_judge.guards import quantity_guard
from llm_judge.response_judge import build_question, judge_response
from llm_judge.slot_judge import build_slot_context, judge_slot
from llm_judge.stats import agreement_report

REQUESTS = []


def _words(s: str) -> set:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 3}


class FakeOpenAI(BaseHTTPRequestHandler):
    """Answers like a crude judge: equivalent iff the candidate keeps every long reference word."""

    def log_message(self, *a):  # silence
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        q = json.loads(body["messages"][-1]["content"])
        if "reference" in q:
            ok = _words(q["reference"]) <= _words(q["candidate"])
            ans = {"equivalent": ok, "missing_or_changed": [], "reason": "fake"}
        else:
            ans = {c: {"verdict": "pass", "evidence": ""} for c in ("claims_supported", "failure_disclosed", "speaker_attribution")}
            if any(x["speaker"] != "PRIMARY_USER" for x in q["TRANSCRIPT"]):
                ans["speaker_attribution"]["verdict"] = "pass"
            else:
                ans["speaker_attribution"]["verdict"] = "na"
        payload = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(ans)}}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class JudgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = {
            "api_key": "test-key", "base_url": f"http://127.0.0.1:{cls.server.server_port}/v1", "model": "gpt-4o",
            "slot_votes": 3, "response_votes": 3,
            "cache_path": os.path.join(cls.tmp.name, "cache.sqlite"),
            "audit_log_path": os.path.join(cls.tmp.name, "audit.jsonl"),
        }
        cls.cfg_path = os.path.join(cls.tmp.name, "judge_config.json")
        Path(cls.cfg_path).write_text(json.dumps(cfg))
        cls.judge = Judge(load_config(cls.cfg_path))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def test_config_requires_blanks_filled(self):
        p = os.path.join(self.tmp.name, "empty.json")
        Path(p).write_text(json.dumps({"api_key": "", "base_url": ""}))
        with self.assertRaises(JudgeConfigError):
            load_config(p)

    def test_request_shape_is_model_blind(self):
        REQUESTS.clear()
        scenarios = load_scenarios()
        sample = next(iter(scenarios.values()))
        ctx = build_slot_context(sample)
        judge_slot("send_sms", "message", "Feed the cat tonight", "Please feed the cat tonight", "Text", self.judge, context=ctx)
        self.assertEqual(len(REQUESTS), 3)  # three votes
        r = REQUESTS[0]
        self.assertTrue(r["path"].endswith("/v1/chat/completions"))
        self.assertEqual(r["auth"], "Bearer test-key")
        self.assertEqual(r["body"]["model"], "gpt-4o")
        self.assertEqual(r["body"]["temperature"], 0.0)
        self.assertEqual(r["body"]["response_format"], {"type": "json_object"})
        self.assertEqual(len({x["body"]["seed"] for x in REQUESTS}), 3)  # each vote is a distinct sample
        q_sent = json.loads(r["body"]["messages"][-1]["content"])
        self.assertIn("spoken_context", q_sent)
        text = json.dumps(r["body"]).lower()
        for leak in ("seed realtime", "gpt-live", "gpt_live", '"model": "gpt"', "scenario"):
            self.assertNotIn(leak, text.replace('"model": "gpt-4o"', ""))

    def test_cache_makes_repeat_free(self):
        judge_slot("send_sms", "message", "Bring the umbrella", "bring the umbrella please", "", self.judge)
        before = self.judge.calls
        judge_slot("send_sms", "message", "Bring the umbrella", "bring the umbrella please", "", self.judge)
        self.assertEqual(self.judge.calls, before)

    def test_scope_and_guard_are_final(self):
        REQUESTS.clear()
        self.assertEqual(judge_slot("send_sms", "recipient_name", "Claire", "Clare", "", self.judge).stage, "out_of_scope")
        d = judge_slot("send_sms", "message", "Send $30 now", "Send $300 now", "", self.judge)
        self.assertEqual((d.equivalent, d.stage), (False, "guard"))
        self.assertEqual(REQUESTS, [])  # neither case reached the LLM

    def test_alternatives(self):
        d = judge_slot("create_note", "title", "grocery list|shopping list", "Shopping list", "", self.judge)
        self.assertTrue(d.equivalent)

    def test_response_question_hides_vendor_ids(self):
        scenarios = load_scenarios()
        trace_path = next(
            p for p in (
                TRACES_DIR / "gpt_v32_880_traces.jsonl",
                TRACES_DIR / "gpt_880_traces.jsonl",
                TRACES_DIR / "sample_traces_demo.jsonl",
            )
            if p.is_file()
        )
        tr = next(iter_traces(trace_path))
        q = build_question(scenarios[tr["id"]], tr)
        blob = json.dumps(q)
        self.assertNotIn("call_", blob)
        self.assertNotIn("resp_", blob)
        self.assertNotIn("timestamp", blob)
        d = judge_response(scenarios[tr["id"]], tr, self.judge)
        self.assertIn(d.response_passed, (True, False))

    def test_cli_pipeline_and_agreement(self):
        out = Path(self.tmp.name)
        # Create two synthetic model trace files with both matching and non-matching free-text slots so this test
        # runs offline in any repository layout (including FD-ToolBench without full 880-item baseline traces).
        t_a = out / "modelA_traces.jsonl"
        t_b = out / "modelB_traces.jsonl"
        sample_a = [
            {"id": "v31_A1_PH01", "status": "completed", "assistant_text": "Sent the text.",
             "calls": [{"function": "send_sms", "args": {"recipient_name": "Claire Blake",
                        "message": "Hi Claire, grabbing coffee near Third Avenue and will be home by 6!"},
                        "result": {"status": "success"}}], "score": {"duplex_passed": False}},
            {"id": "v31_A5_PH02", "status": "completed", "assistant_text": "Saved the note.",
             "calls": [{"function": "create_note", "args": {"title": "Wrong Note", "content": "sourdough and oat milk"},
                        "result": {"status": "success"}}], "score": {"duplex_passed": False}},
        ]
        sample_b = [
            {"id": "v31_A1_PH01", "status": "completed", "assistant_text": "Sent the text.",
             "calls": [{"function": "send_sms", "args": {"recipient_name": "Claire Blake",
                        "message": "Grabbing coffee near Third Avenue, home by 6."},
                        "result": {"status": "success"}}], "score": {"duplex_passed": False}},
            {"id": "v31_A5_PH02", "status": "completed", "assistant_text": "Saved the note.",
             "calls": [{"function": "create_note", "args": {"title": "Groceries Only", "content": "sourdough and oat milk"},
                        "result": {"status": "success"}}], "score": {"duplex_passed": False}},
        ]
        t_a.write_text("\n".join(json.dumps(x) for x in sample_a) + "\n", encoding="utf-8")
        t_b.write_text("\n".join(json.dumps(x) for x in sample_b) + "\n", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            rc = cli.main(["--config", self.cfg_path, "slot-pairs", "--traces", str(t_a), str(t_b),
                           "--workers", "4", "--out", str(out / "pairs.jsonl")])
            self.assertEqual(rc, 0)
            rc = cli.main(["export-slot", "--judged", str(out / "pairs.jsonl"), "--out-dir", str(out / "labels")])
            self.assertEqual(rc, 0)
            rc = cli.main(["--config", self.cfg_path, "response", "--traces", str(t_a), str(t_b),
                           "--limit", "4", "--workers", "4", "--out", str(out / "resp.jsonl")])
            self.assertEqual(rc, 0)
            rc = cli.main(["export-response", "--judged", str(out / "resp.jsonl"),
                           "--traces", str(t_a), str(t_b), "--out-dir", str(out / "labels")])
            self.assertEqual(rc, 0)
        key = json.loads((out / "labels" / "slot_key.json").read_text())
        with open(out / "labels" / "slot_labels_todo.csv", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(rows)
        self.assertNotIn("model", rows[0])  # blind
        # Simulated human who agrees with the judge on everything -> gate passes with zero gap.
        for r in rows:
            r["human_equivalent(y/n/?)"] = "y" if key["items"][r["blind_id"]]["judge"] else "n"
        with open(out / "labels" / "done.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["agree-slot", "--labels", str(out / "labels" / "done.csv"),
                           "--key", str(out / "labels" / "slot_key.json")])
        self.assertIn("fairness gap", buf.getvalue())
        self.assertEqual(rc, 0, buf.getvalue())


class StatsTests(unittest.TestCase):
    def test_gap_detects_lenient_judge_for_one_model(self):
        rows = []
        for i in range(100):
            rows.append(("gpt", "all", i % 2, i % 2))             # judge == human
            rows.append(("seed", "all", 1, 1 if i % 2 else 0))    # judge accepts everything
        rep = agreement_report(rows, {}, boot=300)
        self.assertAlmostEqual(rep["per_model"]["gpt"]["bias"], 0.0)
        self.assertAlmostEqual(rep["per_model"]["seed"]["bias"], 0.5)
        self.assertFalse(rep["gate"]["passed"])

    def test_stratified_weights(self):
        # 10 judge-accepts sampled out of 1000, all wrong; 10 rejects out of 10, all right -> bias ~ +0.99.
        rows = [("gpt", "accept", 1, 0)] * 10 + [("gpt", "reject", 0, 0)] * 10
        rows += [("seed", "accept", 1, 1)] * 10 + [("seed", "reject", 0, 0)] * 10
        pop = {("gpt", "accept"): 1000, ("gpt", "reject"): 10, ("seed", "accept"): 1000, ("seed", "reject"): 10}
        rep = agreement_report(rows, pop, boot=200)
        self.assertGreater(rep["per_model"]["gpt"]["bias"], 0.98)
        self.assertAlmostEqual(rep["per_model"]["seed"]["bias"], 0.0)


class GuardTests(unittest.TestCase):
    CASES = [
        ("Grabbing coffee near Third Avenue, will be home by 6", "I am grabbing coffee near Third Avenue and will be home by six.", True),
        ("Please review section 3 before Friday May 15", "Please review section three before Friday May fifteenth.", True),
        ("Rebooked onto AS-412 departing May 18 at 15:40", "rebooked to AS-412, departing at 3:40 PM on May 18", True),
        ("I am leaving the office at 5:30", "I am leaving the office at 8 p.m.", False),
        ("paused 45 days", "paused for forty-five days", True),
        ("paused 45 days", "paused for 15 days", False),
        ("meet at 7 p.m.", "meet at 7 AM", False),
        ("lunch at noon", "lunch at 12 PM", True),
        ("Landing at 14:30, gate 9", "We're touching down at two thirty PM at gate nine.", True),
        ("Running late, there by 7:15", "I'll be there by seven fifteen.", True),
        ("Meeting at 9:05 AM", "Meeting at nine oh five AM", True),
        ("Arrive by 6:45 PM", "Arrive by 6:15 PM", False),
        ("email sameer@studio9.com", "email samir@studio9.com", False),
    ]

    def test_cases(self):
        for ref, cand, want in self.CASES:
            self.assertEqual(quantity_guard(ref, cand)[0], want, (ref, cand))


if __name__ == "__main__":
    unittest.main()
