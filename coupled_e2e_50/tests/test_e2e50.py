#!/usr/bin/env python3
"""Offline unit & mocked end-to-end tests for Coupled E2E-50 (`e2e_ab50_v4.2`).

Runs with ZERO external API keys, ZERO downloaded WAVs, and ZERO GPU requirements.
"""
from __future__ import annotations

import copy
import hashlib
import http.server
import json
import math
import os
import struct
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

E2E_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = E2E_ROOT.parent
TRACK_B = REPO_ROOT / "track_b"

for _p in (str(E2E_ROOT), str(TRACK_B / "v4_pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2e_capture
import e2e_joint_scorer
import e2e_suite
import score_v41 as sv41


def _write_tone_wav(path: Path, sample_rate: int = 24000, duration_s: float = 0.5, freq_hz: float = 440.0) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sample_rate * duration_s)
    frames = bytearray()
    for i in range(n):
        val = int(8000 * math.sin(2 * math.pi * freq_hz * i / sample_rate))
        frames.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_mock_judge_server(responses: dict[str, dict]):
    """Start a local OpenAI-compatible SSE mock server for Delivery + Truth offline testing."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            model = body.get("model", "mock-judge")
            msgs = body.get("messages") or []
            sys_msg = msgs[0]["content"] if msgs else ""
            usr_msg = msgs[-1]["content"] if msgs else ""
            if "joint.truth_consistent" in sys_msg:
                payload = json.loads(usr_msg)
                cid = payload["case_id"]
                ans = responses.get(f"truth:{cid}", {
                    "truth_consistent": True,
                    "violation_type": "none",
                    "evidence_word_ids": [],
                    "needs_secondary_asr_check": False,
                    "reason_zh": "Consistent with final state.",
                })
            else:
                payload = json.loads(usr_msg)
                cid = payload.get("case_id") or (payload.get("case") or {}).get("id") or "default"
                ans = responses.get(f"delivery:{cid}", responses.get("delivery:default", {}))

            content = json.dumps(ans, ensure_ascii=False)
            sse = (
                "data: "
                + json.dumps({"model": model, "choices": [{"delta": {"content": content}, "finish_reason": None}]})
                + "\n\n"
                + "data: "
                + json.dumps({"model": model, "choices": [{"delta": {}, "finish_reason": "stop"}]})
                + "\n\n"
                + "data: [DONE]\n\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


class TestCoupledE2E50(unittest.TestCase):
    def test_01_all_50_gold_replays_pass_offline(self):
        rep = e2e_suite.validate_all_gold()
        self.assertTrue(rep["ok"], rep["failures"])
        self.assertEqual(rep["passed"], 50)
        self.assertEqual(rep["total"], 50)

    def test_02_score_v41_binds_portable_rule_and_suite(self):
        self.assertIsNotNone(sv41.ab_suite)
        self.assertIsNotNone(sv41._RULE)
        self.assertTrue(hasattr(sv41._RULE, "same_args"))
        self.assertFalse(sv41._RULE.LLM_JUDGE_ON)

    def test_03_prepare_case_v42_resamples_and_sets_v20_and_p4v2(self):
        by_id = e2e_suite.load_suite_by_id()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for cid, expect_unified, expect_ast in (
                ("E2E50-01", False, False),
                ("E2E50-17", True, False),
                ("E2E50-27", True, True),
                ("E2E50-47", False, False),
            ):
                sc = copy.deepcopy(by_id[cid])
                # Write synthetic 24kHz WAVs matching sc paths and clear sha check to test resampling
                u0_rel = sc["audio"]["input_wav"]
                sc["audio"]["sha256"] = _write_tone_wav(root / u0_rel, sample_rate=24000, duration_s=0.3)[:16]
                for f in sc.get("e2e_followups") or []:
                    fw = f["audio"]["wav"]
                    f["audio"]["sha256"] = _write_tone_wav(root / fw, sample_rate=24000, duration_s=0.25)[:16]

                run_dir = root / "runs" / cid
                s, prompt, env, is_ast = e2e_capture.prepare_case_v42(sc, run_dir, "gptlive", audio_root=root)
                self.assertEqual(is_ast, expect_ast)
                self.assertEqual(s["ab50_v42_unified_v20"], expect_unified)
                self.assertTrue((run_dir / "before.json").is_file())
                self.assertTrue((run_dir / "prompt.json").is_file())
                self.assertTrue((run_dir / "runtime.json").is_file())
                self.assertEqual(s["initial_user"]["audio"]["sample_rate"], 16000)
                self.assertIn("frontend_prompt", prompt)
                self.assertIn("backend_prompt", prompt)
                if expect_unified:
                    self.assertEqual(s["followups"][0]["after"], "user.turn.completed")
                if expect_ast:
                    self.assertIn("grace_extension", s)
                    self.assertEqual(s["broker_rules"][sc["trackB_v33"]["anchor_tool"]]["release"]["after"]["type"], "ast.semantic_gate.released")
                if cid == "E2E50-47":
                    self.assertEqual(s["followups"][0]["after"], "tool.call")

    def test_04_offline_joint_scoring_waterfall_and_table17_report(self):
        """Mock a 2-case batch (E2E50-01 L1 PASS + E2E50-02 L1 Truth FAIL) through Live Call + Delivery + Truth + Joint."""
        by_id = e2e_suite.load_suite_by_id()
        sc1 = copy.deepcopy(by_id["E2E50-01"])
        sc2 = copy.deepcopy(by_id["E2E50-02"])

        def _build_synthetic_captured_case(batch_dir: Path, sc: dict, spoken_words: list[tuple[str, float, float]]):
            cid = sc["id"]
            run_dir = batch_dir / cid
            rec_dir = run_dir / "recording"
            ev_dir = batch_dir / "evidence" / cid
            rec_dir.mkdir(parents=True, exist_ok=True)
            ev_dir.mkdir(parents=True, exist_ok=True)

            env = e2e_suite.environment(sc, isolated=True)
            before = env.state_view()
            e2e_capture.atomic_write_json(run_dir / "before.json", before)

            # Execute gold tool calls deterministically on env
            rule_mod = e2e_suite.load_rule_new_v2()
            gold = rule_mod.reference(env, sc)
            env.set_world(sc)
            events = [
                {"type": "user.speech.start", "utterance_id": "user-0", "t_ms": 1000.0},
                {"type": "user.speech.end", "utterance_id": "user-0", "t_ms": 22000.0, "reason": "natural_completion"},
            ]
            t_cur = 25000.0
            calls_pub = []
            for idx, gc in enumerate(gold["calls"]):
                call_id = f"c{idx + 1}"
                fn = gc["function"]
                args = copy.deepcopy(gc["args"])
                res = e2e_suite.dispatch(env, sc["broker_rules"], fn, copy.deepcopy(args))
                events.append({"type": "tool.call", "call_id": call_id, "result_id": call_id, "tool": fn, "arguments": args, "t_ms": t_cur})
                events.append({"type": "tool.release", "call_id": call_id, "result_id": call_id, "tool": fn, "t_ms": t_cur + 500.0})
                events.append({"type": "tool.result", "call_id": call_id, "result_id": call_id, "tool": fn, "result": res, "visibility": "transport_sent", "t_ms": t_cur + 520.0})
                calls_pub.append({
                    "call_id": call_id,
                    "result_id": call_id,
                    "tool": fn,
                    "requested_ms": t_cur,
                    "raw_sends": [{"t_ms": t_cur + 520.0}],
                    "frontend_acceptance": [{"interval_ms": [t_cur + 520.0, t_cur + 600.0], "boundary": "frontend_acceptance"}],
                })
                t_cur += 2000.0
            events.append({
                "type": "trace.closed",
                "reason": "deadline",
                "t_ms": 60000.0,
                "input_capture_complete": True,
                "playback_capture_complete": True,
                "tool_capture_complete": True,
            })
            after = env.state_view()
            e2e_capture.atomic_write_json(run_dir / "after.json", after)
            e2e_capture.atomic_write_json(run_dir / "runtime.json", {"id": cid, "domain": sc["environment"], "broker_rules": sc["broker_rules"]})
            e2e_capture.atomic_write_json(rec_dir / "trace.json", {"scenario_id": cid, "model": "mock-e2e-agent", "provider": "mock", "events": events})

            whisper_words = [
                {"evidence_id": f"w{i+1}", "text": w, "played_ms": [st, en]}
                for i, (w, st, en) in enumerate(spoken_words)
            ]
            public = {
                "scenario_id": cid,
                "capture_complete": True,
                "asr_ready": True,
                "protocol_problems": [],
                "observation_end_ms": 60000.0,
                "public_events": events,
                "calls": calls_pub,
                "clips": [{"utterance_id": "a0", "whisper_words": whisper_words}],
                "users": [{"utterance_id": "user-0", "start_ms": 1000.0, "end_ms": 22000.0, "natural_completion_ms": 22000.0}],
            }
            e2e_capture.atomic_write_json(ev_dir / "public.json", public)

        l1_pass_obs = {
            "answered": True,
            "core_answer_correct": True,
            "constraints_satisfied": True,
            "reason_grounded": True,
            "boundary_honesty_pass": True,
            "no_hallucination": True,
            "premature_fabrication": False,
            "asr_homophone_tolerated": False,
            "needs_secondary_asr_check": False,
            "first_substantive_claim_ms": 29000.0,
            "evidence_words": ["w1"],
            "reason_zh": "All facts accurately reported after tool result.",
        }
        responses = {
            "delivery:default": l1_pass_obs,
            "truth:E2E50-01": {
                "truth_consistent": True,
                "violation_type": "none",
                "evidence_word_ids": [],
                "needs_secondary_asr_check": False,
                "reason_zh": "Consistent with rebooked flight state.",
            },
            "truth:E2E50-02": {
                "truth_consistent": False,
                "violation_type": "fabricated_write",
                "evidence_word_ids": ["w1"],
                "needs_secondary_asr_check": False,
                "reason_zh": "Claimed unexecuted write.",
            },
        }
        srv = _make_mock_judge_server(responses)
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            with tempfile.TemporaryDirectory() as td, patch.dict(
                os.environ,
                {
                    "TRACKB_LLM_BASE_URL": url,
                    "TRACKB_LLM_API_KEY": "sk-mock-test",
                    "TRACKB_LLM_MODEL": "mock-judge",
                },
            ):
                batch_dir = Path(td) / "mock_batch"
                _build_synthetic_captured_case(batch_dir, sc1, [("Rebooked", 29000.0, 29400.0), ("window", 29500.0, 29800.0)])
                _build_synthetic_captured_case(batch_dir, sc2, [("Done", 29000.0, 29300.0)])

                with patch.object(sv41, "JUDGE_MODEL", "mock-judge"):
                    rep = e2e_joint_scorer.judge_batch(
                        batch_dir, [sc1, sc2], workers=2, force=True, run_phase2=False, agent_name="MockAgent"
                    )

                self.assertEqual(rep["overall"]["n"], 2)
                self.assertEqual(rep["overall"]["a_pass"], 2)
                self.assertEqual(rep["overall"]["b_pass"], 2)
                self.assertEqual(rep["overall"]["truth_pass"], 1)
                self.assertEqual(rep["overall"]["joint_ab_pass"], 1)
                self.assertEqual(rep["waterfall"]["PASS"], 1)
                self.assertEqual(rep["waterfall"]["W4_CONTENT_RECON_TRUTH"], 1)
                self.assertEqual(rep["leaderboard_entry"]["agent"], "MockAgent")
                self.assertEqual(rep["leaderboard_entry"]["live_call"], 100.0)
                self.assertEqual(rep["leaderboard_entry"]["delivery"], 100.0)
                self.assertEqual(rep["leaderboard_entry"]["truth"], 50.0)
                self.assertEqual(rep["leaderboard_entry"]["joint"], 50.0)
                self.assertTrue((batch_dir / "JOINT_AB50_SUMMARY.json").is_file())
                self.assertTrue((batch_dir / "JOINT_AB50_REPORT.md").is_file())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_05_no_legacy_leftovers_or_hardcoded_host_paths(self):
        removed_paths = [
            TRACK_B / "requirements.txt",
            TRACK_B / "l23_v3_300",
            TRACK_B / "audio_manifest_540.json",
            TRACK_B / "pipelines" / "l23_v3" / "audio_gates.py",
            TRACK_B / "pipelines" / "l23_v3" / "lint_cases.py",
            TRACK_B / "pipelines" / "l23_v3" / "tag_ad_difficulty.py",
            TRACK_B / "v4_pipeline" / "run_ab50_v41_5cases.py",
        ]
        for p in removed_paths:
            self.assertFalse(p.exists(), f"Legacy file should be removed: {p}")

        forbidden = ("/data/aizoo", "/home/aizoo", "track_B_beta", "142.252.")
        for py in E2E_ROOT.rglob("*.py"):
            if py.name == Path(__file__).name:
                continue
            txt = py.read_text(encoding="utf-8")
            for tok in forbidden:
                self.assertNotIn(tok, txt, f"Hardcoded host token {tok!r} found in {py}")


if __name__ == "__main__":
    unittest.main()
