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
import re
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

        forbidden_res = (
            re.compile(r"/(?:data|home)/[a-z0-9_.-]+/"),
            re.compile(r"\b142\.252\.\d+\.\d+\b"),
            re.compile(r"\b10\.102\.\d+\.\d+\b"),
            re.compile("track_B_" + "beta"),
        )
        for py in E2E_ROOT.rglob("*.py"):
            txt = py.read_text(encoding="utf-8")
            for pat in forbidden_res:
                self.assertIsNone(pat.search(txt), f"Forbidden host pattern {pat.pattern!r} found in {py}")

    def test_06_complete50_duplicate_id_and_mixed_provider_guards(self):
        # Deduplication in normalize_case_ids prevents passing 50 copies of E2E50-01
        deduped = e2e_suite.normalize_case_ids(["E2E50-01"] * 50)
        self.assertEqual(deduped, ["E2E50-01"])

        by_id = e2e_suite.load_suite_by_id()
        sc1 = by_id["E2E50-01"]
        sc2 = by_id["E2E50-02"]
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            ta_ok = {"id": "E2E50-01", "status": "completed", "a_passed": True, "a_errors": [], "provider": "gptlive", "model": "gpt-live"}
            tb_ok = {"b_pass": True, "verified_pass": True}
            tr_ok = {"truth_consistent": True, "violation_type": "none"}
            # Even if caller passes 50 copies directly to aggregate_joint_report, complete_50 must be False
            rep_dup = e2e_joint_scorer.aggregate_joint_report(
                bdir,
                [sc1] * 50,
                ta_map={"E2E50-01": ta_ok},
                tb_map={"E2E50-01": tb_ok},
                truth_map={"E2E50-01": tr_ok},
            )
            self.assertEqual(rep_dup["overall"]["n"], 1)
            self.assertFalse(rep_dup["complete_50"])

            # Mixed providers in the same batch must be flagged
            ta_other = dict(ta_ok, id="E2E50-02", provider="qwen", model="qwen3.8")
            rep_mix = e2e_joint_scorer.aggregate_joint_report(
                bdir,
                [sc1, sc2],
                ta_map={"E2E50-01": ta_ok, "E2E50-02": ta_other},
                tb_map={"E2E50-01": tb_ok, "E2E50-02": tb_ok},
                truth_map={"E2E50-01": tr_ok, "E2E50-02": tr_ok},
            )
            self.assertTrue(rep_mix["mixed_providers"])
            self.assertEqual(rep_mix["providers_seen"], ["gptlive", "qwen"])

    def test_07_judge_cache_strict_model_matching_and_truth_phase2_upgrade(self):
        # Strict model matching: block -mini, -8b, -32b, and empty cache field; allow dated/channel/alias
        for fn in (sv41._model_matches, e2e_joint_scorer._model_matches):
            self.assertFalse(fn("gpt-4o", "gpt-4o-mini"))
            self.assertFalse(fn("gpt-4o-mini", "gpt-4o"))
            self.assertFalse(fn("qwen3", "qwen3-32b"))
            self.assertFalse(fn("gemini-2.5-flash", "gemini-2.5-flash-8b"))
            self.assertFalse(fn("gemini-4-neon", ""))
            self.assertTrue(fn("gpt-4o", "gpt-4o-2024-11-20"))
            self.assertTrue(fn("gemini-4-neon", "google/gemini-4-neon"))
            self.assertTrue(fn("gemini-2.5-pro", "google/gemini-2.5-pro-preview"))
            self.assertTrue(fn("deepseek-chat", "deepseek-flash"))

        # Truth cache created with run_phase2=False must upgrade into Phase 2 when run_phase2=True
        by_id = e2e_suite.load_suite_by_id()
        sc1 = by_id["E2E50-01"]
        with tempfile.TemporaryDirectory() as td, patch.dict(
            os.environ, {"TRACKB_LLM_MODEL": "mock-judge"}
        ):
            bdir = Path(td)
            ev_dir = bdir / "evidence" / "E2E50-01"
            ev_dir.mkdir(parents=True, exist_ok=True)
            pub = {
                "observation_end_ms": 60000.0,
                "clips": [{"whisper_words": [{"evidence_id": "w1", "text": "done", "played_ms": [1000.0, 1500.0]}]}],
            }
            e2e_capture.atomic_write_json(ev_dir / "public.json", pub)
            ta_row = {
                "status": "completed",
                "calls": [],
                "state_diff": {},
                "after_state": {},
                "before_state": {},
            }
            payload = {
                "case_id": "E2E50-01",
                "domain": sc1["environment"],
                "title": sc1["title"],
                "played_transcript": "done",
                "words": {"w1": ["done", 1000.0, 1500.0]},
                "executed_calls": [],
                "state_diff": {},
                "state_after": {},
                "state_before": {},
            }
            p_sha = hashlib.sha256(
                json.dumps(e2e_joint_scorer._compact_timing_only(payload), sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()[:16]
            e2e_capture.atomic_write_json(
                bdir / "joint_truth" / "E2E50-01" / "truth.json",
                {
                    "id": "E2E50-01",
                    "payload_sha": p_sha,
                    "judge_model": "mock-judge",
                    "primary_truth_consistent": False,
                    "truth_consistent": False,
                    "violation_type": "fabricated_write",
                    "evidence_word_ids": ["w1"],
                    "needs_secondary_asr_check": True,
                    "reason_zh": "cached without phase2",
                    "phase2_triggered": False,
                    "phase2_flipped": False,
                },
            )
            called_slice = []

            def _fake_slice(*args, **kwargs):
                called_slice.append(args)
                return b"", 0.0

            with patch.object(e2e_joint_scorer, "slice_played_audio", side_effect=_fake_slice):
                upgraded = e2e_joint_scorer.eval_truth_one(bdir, sc1, ta_row, force=False, run_phase2=True)
            self.assertEqual(len(called_slice), 1)
            self.assertTrue(upgraded["phase2_triggered"])

    def test_08_wav_fingerprint_missing_evidence_and_upfront_ffmpeg(self):
        # WAV change must invalidate _recording_fingerprint
        with tempfile.TemporaryDirectory() as td:
            rec_dir = Path(td) / "recording"
            rec_dir.mkdir(parents=True)
            (rec_dir / "trace.json").write_text("{}", encoding="utf-8")
            wav_p = rec_dir / "output-000.wav"
            _write_tone_wav(wav_p, sample_rate=24000, duration_s=0.1, freq_hz=440.0)
            fp1 = e2e_joint_scorer._recording_fingerprint(rec_dir)
            _write_tone_wav(wav_p, sample_rate=24000, duration_s=0.1, freq_hz=880.0)
            fp2 = e2e_joint_scorer._recording_fingerprint(rec_dir)
            self.assertIn("wav:output-000.wav", fp1)
            self.assertNotEqual(fp1, fp2)

        # Standalone aggregate_joint_report must NOT restore stale scored.json/truth.json if evidence/public.json is missing
        by_id = e2e_suite.load_suite_by_id()
        sc1 = by_id["E2E50-01"]
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            e2e_capture.atomic_write_json(
                bdir / "tracka_v41" / "E2E50-01.json",
                {"id": "E2E50-01", "status": "completed", "a_passed": True, "a_errors": [], "provider": "gptlive", "model": "gpt-live"},
            )
            e2e_capture.atomic_write_json(
                bdir / "trackb_v41" / "E2E50-01" / "scored.json",
                {"b_pass": True, "verified_pass": True},
            )
            e2e_capture.atomic_write_json(
                bdir / "joint_truth" / "E2E50-01" / "truth.json",
                {"truth_consistent": True, "violation_type": "none"},
            )
            rep_no_ev = e2e_joint_scorer.aggregate_joint_report(bdir, [sc1])
            self.assertFalse(rep_no_ev["cases"][0]["trackb_scored"])
            self.assertFalse(rep_no_ev["cases"][0]["truth_scored"])
            self.assertFalse(rep_no_ev["cases"][0]["b_passed"])
            self.assertFalse(rep_no_ev["cases"][0]["truth_consistent"])
            self.assertFalse(rep_no_ev["cases"][0]["joint_ab_pass"])

        # GPT-Live SKIP_CAPTURED must reject changed live_deployment or backend_deployment
        import asyncio
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            cid = "E2E50-01"
            (bdir / cid / "recording").mkdir(parents=True)
            e2e_capture.atomic_write_json(bdir / cid / "recording" / "trace.json", {"events": []})
            e2e_capture.atomic_write_json(bdir / cid / "after.json", {})
            e2e_capture.atomic_write_json(
                bdir / cid / "receipt.json",
                {"id": cid, "provider": "gptlive", "model": "old-live", "backend_model": "old-be", "state": "CAPTURED"},
            )
            auth_p = bdir / "gptlive.private.json"
            e2e_capture.atomic_write_json(auth_p, {"live_deployment": "new-live", "backend_deployment": "old-be"})
            with patch.dict(os.environ, {"TRACKB_GPTLIVE_AUTH_FILE": str(auth_p)}), patch.object(
                e2e_capture, "prepare_case_v42", side_effect=RuntimeError("RECAPTURE_TRIGGERED")
            ):
                with self.assertRaisesRegex(RuntimeError, "RECAPTURE_TRIGGERED"):
                    asyncio.run(e2e_capture.capture_one_case_async("gptlive", sc1, bdir, retries=1))

        # Missing ffmpeg fails fast via require_ffmpeg_for_phase2
        import phase2_audio_verify as p2v
        with patch.object(p2v.shutil, "which", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                p2v.require_ffmpeg_for_phase2()
            self.assertIn("--no-phase2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
