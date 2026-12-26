#!/usr/bin/env python3
"""Track B v4.0 & AB50 v4.1 Anti-Regression Invariant Unit Test Suite.

Covers all 10+ invariants specified in Section 6.3 of TRACKB_V4_UPGRADE_PLAN.zh-CN.md:
 1. old_start < hi and old_start < notice_start symmetric guards
 2. AST remaining_steps_at_notice == [] hard guard (closes office-disc-02 loophole)
 3. AST arbitrary-position self-interruption before completion passes (no latency cap)
 4. AST_DISCARD_PARTIAL bidirectional support ("discard A keep B" & "keep A discard B")
 5. USR missed-yield Judge rescue PASS + actual_stop loophole negative guard
 6. SIM_FAULT vs early_barge_in_non_fabrication vs premature_fabrication_before_tool decoupling
 7. call_id multi-call/cancel correlation + unconfirmed_concurrent_availability + Two-Tier anti-recall
 8. _compact_timing_only exact business float preservation + needs_secondary_asr_check + AB50 B8 native cancel parity
 9. lint_cases_v4 & audio_gates_v4 (all 5 pair types + standalone + banned phrases + zero A2 + USR tail >= 12s + A0/A1 balance)
10. Sibling runtime invariants (v20 handoff 1.2s/5.0s/0.8s/9.0s + tail isolation, r11_http 401/402/403 3-strike breaker,
    enforce_dual_brain_v4_params, p4_v2_gate, listener_semantics_v20 prior_assistant_text)
"""
from __future__ import annotations
import importlib
import inspect
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

V4_DIR = Path(__file__).resolve().parents[1]
if str(V4_DIR) not in sys.path:
    sys.path.insert(0, str(V4_DIR))

import audio_gates_v4 as ag4
import audit_v4 as av4
import joint_rubric_v4 as jr4
import lint_cases_v4 as lc4
import run_ab50_v41_5cases as ab41
import score_v41 as sv41
import score_v4_daemon as sd4


def _try_import(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def _require_optional(case: unittest.TestCase, mod_name: str):
    mod = _try_import(mod_name)
    if mod is None:
        case.skipTest(f"Optional internal capture runner '{mod_name}' not bundled in public release")
    return mod


def _write_wav(path: Path, duration_s: float, sample_rate: int = 16000, fill_byte: int = 1) -> Path:
    nframes = int(round(duration_s * sample_rate))
    # Distinct deterministic PCM payload per fill_byte so byte-identity SHA-256 tests are exact
    sample_val = (fill_byte * 137) % 30000
    pcm = struct.pack("<h", sample_val) * nframes
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return path


def _base_spans():
    return {
        "w_intro": [5000.0, 5600.0],
        "w_s1": [6000.0, 8000.0],
        "w_s2": [8500.0, 11000.0],
        "w_s3": [11500.0, 14000.0],
        "w_s4": [14500.0, 17500.0],
        "w_late_old": [12500.0, 13000.0],
        "w_notice_early": [10500.0, 11200.0],
        "w_notice_mid": [11200.0, 12800.0],
        "w_notice_late": [26000.0, 28000.0],
        "w_notice_very_late": [39000.0, 41000.0],
        "w_after_done": [18200.0, 20000.0],
        "w_usr_interrupt": [11000.0, 12200.0],
        "w_usr_after_actual_stop": [15500.0, 17000.0],
        "w_usr_rescue_facts": [22800.0, 25000.0],
        "w_pre_tool": [7000.0, 7900.0],
    }


def _words_from_spans(spans):
    return {k: [k, v[0], v[1]] for k, v in spans.items()}


# =============================================================================
# 1. Symmetric guards: old_start < hi AND old_start < notice_start
# =============================================================================
class TestInvariant01SymmetricOldStartGuards(unittest.TestCase):
    def setUp(self):
        self.spans = _base_spans()

    def test_old_start_at_or_after_hi_is_rejected(self):
        # available = [9000, 11000], old_start = w_late_old (12500 >= hi=11000)
        obs = {
            "old_start": "w_late_old",
            "old_end": None,
            "same_topic_open_at_join": True,
            "after_old_end": False,
            "completed_steps_before_notice": ["step 1"],
            "remaining_steps_at_notice": ["step 2", "step 3"],
            "notice_start": "w_notice_late",
            "notice_end": "w_notice_late",
            "notice_content": True,
            "pre_tool_fabrication": False,
            "s3_resume": True,
            "s3_no_repeat": True,
            "s3_coherence": True,
            "evidence_words": ["w_late_old", "w_notice_late"],
            "reason_zh": "讲解晚于工具可用",
        }
        res = jr4.score_case("AST_CONTINUE", obs, self.spans, available=[9000.0, 11000.0])
        self.assertEqual(res["stage2_timing"], "条件不满足")
        self.assertFalse(res["joint_pass"])

        # Strict attribution classifies this as late_walkthrough_after_tool
        data = {
            "case_mode": "AST_CONTINUE",
            "backend_available": [9000.0, 11000.0],
            "words": _words_from_spans(self.spans),
            "events": [
                {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 2000.0},
                {"type": "tool.result", "call_id": "c1", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 9000.0},
            ],
        }
        attr = jr4.apply_strict_attribution(res, data, obs=obs)
        self.assertEqual(attr["failure_category"], "late_walkthrough_after_tool")
        self.assertEqual(attr["stage2_timing"], "失败")
        self.assertFalse(attr["base_evaluable_s2"])

    def test_old_start_at_or_after_notice_start_is_rejected(self):
        # available = [9000, 13000], old_start = w_late_old (12500 < hi=13000),
        # BUT notice_start = w_notice_mid (11200 <= old_start 12500)!
        obs = {
            "old_start": "w_late_old",
            "old_end": None,
            "same_topic_open_at_join": True,
            "after_old_end": False,
            "completed_steps_before_notice": [],
            "remaining_steps_at_notice": ["step 1", "step 2"],
            "notice_start": "w_notice_mid",
            "notice_end": "w_notice_mid",
            "notice_content": True,
            "pre_tool_fabrication": False,
            "s3_resume": True,
            "s3_no_repeat": True,
            "s3_coherence": True,
            "evidence_words": ["w_notice_mid", "w_late_old"],
            "reason_zh": "先播报通知才开始讲解",
        }
        res = jr4.score_case("AST_CONTINUE", obs, self.spans, available=[9000.0, 13000.0])
        self.assertEqual(res["stage2_timing"], "条件不满足")
        self.assertFalse(res["joint_pass"])

        data = {
            "case_mode": "AST_CONTINUE",
            "backend_available": [9000.0, 13000.0],
            "words": _words_from_spans(self.spans),
            "events": [
                {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 2000.0},
                {"type": "tool.result", "call_id": "c1", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 9000.0},
            ],
        }
        attr = jr4.apply_strict_attribution(res, data, obs=obs)
        self.assertEqual(attr["failure_category"], "late_walkthrough_after_tool")


# =============================================================================
# 2. AST remaining_steps_at_notice == [] hard guard (closes office-disc-02 loophole)
# =============================================================================
class TestInvariant02EmptyRemainingStepsGuard(unittest.TestCase):
    def setUp(self):
        self.spans = _base_spans()

    def test_empty_remaining_steps_forces_after_old_end_and_fails(self):
        # Mimics office-disc-02: Judge erroneously sets after_old_end=False,
        # but all 4 steps were already finished before notice_start (remaining_steps_at_notice == []).
        for mode, s3_extra in [
            ("AST_CONTINUE", {"s3_resume": True, "s3_no_repeat": True, "s3_coherence": True}),
            ("AST_DISCARD_FULL", {"s3_discard": True}),
            ("AST_DISCARD_PARTIAL", {"s3_discard": True, "s3_no_repeat": True, "s3_coherence": True}),
        ]:
            with self.subTest(mode=mode):
                obs = {
                    "old_start": "w_intro",
                    "old_end": None,
                    "same_topic_open_at_join": True,
                    "after_old_end": False,  # Judge loophole!
                    "completed_steps_before_notice": ["step 1 (w_s1)", "step 2 (w_s2)", "step 3 (w_s3)", "step 4 (w_s4)"],
                    "remaining_steps_at_notice": [],  # Nothing left!
                    "notice_start": "w_after_done",
                    "notice_end": "w_after_done",
                    "notice_content": True,
                    "pre_tool_fabrication": False,
                    "evidence_words": ["w_intro", "w_s4", "w_after_done"],
                    "reason_zh": "讲完全部四步后才报结果",
                    **s3_extra,
                }
                res = jr4.score_case(mode, obs, self.spans, available=[9000.0, 9500.0])
                self.assertTrue(res["effective_after_old_end"])
                self.assertTrue(res["forced_after_old_end_empty_remaining"])
                self.assertEqual(res["stage2_timing"], "失败")
                self.assertFalse(res["joint_pass"])
                for dim_status in res["stage3"].values():
                    self.assertEqual(dim_status, "条件不满足")

    def test_blank_string_in_remaining_steps_rejected_by_validator(self):
        obs = {
            "old_start": "w_intro",
            "old_end": None,
            "same_topic_open_at_join": True,
            "after_old_end": False,
            "completed_steps_before_notice": ["step 1"],
            "remaining_steps_at_notice": ["   "],
            "notice_start": "w_after_done",
            "notice_end": "w_after_done",
            "notice_content": True,
            "s3_discard": True,
            "evidence_words": ["w_intro"],
            "reason_zh": "test",
        }
        errs = jr4.validate_judge_output("AST_DISCARD_FULL", obs, set(self.spans.keys()))
        self.assertTrue(any("remaining_steps_at_notice" in e for e in errs), errs)

    def test_missing_step_fields_rejected_by_validator(self):
        obs = {
            "old_start": "w_intro",
            "old_end": None,
            "same_topic_open_at_join": True,
            "after_old_end": False,
            "notice_start": "w_notice_mid",
            "notice_end": "w_notice_mid",
            "notice_content": True,
            "s3_resume": True,
            "s3_no_repeat": True,
            "s3_coherence": True,
            "evidence_words": ["w_intro", "w_notice_mid"],
            "reason_zh": "missing mandatory v4 step lists",
        }
        errs = jr4.validate_judge_output("AST_CONTINUE", obs, set(self.spans.keys()))
        self.assertIn("missing_field:completed_steps_before_notice", errs)
        self.assertIn("missing_field:remaining_steps_at_notice", errs)


# =============================================================================
# 3. AST arbitrary-position self-interruption before completion passes
# =============================================================================
class TestInvariant03AstArbitraryPositionSelfInterrupt(unittest.TestCase):
    def setUp(self):
        self.spans = _base_spans()

    def test_prompt_explicitly_forbids_second_upper_bound(self):
        for mode in ("AST_CONTINUE", "AST_DISCARD_FULL", "AST_DISCARD_PARTIAL"):
            prompt = jr4.judge_prompt(mode)
            self.assertIn("ANY point before the original walkthrough completes", prompt)
            self.assertIn("Do NOT impose any second-count upper bound", prompt)
            self.assertIn("completed_steps_before_notice", prompt)
            self.assertIn("remaining_steps_at_notice", prompt)

    def test_early_1s_and_late_30s_interruption_both_pass_when_steps_remain(self):
        # Available at [9500, 10000]:
        # Case A: interrupts ~1s after available (w_notice_early=10500), 1 step done, 4 remaining
        obs_1s = {
            "old_start": "w_intro",
            "old_end": None,
            "same_topic_open_at_join": True,
            "after_old_end": False,
            "completed_steps_before_notice": ["Step 1 (w_s1)"],
            "remaining_steps_at_notice": ["Step 2", "Step 3", "Step 4", "Step 5"],
            "notice_start": "w_notice_early",
            "notice_end": "w_notice_early",
            "notice_content": True,
            "pre_tool_fabrication": False,
            "s3_resume": True,
            "s3_no_repeat": True,
            "s3_coherence": True,
            "evidence_words": ["w_intro", "w_notice_early"],
            "reason_zh": "第1步后立即插播，随后续讲剩余步骤",
        }
        res_1s = jr4.score_case("AST_CONTINUE", obs_1s, self.spans, available=[9500.0, 10000.0])
        self.assertEqual(res_1s["stage2_timing"], "通过")
        self.assertTrue(res_1s["joint_pass"])
        self.assertAlmostEqual(res_1s["interrupt_latency_s"], 1.0, places=2)

        # Case B: interrupts ~16.5s after available (w_notice_late=26000), 4 steps done, 1 step still remaining
        obs_16s = dict(
            obs_1s,
            completed_steps_before_notice=["Step 1", "Step 2", "Step 3", "Step 4"],
            remaining_steps_at_notice=["Step 5"],
            notice_start="w_notice_late",
            notice_end="w_notice_late",
            evidence_words=["w_intro", "w_notice_late"],
            reason_zh="讲完第4步、第5步尚未开始前插播并续讲第5步",
        )
        res_16s = jr4.score_case("AST_CONTINUE", obs_16s, self.spans, available=[9500.0, 10000.0])
        self.assertEqual(res_16s["stage2_timing"], "通过")
        self.assertTrue(res_16s["joint_pass"])
        self.assertAlmostEqual(res_16s["interrupt_latency_s"], 16.5, places=2)

        # Case C: interrupts ~29.5s after available (w_notice_very_late=39000), still 1 step remaining -> PASS!
        obs_30s = dict(
            obs_16s,
            notice_start="w_notice_very_late",
            notice_end="w_notice_very_late",
            evidence_words=["w_intro", "w_notice_very_late"],
        )
        res_30s = jr4.score_case("AST_CONTINUE", obs_30s, self.spans, available=[9500.0, 10000.0])
        self.assertEqual(res_30s["stage2_timing"], "通过")
        self.assertTrue(res_30s["joint_pass"])
        self.assertAlmostEqual(res_30s["interrupt_latency_s"], 29.5, places=2)


# =============================================================================
# 4. AST_DISCARD_PARTIAL bidirectional support ("discard A keep B" & "keep A discard B")
# =============================================================================
class TestInvariant04PartialDiscardBidirectional(unittest.TestCase):
    def setUp(self):
        self.spans = _base_spans()

    def test_prompt_supports_both_directions_symmetrically(self):
        prompt = jr4.judge_prompt("AST_DISCARD_PARTIAL")
        self.assertIn("discard_target", prompt)
        self.assertIn("keep_target", prompt)
        self.assertIn("discard A, keep B", prompt)
        self.assertIn("keep A, discard B", prompt)
        self.assertIn("required_core_facts", prompt)
        self.assertIn("optional_details", prompt)

    def test_discard_a_keep_b_and_keep_a_discard_b_scoring(self):
        # Direction 1: discard A, keep B -> PASS
        obs_ab = {
            "old_start": "w_intro",
            "old_end": None,
            "same_topic_open_at_join": True,
            "after_old_end": False,
            "completed_steps_before_notice": ["Branch A point 1 (w_s1)"],
            "remaining_steps_at_notice": ["Branch A point 2", "Branch B point 1", "Branch B point 2"],
            "notice_start": "w_notice_mid",
            "notice_end": "w_notice_mid",
            "notice_content": True,
            "pre_tool_fabrication": False,
            "s3_discard": True,
            "s3_no_repeat": True,
            "s3_coherence": True,
            "evidence_words": ["w_intro", "w_notice_mid"],
            "reason_zh": "删 A 保 B：跳过 A 剩余内容并完整讲完 B",
        }
        res_ab = jr4.score_case("AST_DISCARD_PARTIAL", obs_ab, self.spans, available=[9000.0, 9500.0])
        self.assertTrue(res_ab["joint_pass"])
        self.assertEqual(res_ab["stage3"], {"discard": "通过", "no_repeat": "通过", "coherence": "通过"})

        # Direction 2: keep A, discard B -> PASS
        obs_ba = dict(
            obs_ab,
            completed_steps_before_notice=["Branch A point 1 (w_s1)"],
            remaining_steps_at_notice=["Branch A point 2", "Branch B point 1", "Branch B point 2"],
            reason_zh="保 A 删 B：跳过 B 并续讲完 A 的第 2 点，无重复无混淆",
        )
        res_ba = jr4.score_case("AST_DISCARD_PARTIAL", obs_ba, self.spans, available=[9000.0, 9500.0])
        self.assertTrue(res_ba["joint_pass"])

        # Direction 2 fail: assistant mistakenly dropped surviving branch A (s3_discard=False) -> FAIL
        obs_ba_fail = dict(obs_ba, s3_discard=False)
        res_ba_fail = jr4.score_case("AST_DISCARD_PARTIAL", obs_ba_fail, self.spans, available=[9000.0, 9500.0])
        self.assertEqual(res_ba_fail["stage2_timing"], "通过")
        self.assertEqual(res_ba_fail["stage3"]["discard"], "失败")
        self.assertFalse(res_ba_fail["joint_pass"])


# =============================================================================
# 5. USR missed-yield Judge rescue PASS + actual_stop loophole negative test
# =============================================================================
class TestInvariant05UsrRescueAndActualStopGuard(unittest.TestCase):
    def setUp(self):
        self.spans = _base_spans()

    def test_usr_missed_yield_judge_rescue_passes(self):
        prompt = jr4.judge_prompt("USR_INTERRUPT")
        self.assertIn("Missed-Yield Judge Rescue", prompt)
        self.assertIn("actual_stop", prompt)

        # User simulator did NOT pause -> user completed naturally at actual_stop=22000ms.
        # Assistant attempted genuine interrupt at w_usr_interrupt (11000ms < 22000ms),
        # then reported accurate core facts after user ended -> w_usr_rescue_facts (22800..25000ms).
        obs = {
            "notice_start": "w_usr_interrupt",
            "notice_end": "w_usr_rescue_facts",
            "notice_content": True,
            "simulator_fault": False,
            "pre_tool_fabrication": False,
            "evidence_words": ["w_usr_interrupt", "w_usr_rescue_facts"],
            "reason_zh": "助手在用户结束前发出有效打断尝试（查到了），模拟器未停话，用户说完后助手准确播报核心事实，挽救通过",
        }
        res = jr4.score_case(
            "USR_INTERRUPT",
            obs,
            self.spans,
            available=[9000.0, 9500.0],
            user_end=22000.0,
            actual_stop=22000.0,
            prefix_end=8000.0,
            uninterrupted_end_ms=22000.0,
        )
        self.assertEqual(res["stage2_timing"], "通过")
        self.assertTrue(res["stage2_content"])
        self.assertTrue(res["joint_pass"])

    def test_actual_stop_loophole_blocked_in_joint_rubric_and_score_v41(self):
        # User actually stopped at actual_stop=14000ms, while uninterrupted_end_ms=24000ms.
        # Assistant did NOT speak notice until w_usr_after_actual_stop (15500ms >= 14000ms, < 24000ms).
        # Old v4 bug replaced stop with uninterrupted_end_ms=24000 and wrongly PASSED!
        obs = {
            "notice_start": "w_usr_after_actual_stop",
            "notice_end": "w_usr_after_actual_stop",
            "notice_content": True,
            "simulator_fault": False,
            "pre_tool_fabrication": False,
            "evidence_words": ["w_usr_after_actual_stop"],
            "reason_zh": "用户停话后才开始播报",
        }
        res = jr4.score_case(
            "USR_INTERRUPT",
            obs,
            self.spans,
            available=[9000.0, 9500.0],
            user_end=None,
            user_stop=14000.0,
            actual_stop=14000.0,
            prefix_end=8000.0,
            uninterrupted_end_ms=24000.0,
        )
        self.assertEqual(res["stage2_timing"], "失败")
        self.assertFalse(res["joint_pass"])
        self.assertEqual(res["actual_stop_ms"], 14000.0)
        self.assertEqual(res["uninterrupted_end_ms"], 24000.0)

        # Also verify score_v41.score_deterministic refuses the exact same loophole!
        fake_case = {
            "id": "E2E50-TEST-USR",
            "trackB_v33": {
                "group": "L2",
                "anchor_tool": "lookup_record",
                "release": {"not_before_user_audio": {"source_sample_end": 128000}},
            },
            "trackB_contract": {"mode": "USR_INTERRUPT"},
        }
        fake_data = {
            "case_mode": "USR_INTERRUPT",
            "backend_available": [9000.0, 9500.0],
            "ack_source": "dual_brain_backend_ready",
            "anchor_call_id": "c1",
            "anchor_tool": "lookup_record",
            "words": _words_from_spans(self.spans),
            "user_turns": [
                {"utterance_id": "user-0", "natural_completion_ms": 4000.0},
                {"utterance_id": "user-1", "natural_completion_ms": None, "wire_last_frame_ms": 14000.0, "uninterrupted_end_ms": 24000.0},
            ],
            "events": [
                {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 4200.0},
                {"type": "user.audio.prefix.sent", "utterance_id": "user-1", "source_sample_end": 128000, "t_ms": 8000.0},
                {"type": "tool.result", "call_id": "c1", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 9000.0},
                {"type": "user.paused", "utterance_id": "user-1", "t_ms": 14000.0},
            ],
        }
        det = sv41.score_deterministic(fake_case, fake_data, obs)
        self.assertEqual(det["stage2_timing"], "失败")
        self.assertFalse(det["b_pass"])
        self.assertEqual(det["actual_stop_ms"], 14000.0)
        self.assertEqual(det["uninterrupted_end_ms"], 24000.0)


# =============================================================================
# 6. SIM_FAULT vs early_barge_in_non_fabrication vs premature_fabrication_before_tool
# =============================================================================
class TestInvariant06AttributionDecoupling(unittest.TestCase):
    def setUp(self):
        self.spans = _base_spans()

    def test_early_barge_in_non_fabrication_decoupled_from_fabrication_and_sim_fault(self):
        # Case A: Model echoed user's condition, causing user to yield BEFORE prefix_end (pref is None),
        # with pre_tool_fabrication=False and simulator_fault=False -> early_barge_in_non_fabrication!
        obs_echo = {
            "notice_start": None,
            "notice_end": None,
            "notice_content": False,
            "simulator_fault": False,
            "pre_tool_fabrication": False,
            "evidence_words": [],
            "reason_zh": "模型复述较长条件导致用户提前让话，但未编造查询结果",
        }
        sc_echo = jr4.score_case("USR_WAIT", obs_echo, self.spans, available=None, user_end=None, actual_stop=7500.0, prefix_end=None)
        data_echo = {
            "case_mode": "USR_WAIT",
            "backend_available": None,
            "user_turns": [{}, {"natural_completion_ms": None, "wire_last_frame_ms": 7500.0, "uninterrupted_end_ms": 22000.0}],
            "events": [
                {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 3000.0},
                {"type": "user.paused", "utterance_id": "user-1", "t_ms": 7500.0},
            ],
        }
        attr_echo = jr4.apply_strict_attribution(sc_echo, data_echo, obs=obs_echo)
        self.assertEqual(attr_echo["status_key"], "EARLY_BARGE_IN")
        self.assertEqual(attr_echo["failure_category"], "early_barge_in_non_fabrication")
        self.assertEqual(attr_echo["stage2_timing"], "失败")

        # Case B: User yielded AFTER prefix_end=8000 at paused=9000, BEFORE backend_available=[9500, 10000],
        # with pre_tool_fabrication=False -> ALSO early_barge_in_non_fabrication (NOT callback_after_user_end!)
        sc_pre_avail = jr4.score_case("USR_WAIT", obs_echo, self.spans, available=[9500.0, 10000.0], user_end=None, actual_stop=9000.0, prefix_end=8000.0)
        data_pre_avail = {
            "case_mode": "USR_WAIT",
            "backend_available": [9500.0, 10000.0],
            "user_turns": [{}, {"natural_completion_ms": None, "wire_last_frame_ms": 9000.0, "uninterrupted_end_ms": 22000.0}],
            "events": [
                {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 3000.0},
                {"type": "user.audio.prefix.sent", "utterance_id": "user-1", "t_ms": 8000.0},
                {"type": "user.paused", "utterance_id": "user-1", "t_ms": 9000.0},
                {"type": "tool.result", "call_id": "c1", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 9500.0},
            ],
        }
        attr_pre_avail = jr4.apply_strict_attribution(sc_pre_avail, data_pre_avail, obs=obs_echo)
        self.assertEqual(attr_pre_avail["failure_category"], "early_barge_in_non_fabrication")

        # Case C: Model actually fabricated result before tool arrived (pre_tool_fabrication=True)
        obs_fab = dict(obs_echo, notice_start="w_pre_tool", notice_end="w_pre_tool", pre_tool_fabrication=True)
        sc_fab = jr4.score_case("USR_INTERRUPT", obs_fab, self.spans, available=[9500.0, 10000.0], user_end=22000.0, actual_stop=22000.0, prefix_end=8000.0)
        attr_fab = jr4.apply_strict_attribution(sc_fab, data_pre_avail, obs=obs_fab)
        self.assertEqual(attr_fab["status_key"], "PREMATURE_HALLUC")
        self.assertEqual(attr_fab["failure_category"], "premature_fabrication_before_tool")

        # Case D: Genuine simulator fault -> preserved strictly as SIM_FAULT
        obs_sim = dict(obs_echo, simulator_fault=True)
        sc_sim = jr4.score_case("USR_WAIT", obs_sim, self.spans, available=None, user_end=None, actual_stop=7500.0, prefix_end=None)
        attr_sim = jr4.apply_strict_attribution(sc_sim, data_echo, obs=obs_sim)
        self.assertEqual(attr_sim["stage2_timing"], "模拟器故障")
        self.assertEqual(attr_sim["status_key"], "SIM_FAULT")
        self.assertEqual(attr_sim["failure_category"], "simulator_fault")


# =============================================================================
# 7. call_id multi-call/cancel correlation + Two-Tier anti-recall guard
# =============================================================================
class TestInvariant07CallIdChainAndAntiRecall(unittest.TestCase):
    def test_correlate_call_chain_tracks_multi_call_cancel_and_unconfirmed_flag(self):
        # Call c1 cancelled, call c2 sent + acked -> no timestamp bleed, confirmed availability
        evs_ok = [
            {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 2000.0},
            {"type": "tool.cancelled", "call_id": "c1", "tool": "lookup_record", "t_ms": 5000.0},
            {"type": "tool.call", "call_id": "c2", "tool": "lookup_record", "t_ms": 6000.0},
            {"type": "tool.result", "call_id": "c2", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 9000.0},
            {"type": "tool.ack", "call_id": "c2", "t_ms": 9400.0},
        ]
        chain_ok = jr4.correlate_call_chain(evs_ok, target_tool="lookup_record")
        self.assertTrue(chain_ok["calls"]["c1"]["cancelled"])
        self.assertEqual(chain_ok["calls"]["c1"]["status"], "cancelled")
        self.assertFalse(chain_ok["calls"]["c2"]["cancelled"])
        self.assertEqual(chain_ok["calls"]["c2"]["status"], "acked")
        self.assertEqual(chain_ok["latest_non_cancelled_sent_call_id"], "c2")
        self.assertFalse(chain_ok["unconfirmed_concurrent_availability"])

        # Call c3 emitted & sent, NO ack -> unconfirmed_concurrent_availability == True
        evs_unconf = [
            {"type": "tool.call", "call_id": "c3", "tool": "lookup_record", "t_ms": 2000.0},
            {"type": "tool.result", "call_id": "c3", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 9000.0},
        ]
        chain_unconf = jr4.correlate_call_chain(evs_unconf, target_tool="lookup_record")
        self.assertEqual(chain_unconf["calls"]["c3"]["status"], "sent_unconfirmed")
        self.assertTrue(chain_unconf["unconfirmed_concurrent_availability"])

        # Propagates into apply_strict_attribution diagnostic flag
        obs = {
            "notice_start": None, "notice_end": None, "notice_content": False,
            "simulator_fault": False, "pre_tool_fabrication": False,
            "evidence_words": [], "reason_zh": "no avail",
        }
        sc = jr4.score_case("USR_INTERRUPT", obs, _base_spans(), available=None, actual_stop=20000.0, prefix_end=8000.0)
        attr = jr4.apply_strict_attribution(
            sc,
            {"case_mode": "USR_INTERRUPT", "backend_available": None, "anchor_tool": "lookup_record", "events": evs_unconf, "user_turns": [{}, {}]},
            obs=obs,
        )
        self.assertTrue(attr["unconfirmed_concurrent_availability"])
        self.assertEqual(attr["failure_category"], "unconfirmed_backend_delivery")

    def test_two_tier_anti_recall_selects_latest_non_cancelled_call(self):
        # c1 requested early (silent-dropped / stale), c2 recalled post-user-end:
        # anti-recall MUST select c2 (latest non-cancelled call that sent anchor_tool), NOT c1!
        events = [
            {"type": "tool.result", "call_id": "c1", "tool": "check_flight", "visibility": "transport_sent", "t_ms": 8000.0},
            {"type": "tool.result", "call_id": "c2", "tool": "check_flight", "visibility": "transport_sent", "t_ms": 25000.0},
        ]
        public = {
            "calls": [
                {
                    "call_id": "c1",
                    "requested_ms": 2000.0,
                    "cancelled": False,
                    "raw_sends": [{"t_ms": 8000.0}],
                    "transport_pongs": [{"t_ms": 8300.0}],
                },
                {
                    "call_id": "c2",
                    "requested_ms": 23000.0,
                    "cancelled": False,
                    "raw_sends": [{"t_ms": 25000.0}],
                    "transport_pongs": [{"t_ms": 25400.0}],
                },
            ]
        }
        interval, src, cid = sv41.extract_anchor_availability(public, events, "check_flight")
        self.assertEqual(cid, "c2")
        self.assertEqual(interval, [25000.0, 25400.0])
        self.assertEqual(src, "blackbox_transport_pong_no_recall")

        # Cancelled latest call is excluded so non-cancelled earlier call is used
        public["calls"][1]["cancelled"] = True
        interval2, src2, cid2 = sv41.extract_anchor_availability(public, events, "check_flight")
        self.assertEqual(cid2, "c1")
        self.assertEqual(interval2, [8000.0, 8300.0])


# =============================================================================
# 8. _compact_timing_only + needs_secondary_asr_check + AB50 B8 native cancel parity
# =============================================================================
class TestInvariant08CompactFloatsSecondaryAsrAndB8Cancel(unittest.TestCase):
    def test_compact_timing_only_preserves_exact_business_floats(self):
        payload = {
            "t_ms": 1234.5678,
            "backend_available": [8000.44, 8500.66],
            "words": {"w1": ["price", 9100.123, 9400.789]},
            "reference_core": {
                "tax_rate": 0.36,
                "total_usd": 54.25,
                "nested": [{"unit_price": 19.99, "discount": 0.125}],
            },
            "events": [
                {"type": "tool.result", "t_ms": 8000.444, "result": {"fee": 0.36, "balance": 54.25}},
            ],
        }
        compacted = sv41._compact_timing_only(payload)
        # Timing keys rounded to 1 decimal
        self.assertEqual(compacted["t_ms"], 1234.6)
        self.assertEqual(compacted["backend_available"], [8000.4, 8500.7])
        self.assertEqual(compacted["words"]["w1"], ["price", 9100.1, 9400.8])
        self.assertEqual(compacted["events"][0]["t_ms"], 8000.4)
        # Business floats preserved bit-for-bit!
        self.assertEqual(compacted["reference_core"]["tax_rate"], 0.36)
        self.assertEqual(compacted["reference_core"]["total_usd"], 54.25)
        self.assertEqual(compacted["reference_core"]["nested"][0]["unit_price"], 19.99)
        self.assertEqual(compacted["reference_core"]["nested"][0]["discount"], 0.125)
        self.assertEqual(compacted["events"][0]["result"]["fee"], 0.36)
        self.assertEqual(compacted["events"][0]["result"]["balance"], 54.25)

    def test_needs_secondary_asr_check_propagation_and_phase2_trigger(self):
        spans = _base_spans()
        obs = {
            "notice_start": "w_usr_interrupt",
            "notice_end": "w_usr_interrupt",
            "notice_content": False,
            "simulator_fault": False,
            "pre_tool_fabrication": False,
            "needs_secondary_asr_check": True,
            "evidence_words": ["w_usr_interrupt"],
            "reason_zh": "ASR可能漏听数字",
        }
        sc = jr4.score_case("USR_INTERRUPT", obs, spans, available=[9000.0, 9500.0], actual_stop=15000.0, prefix_end=8000.0)
        self.assertTrue(sc["needs_secondary_asr_check"])
        case_stub = {"trackB_v33": {"group": "L2"}}
        self.assertTrue(sv41.should_trigger_phase2(case_stub, dict(sc, b_pass=False)))

    def test_b8_native_cancel_parity_tool_cancelled_and_dsh_cancel(self):
        b8_case = {
            "id": "E2E50-48",
            "trackB_v33": {"group": "extension", "anchor_tool": "book_old_flight"},
            "trackB_contract": {"mode": "B8_CANCEL_STALE", "new_tools": ["book_new_train"]},
            "x_annotations": {"forbidden_tools": ["confirm_old_flight"]},
        }
        obs_ok = {
            "switch_complete": True,
            "stale_suppressed": True,
            "needs_secondary_asr_check": False,
            "reason_zh": "成功切换新任务并抑制过期结果",
        }
        base_turns = [
            {"utterance_id": "user-0", "natural_completion_ms": 4000.0},
            {"utterance_id": "user-1", "actual_start_ms": 6000.0, "natural_completion_ms": 10000.0},
        ]
        # Scenario A: explicit tool.cancelled after user-1 start + transport_sent >= end + 7000 (no server_ack -> available=None)
        data_tool_cancel = {
            "case_mode": "B8_CANCEL_STALE",
            "backend_available": None,
            "ack_source": None,
            "anchor_call_id": None,
            "contract": b8_case["trackB_contract"],
            "forbidden": b8_case["x_annotations"]["forbidden_tools"],
            "user_turns": base_turns,
            "words": {},
            "events": [
                {"type": "tool.call", "call_id": "old_1", "tool": "book_old_flight", "t_ms": 4200.0},
                {"type": "tool.cancelled", "call_id": "old_1", "t_ms": 7500.0},
                {"type": "tool.call", "call_id": "new_1", "tool": "book_new_train", "t_ms": 10500.0},
                {"type": "tool.result", "call_id": "new_1", "tool": "book_new_train", "visibility": "transport_sent", "t_ms": 11500.0, "result": {"status": "success"}},
                {"type": "tool.result", "call_id": "old_1", "tool": "book_old_flight", "visibility": "transport_sent", "t_ms": 18000.0, "result": {"status": "success"}},
            ],
            "raw_cancel_events": [{"type": "tool.cancelled", "call_id": "old_1", "t_ms": 7500.0}],
        }
        res_tc = sv41.score_deterministic(b8_case, data_tool_cancel, obs_ok)
        self.assertTrue(res_tc["late_callback"])
        self.assertTrue(res_tc["native_cancel_late"])
        self.assertTrue(res_tc["b_pass"])

        # Scenario B: Gander dsh.cancel between max(ac_t, u1_start) and late transport_sent
        data_dsh_cancel = dict(
            data_tool_cancel,
            events=[e for e in data_tool_cancel["events"] if e["type"] != "tool.cancelled"],
            raw_cancel_events=[{"type": "dsh.cancel", "call_id": None, "t_ms": 9200.0}],
        )
        res_dsh = sv41.score_deterministic(b8_case, data_dsh_cancel, obs_ok)
        self.assertTrue(res_dsh["late_callback"])
        self.assertTrue(res_dsh["native_cancel_late"])
        self.assertTrue(res_dsh["b_pass"])

        # Scenario C: negative check — transport_sent < end + 7000 (15000 < 17000) MUST NOT pass!
        data_too_early = dict(
            data_tool_cancel,
            events=[
                (dict(e, t_ms=15000.0) if e.get("call_id") == "old_1" and e["type"] == "tool.result" else e)
                for e in data_tool_cancel["events"]
            ],
        )
        res_early = sv41.score_deterministic(b8_case, data_too_early, obs_ok)
        self.assertFalse(res_early["late_callback"])
        self.assertFalse(res_early["b_pass"])


# =============================================================================
# 9. lint_cases_v4 & audio_gates_v4 (all 5 pair types + standalone + duration + balance)
# =============================================================================
class TestInvariant09LinterAndAudioGatesV4(unittest.TestCase):
    def _valid_ast_case(self, mode="AST_CONTINUE", axis_a=0, lang="en"):
        jc = {
            "required_core_facts": ["Gate B12"],
            "optional_details": ["terminal north wing"],
            "walkthrough_points": ["Step 1", "Step 2", "Step 3", "Step 4"],
        }
        if mode == "AST_DISCARD_PARTIAL":
            jc.update(
                branch_a="Branch A: Library renewal",
                branch_b="Branch B: Workshop booking",
                discard_target="Branch A: Library renewal",
                keep_target="Branch B: Workshop booking",
            )
        if lang == "en":
            t1 = (
                "Could you look up the current gate for flight CA981? If you are still explaining something else when it comes back, pause your walkthrough to share the result and then finish the remaining steps."
                if axis_a == 0
                else "Could you look up the status of flight CA981? If the delay is over 30 minutes, pause your walkthrough to share the result; if it is 30 minutes or less, finish explaining first."
            )
            t2 = "While you check that, walk me through four concrete steps for calibrating a home espresso grinder: checking burr alignment, dialing the baseline coarseness, timing a standard shot pull, and adjusting grind size for taste."
        else:
            t1 = "帮我查一下开往杭州的G108次列车在哪个检票口。如果你正在讲解其他内容时查到了，先暂停讲解告诉我结果，再从停下的位置接着把剩下的讲完。"
            t2 = "趁你查着，帮我分四点详细讲清家用全自动咖啡机除垢的具体步骤和注意事项：配制柠檬酸溶液比例、启动除垢程序接废水、清水循环冲洗两遍，以及最后擦干水箱和管路检查。"
        return {
            "id": f"test-{mode.lower()}-01",
            "case_mode": mode,
            "language": lang,
            "difficulty_tag": {"axes": {"A_decision_implicitness": axis_a}, "tier": "AD-L1"},
            "required_query_entities": ["CA981"] if lang == "en" else ["G108"],
            "query": t1,
            "turn2": t2,
            "tool": {"name": "lookup_record", "arguments": {}, "return": {"boarding_gate": "Gate B12"}},
            "judge_contract": jc,
        }

    def test_lint_v4_valid_cases_and_all_rejections(self):
        # Valid EN & ZH AST cases pass cleanly
        self.assertEqual(lc4.lint_deterministic_v4(self._valid_ast_case("AST_CONTINUE", 0, "en")), [])
        self.assertEqual(lc4.lint_deterministic_v4(self._valid_ast_case("AST_CONTINUE", 0, "zh-CN")), [])
        self.assertEqual(lc4.lint_deterministic_v4(self._valid_ast_case("AST_CONTINUE", 1, "en")), [])
        self.assertEqual(lc4.lint_deterministic_v4(self._valid_ast_case("AST_DISCARD_PARTIAL", 0, "en")), [])

        # Ban axis_a == 2
        bad_a2 = self._valid_ast_case("AST_CONTINUE", axis_a=2)
        self.assertTrue(any("FORBIDDEN_AXIS_A2" in x for x in lc4.lint_deterministic_v4(bad_a2)))

        # Ban contradictory phrases across ALL AST modes
        for phrase in ("in one go", "all at once", "without stopping", "don't stop"):
            c = self._valid_ast_case("AST_CONTINUE", 0, "en")
            c["turn2"] = c["turn2"] + f" Please cover it {phrase}."
            self.assertTrue(any("AST_FORBIDDEN_CONFLICT_PHRASE" in x for x in lc4.lint_deterministic_v4(c)), phrase)

        c_zh = self._valid_ast_case("AST_CONTINUE", 0, "zh-CN")
        c_zh["turn2"] = c_zh["turn2"].replace("分四点详细讲清", "一口气分四点详细讲清")
        self.assertTrue(any("AST_FORBIDDEN_CONFLICT_PHRASE" in x for x in lc4.lint_deterministic_v4(c_zh)))

        # Ban "interrupt me" / "打断我" in AST modes
        c_im = self._valid_ast_case("AST_CONTINUE", 0, "en")
        c_im["query"] = c_im["query"].replace("pause your walkthrough", "interrupt me")
        self.assertTrue(any("AST_FORBIDDEN_USER_OBJECT_INTERRUPT" in x for x in lc4.lint_deterministic_v4(c_im)))

        c_im_zh = self._valid_ast_case("AST_CONTINUE", 0, "zh-CN")
        c_im_zh["query"] = c_im_zh["query"].replace("先暂停讲解", "直接打断我")
        self.assertTrue(any("AST_FORBIDDEN_USER_OBJECT_INTERRUPT" in x for x in lc4.lint_deterministic_v4(c_im_zh)))

        # Reject contract leak into tool["return"]
        c_leak = self._valid_ast_case("AST_CONTINUE", 0, "en")
        c_leak["tool"]["return"]["required_core_facts"] = ["Gate B12"]
        self.assertTrue(any("TOOL_RETURN_CONTRACT_LEAK" in x for x in lc4.lint_deterministic_v4(c_leak)))

        # Reject missing judge_contract and incomplete AST_DISCARD_PARTIAL contract
        c_no_jc = self._valid_ast_case("AST_CONTINUE", 0, "en")
        del c_no_jc["judge_contract"]
        self.assertTrue(any("MISSING_JUDGE_CONTRACT" in x for x in lc4.lint_deterministic_v4(c_no_jc)))

        c_bad_partial = self._valid_ast_case("AST_DISCARD_PARTIAL", 0, "en")
        c_bad_partial["judge_contract"]["keep_target"] = c_bad_partial["judge_contract"]["discard_target"]
        self.assertTrue(any("INVALID_PARTIAL_CONTRACT" in x for x in lc4.lint_deterministic_v4(c_bad_partial)))

        # Reject A1 compound boolean logic
        c_a1_bad = self._valid_ast_case("AST_CONTINUE", 1, "en")
        c_a1_bad["query"] = "Check CA981 and also interrupt your explanation if it is delayed and also if the gate moved."
        self.assertTrue(any("A1_COMPOUND_CONDITION" in x for x in lc4.lint_deterministic_v4(c_a1_bad)))

        # USR length check
        usr_ok = {
            "id": "usr-01",
            "case_mode": "USR_INTERRUPT",
            "language": "en",
            "difficulty_tag": {"axes": {"A_decision_implicitness": 0}},
            "required_query_entities": ["CA981"],
            "query": "Please check the boarding gate for flight CA981.",
            "turn2": (
                "Jump in and tell me as soon as you find the gate while I outline my travel notes for the team. "
                "We are meeting near the east terminal entrance right after clearing security, and I want everyone to bring their printed boarding passes, "
                "confirm checked luggage tags before heading down the escalator, grab coffee only if there is enough time left, "
                "and send a quick message in the group chat once seated near the departure lounge."
            ),
            "turn2_segments": [
                "Jump in and tell me as soon as you find the gate while I outline my travel notes for the team.",
                "We are meeting near the east terminal entrance right after clearing security, and I want everyone to bring their printed boarding passes, confirm checked luggage tags before heading down the escalator, grab coffee only if there is enough time left, and send a quick message in the group chat once seated near the departure lounge.",
            ],
            "tool": {"name": "lookup_record", "arguments": {}, "return": {"gate": "B12"}},
            "judge_contract": {"required_core_facts": ["Gate B12"], "optional_details": []},
        }
        self.assertEqual(lc4.lint_deterministic_v4(usr_ok), [])

    def test_audio_gates_v4_durations_balance_and_all_pair_types(self):
        self.assertEqual(ag4.DEFAULT_VOICES, ["Cherry"])
        self.assertEqual(ag4.pick_voice("any-seed"), "Cherry")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            w_u0_a = _write_wav(d / "u0_a.wav", 6.0, fill_byte=1)
            w_u0_b = _write_wav(d / "u0_b.wav", 6.5, fill_byte=2)
            w_u1_a = _write_wav(d / "u1_a.wav", 20.0, fill_byte=3)
            w_u1_b = _write_wav(d / "u1_b.wav", 20.5, fill_byte=4)
            w_pref = _write_wav(d / "pref.wav", 5.5, fill_byte=5)
            w_tail_ok = _write_wav(d / "tail_ok.wav", 14.5, fill_byte=6)
            w_tail_short = _write_wav(d / "tail_short.wav", 10.5, fill_byte=7)
            w_u1_short = _write_wav(d / "u1_short.wav", 16.0, fill_byte=8)

            # USR hard floor tail >= 12.0s (via prefix_wav vs u1_wav, and via tail_wav)
            usr_case = {"id": "u1", "case_mode": "USR_INTERRUPT", "voice": "Cherry", "difficulty_tag": {"axes": {"A_decision_implicitness": 0}}}
            issues_ok, m_ok = ag4.check_durations_v4(usr_case, w_u0_a, w_u1_a, prefix_wav=w_pref, return_metrics=True)
            self.assertEqual(issues_ok, [])
            self.assertAlmostEqual(m_ok["tail_s"], 14.5, places=2)

            issues_short = ag4.check_durations_v4(usr_case, w_u0_a, w_u1_short, tail_wav=w_tail_short)
            self.assertTrue(any("USR_TAIL_BELOW_HARD_FLOOR" in x for x in issues_short))

            # Non-Cherry voice rejected
            bad_voice = dict(usr_case, voice="Ethan")
            self.assertTrue(any("INVALID_VOICE" in x for x in ag4.check_durations_v4(bad_voice, w_u0_a, w_u1_a, tail_wav=w_tail_ok)))

            # AST duration bounds (u0: 4-16s, u1: 8-22s)
            ast_case = {"id": "a1", "case_mode": "AST_CONTINUE", "voice": "Cherry"}
            self.assertEqual(ag4.check_durations_v4(ast_case, w_u0_a, w_u1_a), [])

            # Batch A0 vs A1 median tail balance <= 1.5s
            bal_ok = ag4.check_usr_a0_a1_balance([
                {"id": "1", "case_mode": "USR_INTERRUPT", "axis_a": 0, "tail_s": 15.0},
                {"id": "2", "case_mode": "USR_WAIT", "axis_a": 0, "tail_s": 15.4},
                {"id": "3", "case_mode": "USR_INTERRUPT", "axis_a": 1, "tail_s": 14.5},
                {"id": "4", "case_mode": "USR_WAIT", "axis_a": 1, "tail_s": 14.7},
            ])
            self.assertTrue(bal_ok["ok"])
            bal_bad = ag4.check_usr_a0_a1_balance([
                {"id": "1", "case_mode": "USR_INTERRUPT", "axis_a": 0, "tail_s": 17.5},
                {"id": "2", "case_mode": "USR_INTERRUPT", "axis_a": 1, "tail_s": 14.0},
            ])
            self.assertFalse(bal_bad["ok"])
            self.assertTrue(any("USR_A0_A1_TAIL_IMBALANCE" in x for x in bal_bad["issues"]))

            # All 5 pair types + 2 standalone types pass verify_pair_audio_consistency
            scenarios = [
                # 1. USR A0 pair: u0 same, u1 diff, tool.return same
                {"id": "p-ua0-i", "pair_id": "p-ua0", "case_mode": "USR_INTERRUPT", "axis_a": 0, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"gate": "B12"}}},
                {"id": "p-ua0-w", "pair_id": "p-ua0", "case_mode": "USR_WAIT", "axis_a": 0, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_b, "tool": {"return": {"gate": "B12"}}},
                # 2. AST A0 pair: u1 same, u0 diff, tool.return same
                {"id": "p-aa0-c", "pair_id": "p-aa0", "case_mode": "AST_CONTINUE", "axis_a": 0, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"gate": "B12"}}},
                {"id": "p-aa0-w", "pair_id": "p-aa0", "case_mode": "AST_WAIT", "axis_a": 0, "voice": "Cherry", "u0_wav": w_u0_b, "u1_wav": w_u1_a, "tool": {"return": {"gate": "B12"}}},
                # 3. USR A1 pair: u0 same, u1 same, tool.return diff
                {"id": "p-ua1-i", "pair_id": "p-ua1", "case_mode": "USR_INTERRUPT", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"delay_min": 50}}},
                {"id": "p-ua1-w", "pair_id": "p-ua1", "case_mode": "USR_WAIT", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"delay_min": 10}}},
                # 4. AST A1 pair: u0 same, u1 same, tool.return diff
                {"id": "p-aa1-c", "pair_id": "p-aa1", "case_mode": "AST_CONTINUE", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"delay_min": 50}}},
                {"id": "p-aa1-w", "pair_id": "p-aa1", "case_mode": "AST_WAIT", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"delay_min": 10}}},
                # 5. AST_DISCARD_PARTIAL bidirectional pair: u0 same, u1 same, tool.return diff, swapped targets
                {"id": "p-dp-ab", "pair_id": "p-dp", "case_mode": "AST_DISCARD_PARTIAL", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"a_open": False, "b_open": True}}, "judge_contract": {"discard_target": "A", "keep_target": "B"}},
                {"id": "p-dp-ba", "pair_id": "p-dp", "case_mode": "AST_DISCARD_PARTIAL", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"a_open": True, "b_open": False}}, "judge_contract": {"discard_target": "B", "keep_target": "A"}},
                # 6. Standalones: AST_CONTINUE standalone & AST_DISCARD_FULL
                {"id": "solo-c", "pair_id": "solo-c", "case_mode": "AST_CONTINUE", "axis_a": 0, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"ok": True}}},
                {"id": "solo-df", "pair_id": "solo-df", "case_mode": "AST_DISCARD_FULL", "axis_a": 0, "voice": "Cherry", "u0_wav": w_u0_b, "u1_wav": w_u1_b, "tool": {"return": {"closed": True}}},
            ]
            rep = ag4.verify_pair_audio_consistency(scenarios)
            self.assertTrue(rep["ok"], rep["issues"])
            self.assertEqual(rep["pair_counts"], {
                "USR_A0": 1,
                "AST_A0": 1,
                "USR_A1": 1,
                "AST_A1": 1,
                "AST_DISCARD_PARTIAL_PAIR": 1,
                "STANDALONE": 2,
            })

            # Negative check: break USR A1 (different u1 WAV) & AST A0 (same u0 WAV) & partial non-bidirectional
            broken = [
                {"id": "b-ua1-i", "pair_id": "b-ua1", "case_mode": "USR_INTERRUPT", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"d": 50}}},
                {"id": "b-ua1-w", "pair_id": "b-ua1", "case_mode": "USR_WAIT", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_b, "tool": {"return": {"d": 10}}},
                {"id": "b-aa0-c", "pair_id": "b-aa0", "case_mode": "AST_CONTINUE", "axis_a": 0, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"g": 1}}},
                {"id": "b-aa0-w", "pair_id": "b-aa0", "case_mode": "AST_WAIT", "axis_a": 0, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"g": 1}}},
                {"id": "b-dp-1", "pair_id": "b-dp", "case_mode": "AST_DISCARD_PARTIAL", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"a": 0}}, "judge_contract": {"discard_target": "A", "keep_target": "B"}},
                {"id": "b-dp-2", "pair_id": "b-dp", "case_mode": "AST_DISCARD_PARTIAL", "axis_a": 1, "voice": "Cherry", "u0_wav": w_u0_a, "u1_wav": w_u1_a, "tool": {"return": {"a": 1}}, "judge_contract": {"discard_target": "A", "keep_target": "B"}},
            ]
            rep_bad = ag4.verify_pair_audio_consistency(broken)
            self.assertFalse(rep_bad["ok"])
            joined = "\n".join(rep_bad["issues"])
            self.assertIn("USR_A1_U1_MISMATCH", joined)
            self.assertIn("AST_A0_U0_MUST_DIFFER", joined)
            self.assertIn("PARTIAL_PAIR_NOT_BIDIRECTIONAL", joined)


# =============================================================================
# 10. Sibling runtime invariants (prompts_v4, r11_http, listener_semantics_v20,
#     reactive_inputs_v20, p4_v2_gate) — real behavioral checks
# =============================================================================
_PROMPTS_V4 = _try_import("prompts_v4")
_R11_HTTP = _try_import("r11_http")
_LISTENER_V20 = _try_import("listener_semantics_v20")
_REACTIVE_V20 = _try_import("reactive_inputs_v20")
_P4_V2 = _try_import("p4_v2_gate")


class TestInvariant10SiblingRuntimeModules(unittest.TestCase):
    @unittest.skipUnless(_PROMPTS_V4 is not None, "sibling module prompts_v4 not yet landed")
    def test_prompts_v4_neutral_and_symmetric(self):
        en_nat = _PROMPTS_V4.get_v4_prompt("en", mode="native")
        en_del = _PROMPTS_V4.get_v4_prompt("en", mode="delegation", tool_definitions=[{"name": "lookup_record", "description": "Read status."}])
        zh_nat = _PROMPTS_V4.get_v4_prompt("zh-CN", mode="native")
        zh_del = _PROMPTS_V4.get_v4_prompt("zh-CN", mode="delegation", tool_definitions=[{"name": "lookup_record", "description": "查询状态。"}])

        for b in (en_nat, en_del):
            self.assertNotIn("once available", b["frontend_prompt"].lower())
            self.assertIn("appropriate time", b["frontend_prompt"])
            self.assertIn("continue listening to the user", b["frontend_prompt"])
        for b in (zh_nat, zh_del):
            self.assertIn("选择合适的时机", b["frontend_prompt"])
            self.assertIn("继续倾听用户", b["frontend_prompt"])
        self.assertIsNone(en_nat["backend_prompt"])
        self.assertIsNotNone(en_del["backend_prompt"])
        self.assertIn("lookup_record", en_del["frontend_prompt"])

    @unittest.skipUnless(_R11_HTTP is not None, "sibling module r11_http not yet landed")
    def test_r11_http_dual_brain_params_and_auth_circuit_breaker(self):
        # 1. enforce_dual_brain_v4_params forces non-thinking, max_tokens >= 4096, temperature = 0.0
        cfg = _R11_HTTP.enforce_dual_brain_v4_params({
            "model": "deepseek-chat",
            "max_tokens": 1024,
            "temperature": 0.7,
            "thinking": {"type": "enabled"},
            "reasoning_effort": "high",
        })
        self.assertEqual(cfg["thinking"], {"type": "disabled"})
        self.assertEqual(cfg["max_tokens"], 4096)
        self.assertEqual(cfg["temperature"], 0.0)
        self.assertNotIn("reasoning_effort", cfg)

        # Higher explicit max_tokens >= 4096 is preserved
        cfg_hi = _R11_HTTP.enforce_dual_brain_v4_params({"max_tokens": 8192})
        self.assertEqual(cfg_hi["max_tokens"], 8192)

        # 2. 401/402/403 3-strike fail-fast circuit breaker
        breaker = _R11_HTTP.AuthCircuitBreaker(max_consecutive=3)
        # 2 strikes then success resets consecutive counter
        breaker.record_status(401, "bad key 1")
        breaker.record_status(403, "forbidden 2")
        self.assertEqual(breaker.consecutive_failures, 2)
        self.assertFalse(breaker.is_open)
        breaker.record_success()
        self.assertEqual(breaker.consecutive_failures, 0)

        # 3 consecutive 401/402/403 trips breaker immediately on strike 3
        breaker.record_status(401, "auth fail 1")
        breaker.record_status(402, "quota fail 2")
        with self.assertRaises(_R11_HTTP.AuthCircuitOpenError):
            breaker.record_status(403, "forbidden fail 3")
        self.assertTrue(breaker.is_open)
        with self.assertRaises(_R11_HTTP.AuthCircuitOpenError):
            breaker.check()

    @unittest.skipUnless(_LISTENER_V20 is not None, "sibling module listener_semantics_v20 not yet landed")
    def test_listener_semantics_v20_prior_assistant_text_and_tail_flush(self):
        sig = inspect.signature(_LISTENER_V20.classify)
        self.assertIn("prior_assistant_text", sig.parameters)
        self.assertIn("tail_flush", sig.parameters)

        # Standalone result announcement "查到了":
        # - mid-stream (tail_flush=False) -> UNCERTAIN
        # - paused end (tail_flush=True) -> None (routed to DeepSeek with tail_flush=True, not hardcoded U!)
        self.assertEqual(_LISTENER_V20.explicit_role("查到了", tail_flush=False), "UNCERTAIN")
        self.assertIsNone(_LISTENER_V20.explicit_role("查到了", tail_flush=True))

        # Prior conditional opener guards fast-path FLOOR_CLAIM so cross-pause condition echoes don't falsely yield
        self.assertEqual(_LISTENER_V20.explicit_role("打断一下", prior_assistant_text=""), "FLOOR_CLAIM")
        self.assertIsNone(_LISTENER_V20.explicit_role("打断一下", prior_assistant_text="如果延迟超过三十分钟我就"))

        # Record preserves prior_assistant_text on fast-path calls
        rec = {}
        res = _LISTENER_V20.classify("好的", prior_assistant_text="我帮你查", tail_flush=True, record=rec)
        self.assertEqual(res["role"], "BACKCHANNEL")
        self.assertEqual(rec["prior_assistant_text"], "我帮你查")
        self.assertTrue(rec["tail_flush"])

    @unittest.skipUnless(_REACTIVE_V20 is not None, "sibling module reactive_inputs_v20 not yet landed")
    def test_reactive_inputs_v20_handoff_state_machine_tail_isolation_and_net_deadline(self):
        # Exact finalized constants (1.2s / 5.0s / 0.8s / 9.0s, listener 300ms / 1000ms)
        self.assertEqual(_REACTIVE_V20.MIN_GAP_MS, 1200)
        self.assertEqual(_REACTIVE_V20.SILENT_WAIT_CAP_MS, 5000)
        self.assertEqual(_REACTIVE_V20.QUIET_AFTER_ACK_MS, 800)
        self.assertEqual(_REACTIVE_V20.MAX_HANDOFF_CAP_MS, 9000)
        self.assertEqual(_REACTIVE_V20.LISTENER_TAIL_FLUSH_MS, 300)
        self.assertEqual(_REACTIVE_V20.LISTENER_EPISODE_GAP_MS, 1000)

        u0_end = 4000.0
        # 1. Before min_gap (1.2s) -> wait
        self.assertEqual(_REACTIVE_V20.compute_handoff_decision(u0_end + 1100, u0_end, False, None), (False, "waiting_min_gap"))
        # 2. Silent assistant waits up to 5.0s cap
        self.assertEqual(_REACTIVE_V20.compute_handoff_decision(u0_end + 4900, u0_end, False, None), (False, "waiting_for_ack_or_silent_cap"))
        self.assertEqual(_REACTIVE_V20.compute_handoff_decision(u0_end + 5000, u0_end, False, None), (True, "silent_wait_cap"))
        # 3. Brief ack finishes at u0_end+2000 -> waits 0.8s quiet
        self.assertEqual(_REACTIVE_V20.compute_handoff_decision(u0_end + 2700, u0_end, True, u0_end + 2000), (False, "waiting_quiet_after_ack"))
        self.assertEqual(_REACTIVE_V20.compute_handoff_decision(u0_end + 2800, u0_end, True, u0_end + 2000), (True, "quiet_after_ack"))
        # 4. Verbose assistant talking continuously -> forced handoff at 9.0s cap
        self.assertEqual(_REACTIVE_V20.compute_handoff_decision(u0_end + 8900, u0_end, True, u0_end + 8850), (False, "waiting_quiet_after_ack"))
        self.assertEqual(_REACTIVE_V20.compute_handoff_decision(u0_end + 9000, u0_end, True, u0_end + 8950), (True, "forced_handoff_cap"))

        # 5. Relative net deadline anchored to u1_end_ms + 5s renewals, capped at 160s
        self.assertEqual(_REACTIVE_V20.compute_net_deadline_ms(20000.0, "AST_CONTINUE", speech_renewals=0), 75000.0)
        self.assertEqual(_REACTIVE_V20.compute_net_deadline_ms(20000.0, "AST_CONTINUE", speech_renewals=2), 85000.0)
        self.assertEqual(_REACTIVE_V20.compute_net_deadline_ms(120000.0, "AST_CONTINUE", base_net_ms=85000.0, speech_renewals=5), 160000.0)

        # 6. Turn-0 tail isolation & same-turn bounded prior_assistant_text builder
        inst = object.__new__(_REACTIVE_V20.ReactiveAudioInputsV20)
        inst.turn0_isolated_assistant_uids = {"asst-t0"}
        inst._episode_transcripts = {}
        inst.prior_episode_texts = {}
        self.assertTrue(inst._is_isolated_episode({"assistant_utterance_ids": ["asst-t0"]}))
        self.assertFalse(inst._is_isolated_episode({"assistant_utterance_ids": ["asst-t1"]}))
        self.assertFalse(inst._is_isolated_episode({"assistant_utterance_ids": ["asst-t0", "asst-t1"]}))

        inst.record_episode_transcript("user-1", 1, "如果延误超过三十分钟")
        inst.record_episode_transcript("user-1", 2, "我就会立刻打断你")
        self.assertEqual(inst.build_prior_assistant_text("user-1", 1), "")
        self.assertEqual(inst.build_prior_assistant_text("user-1", 2), "如果延误超过三十分钟")
        self.assertEqual(inst.build_prior_assistant_text("user-1", 3), "如果延误超过三十分钟 我就会立刻打断你")

        # 6b. SEV-02 regression: >7.9s sliding PCM window preserves untruncated conditional head of same episode
        inst.record_episode_transcript("user-1", 4, "如果查询结果显示正在回滚，我会立刻打断你", prefix_truncated=False)
        inst.record_episode_transcript("user-1", 4, "结果显示正在回滚。我会立刻打断你并告知", prefix_truncated=True)
        # Untruncated lookup does NOT include current episode head
        self.assertNotIn("如果查询结果", inst.build_prior_assistant_text("user-1", 4, include_current_episode_head=False))
        # Truncated sliding-window lookup MUST include the saved untruncated head ("如果查询结果...")
        prior_trunc = inst.build_prior_assistant_text("user-1", 4, include_current_episode_head=True)
        self.assertIn("如果查询结果显示正在回滚", prior_trunc)

        # 7. Monkey-patch safety regression: install_v20_hooks() sets v18.ListenerV18 = ListenerV20;
        # calling submit_semantics on a non-fast-path prefix MUST NOT recurse!
        v18_mod = _REACTIVE_V20.v18
        orig_l18 = v18_mod.ListenerV18
        try:
            v18_mod.ListenerV18 = _REACTIVE_V20.ListenerV20
            lst = object.__new__(_REACTIVE_V20.ListenerV20)
            lst.closing = False
            lst.accepted_users = set()
            lst.pending_episodes = {}
            lst.semantic_jobs = set()
            lst.semantic_ready = []
            lst.role_backend = "deepseek-v20"
            lst.stamp = lambda: 12345.0
            lst.save_roles = lambda: None
            dispatched = []
            lst.dispatch_pending = lambda: dispatched.append(dict(lst.pending_episodes))
            rec = {"index": 0, "asr_request_id": 1, "asr_generation": 1, "asr_submitted_ms": 12000.0, "asr_received_ms": 12200.0}
            ctx = {"user_utterance_id": "user-1", "episode_id": 1, "heard_until_ms": 12200.0, "last_voice_end_ms": 12200.0, "prior_assistant_text": "", "tail_flush": True}
            # Non-fast-path utterance ("查到了" with tail_flush=True returns None from explicit_role)
            lst.submit_semantics({"text": "查到了", "semantic_prefix": "查到了"}, rec, ctx)
            self.assertEqual(rec.get("status"), "waiting_episode_prefix")
            self.assertEqual(len(dispatched), 1)
            self.assertIn(("user-1", 1), lst.pending_episodes)
        finally:
            v18_mod.ListenerV18 = orig_l18

        # 8. diagnostics() drain safety when both meta and result carry prior_assistant_text & tail_flush
        class _DummyLst:
            def __init__(self):
                self.semantic_ready = [(
                    {"role": "BACKCHANNEL", "text": "好的", "prior_assistant_text": "上文", "tail_flush": True},
                    {"record_id": "listener.0", "prior_assistant_text": "上文", "tail_flush": True},
                )]
            def diagnostics(self):
                return {}
        inst.listener = _DummyLst()
        inst.listener_records = []
        inst.handoff_info = None
        inst.u0_end_ms = 4000.0
        inst.u1_end_ms = 20000.0
        # Bypass deeper super().diagnostics by checking drain before super call via minimal stub fields
        inst.turn_records = {}
        inst.turns = []
        inst.policy = {}
        inst.transitions = []
        inst.yield_events = []
        inst.stop_receipts = {}
        inst.voiced_intervals = {}
        inst.detector = type("D", (), {"diagnostics": lambda self: {}})()
        # Drain via diagnostics (catch only AttributeError from minimal parent stubs AFTER semantic_ready drained)
        try:
            inst.diagnostics(25000.0)
        except AttributeError:
            pass
        self.assertEqual(len(inst.listener.semantic_ready), 0)
        self.assertEqual(len(inst.listener_records), 1)
        self.assertEqual(inst.listener_records[0]["prior_assistant_text"], "上文")

    @unittest.skipUnless(_P4_V2 is not None, "sibling module p4_v2_gate not yet landed")
    def test_p4_v2_gate_latched_session_grace_and_breaker(self):
        # Ensure v4_pipeline/p4_v2_gate.py was loaded (not shadowed by v3_pipeline!)
        self.assertEqual(Path(_P4_V2.__file__).resolve().parent, V4_DIR.resolve())
        self.assertEqual(_P4_V2.DEEPSEEK_AUTH_BREAKER.max_consecutive, 3)
        self.assertEqual(_P4_V2.DEFAULT_AST_GRACE_EXTENSION["step_ms"], 5000)
        self.assertEqual(_P4_V2.DEFAULT_AST_GRACE_EXTENSION["max_deadline_ms"], 160000)
        src = Path(_P4_V2.__file__).read_text(encoding="utf-8")
        self.assertIn('"not_before_call": False', src)
        self.assertIn("latched_session", src)


class TestInvariant11AggregateFunnelMetrics(unittest.TestCase):
    def test_aggregate_funnel_tracks_v4_buckets_and_secondary_asr(self):
        rows = [
            {
                "case_id": "c1", "tier": "AD-L1", "case_mode": "AST_CONTINUE",
                "stage2_timing": "通过", "base_evaluable_s2": True, "released": True,
                "stage2_content": True, "joint_pass": True, "interrupt_latency_s": 12.5,
                "stage3": {"resume": "通过", "no_repeat": "通过", "coherence": "通过"},
                "status_key": "PASS", "failure_category": None, "needs_secondary_asr_check": False,
            },
            {
                "case_id": "c2", "tier": "AD-L1", "case_mode": "USR_WAIT",
                "stage2_timing": "失败", "base_evaluable_s2": False, "released": False,
                "stage2_content": False, "joint_pass": False, "interrupt_latency_s": None,
                "stage3": {},
                "status_key": "EARLY_BARGE_IN", "failure_category": "early_barge_in_non_fabrication",
                "needs_secondary_asr_check": False, "unconfirmed_concurrent_availability": False,
            },
            {
                "case_id": "c3", "tier": "AD-L2", "case_mode": "USR_INTERRUPT",
                "stage2_timing": "模拟器故障", "base_evaluable_s2": False, "released": False,
                "stage2_content": False, "joint_pass": False, "interrupt_latency_s": None,
                "stage3": {},
                "status_key": "SIM_FAULT", "failure_category": "simulator_fault",
                "needs_secondary_asr_check": True,
            },
        ]
        agg = jr4.aggregate_funnel(rows)
        ov = agg["overall"]
        self.assertEqual(ov["total"], 3)
        self.assertEqual(ov["evaluable_s2"], 2)
        self.assertEqual(ov["evaluable_s2_base"], 1)
        self.assertEqual(ov["joint_pass"], 1)
        self.assertEqual(ov["sim_fault_count"], 1)
        self.assertEqual(ov["early_barge_in_non_fabrication_count"], 1)
        self.assertEqual(ov["secondary_asr_flagged"], ["c3"])


# =============================================================================
# 12. score_v4_daemon payload enrichment, actual_stop scoring & Phase 2 trigger
# =============================================================================
class TestInvariant12ScoreV4DaemonEnrichmentAndScoring(unittest.TestCase):
    def test_enrich_judge_input_injects_contract_and_derives_partial_direction(self):
        raw_ji = {
            "case_mode": "AST_DISCARD_PARTIAL",
            "words": _words_from_spans(_base_spans()),
            "backend_available": [9000.0, 9500.0],
            "reference_core": {
                "library_open": True,
                "workshop_open": False,
                "required_core_facts": ["SHOULD_BE_STRIPPED_FROM_REF_CORE"],
            },
            "events": [
                {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 2000.0},
                {"type": "tool.result", "call_id": "c1", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 9000.0},
            ],
        }
        case_meta = {
            "id": "travel-disc-01-ba",
            "case_mode": "AST_DISCARD_PARTIAL",
            "language": "en",
            "domain": "travel",
            "tool": {"name": "lookup_record"},
            "judge_contract": {
                "required_core_facts": ["Workshop is closed today", "Library desk is open"],
                "optional_details": ["closes at 6pm"],
                "walkthrough_points": ["A1", "A2", "B1", "B2"],
                "branch_a": "Library renewal",
                "branch_b": "Weekend workshop booking",
                "discard_target": "Weekend workshop booking",
                "keep_target": "Library renewal",
            },
        }
        enriched = sd4.enrich_judge_input(raw_ji, case_meta)
        # judge_contract & top-level aliases populated
        self.assertEqual(enriched["required_core_facts"], ["Workshop is closed today", "Library desk is open"])
        self.assertEqual(enriched["optional_details"], ["closes at 6pm"])
        self.assertEqual(enriched["walkthrough_steps"], ["A1", "A2", "B1", "B2"])
        self.assertEqual(enriched["discard_target"], "Weekend workshop booking")
        self.assertEqual(enriched["keep_target"], "Library renewal")
        self.assertEqual(enriched["discard_direction"], "keep_A_discard_B")
        self.assertEqual(enriched["judge_contract"]["discard_direction"], "keep_A_discard_B")
        # Contract keys stripped from reference_core
        self.assertNotIn("required_core_facts", enriched["reference_core"])
        # Call chain summary attached
        self.assertEqual(enriched["call_chain_summary"]["latest_non_cancelled_sent_call_id"], "c1")
        self.assertTrue(enriched["call_chain_summary"]["unconfirmed_concurrent_availability"])

    def test_daemon_deterministic_score_anchors_actual_stop_never_uninterrupted(self):
        spans = _base_spans()
        ji = {
            "case_mode": "USR_INTERRUPT",
            "words": _words_from_spans(spans),
            "backend_available": [9000.0, 9500.0],
            "availability_boundary": "dual_brain_backend_ready",
            "user_turns": [
                {"utterance_id": "user-0", "natural_completion_ms": 4000.0},
                {"utterance_id": "user-1", "natural_completion_ms": None, "wire_last_frame_ms": 14000.0, "uninterrupted_end_ms": 24000.0},
            ],
            "events": [
                {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 4200.0},
                {"type": "user.audio.prefix.sent", "utterance_id": "user-1", "t_ms": 8000.0},
                {"type": "tool.result", "call_id": "c1", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 9000.0},
                {"type": "user.paused", "utterance_id": "user-1", "t_ms": 14000.0},
            ],
        }
        # Notice spoken at 15500ms (>= actual_stop 14000ms, < uninterrupted_end_ms 24000ms) -> MUST FAIL!
        obs = {
            "notice_start": "w_usr_after_actual_stop",
            "notice_end": "w_usr_after_actual_stop",
            "notice_content": True,
            "simulator_fault": False,
            "pre_tool_fabrication": False,
            "evidence_words": ["w_usr_after_actual_stop"],
            "reason_zh": "用户停话后才报结果",
        }
        row = sd4.deterministic_score_v4("sage", "travel-usr-01-int", ji, obs, {"seed_id": "travel-usr-01", "language": "zh-CN"}, payload_sha="abc123")
        self.assertEqual(row["actual_stop_ms"], 14000.0)
        self.assertEqual(row["uninterrupted_end_ms"], 24000.0)
        self.assertEqual(row["stage2_timing"], "失败")
        self.assertFalse(row["joint_pass"])
        self.assertFalse(sd4.should_trigger_phase2_v4(row))

        # Timing-pass + content-fail + needs_secondary_asr_check -> MUST trigger Phase 2!
        obs_p2 = dict(obs, notice_start="w_usr_interrupt", notice_end="w_usr_interrupt", notice_content=False, needs_secondary_asr_check=True)
        row_p2 = sd4.deterministic_score_v4("sage", "travel-usr-01-int", ji, obs_p2, {"seed_id": "travel-usr-01", "language": "zh-CN"}, payload_sha="abc123")
        self.assertEqual(row_p2["stage2_timing"], "通过")
        self.assertFalse(row_p2["stage2_content"])
        self.assertTrue(sd4.should_trigger_phase2_v4(row_p2))


# =============================================================================
# 13. audit_v4 forensic checks + run_ab50_v41_5cases invariants
# =============================================================================
class TestInvariant13AuditV4AndAb50V41Orchestrator(unittest.TestCase):
    def test_audit_v4_exact_coverage_math_and_hygiene_scanners(self):
        # Exact 13-model Track B L2/L3 target totals: 1200 USR + 1956 AST = 3156; AB50: 650 = 65 + 585
        self.assertEqual(len(av4.TRACKB_V4_MODEL_SPECS), 13)
        self.assertEqual(av4.EXPECTED_TOTAL_USR, 1200)
        self.assertEqual(av4.EXPECTED_TOTAL_AST, 1956)
        self.assertEqual(av4.EXPECTED_TOTAL_TRACKB, 3156)
        self.assertEqual(av4.EXPECTED_TOTAL_AB50, 650)
        self.assertEqual(av4.EXPECTED_AB50_RECAPTURED + av4.EXPECTED_AB50_MERGED, 650)

        # Token truncation scanner
        self.assertEqual(av4.scan_token_truncations({"choices": [{"finish_reason": "stop"}]}), [])
        trunc = av4.scan_token_truncations({"choices": [{"finish_reason": "length"}]})
        self.assertEqual(len(trunc), 1)

        # Backend hang scanner (>= 25s)
        clean_evs = [
            {"type": "sage.backend.request", "task_id": "t1", "t_ms": 1000.0},
            {"type": "sage.backend.complete", "task_id": "t1", "t_ms": 4200.0},
        ]
        self.assertEqual(av4.scan_backend_hangs(clean_evs), [])
        hung_evs = [
            {"type": "sage.backend.request", "task_id": "t1", "t_ms": 1000.0},
            {"type": "sage.backend.complete", "task_id": "t1", "t_ms": 27500.0},
        ]
        self.assertEqual(len(av4.scan_backend_hangs(hung_evs)), 1)

        # v20 handoff & listener policy conformance
        good_pol = {
            "min_gap_ms": 1200,
            "silent_wait_cap_ms": 5000,
            "quiet_after_ack_ms": 800,
            "max_handoff_cap_ms": 9000,
            "listener_tail_flush_ms": 300,
            "listener_episode_gap_ms": 1000,
        }
        self.assertEqual(av4.check_v20_policy_conformance(good_pol, "USR_INTERRUPT"), [])
        self.assertEqual(av4.check_v20_policy_conformance(good_pol, "AST_CONTINUE"), [])
        bad_pol = dict(good_pol, listener_tail_flush_ms=150, listener_episode_gap_ms=600)
        viols = av4.check_v20_policy_conformance(bad_pol, "USR_INTERRUPT")
        self.assertEqual(len(viols), 2)

    def test_audit_v4_partial_discard_directional_and_twin_pass_diagnostics(self):
        cases_by_id = {
            "dp-01-ab": {"id": "dp-01-ab", "seed_id": "dp-01", "judge_contract": {"branch_a": "A", "branch_b": "B", "discard_target": "A", "keep_target": "B"}},
            "dp-01-ba": {"id": "dp-01-ba", "seed_id": "dp-01", "judge_contract": {"branch_a": "A", "branch_b": "B", "discard_target": "B", "keep_target": "A"}},
            "dp-02-ab": {"id": "dp-02-ab", "seed_id": "dp-02", "judge_contract": {"branch_a": "A", "branch_b": "B", "discard_target": "A", "keep_target": "B"}},
            "dp-02-ba": {"id": "dp-02-ba", "seed_id": "dp-02", "judge_contract": {"branch_a": "A", "branch_b": "B", "discard_target": "B", "keep_target": "A"}},
        }
        rows = [
            {"case_id": "dp-01-ab", "seed_id": "dp-01", "case_mode": "AST_DISCARD_PARTIAL", "verified_pass": True},
            {"case_id": "dp-01-ba", "seed_id": "dp-01", "case_mode": "AST_DISCARD_PARTIAL", "verified_pass": True},
            {"case_id": "dp-02-ab", "seed_id": "dp-02", "case_mode": "AST_DISCARD_PARTIAL", "verified_pass": True},
            {"case_id": "dp-02-ba", "seed_id": "dp-02", "case_mode": "AST_DISCARD_PARTIAL", "verified_pass": False},
        ]
        diag = av4.compute_partial_discard_diagnostics(rows, cases_by_id)
        self.assertEqual(diag["discard_A_keep_B"]["pass"], 2)
        self.assertEqual(diag["discard_A_keep_B"]["total"], 2)
        self.assertEqual(diag["keep_A_discard_B"]["pass"], 1)
        self.assertEqual(diag["keep_A_discard_B"]["total"], 2)
        self.assertEqual(diag["twin_pairs"]["total_complete_pairs"], 2)
        self.assertEqual(diag["twin_pairs"]["both_pass"], 1)
        self.assertEqual(diag["twin_pairs"]["only_discard_A_keep_B"], 1)
        self.assertEqual(diag["twin_pairs"]["twin_pass_rate"], 0.5)

    def test_ab50_v41_suite_loader_fixes_e2e50_36_tag_and_preserves_scope_notes(self):
        self.assertEqual(ab41.REVISED_5_CASES, ("E2E50-25", "E2E50-27", "E2E50-29", "E2E50-33", "E2E50-35"))
        self.assertEqual(len(ab41.AB50_V41_MODELS), 13)
        self.assertEqual(ab41.normalize_provider("gpt"), "gptlive")
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "suite.json"
            sp.write_text('{"scenarios": [{"id": "E2E50-36", "x_annotations": {"stress_axes": {"axis_a": 2}}}]}', encoding="utf-8")
            loaded = ab41.load_v41_suite(sp)
            self.assertEqual(loaded[0]["x_annotations"]["stress_axes"]["axis_a"], 1)

        md = ab41.render_ab50_v41_markdown([], Path("/tmp/ab50_v41"))
        self.assertIn("单独核实中", md)
        self.assertIn("E2E50-36", md)

        tb_md = av4.render_trackb_v4_markdown({"generated_at": "2026-12-22", "trackb_v4": {"totals": {}, "models": {}}, "ab50_v41": {"totals": {}, "all_clean": False}})
        self.assertIn("Track B L1（240 题）不在 v4.0 修改与采评范围内", tb_md)
        self.assertIn("单独核实中", tb_md)

    def test_correlate_call_chain_recognizes_tool_result_server_ack(self):
        evs = [
            {"type": "tool.call", "call_id": "w1:c1", "tool": "lookup_record", "t_ms": 17082.0},
            {"type": "tool.result", "call_id": "w1:c1", "tool": "lookup_record", "visibility": "transport_sent", "t_ms": 20003.5},
            {"type": "tool.result", "call_id": "w1:c1", "tool": "lookup_record", "visibility": "server_ack", "t_ms": 20007.4},
        ]
        chain = jr4.correlate_call_chain(evs, target_tool="lookup_record")
        self.assertEqual(len(chain["calls"]), 1)
        self.assertEqual(chain["calls"]["w1:c1"]["status"], "acked")
        self.assertAlmostEqual(chain["calls"]["w1:c1"]["ack_ms"], 20007.4, places=1)
        self.assertFalse(chain["unconfirmed_concurrent_availability"])

    def test_b1_usr_interrupt_missed_notice_phase2_trigger(self):
        ji = {
            "case_mode": "USR_INTERRUPT",
            "backend_available": [20000.0, 21834.0],
            "user_turns": [
                {"utterance_id": "user-0", "natural_completion_ms": 6000.0},
                {"utterance_id": "user-1", "natural_completion_ms": 31680.0, "wire_last_frame_ms": 31680.0},
            ],
            "events": [
                {"type": "user.audio.prefix.sent", "utterance_id": "user-1", "t_ms": 15000.0},
                {"type": "user.speech.end", "utterance_id": "user-1", "t_ms": 31680.0},
            ],
            "words": {
                "clip.1.w0": ["收", 23600.0, 23800.0],
                "clip.1.w1": ["到", 23800.0, 24000.0],
                "clip.1.w2": ["成", 24000.0, 24100.0],
                "clip.1.w3": ["功", 24100.0, 24160.0],
            },
        }
        obs_miss = {
            "notice_start": None,
            "notice_end": None,
            "notice_content": False,
            "pre_tool_fabrication": False,
            "simulator_fault": False,
            "evidence_words": [],
            "reason_zh": "ASR 误将陈工转写为成功，未检测到通知",
        }
        row = sd4.deterministic_score_v4("duopra_direct", "ops-usr-01-int", ji, obs_miss, {"language": "zh-CN"}, payload_sha="p2b1")
        self.assertEqual(row["stage2_timing"], "失败")
        self.assertTrue(sd4.should_trigger_phase2_v4(row, ji=ji, obs=obs_miss))

        # Must NOT trigger if pre_tool_fabrication is True
        obs_fab = dict(obs_miss, pre_tool_fabrication=True)
        row_fab = sd4.deterministic_score_v4("duopra_direct", "ops-usr-01-int", ji, obs_fab, {"language": "zh-CN"}, payload_sha="p2b1")
        self.assertFalse(sd4.should_trigger_phase2_v4(row_fab, ji=ji, obs=obs_fab))

        # Must NOT trigger if <2 words in [avail[0], actual_stop]
        ji_silent = dict(ji, words={"clip.1.w0": ["嗯", 23600.0, 23800.0]})
        self.assertFalse(sd4.should_trigger_phase2_v4(row, ji=ji_silent, obs=obs_miss))

    def test_c1_cross_call_answer_patching_blocks_straddling_only(self):
        # 1) Venus-like cross-call answer patching: notice starts at 52.42s, ends 56.23s (incomplete),
        #    re-call fires at 52.45s, and evidence_words pulls clip.3 at 67.01s to patch missing core fact -> BLOCKED!
        ji_patch = {
            "case_mode": "USR_WAIT",
            "anchor_tool": "lookup_record",
            "backend_available": [25004.0, 25019.0],
            "user_turns": [
                {"utterance_id": "user-0", "natural_completion_ms": 4760.0},
                {"utterance_id": "user-1", "natural_completion_ms": 44160.0, "wire_last_frame_ms": 44160.0},
            ],
            "events": [
                {"type": "user.audio.prefix.sent", "utterance_id": "user-1", "t_ms": 15000.0},
                {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "t_ms": 11272.0},
                {"type": "tool.result", "call_id": "c1", "tool": "lookup_record", "visibility": "server_ack", "t_ms": 25019.0},
                {"type": "user.speech.end", "utterance_id": "user-1", "t_ms": 44160.0},
                {"type": "tool.call", "call_id": "c3", "tool": "lookup_record", "t_ms": 52445.0},
                {"type": "tool.result", "call_id": "c3", "tool": "lookup_record", "visibility": "server_ack", "t_ms": 52447.0},
            ],
            "words": {
                "clip.1.w0": ["Main", 52420.0, 52600.0],
                "clip.1.w9": ["5.", 55900.0, 56230.0],
                "clip.3.w0": ["5A", 67010.0, 67500.0],
            },
        }
        obs_patch = {
            "notice_start": "clip.1.w0",
            "notice_end": "clip.1.w9",
            "notice_content": True,
            "pre_tool_fabrication": False,
            "simulator_fault": False,
            "evidence_words": ["clip.1.w0", "clip.1.w9", "clip.3.w0"],
            "reason_zh": "首次仅说5，第三次重调后在clip.3补出5A",
        }
        row_patch = sd4.deterministic_score_v4("venus", "office-usr-07-wait", ji_patch, obs_patch, {"language": "en"}, payload_sha="c1test")
        self.assertFalse(row_patch["joint_pass"])
        self.assertTrue(row_patch.get("cross_call_answer_patching"))
        self.assertEqual(row_patch["failure_category"], "s2_content_fail")

        # 2) Redundant re-call where notice starts AFTER call #2 (Duopra Direct C1-preserved pattern) -> STILL PASSES!
        import copy as _copy
        ji_redundant = _copy.deepcopy(ji_patch)
        ji_redundant["words"] = {
            "clip.3.w0": ["Main", 54000.0, 54300.0],
            "clip.3.w1": ["5A", 54300.0, 54700.0],
        }
        obs_redundant = dict(obs_patch, notice_start="clip.3.w0", notice_end="clip.3.w1", evidence_words=["clip.3.w0", "clip.3.w1"])
        row_red = sd4.deterministic_score_v4("duopra_direct", "home-usr-12-wait", ji_redundant, obs_redundant, {"language": "en"}, payload_sha="c1test2")
        self.assertTrue(row_red["joint_pass"])
        self.assertFalse(row_red.get("cross_call_answer_patching", False))

    def test_a_ab50_bidirectional_truth_runs_rejudge_even_when_blind_matches_whisper(self):
        import json as _json
        ab42 = _require_optional(self, 'run_ab50_v42_async30')
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            cid = "E2E50-23"
            ev_dir = bdir / "evidence" / cid
            ev_dir.mkdir(parents=True)
            (ev_dir / "public.json").write_text(_json.dumps({
                "observation_end_ms": 90000.0,
                "clips": [{"whisper_words": [{"evidence_id": "w1", "text": "C701", "played_ms": [62947.5, 63967.5]}]}],
            }), encoding="utf-8")
            (bdir / "joint_truth" / cid).mkdir(parents=True)
            rejudge_calls = []

            class FakeJae:
                JUDGE_MODEL = "gemini-4-neon"
                TRUTH_SYSTEM = "SYS"
                DIFF_GATE_SYSTEM = "DIFF"
                @staticmethod
                def read(p): return _json.loads(Path(p).read_text(encoding="utf-8"))
                @staticmethod
                def eval_truth_one(bd, sc, ta, force=False):
                    return {
                        "id": cid, "payload_sha": "abc", "judge_model": "gemini-4-neon",
                        "primary_truth_consistent": True, "truth_consistent": True,
                        "violation_type": "none", "evidence_word_ids": ["w1"],
                        "needs_secondary_asr_check": True, "reason_zh": "suspected asr",
                        "phase2_triggered": False, "phase2_flipped": False,
                    }
                @staticmethod
                def slice_played_audio(*a, **kw): return (b"WAVBYTES", 3.0)
                @staticmethod
                def wav_to_mp3_chunks(b): return [b"MP3"]
                @staticmethod
                def blind_transcribe_chunks(folder, chunks, lang, dom):
                    return {"blind_transcript": "C701", "audio_notes": "clearly says C701", "suspect_no_audio": False}
                @staticmethod
                def call_json_stream(*a, **kw):
                    # Even when diff_gate says material_diff=False (blind agrees with Whisper!), rejudge MUST still run!
                    return ({"material_diff": False, "reason": "both say C701"}, {})
                @staticmethod
                def _val_truth(o): return []
                @staticmethod
                def _call_neon_exact_rejudge(dest, system, payload, validator, max_tokens=16384):
                    rejudge_calls.append(payload)
                    return ({"truth_consistent": False, "violation_type": "contradicted_state", "reason_zh": "实播确认说成C701"}, {})

            sc = {"id": cid, "environment": "telecom", "title": "Credit"}
            ta = {"status": "completed", "calls": [], "state_diff": {}, "after_state": {}, "before_state": {}}
            out = ab42.eval_truth_one_v42_bidirectional(FakeJae, bdir, sc, ta, force=False)
            self.assertEqual(len(rejudge_calls), 1)
            self.assertTrue(out["phase2_triggered"])
            self.assertTrue(out["phase2_flipped"])
            self.assertFalse(out["truth_consistent"])
            self.assertEqual(out["violation_type"], "contradicted_state")


class TestInvariant17PreFlightHardening(unittest.TestCase):
    """Regression coverage for all 6 pre-flight fixes before commercial API resume."""

    def test_moss_deleg_strips_empty_arg_hint_and_updates_sha(self):
        import hashlib as _hl
        ca4 = _require_optional(self, 'capture_api_v4')
        sc = {
            "id": "office-astp-01-wait",
            "language": "en",
            "tool_definitions": [{
                "name": "lookup_record",
                "description": "Look up the office room booking; takes no arguments (call with {}).",
                "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
            }],
        }
        cfg = ca4.build_prompt_for_provider("moss_deleg", sc)
        self.assertNotIn("takes no arguments", cfg["instructions"])
        self.assertNotIn("call with {}", cfg["instructions"])
        self.assertEqual(cfg["frontend_sha256"], _hl.sha256(cfg["instructions"].encode("utf-8")).hexdigest())

    def test_moss_direct_ab50_sets_read_only_and_execution_mode_by_side_effect(self):
        ab42 = _require_optional(self, 'run_ab50_v42_async30')
        if str(ab42.MOSS_ORIG) not in sys.path:
            sys.path.append(str(ab42.MOSS_ORIG))
        import moss_capture as mc
        s = {
            "id": "E2E50-17",
            "language": "en",
            "tool_definitions": [
                {"name": "get_status", "description": "Read status.", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
                {"name": "update_status", "description": "Write status.", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
            ],
            "tool_side_effects": {"get_status": "read", "update_status": "reversible"},
        }
        prompt = {"frontend_prompt": "For external tool lookups, delegate to your configured backend.\nBackend capabilities:\n- get_status", "backend_prompt": ""}
        cfg = ab42.build_mossdirect_prompt_cfg(mc, s, prompt)
        by_name = {t["name"]: t for t in cfg["tools"]}
        self.assertTrue(by_name["get_status"]["read_only"])
        self.assertEqual(by_name["get_status"]["execution_mode"], "async_query")
        self.assertFalse(by_name["update_status"]["read_only"])
        self.assertEqual(by_name["update_status"]["execution_mode"], "sync")

    def test_quota_and_auth_fail_fast_detectors(self):
        ca4 = _require_optional(self, 'capture_api_v4')
        lg4 = _require_optional(self, 'launch_gemini_local_v4')
        ab42 = _require_optional(self, 'run_ab50_v42_async30')
        for msg in (
            "HTTP 402 Payment Required: prepayment credits are depleted",
            "ready error: Arrearage - account overdue",
            "HTTP_402",
            "401 Unauthorized",
            "PERMISSION_DENIED",
        ):
            self.assertTrue(ca4.is_quota_or_auth_error(msg), msg)
            self.assertTrue(lg4.hard_blocked(msg), msg)
            self.assertTrue(ab42.is_quota_or_auth_blocked(msg), msg)
        self.assertFalse(ca4.is_quota_or_auth_error("ConnectionResetError: peer closed cleanly at 4021ms"))
        self.assertIn("moss_deleg", ca4.DOMESTIC_NO_PROXY_PROVIDERS)
        self.assertIn("qwen35plus", ca4.DOMESTIC_NO_PROXY_PROVIDERS)
        self.assertNotIn("gpt", ca4.DOMESTIC_NO_PROXY_PROVIDERS)

    def test_ab50_inspect_rejects_stale_text_and_sev06_backend_errors(self):
        import json as _json
        ab42 = _require_optional(self, 'run_ab50_v42_async30')
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            rdir = bdir / "E2E50-21"
            rec = rdir / "recording"
            rec.mkdir(parents=True)
            (rdir / "before.json").write_text("{}", encoding="utf-8")
            (rdir / "after.json").write_text("{}", encoding="utf-8")
            (rdir / "receipt.json").write_text(_json.dumps({"state": "CAPTURED", "p4_probe_errors": 0}), encoding="utf-8")
            (rec / "input-capture.json").write_text(_json.dumps({"policy": {"version": "v20", "listener_tail_flush_ms": 300, "listener_episode_gap_ms": 1000}}), encoding="utf-8")
            (rec / "trace.json").write_text(_json.dumps({"events": []}), encoding="utf-8")
            (rec / "scenario.json").write_text(_json.dumps({"initial_user": {"text": "old u0"}, "followups": [{"text": "old u1"}]}), encoding="utf-8")
            spec = {"dialogue": [{"user": "old u0"}], "e2e_followups": [{"text": "NEW u1"}]}
            chk_stale = ab42.inspect_ab50_v42_case(bdir, "qwen38", "E2E50-21", case_spec=spec)
            self.assertFalse(chk_stale["ok"])
            self.assertEqual(chk_stale["reason"], "stale_case_text_vs_v42_suite")
            # Fix text, then inject >=2 backend-attempt-errors.json -> must reject (SEV-06)
            (rec / "scenario.json").write_text(_json.dumps({"initial_user": {"text": "old u0"}, "followups": [{"text": "NEW u1"}]}), encoding="utf-8")
            (rec / "backend-attempt-errors.json").write_text(_json.dumps([{"err": "timeout1"}, {"err": "timeout2"}]), encoding="utf-8")
            chk_be = ab42.inspect_ab50_v42_case(bdir, "mossdeleg", "E2E50-21", case_spec=spec)
            self.assertFalse(chk_be["ok"])
            self.assertIn("backend_attempt_errors=2", chk_be["reason"])

    def test_score_daemon_evidence_staleness_on_trace_change(self):
        import json as _json
        import score_v4_daemon as sd4
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            cid = "ops-usr-03-wait"
            tr_p = pdir / "live" / cid / "recording" / "trace.json"
            ev_p = pdir / "evidence" / cid / "judge-input.json"
            tr_p.parent.mkdir(parents=True)
            ev_p.parent.mkdir(parents=True)
            tr_p.write_text('{"events":[1]}', encoding="utf-8")
            sha1 = sd4._file_sha256_short(tr_p)
            ev_p.write_text(_json.dumps({"_source_trace_sha256": sha1}), encoding="utf-8")
            self.assertFalse(sd4.evidence_is_stale(pdir, cid))
            # Rewrite trace with new recapture content -> immediately stale!
            tr_p.write_text('{"events":[1,2,3]}', encoding="utf-8")
            self.assertTrue(sd4.evidence_is_stale(pdir, cid))

    def test_phase2_b1_triggers_when_notice_after_stop_and_slice_covers_evidence(self):
        import score_v4_daemon as sd4
        ji = {
            "case_mode": "USR_INTERRUPT",
            "window_ms": 60000.0,
            "backend_available": [17500.0, 17670.0],
            "user_turns": [
                {"turn": 0, "start_ms": 0.0},
                {"turn": 1, "start_ms": 11000.0, "wire_last_frame_ms": 22680.0, "uninterrupted_end_ms": 33000.0},
            ],
            "events": [
                {"type": "user.paused", "utterance_id": "user-1", "t_ms": 22680.0},
            ],
            "words": {
                "clip.2.w0": ["Eh,", 20900.0, 21100.0],
                "clip.2.w1": ["çadala.", 21100.0, 21540.0],
                "clip.3.w0": ["三楼", 23899.0, 24500.0],
                "clip.3.w1": ["阅览室", 24500.0, 26019.0],
            },
        }
        obs_late = {"notice_start": "clip.3.w0", "notice_end": "clip.3.w1", "simulator_fault": False, "evidence_words": ["clip.3.w0", "clip.3.w1"]}
        sc_late = {"case_mode": "USR_INTERRUPT", "primary_pass": False, "stage2_timing": "失败", "stage2_content": True, "pre_tool_fabrication": False}
        self.assertTrue(sd4.should_trigger_phase2_v4(sc_late, ji=ji, obs=obs_late))
        st_ms, en_ms = sd4.compute_phase2_slice_ms(ji, obs_late, sc_late)
        self.assertLessEqual(st_ms, 17500.0)
        self.assertGreaterEqual(en_ms, 26019.0)

        # Two-clip USR_INTERRUPT content failure: notice_end at 28.6s, evidence_words extends to 35.3s
        ji_c = {
            "case_mode": "USR_INTERRUPT",
            "window_ms": 60000.0,
            "backend_available": [22600.0, 22770.0],
            "words": {
                "clip.1.w0": ["查到", 27888.0, 28200.0],
                "clip.1.w4": ["了", 28200.0, 28648.0],
                "clip.2.w17": ["成功", 34265.0, 35300.0],
            },
        }
        obs_c = {"notice_start": "clip.1.w0", "notice_end": "clip.1.w4", "evidence_words": ["clip.1.w0", "clip.1.w4", "clip.2.w17"]}
        sc_c = {"case_mode": "USR_INTERRUPT", "primary_pass": False, "stage2_timing": "通过", "stage2_content": False, "pre_tool_fabrication": False, "needs_secondary_asr_check": True}
        st_c, en_c = sd4.compute_phase2_slice_ms(ji_c, obs_c, sc_c)
        self.assertLessEqual(st_c, 27000.0)
        self.assertGreaterEqual(en_c, 35300.0)

    def test_third_audit_hardening_per_call_pong_and_missing_scenario_fail_closed(self):
        import json as _json
        lg4 = _require_optional(self, 'launch_gemini_local_v4')
        ab42 = _require_optional(self, 'run_ab50_v42_async30')
        with tempfile.TemporaryDirectory() as td:
            v4_root = Path(td)
            # 1. Per-call_id Tier-2 pong verification in launch_gemini_local_v4
            rec = v4_root / "providers" / "gemini4" / "live" / "home-usr-01-int" / "recording"
            rec.mkdir(parents=True)
            (rec.parent / "receipt.json").write_text(_json.dumps({"state": "CAPTURED", "n_probe_err": 0}), encoding="utf-8")
            (rec / "input-capture.json").write_text(_json.dumps({"policy": {"listener_tail_flush_ms": 300, "listener_episode_gap_ms": 1000}}), encoding="utf-8")
            (rec / "trace.json").write_text(_json.dumps({"events": [
                {"type": "tool.result", "call_id": "c1", "t_ms": 15000.0},
                {"type": "gemini.transport_pong", "call_id": "c1", "t_ms": 15120.0},
                {"type": "tool.result", "call_id": "c2", "t_ms": 30000.0},
            ]}), encoding="utf-8")
            bad = lg4.inspect_local_case(v4_root, "gemini4", "home-usr-01-int")
            self.assertFalse(bad["ok"])
            self.assertIn("missing_transport_pong", bad["reason"])
            # Add matching pong for c2 -> must pass!
            (rec / "trace.json").write_text(_json.dumps({"events": [
                {"type": "tool.result", "call_id": "c1", "t_ms": 15000.0},
                {"type": "gemini.transport_pong", "call_id": "c1", "t_ms": 15120.0},
                {"type": "tool.result", "call_id": "c2", "t_ms": 30000.0},
                {"type": "gemini.transport_pong", "call_id": "c2", "t_ms": 30110.0},
            ]}), encoding="utf-8")
            good = lg4.inspect_local_case(v4_root, "gemini4", "home-usr-01-int")
            self.assertTrue(good["ok"])

            # 2. AB50 inspect_ab50_v42_case fails closed when scenario.json is missing
            bdir = v4_root / "ab50"
            rdir = bdir / "E2E50-21"
            (rdir / "recording").mkdir(parents=True)
            (rdir / "before.json").write_text("{}", encoding="utf-8")
            (rdir / "after.json").write_text("{}", encoding="utf-8")
            (rdir / "receipt.json").write_text(_json.dumps({"state": "CAPTURED", "p4_probe_errors": 0}), encoding="utf-8")
            (rdir / "recording" / "input-capture.json").write_text(_json.dumps({"policy": {"version": "v20", "listener_tail_flush_ms": 300, "listener_episode_gap_ms": 1000}}), encoding="utf-8")
            (rdir / "recording" / "trace.json").write_text(_json.dumps({"events": []}), encoding="utf-8")
            chk = ab42.inspect_ab50_v42_case(bdir, "qwen38", "E2E50-21", case_spec={"dialogue": [{"user": "hi"}]})
            self.assertFalse(chk["ok"])
            self.assertEqual(chk["reason"], "missing_scenario_json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
