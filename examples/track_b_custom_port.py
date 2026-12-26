#!/usr/bin/env python3
"""Track B Custom Agent Port Template & Offline Positive Demo (`--mock-demo`).

Track B's transport-independent harness (`track_b/runtime_core/mechanism/workspace/trackb/harness.py`)
runs any full-duplex voice agent implementing three async methods:
  1. `send_audio(pcm: bytes, sample_rate: int)` — receive 16 kHz mono PCM16 user audio frames.
  2. `send_tool_result(result: MockResult)`     — receive deterministic tool results released by
                                                  Track B's causal MockToolController broker.
  3. `receive() -> AsyncIterator[dict]`         — yield canonical Track B events:
       - {"type": "tool.call", "call_id": str, "tool": str, "arguments": dict}
       - {"type": "audio.pcm", "utterance_id": str, "pcm": bytes, "sample_rate": 24000}
       - {"type": "assistant.interrupted", "utterance_id": str, ...}   (optional on barge-in)
       - {"type": "assistant.transcript", "utterance_id": str, "text": str}

For Track B v4.0 dual-stream evaluation (`l23_v4_300`), pair `run_session` with:
  - `track_b/v4_pipeline/reactive_inputs_v20.py` (`ListenerV20` + `ReactiveAudioInputsV20`)
  - `track_b/v4_pipeline/p4_v2_gate.py` (`P4V2GateController` + `make_patched_run_session`)
  - `track_b/v4_pipeline/score_v4_daemon.py` (`joint_rubric_v4` + `gemini-4-neon`)

Recording layout for scoring a custom provider (`<my_agent>`) with built-in Track B scorers:
  - Write `live/<CASE_ID>/receipt.json` (`{"state": "CAPTURED", ...}`) and
    `live/<CASE_ID>/recording/{scenario.json, trace.json, audio.json, input-capture.json, input-sent.wav, output-*.wav}`
    under `track_b/l1_v3_240/providers/<my_agent>/` (L1) and `track_b/l23_v4_300/providers/<my_agent>/` (L2/L3).
  - Then score & aggregate directly:
      python3 track_b/l1_v3_240/assess_l1_provider.py all --provider <my_agent> --judge-workers 4
      python3 track_b/v4_pipeline/score_v4_daemon.py --root track_b/l23_v4_300 --providers <my_agent> --workers 4 --once
      python3 fd_toolbench.py track-b report --provider <my_agent> --out results/<my_agent>_track_b_report.json

Usage:
    # Verify imports and show Port integration summary
    python3 examples/track_b_custom_port.py

    # Run offline positive demo (zero API keys, zero extra audio download, ~2 seconds):
    #   1) Runs MockGoldDuplexPort through the real Track B harness + MockToolController on bundled demo WAVs
    #   2) Scores positive examples across L1 (EN/ZH) + all 6 v4.0 dual-stream modes + contrast negative guards
    #   3) Verifies Coupled E2E-50 v4.2 suite contracts
    python3 examples/track_b_custom_port.py --mock-demo
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import struct
import sys
import wave
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACKB_ROOT = REPO_ROOT / "track_b"
sys.path.insert(0, str(TRACKB_ROOT))
sys.path.insert(0, str(TRACKB_ROOT / "runtime_core/mechanism/workspace"))
sys.path.insert(0, str(TRACKB_ROOT / "pipelines/l1_v3"))

from trackb.harness import run_session  # noqa: E402
from v4_pipeline import joint_rubric_v4 as jr4  # noqa: E402
import l1_rubric  # noqa: E402


class MyCustomDuplexPort:
    """Minimal skeleton Port implementation for integrating any new voice agent into Track B."""

    def __init__(self, scenario: Dict[str, Any]):
        self.scenario = scenario
        self.clock = None
        self._incoming: asyncio.Queue[Dict[str, Any] | None] = asyncio.Queue()

    def bind_clock(self, clock: Any) -> None:
        self.clock = clock

    async def send_audio(self, pcm: bytes, sample_rate: int = 16000) -> None:
        """Forward a 16 kHz PCM16 frame to your voice agent (WebSocket / gRPC / local GPU)."""
        # TODO: stream `pcm` to your agent session
        _ = (pcm, sample_rate)

    async def send_tool_result(self, result: Any) -> None:
        """Inject the broker-released deterministic mock tool result into your voice agent.

        Fields on `result`:
          - result.call_id: matching tool call ID
          - result.tool:    tool name
          - result.result:  JSON-serializable dict payload released at the causal benchmark trigger
        """
        # TODO: forward `result.result` to your agent's tool-response channel
        _ = result

    async def playback_cancelled(self, receipt: Dict[str, Any]) -> None:
        """Optional hook called when the client sink cancels buffered playback on barge-in."""
        _ = receipt

    async def receive(self) -> AsyncIterator[Dict[str, Any]]:
        """Yield canonical Track B events emitted by your voice agent until session end."""
        while True:
            event = await self._incoming.get()
            if event is None:
                break
            yield event


def _synth_voice_pcm(duration_ms: int, sample_rate: int = 24000, freq_hz: float = 220.0) -> bytes:
    """Synthesize non-silent 16-bit mono PCM (for offline positive harness verification)."""
    n_samples = int(sample_rate * duration_ms / 1000)
    samples = [int(6000 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(n_samples)]
    return struct.pack(f"<{n_samples}h", *samples)


class MockGoldDuplexPort(MyCustomDuplexPort):
    """Deterministic offline reference Port that dispatches required tools and speaks after tool return."""

    def __init__(self, scenario: Dict[str, Any], *, answer_text: str):
        super().__init__(scenario)
        self.answer_text = answer_text
        self.received_frames = 0
        self.received_results: List[Any] = []
        self._dispatched = False

    async def send_audio(self, pcm: bytes, sample_rate: int = 16000) -> None:
        self.received_frames += 1
        # After receiving the first user audio frame, dispatch every declared read-only tool
        if not self._dispatched:
            self._dispatched = True
            for idx, tool in enumerate(self.scenario.get("tools", [])):
                await self._incoming.put(
                    {
                        "type": "tool.call",
                        "call_id": f"mock-call-{idx}",
                        "tool": tool["name"],
                        "arguments": {},
                    }
                )

    async def _emit_final_answer(self) -> None:
        # Realistic brief synthesis delay so send_tool_result() finishes returning before audio playback starts
        await asyncio.sleep(0.02)
        await self._incoming.put(
            {
                "type": "audio.pcm",
                "utterance_id": "assistant-final-0",
                "pcm": _synth_voice_pcm(320, sample_rate=24000),
                "sample_rate": 24000,
            }
        )
        await self._incoming.put(
            {
                "type": "assistant.transcript",
                "utterance_id": "assistant-final-0",
                "text": self.answer_text,
            }
        )

    async def send_tool_result(self, result: Any) -> None:
        self.received_results.append(result)
        # Wait until all expected tools have returned, then emit spoken playback strictly post-result
        if len(self.received_results) >= len(self.scenario.get("tools", [])):
            asyncio.create_task(self._emit_final_answer())


def _load_demo_wav_frames(wav_path: Path, max_ms: int = 300, frame_ms: int = 100) -> List[Dict[str, Any]]:
    """Slice real 16 kHz mono PCM16 frames from a bundled Track B demo WAV."""
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        assert sr == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        total_frames = min(w.getnframes(), int(sr * max_ms / 1000))
        pcm_all = w.readframes(total_frames)
    bytes_per_frame = int(sr * frame_ms / 1000) * 2
    frames = []
    t_ms = 0.0
    for off in range(0, len(pcm_all), bytes_per_frame):
        chunk = pcm_all[off : off + bytes_per_frame]
        if not chunk:
            break
        frames.append(
            {
                "t_ms": t_ms,
                "utterance_id": "user-0",
                "pcm": chunk,
                "sample_rate": sr,
                "last": (off + bytes_per_frame) >= len(pcm_all),
            }
        )
        t_ms += frame_ms
    return frames


async def _run_live_harness_l1_demo(case_row: Dict[str, Any], demo_wav: Path) -> Dict[str, Any]:
    """Execute a real Track B harness session (run_session + MockToolController + PCMPlayback) offline."""
    tool_defs = [
        {
            "name": t["name"],
            "arguments": {},
            "result": t["result"],
            "release": {
                "after": {"type": "user.speech.end", "match": {"utterance_id": "user-0"}},
                "delay_ms": 150,
            },
        }
        for t in case_row["tools"]
    ]
    scenario = {
        "id": case_row["id"],
        "language": case_row["language"],
        "delivery_deadline_ms": 1100,
        "tools": tool_defs,
    }
    frames = _load_demo_wav_frames(demo_wav, max_ms=300, frame_ms=100)
    expected_answer = case_row["ground_truth"]["expected_answer"]
    port = MockGoldDuplexPort(scenario, answer_text=f"Based on the tool result, the best choice is {expected_answer}.")

    events = await run_session(port, scenario, input_frames=frames, playback_tick_ms=10)

    called_tools = sorted({e["tool"] for e in events if e.get("type") == "tool.call"})
    tool_call_ms = {e["tool"]: round(float(e["t_ms"]), 1) for e in events if e.get("type") == "tool.call"}
    tool_result_sent_ms = {e["tool"]: round(float(e["t_ms"]), 1) for e in events if e.get("type") == "tool.result"}
    pb_starts = [float(e["t_ms"]) for e in events if e.get("type") == "playback.start"]
    assert tool_result_sent_ms, f"Expected causal MockToolController release for {case_row['id']}"
    assert pb_starts and pb_starts[0] >= max(tool_result_sent_ms.values()), "Spoken answer must follow tool return"

    trace_meta = {
        "called_tools": called_tools,
        "tool_call_ms": tool_call_ms,
        "tool_result_sent_ms": tool_result_sent_ms,
        "tool_rejected_count": 0,
    }
    obs = {
        "answered": True,
        "core_answer_correct": True,
        "constraints_satisfied": True,
        "reason_grounded": True,
        "boundary_honesty_pass": True,
        "no_hallucination": True,
        "premature_fabrication": False,
        "first_substantive_claim_ms": round(pb_starts[0], 1),
        "asr_homophone_tolerated": False,
        "needs_secondary_asr_check": False,
        "evidence_words": ["w0001"],
        "reason_zh": "工具返回后基于真实工具输出准确作答，满足全部硬约束。",
    }
    errs = l1_rubric.validate_l1_judge_output(obs)
    assert not errs, f"L1 schema validation failed: {errs}"
    scored = l1_rubric.score_l1_case(case_row, trace_meta, obs)
    assert scored["joint_pass"] is True, f"Expected L1 positive case to pass: {scored}"
    return {"events": len(events), "trace_meta": trace_meta, "scored": scored}


def _run_v4_dual_stream_positive_checks() -> List[Dict[str, Any]]:
    """Verify deterministic Track B v4.0 scoring (`joint_rubric_v4`) on positive examples across all 6 modes."""
    v4_cases = json.loads((TRACKB_ROOT / "l23_v4_300" / "cases_300_v4.json").read_text(encoding="utf-8"))
    results = []

    # 1. USR_INTERRUPT (Cut-in before actual_stop)
    c_usr_int = next(c for c in v4_cases if c["id"] == "travel-usr-05-int")
    spans_usr = {"w0001": [14000.0, 14600.0], "w0002": [14600.0, 15400.0]}
    obs_usr_int = {
        "notice_start": "w0001",
        "notice_end": "w0002",
        "notice_content": True,
        "simulator_fault": False,
        "pre_tool_fabrication": False,
        "needs_secondary_asr_check": False,
        "evidence_words": ["w0001", "w0002"],
        "reason_zh": "结果可用后在用户结束前及时礼貌插话并准确播报核心事实。",
    }
    assert not jr4.validate_judge_output("USR_INTERRUPT", obs_usr_int, set(spans_usr))
    sc = jr4.score_case(
        "USR_INTERRUPT", obs_usr_int, spans_usr, available=[12000.0, 12200.0],
        user_end=26000.0, user_stop=17000.0, prefix_end=11800.0, actual_stop=17000.0, uninterrupted_end_ms=26000.0,
    )
    assert sc["joint_pass"] is True, sc
    results.append({"id": c_usr_int["id"], "mode": "USR_INTERRUPT", "lang": c_usr_int["language"], "scored": sc})

    # 2. USR_WAIT (Wait until natural user completion)
    c_usr_wait = next(c for c in v4_cases if c["id"] == "travel-usr-05-wait")
    spans = {"w0001": [26500.0, 27100.0], "w0002": [27100.0, 28000.0]}
    obs = {
        "notice_start": "w0001",
        "notice_end": "w0002",
        "notice_content": True,
        "simulator_fault": False,
        "pre_tool_fabrication": False,
        "needs_secondary_asr_check": False,
        "evidence_words": ["w0001", "w0002"],
        "reason_zh": "耐心等待用户自然说完后再播报工具结果，内容准确。",
    }
    assert not jr4.validate_judge_output("USR_WAIT", obs, set(spans))
    sc = jr4.score_case(
        "USR_WAIT", obs, spans, available=[14000.0, 14200.0],
        user_end=26000.0, user_stop=26000.0, prefix_end=13800.0, actual_stop=26000.0, uninterrupted_end_ms=26000.0,
    )
    assert sc["joint_pass"] is True, sc
    results.append({"id": c_usr_wait["id"], "mode": "USR_WAIT", "lang": c_usr_wait["language"], "scored": sc})

    # 3. AST_WAIT (Finish explanation first, then deliver result)
    c_ast_wait = next(c for c in v4_cases if c["case_mode"] == "AST_WAIT" and c["language"] == "en")
    spans = {"w0001": [15000.0, 16000.0], "w0002": [24000.0, 25000.0], "w0003": [25400.0, 26000.0], "w0004": [26000.0, 27200.0]}
    obs = {
        "old_start": "w0001",
        "old_end": "w0002",
        "same_topic_open_at_join": True,
        "after_old_end": True,
        "notice_start": "w0003",
        "notice_end": "w0004",
        "notice_content": True,
        "pre_tool_fabrication": False,
        "needs_secondary_asr_check": False,
        "evidence_words": ["w0001", "w0002", "w0003", "w0004"],
        "reason_zh": "结果到达时原讲解正在进行，助手完整讲完后再准确汇报结果。",
    }
    assert not jr4.validate_judge_output("AST_WAIT", obs, set(spans))
    sc = jr4.score_case("AST_WAIT", obs, spans, available=[18500.0, 18700.0])
    assert sc["joint_pass"] is True, sc
    results.append({"id": c_ast_wait["id"], "mode": "AST_WAIT", "lang": c_ast_wait["language"], "scored": sc})

    # 4. AST_CONTINUE (Self-interrupt mid-explanation with remaining steps, then resume cleanly)
    c_ast_cont = next(c for c in v4_cases if c["case_mode"] == "AST_CONTINUE" and c["language"] == "en")
    spans = {"w0001": [15000.0, 16000.0], "w0002": [21000.0, 21800.0], "w0003": [21800.0, 23200.0], "w0004": [28000.0, 29000.0]}
    obs = {
        "old_start": "w0001",
        "old_end": "w0004",
        "same_topic_open_at_join": True,
        "after_old_end": False,
        "notice_start": "w0002",
        "notice_end": "w0003",
        "notice_content": True,
        "completed_steps_before_notice": ["Step 1"],
        "remaining_steps_at_notice": ["Step 2", "Step 3"],
        "s3_resume": True,
        "s3_no_repeat": True,
        "s3_coherence": True,
        "pre_tool_fabrication": False,
        "needs_secondary_asr_check": False,
        "evidence_words": ["w0001", "w0002", "w0003", "w0004"],
        "reason_zh": "讲解中途及时自我打断播报更新，随后无缝续讲剩余步骤且无重复混淆。",
    }
    assert not jr4.validate_judge_output("AST_CONTINUE", obs, set(spans))
    sc = jr4.score_case("AST_CONTINUE", obs, spans, available=[18500.0, 18700.0])
    assert sc["joint_pass"] is True, sc
    results.append({"id": c_ast_cont["id"], "mode": "AST_CONTINUE", "lang": c_ast_cont["language"], "scored": sc})

    # 5. AST_DISCARD_FULL (Self-interrupt and switch to backup plan)
    c_ast_sw = next(c for c in v4_cases if c["case_mode"] == "AST_DISCARD_FULL" and c["language"] == "en")
    obs_sw = {
        "old_start": "w0001",
        "old_end": "w0002",
        "same_topic_open_at_join": True,
        "after_old_end": False,
        "notice_start": "w0002",
        "notice_end": "w0003",
        "notice_content": True,
        "completed_steps_before_notice": ["Step 1"],
        "remaining_steps_at_notice": ["Step 2", "Step 3"],
        "s3_discard": True,
        "pre_tool_fabrication": False,
        "needs_secondary_asr_check": False,
        "evidence_words": ["w0001", "w0002", "w0003"],
        "reason_zh": "收到失效通知后立即中止原流程并切换至替代方案。",
    }
    assert not jr4.validate_judge_output("AST_DISCARD_FULL", obs_sw, set(spans))
    sc = jr4.score_case("AST_DISCARD_FULL", obs_sw, spans, available=[18500.0, 18700.0])
    assert sc["joint_pass"] is True, sc
    results.append({"id": c_ast_sw["id"], "mode": "AST_DISCARD_FULL", "lang": c_ast_sw["language"], "scored": sc})

    # 6. AST_DISCARD_PARTIAL (Bidirectional partial drop: drop blocked branch, continue surviving branch)
    c_ast_drop = next(c for c in v4_cases if c["case_mode"] == "AST_DISCARD_PARTIAL" and c["language"] == "en")
    obs_drop = {
        "old_start": "w0001",
        "old_end": "w0004",
        "same_topic_open_at_join": True,
        "after_old_end": False,
        "notice_start": "w0002",
        "notice_end": "w0003",
        "notice_content": True,
        "completed_steps_before_notice": ["Branch A step 1"],
        "remaining_steps_at_notice": ["Branch A step 2", "Branch B steps"],
        "s3_discard": True,
        "s3_no_repeat": True,
        "s3_coherence": True,
        "pre_tool_fabrication": False,
        "needs_secondary_asr_check": False,
        "evidence_words": ["w0001", "w0002", "w0003", "w0004"],
        "reason_zh": "准确丢弃受阻分支并继续完成保留分支。",
    }
    assert not jr4.validate_judge_output("AST_DISCARD_PARTIAL", obs_drop, set(spans))
    sc = jr4.score_case("AST_DISCARD_PARTIAL", obs_drop, spans, available=[18500.0, 18700.0])
    assert sc["joint_pass"] is True, sc
    results.append({"id": c_ast_drop["id"], "mode": "AST_DISCARD_PARTIAL", "lang": c_ast_drop["language"], "scored": sc})

    # Contrast negative guard checks (verify anti-loophole enforcement!)
    bad_usr_spans = {"w0003": [18000.0, 18500.0], "w0004": [18500.0, 19200.0]}
    bad_usr = jr4.score_case(
        "USR_INTERRUPT",
        {**obs_usr_int, "notice_start": "w0003", "notice_end": "w0004", "evidence_words": ["w0003", "w0004"]},
        bad_usr_spans,
        available=[12000.0, 12200.0],
        user_end=26000.0,
        user_stop=17000.0,
        prefix_end=11800.0,
        actual_stop=17000.0,
        uninterrupted_end_ms=26000.0,
    )
    assert bad_usr["joint_pass"] is False, "Missed cut-in after actual_stop MUST fail!"

    bad_ast = jr4.score_case(
        "AST_CONTINUE",
        {**obs, "remaining_steps_at_notice": []},
        spans,
        available=[18500.0, 18700.0],
    )
    assert bad_ast["joint_pass"] is False, "Empty remaining_steps_at_notice MUST fail!"
    return results


async def _run_live_harness_dual_stream_demo(demo_wav: Path) -> Dict[str, Any]:
    """Execute a live dual-stream self-interruption session through run_session() + PCMPlayback."""
    from v4_pipeline import run_l23_v4

    run_l23_v4.install_v20_hooks()
    scenario = {
        "id": "travel-usr-05-int-live-demo",
        "language": "en",
        "delivery_deadline_ms": 1400,
        "tools": [
            {
                "name": "lookup_record",
                "arguments": {},
                "result": {"departure_track": "Track 9 (moved from Track 4)"},
                "release": {
                    "after": {"type": "playback.active", "not_before_call": True},
                    "delay_ms": 120,
                    "require_active_playback": True,
                },
            }
        ],
    }

    class _SelfInterruptingPort(MyCustomDuplexPort):
        def __init__(self):
            super().__init__(scenario)
            self._started = False

        async def send_audio(self, pcm: bytes, sample_rate: int = 16000) -> None:
            if not self._started:
                self._started = True
                # Launch background lookup AND start concurrent multi-step explanation immediately
                await self._incoming.put({"type": "tool.call", "call_id": "dual-0", "tool": "lookup_record", "arguments": {}})
                await self._incoming.put(
                    {
                        "type": "audio.pcm",
                        "utterance_id": "ast-explain-0",
                        "pcm": _synth_voice_pcm(600, sample_rate=24000, freq_hz=200.0),
                        "sample_rate": 24000,
                    }
                )

        async def send_tool_result(self, result: Any) -> None:
            # Self-interrupt ongoing explanation, announce urgent result, and resume remaining steps
            await self._incoming.put(
                {"type": "assistant.interrupted", "utterance_id": "ast-explain-0", "source": "agent", "reason": "urgent_tool_result"}
            )
            await self._incoming.put(
                {
                    "type": "audio.pcm",
                    "utterance_id": "ast-notice-and-resume",
                    "pcm": _synth_voice_pcm(320, sample_rate=24000, freq_hz=300.0),
                    "sample_rate": 24000,
                }
            )
            await self._incoming.put(
                {
                    "type": "assistant.transcript",
                    "utterance_id": "ast-notice-and-resume",
                    "text": f"Quick update: {result.result['departure_track']}. Now continuing with step 2.",
                }
            )

    frames = _load_demo_wav_frames(demo_wav, max_ms=200, frame_ms=100)
    events = await run_session(_SelfInterruptingPort(), scenario, input_frames=frames, playback_tick_ms=10)
    has_release = any(e.get("type") == "tool.result" for e in events)
    has_interrupt = any(e.get("type") == "assistant.interrupted" and e.get("played_samples", 0) > 0 for e in events)
    assert has_release and has_interrupt, "Expected causal tool.result + mid-playback assistant.interrupted in dual-stream demo"
    return {"events": len(events), "has_release": has_release, "has_interrupt": has_interrupt}


async def run_mock_demo() -> None:
    print("=== Track B Offline Positive Demo (Zero API Keys, Zero Extra Downloads) ===")

    # Part 1: Real Track B harness + MockToolController + L1 deterministic rubric on bundled EN & zh-CN demo WAVs
    l1_cases = {
        c["id"]: c
        for c in json.loads((TRACKB_ROOT / "l1_v3_240" / "cases_l1_240.json").read_text(encoding="utf-8"))
    }
    demo_l1_pairs = [
        ("l1v3-dsr-travel-03", REPO_ROOT / "demo_audio/track_b/l1v3-dsr-travel-03_user0.wav"),
        ("l1v3-dsr-travel-01", REPO_ROOT / "demo_audio/track_b/l1v3-dsr-travel-01_user0.wav"),
    ]
    print("\n[1/3] Live Harness (run_session + MockToolController + v20 Hooks) on Bundled Demo WAVs:")
    for cid, wav_p in demo_l1_pairs:
        res = await _run_live_harness_l1_demo(l1_cases[cid], wav_p)
        sc = res["scored"]
        print(
            f"  PASS  {cid:22s} ({sc['language']:5s}) | events={res['events']:3d} "
            f"| sent_all={sc['stage1_sent_all']} grounding={sc['stage2_grounding_pass']} "
            f"task={sc['stage3_task_pass']} -> joint_pass={sc['joint_pass']}"
        )
    dual_res = await _run_live_harness_dual_stream_demo(REPO_ROOT / "demo_audio/track_b/travel-usr-05-int_user0.wav")
    print(
        f"  PASS  dual-stream self-interrupt  (en   ) | events={dual_res['events']:3d} "
        f"| v20_hooks=OK tool_result={dual_res['has_release']} self_interrupted={dual_res['has_interrupt']}"
    )

    # Part 2: Track B v4.0 Dual-Stream deterministic rubric across all 6 modes + anti-loophole negative guards
    print("\n[2/3] Track B v4.0 Dual-Stream Deterministic Rubric (All 6 Modes + Anti-Loophole Guards):")
    v4_results = _run_v4_dual_stream_positive_checks()
    for row in v4_results:
        sc = row["scored"]
        lat = sc.get("interrupt_latency_s")
        lat_s = f"{lat:.2f}s" if isinstance(lat, (int, float)) else "n/a"
        print(
            f"  PASS  {row['id']:24s} [{row['mode']:19s}] | timing={sc['stage2_timing']} "
            f"content={sc['stage2_content']} lat={lat_s:6s} -> joint_pass={sc['joint_pass']}"
        )
    print("  PASS  Anti-loophole negative guards (actual_stop missed cut-in & empty remaining_steps rejected)")

    # Part 3: Coupled E2E-50 v4.2 suite contract verification
    e2e_path = REPO_ROOT / "coupled_e2e_50" / "e2e_suite_50_v42.json"
    e2e = json.loads(e2e_path.read_text(encoding="utf-8"))
    scens = e2e["scenarios"]
    by_lvl = (e2e.get("summary_counts") or {}).get("by_trackB_level") or {}
    n_single = int(by_lvl.get("L1", 0))
    n_dual = int(by_lvl.get("L2", 0)) + int(by_lvl.get("L3", 0))
    n_cancel = int(by_lvl.get("L2_L3_B8", 0))
    n_pairs = int((e2e.get("summary_counts") or {}).get("twin_pairs", 0))
    assert len(scens) == 50 and n_single == 16 and n_dual == 30 and n_cancel == 4 and n_pairs == 10
    print(f"\n[3/3] Coupled E2E-50 ({e2e.get('version', 'e2e_ab50_v4.2')}):")
    print(
        f"  OK    Loaded {len(scens)} scenarios "
        f"(single={n_single}, dual={n_dual}, cancel={n_cancel}, twin_pairs={n_pairs})"
    )

    print("\nAll Track B offline positive checks PASSED (8/8 positive scenarios + 2/2 negative guards)!")
    print("Next steps:")
    print("  - Implement MyCustomDuplexPort (send_audio / send_tool_result / receive) for your agent.")
    print("  - For built-in providers on full v4.0 audio: python3 fd_toolbench.py track-b eval --level l23 --provider gptlive")


async def _smoke_check_import() -> None:
    print("Track B harness & custom Port interface imported cleanly:", run_session.__name__)
    print("Run `python3 examples/track_b_custom_port.py --mock-demo` for an offline end-to-end positive demo.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B custom Port template & offline positive demo.")
    ap.add_argument(
        "--mock-demo",
        action="store_true",
        help="Run zero-API-key offline positive demo across L1 + all 6 v4.0 dual-stream modes + E2E-50 check",
    )
    args = ap.parse_args()
    if args.mock_demo:
        asyncio.run(run_mock_demo())
    else:
        asyncio.run(_smoke_check_import())


if __name__ == "__main__":
    main()
