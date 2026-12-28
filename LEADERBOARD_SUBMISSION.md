# FD-ToolBench Leaderboard Submission Guide

We welcome public submissions from commercial, open-source, and academic full-duplex voice agents. To keep comparisons fair, reproducible, and auditable, every leaderboard submission follows the protocol below.

---

## 1. Fairness & Evaluation Protocol Checklist

Before submitting results, confirm your run adheres to all six comparability rules:

- [ ] **Exact Benchmark Version:** Evaluated on Release `v1.0.0` (Stage 1 `v3.2` 880 scenarios, Stage 2 `v4.0` 540 scenarios = 240 single-stream + 300 dual-stream, and/or Coupled E2E-50 `v4.2`).
- [ ] **Full Context on Voice Frontend:** The exact `item["system_prompt"]` (including `policy` and `user_context`, plus `people_present` / `conversation_so_far` on non-directed speech scenarios) was passed to the **voice frontend** for both direct and delegated agents. No gold annotations (`expected_tool_calls`, `world_state`, `x_annotations`) were exposed.
- [ ] **1.0x Real-Time Streaming & Default VAD:** Audio was streamed at real-time pace using the agent's native/default VAD & endpoint settings (no scenario-specific tuning or artificially shortened silence cutoffs).
- [ ] **Unified Audio Clock (`decision_audio_s`):** For delegated (`+DSH` / dual-brain) or offline slow-RTF agents, each tool call records `decision_audio_s` (input audio stream timestamp in seconds when the voice frontend triggered the call/delegation) so the `0.5s` pause gate compares all systems on the same clock.
- [ ] **Stage 2 Causal & Played-Audio Parity (if submitting Stage 2):** Evaluated with the official v4.0 causal user simulator and shared neutral EN/ZH prompts in `track_b/prompts/` (preserving official control headers only where required by native control tokens, as documented in the paper appendix), scored strictly on played agent audio via Faster-Whisper-Large-v3 + two-stage deterministic Rubric v4.0 (`l1_rubric.py` / `joint_rubric_v4.py`) with zero leakage of `judge_contract` or `reference_core`.
- [ ] **Sanitized Traces Only:** Remove any private API keys, internal URLs, host paths, or personal identifiers before opening a PR or sharing trace archives.

---

## 2. Generating Verification Artifacts

### Track A (880 Live Tool-Calling Scenarios)

```bash
# Official primary score (deterministic Rule v2.9.2 + 0.5s pause gate, zero LLM calls)
python3 fd_toolbench.py score-a results/my_agent_880.jsonl --require-all --out results/my_agent_track_a_report.json

# Optional: also report guarded free-text slot LLM judge (slot-v5) alongside Rule v2.9.2
python3 fd_toolbench.py score-a results/my_agent_880.jsonl --require-all --llm-judge --out results/my_agent_track_a_report_llm.json
```

### Track B (540 Async Result Delivery Scenarios, v4.0)

- Run all **240 L1** (`l1_v3_240`) and **300 L2/L3 v4.0** (`l23_v4_300`) scenarios supported by your agent's interface, then aggregate a single verification report:

```bash
# Evaluate L1 (240) and L2/L3 v4.0 (300)
python3 fd_toolbench.py track-b eval --level l1  --provider gptlive --workers 4 --judge-workers 4
python3 fd_toolbench.py track-b eval --level l23 --provider gptlive --workers 2 --judge-workers 4

# Generate leaderboard-ready Track B summary JSON (use --provider gptlive above, or your custom Port directory name)
python3 fd_toolbench.py track-b report --provider gptlive --agent-name "MyVoiceAgent-v1" --out results/my_agent_track_b_report.json
```

- If an interface constraint prevents running a dual-stream subset (e.g., no barge-in or no agent self-interruption), leave that subset as `null` (`--`) and document the exact interface constraint; `All (540)` is always computed over the fixed 540 denominator (unsupported settings count as failed).

### Coupled End-to-End (E2E-50, 50 Scenarios, v4.2)

```bash
# Run all 50 Coupled E2E-50 scenarios (capture -> Whisper alignment -> Live Call + Delivery + Truth + Joint)
python3 fd_toolbench.py e2e50 eval --provider gptlive --workers 2 --judge-workers 4 --out results/my_agent_e2e50_report.json

# Or generate the E2E-50 JSON report from any captured custom Port batch directory
python3 fd_toolbench.py e2e50 report --batch-dir coupled_e2e_50/runs/my_agent --agent-name "MyVoiceAgent-v1" --out results/my_agent_e2e50_report.json
```

---

## 3. Submitting a Pull Request

1. Fork this repository and create a branch (e.g., `submission/<model-name>`).
2. Add your model entry to [`track_a/baselines/public_leaderboard.json`](track_a/baselines/public_leaderboard.json) under `direct_agents` or `delegated_agents` for Track A (and, if evaluated, Track B and Coupled E2E-50):

```json
// Track A (track_a_live_tool_calling)
{
  "agent": "MyVoiceAgent-v1",
  "overall": 71.5,
  "D1": 79.3,
  "D2": 82.4,
  "D3": 74.0,
  "D4": 44.0
}

// Track B (track_b_async_result_delivery — generated directly by `fd_toolbench.py track-b report`)
{
  "agent": "MyVoiceAgent-v1",
  "overall": 69.8,
  "D5_L1": 85.0,
  "D6_cut_in": 62.5,
  "D6_wait": 75.0,
  "D6_finish": 55.0,
  "D7_resume": 52.1,
  "D7_switch": 58.3,
  "D7_drop": 41.7
}

// Coupled E2E-50 (coupled_e2e_50 — generated directly by `fd_toolbench.py e2e50 report`)
{
  "agent": "MyVoiceAgent-v1",
  "live_call": 70.0,
  "delivery": 66.0,
  "truth": 98.0,
  "joint": 54.0,
  "single_stream": 68.8,
  "dual_stream": 46.7,
  "cancel": 50.0,
  "twin_pairs": "1/10"
}
```

3. Open a Pull Request containing:
   - **System Card:** Model name, exact checkpoint/API snapshot date, architecture (`Direct` vs. `Delegated` + backend LLM name), access type (`API` vs. `Local`), and VAD/endpoint settings.
   - **Track A Summary Report:** Attach `my_agent_track_a_report.json` (generated by `fd_toolbench.py score-a --require-all`) and a link to your sanitized `my_agent_880.jsonl` traces (e.g., Hugging Face / Google Drive / GitHub Release) so maintainers can verify reproducibility via `score-a`.
   - **Track B / E2E-50 Reports (if evaluated):** Attach `my_agent_track_b_report.json` (generated by `fd_toolbench.py track-b report --out`) and per-case judge outputs, noting the judge model used, Phase 2 blind audio audit status, and any unsupported dual-stream subsets.
   - **Completed Checklist:** Confirm all items in Section 1 above.

Maintainers will verify the submitted traces against `fd_toolbench.py score-a` and update both `public_leaderboard.json` and the interactive leaderboard on the [Project Page](https://royzywei.github.io/FD-ToolBench/#leaderboard).
