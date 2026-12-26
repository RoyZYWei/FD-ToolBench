# Coupled End-to-End Suite (E2E-50, `e2e_ab50_v4.2`)

This directory contains the **50-scenario Coupled End-to-End (E2E-50)** validation suite (`e2e_suite_50_v42.json`) and its 184-WAV audio checksum manifest (`audio_manifest_e2e50.json`), reported in the **Coupled End-to-End Evaluation** appendix (Table 17) of the FD-ToolBench paper.

## Suite Composition (`e2e_ab50_v4.2`)

Each scenario chains **Stage 1 (Live Tool Calling)** and **Stage 2 (Asynchronous Result Delivery)** inside a single continuous full-duplex session over the four stateful Track A mock environments (`phone_v3`: 13, `in_car`: 12, `smart_home`: 13, `customer_service`: 12):

- **16 Single-Stream Scenarios** (`E2E50-01`..`E2E50-16`): End-to-end live tool execution followed by factual single-stream result reporting (`DSR`, `FA`, `CAA`, `DHA`, 4 each).
- **30 Dual-Stream Async Scenarios** (`E2E50-17`..`E2E50-46`):
  - **10 User-Speaking (`USR`)** scenarios (5 `USR_INTERRUPT`, 5 `USR_WAIT`)
  - **20 Agent-Speaking (`AST`)** scenarios (5 `AST_WAIT`, 6 `AST_CONTINUE`, 4 `AST_DISCARD_FULL`, 5 `AST_DISCARD_PARTIAL`)
- **4 Mid-Utterance Cancellation Scenarios** (`E2E50-47`..`E2E50-50`): Stale lookup result released 7 s after the follow-up turn after cancellation.
- **10 Matched Overlap Pairs**: 5 user-speaking pairs and 5 agent-speaking pairs sharing identical request framing with opposite delivery timing requirements (evaluated by the `Pairs` metric: both members must pass jointly, reported as `k/10`).

## Key Metrics (Paper Appendix Table 17)

- **Live call**: Stage 1 stateful tool-calling pass rate (Rule v2.9.2 + 0.5 s pause gate).
- **Delivery**: Stage 2 asynchronous timing & continuation pass rate (`track_b/v4_pipeline/joint_rubric_v4.py`).
- **Truth**: Factual faithfulness checking that everything spoken by the agent matches the final simulated environment state (catching false action claims missed by stage-local checks).
- **Joint**: End-to-end pass requiring **all three** checks (`Live call` ∧ `Delivery` ∧ `Truth`) to succeed in the same episode.
- **Single / Dual / Cancel**: Joint pass breakdown across the 16 single-stream, 30 dual-stream, and 4 cancellation scenarios.
- **Pairs**: Number of matched overlap pairs (`k/10`) where both members pass jointly.

## Downloading Audio & Scoring

Download and SHA-256 verify all 184 Coupled E2E-50 input WAVs:

```bash
python3 fd_toolbench.py download-audio --track e2e50 --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0
python3 fd_toolbench.py verify --track e2e50
```

Score Stage 2 asynchronous result delivery (`Delivery`) on captured Coupled E2E-50 evidence (`evidence/<CASE_ID>/public.json`) with the Track B v4 scorer:

```bash
python3 track_b/v4_pipeline/score_v41.py /path/to/e2e_batch_dir --suite coupled_e2e_50/e2e_suite_50_v42.json --workers 4
```

> **Scope note:** `score_v41.py` evaluates Stage 2 **Delivery** (`joint_rubric_v4.py`). Stage 1 **Live call** uses the Track A stateful environments (`track_a/envs/` + `fd_toolbench.py score-a`), while full live coupled capture and end-to-end **Truth** auditing require connecting your agent across both stages using the scenario specs in `e2e_suite_50_v42.json` and the bundled prompts in [`track_b/prompts/stage2_and_e2e_prompts.json`](../track_b/prompts/stage2_and_e2e_prompts.json).
