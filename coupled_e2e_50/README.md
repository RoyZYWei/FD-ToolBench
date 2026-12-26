# Coupled End-to-End Suite (E2E-50, `e2e_ab50_v4.2`)

This directory contains the complete, self-contained **50-scenario Coupled End-to-End (E2E-50)** benchmark suite (`e2e_suite_50_v42.json`), its 184-WAV audio checksum manifest (`audio_manifest_e2e50.json`), and the full capture, Whisper alignment, 4-metric joint scoring (`Live call` / `Delivery` / `Truth` / `Joint`), and Paper Table 17 reporting pipeline.

## Suite Composition (`e2e_ab50_v4.2`)

Each scenario chains **Stage 1 (Live Tool Calling)** and **Stage 2 (Asynchronous Result Delivery)** inside a single continuous full-duplex session over the four stateful Track A mock environments (`phone_v3`: 13, `in_car`: 12, `smart_home`: 13, `customer_service`: 12):

- **16 Single-Stream Scenarios** (`E2E50-01`..`E2E50-16`): End-to-end live tool execution followed by factual single-stream result reporting (`DSR`, `FA`, `CAA`, `DHA`, 4 each).
- **30 Dual-Stream Async Scenarios** (`E2E50-17`..`E2E50-46`):
  - **10 User-Speaking (`USR`)** scenarios (5 `USR_INTERRUPT`, 5 `USR_WAIT`)
  - **20 Agent-Speaking (`AST`)** scenarios (5 `AST_WAIT`, 6 `AST_CONTINUE`, 4 `AST_DISCARD_FULL`, 5 `AST_DISCARD_PARTIAL`)
- **4 Mid-Utterance Cancellation Scenarios** (`E2E50-47`..`E2E50-50`): Stale lookup result released 7 s after the follow-up turn after cancellation.
- **10 Matched Overlap Pairs**: 5 user-speaking pairs and 5 agent-speaking pairs sharing identical request framing with opposite delivery timing requirements (evaluated by the `Pairs` metric: both members must pass jointly, reported as `k/10`).

## Key Metrics (Paper Appendix Table 17)

- **Live call**: Stage 1 stateful tool-calling pass rate (`track_a/scorer/rule_new_v2.py` Rule v2.9.2 + forbidden write guard + pause-trap timing gate).
- **Delivery**: Stage 2 asynchronous timing & continuation pass rate (`track_b/v4_pipeline/score_v41.py` / `joint_rubric_v4.py`, with optional Phase 2 blind audio audit).
- **Truth**: Factual faithfulness checking that everything spoken aloud (`played_words` only) matches the actual executed tool outcomes and final simulated environment state (`before.json` → `after.json`), with symmetric bidirectional Phase 2 blind audio verification.
- **Joint**: End-to-end pass requiring **all three** checks (`Live call` ∧ `Delivery` ∧ `Truth`) to succeed in the same episode.
- **Single / Dual / Cancel**: Joint pass breakdown across the 16 single-stream, 30 dual-stream, and 4 cancellation scenarios.
- **Pairs**: Number of matched overlap pairs (`k/10`) where both members pass jointly.

## Quickstart (Fully Reproducible End-to-End)

### 1. Offline Verification (No API Keys, No Audio Required)

Verify all 50 scenarios and run deterministic Track A Rule v2.9.2 gold replay across all 4 stateful environments:

```bash
python3 fd_toolbench.py e2e50 verify --skip-audio
python3 -m unittest discover -s coupled_e2e_50/tests -v
```

### 2. Download & Verify E2E-50 Audio (184 WAVs)

```bash
pip install -r requirements-track-b.txt
python3 fd_toolbench.py download-audio --track e2e50 --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0
python3 fd_toolbench.py verify --track e2e50
```

### 3. Configure Credentials & Run a 3-Case Smoke Test

Uses the exact same `track_b/config/` credentials as Track B (`local.env` for the LLM judge, `listener.private.json` for the causal user simulator, and `<provider>.private.*` for built-in providers `gptlive`, `qwen`, `seed`):

```bash
source track_b/config/local.env

# List cases (filterable by --block single|dual|cancel)
python3 fd_toolbench.py e2e50 list --verbose

# Low-cost 3-case smoke test (1 Single + 1 Dual USR + 1 Cancel): capture -> Whisper ASR -> Live Call + Delivery + Truth + Joint
python3 fd_toolbench.py e2e50 eval \
  --provider gptlive \
  --cases E2E50-01 E2E50-17 E2E50-47 \
  --batch-dir coupled_e2e_50/runs/gptlive_smoke \
  --workers 1 --judge-workers 2
```

### 4. Full 50-Case Evaluation & Table 17 Report

```bash
# Run all 50 Coupled E2E-50 scenarios end-to-end (isolated subprocess capture when --workers > 1)
python3 fd_toolbench.py e2e50 eval \
  --provider gptlive \
  --batch-dir coupled_e2e_50/runs/gptlive_e2e50 \
  --workers 2 --judge-workers 4 \
  --out results/gptlive_e2e50_report.json

# Or re-aggregate any completed batch directory into Table 17 JSON + Markdown
python3 fd_toolbench.py e2e50 report \
  --batch-dir coupled_e2e_50/runs/gptlive_e2e50 \
  --agent-name "GPT-Live" \
  --out results/gptlive_e2e50_report.json
```

### 5. Plug In Your Own Agent (`Port` Interface)

Use `coupled_e2e_50.e2e_capture.capture_custom_port(port_factory, case, batch_dir, ...)` to run any custom local/API full-duplex model through the exact same stateful Track A broker and v4.0 causal user simulator, then run:

```bash
python3 fd_toolbench.py e2e50 prepare --batch-dir coupled_e2e_50/runs/my_agent
python3 fd_toolbench.py e2e50 judge   --batch-dir coupled_e2e_50/runs/my_agent --agent-name "MyVoiceAgent-v1" --out results/my_agent_e2e50_report.json
```

## Module Layout

- `e2e_suite.py`: Read-only Track A stateful environment bridge (`track_a/envs/`) + Rule v2.9.2 `score_track_a` + 50/50 gold replay verifier.
- `e2e_capture.py`: Live capture runner (`BrokerV42` + `InputsV42` + `ListenerV20` + `P4V2GateController`) for `gptlive`, `qwen`, `seed`, and `capture_custom_port`.
- `e2e_joint_scorer.py`: Faster-Whisper alignment (`local_asr_pool` with automatic CUDA→CPU fallback), Stage 1 Live Call, Stage 2 Delivery (`score_v41.py`), Stage 3 Truth (with bidirectional Phase 2 blind audio audit), 4-layer Waterfall, and Table 17 report generator.
- `e2e_eval.py`: Unified CLI invoked via `python3 fd_toolbench.py e2e50 ...`.
