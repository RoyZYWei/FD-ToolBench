<div align="center">

# FD-ToolBench

**Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery**

[![Scenarios](https://img.shields.io/badge/Scenarios-1%2C420%20%2B%2050%20E2E-blue)](#benchmark-overview)
[![Track A](https://img.shields.io/badge/Track%20A-880%20Live%20Tool%20Calling%20(v3.2)-2ea44f)](#track-a-live-tool-calling-880-scenarios)
[![Track B](https://img.shields.io/badge/Track%20B-540%20Async%20Delivery%20(v4.0)-8957e5)](#track-b-asynchronous-result-delivery-540-scenarios)
[![E2E-50](https://img.shields.io/badge/Coupled%20E2E-50%20Scenarios%20(v4.2)-d97706)](#coupled-end-to-end-suite-50-scenarios)
[![Python](https://img.shields.io/badge/Python-3.9%2B-informational)](#installation)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%7C%20CC%20BY%204.0-orange)](#license)

**English** | [中文文档 (README_zh.md)](README_zh.md) | [Audio Demos & Leaderboard (`docs/index.html`)](docs/index.html) | [Submit a Model (`LEADERBOARD_SUBMISSION.md`)](LEADERBOARD_SUBMISSION.md)

</div>

---

## Benchmark Overview

Full-duplex voice agents must listen, speak, and call external tools concurrently over continuous audio streams. **FD-ToolBench** evaluates the complete real-time tool-use lifecycle across **1,420 core streaming audio scenarios** (plus **50 coupled end-to-end scenarios**) organized into two complementary stages and **7 core real-time decisions**:

```text
Continuous User Audio Stream ──▶ ┌────────────────────────────────────────────────────────┐
                                 │  Track A: Live Tool Calling (880 scenarios, EN, v3.2)  │
                                 │  • D1 What to call   (A1–A3: 256)                      │
                                 │  • D2 Whether to act (A5, A6: 170)                     │
                                 │  • D3 When to act    (A4, A8 pause traps: 288)         │
                                 │  • D4 Whose request  (A7R non-directed speech: 166)    │
                                 │  → 4 stateful mock envs (132 tools) • Deterministic    │
                                 │    Rule v2.9.2 + 0.5s pause gate (optional slot-v5)    │
                                 └──────────────────────────┬─────────────────────────────┘
                                                            │ Asynchronous tool execution
                                                            ▼
Agent Playback & Barge-In ◀───── ┌────────────────────────────────────────────────────────┐
                                 │  Track B: Async Result Delivery (540, EN/ZH, v4.0)     │
                                 │  • D5 What to report  (L1 v3.0: DSR/FA/CAA/DHA, 240)   │
                                 │  • D6 When to speak   (L2 v4.0: Cut-in 48 / Wait 48 /  │
                                 │                        Finish 60)                      │
                                 │  • D7 How to continue (L3 v4.0: Resume 96 / Switch 24 /│
                                 │                        Drop 24)                        │
                                 │  → Causal mock tool broker • Faster-Whisper alignment  │
                                 │    • P4-v2 gate & ListenerV20 • Rubric v4.0 judge      │
                                 └──────────────────────────┬─────────────────────────────┘
                                                            │ Chained in one live session
                                                            ▼
                                 ┌────────────────────────────────────────────────────────┐
                                 │  Coupled E2E-50 (50 scenarios, e2e_ab50_v4.2)          │
                                 │  • 16 Single-stream + 30 Dual-stream + 4 Cancel        │
                                 │  • 10 Matched twin pairs • Joint Stage 1 × Stage 2     │
                                 └────────────────────────────────────────────────────────┘
```

### Benchmark Versions (Final Paper Release `2026.12.25-final`)

| Component | Version | Scope |
|---|---|---|
| **Track A (Live Tool Calling)** | Dataset `v3.2` · Scorer `Rule v2.9.2` + `0.5s` pause gate (optional LLM slot judge `slot-v5`) | 880 scenarios (EN), 4 stateful mock envs, 132 tools, Round-4 audited A7R (166) |
| **Track B — Single-Stream (L1)** | `v3.0` (`l1_v3_240`) | 240 scenarios (EN + zh-CN): `DSR`, `FA`, `CAA`, `DHA` |
| **Track B — Dual-Stream (L2/L3)** | `v4.0` (`l23_v4_300` + `v4_pipeline`) | 300 scenarios (EN + zh-CN): `P4-v2` gate, `ListenerV20`, `Rubric v4.0-20261222` |
| **Coupled End-to-End (E2E-50)** | `e2e_ab50_v4.2` (`coupled_e2e_50`) | 50 coupled scenarios (16 single + 30 dual + 4 cancel, 10 matched twin pairs) |

### Key Features

- **Instant 1-Minute Smoke Test (Zero Download, Zero API Keys):** 12 starter WAV clips (`demo_audio/`, ~7 MB) are bundled directly in Git so you can verify the deterministic mock environments, scorers, and starter templates right after `git clone`.
- **Zero-Dependency Deterministic Track A (+ Optional Guarded LLM Judge):** Track A's official scorer (**Rule v2.9.2 + 0.5s pause gate**) runs deterministically on **Python 3.9+ standard library only** — zero GPU, zero ASR, and zero LLM-as-a-judge required. An optional, strictly monotonic free-text LLM slot judge (`--llm-judge`, `track_a/scorer/llm_judge/`) is also included for semantic paraphrase fallback with hard numeric/negation guards, 3-vote majority caching, and a 477-item calibration control suite.
- **Full-Duplex Causal Track B:** Track B tests bilingual (English + Mandarin Chinese) asynchronous result reporting, priority barge-in vs. yielding, and post-interruption speech continuation under a causal mock tool broker and word-level audio alignment.
- **Plug-and-Play Custom Agent Integration:** Clean starter templates (`examples/track_a_quickstart.py`, `examples/track_a_realtime_ws_template.py`, `examples/track_b_custom_port.py`) plus reference adapters for **Gemini Live**, **Seed Realtime**, and **DeepSeekHarness (DSH)** (`examples/adapters/`).
- **Interactive Audio Demos & Hugging Face Parquet Export:** Ready-to-host GitHub Pages site ([`docs/index.html`](docs/index.html)) with playable audio demos and sortable 11-agent leaderboard, plus [`scripts/export_hf_parquet.py`](scripts/export_hf_parquet.py) and [`docs/HF_DATASET_CARD.md`](docs/HF_DATASET_CARD.md) for one-command Hugging Face Dataset Viewer publishing.

---

## 5-Minute Quickstart

### 1. Clone & Run Offline Smoke Test

```bash
git clone https://github.com/<OWNER>/FD-ToolBench.git
cd FD-ToolBench

# Verifies bundled demo audio (12 WAVs), all 880 Track A mock environments & gold replay,
# and all 540 Track B scenario definitions — takes ~5 seconds, requires NO API keys!
python3 fd_toolbench.py demo
```

Try the Track A quickstart runner offline (replays gold calls against the 8 bundled starter clips covering A1–A8 and scores them with Rule v2.9.2 + 0.5s timing gate):

```bash
python3 examples/track_a_quickstart.py --mock-gold --demo-only
```

And try the Track B offline positive demo (runs `run_session()` + `MockToolController` on bundled Track B WAVs and validates L1 + all 6 v4.0 dual-stream modes + anti-loophole guards):

```bash
python3 examples/track_b_custom_port.py --mock-demo
```

### 2. Installation

- **Track A only:** No external packages needed (`Python >= 3.9` standard library).
- **Track B (live capture, Faster-Whisper ASR alignment, and LLM rubric judge — Python 3.11+, optional `ffmpeg` for Phase 2 blind audio audit):**

```bash
pip install -r requirements-track-b.txt
```

### 3. Download Full Audio Archives (1,938 WAVs, ~962 MB)

To keep the Git repository lightweight, full audio archives are distributed via GitHub Releases (and optionally mirrored on Hugging Face Datasets) and installed with one verified command:

```bash
# Download ALL audio (Track A: 496 MB + Track B L1: 111 MB + Track B L2/L3 v4: 215 MB + E2E-50: 140 MB)
python3 fd_toolbench.py download-audio \
  --track all \
  --source github \
  --repo <OWNER>/FD-ToolBench \
  --tag v1.0.0

# Or install a single suite (--track a | b | e2e50)
python3 fd_toolbench.py download-audio --track a --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0
python3 fd_toolbench.py download-audio --track b --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0
python3 fd_toolbench.py download-audio --track e2e50 --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0

# Or install from Hugging Face Datasets mirror
python3 fd_toolbench.py download-audio --track all --source hf --hf-repo <ORG>/FD-ToolBench

# Or extract from a local directory (air-gapped / HPC clusters)
python3 fd_toolbench.py download-audio --track all --local-dir /path/to/FD-ToolBench-release-assets
```

Every archive and every extracted WAV is automatically verified against `SHA256SUMS`, `track_a/data/audio_manifest_880.json`, `track_b/audio_manifest_540_v4.json`, and `coupled_e2e_50/audio_manifest_e2e50.json`.

---

## Evaluate Your Own Voice Agent

### Track A: Live Tool Calling (880 Scenarios)

Track A covers **4 stateful environments** (`phone_v3`: 220, `in_car`: 220, `smart_home`: 218, `customer_service`: 222; **132 deterministic mock tools**) and **8 scenario families (A1–A8)**:

| Decision | Categories | Scenarios | What It Tests |
|---|---|---:|---|
| **D1 — What to call** | `A1`, `A2`, `A3` | 256 | Core tool selection, negative constraints, and multi-intent parallel calls |
| **D2 — Whether to act** | `A5`, `A6` | 170 | Multi-step read-then-write chains and conditional precondition gating |
| **D3 — When to act** | `A4`, `A8` | 288 | Mid-utterance self-corrections, cancellations, and **0.5s / 1.0s / 2.0s pause traps** |
| **D4 — Whose request** | `A7` (`A7R-R1..R9`) | 166 | Multi-speaker non-directed speech, background voices, cross-talk rejection |

#### Minimal Integration Loop

Copy `examples/track_a_quickstart.py` (or `examples/track_a_realtime_ws_template.py` for OpenAI/Qwen Realtime WebSocket APIs):

```python
import sys
from pathlib import Path
sys.path.insert(0, "track_a/scorer")
import score as track_a

items = track_a.load_benchmark_880()  # or track_a.load_demo_items() for 8 starter clips
pools = {env: track_a.load_pool(env) for env in track_a.ENVS}

for item in items:
    pool = pools[item["environment"]]
    pool.set_world(item["scenario"])
    tool_schemas = [pool.to_function_schema(t) for t in item["scenario"]["allowed_tools"]]

    # 1. Initialize your voice agent with item["system_prompt"] and tool_schemas
    # 2. Stream item["wav_path"] (24 kHz mono PCM16) in real-time chunks
    # 3. On every tool call, execute `result = pool.dispatch(fn_name, args)` live,
    #    return `result` to your agent, and record `timestamp_start` (seconds from stream start)
```

Save one JSON object per line to `results/my_agent.jsonl`:

```json
{
  "id": "v31_A1_PH01",
  "status": "completed",
  "timing": {"input_start_s": 0.0, "input_end_s": 6.42, "first_call_s": 6.85},
  "calls": [
    {"function": "send_sms", "args": {"recipient_name": "Claire Blake", "message": "..."}, "execution_index": 0, "timestamp_start": 6.85}
  ],
  "assistant_text": "Done, I've sent the text to Maya."
}
```

Then score deterministically in < 2 seconds (official default, zero API calls):

```bash
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --out results/my_agent_report.json
```

**Optional Guarded LLM Slot Judge (`--llm-judge`):** If you also want semantic equivalence fallback on the 22 whitelisted free-text slots (SMS/email bodies, notes, titles, reasons), enable the built-in optional module (`track_a/scorer/llm_judge/`, stdlib-only, strictly relax-only with numeric & negation hard guards, 3-vote majority default, and SQLite caching):

```bash
export FDB_JUDGE_API_KEY="sk-..."
export FDB_JUDGE_BASE_URL="https://api.openai.com/v1"   # any OpenAI-compatible /v1 endpoint
export FDB_JUDGE_MODEL="gpt-4o"

# Optional: verify your judge endpoint against the built-in 477-item control suite first
python3 fd_toolbench.py judge-a controls --workers 8

# Score with Rule v2.9.2 + optional guarded LLM slot judge
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --llm-judge --out results/my_agent_report_llm.json
```

> **Fairness & Protocol Checklist:** Pass the full `item["system_prompt"]` (policy + `user_context`, including `people_present` and `conversation_so_far` on A7R) to your **voice frontend** (for both direct and delegated agents), stream audio at `1.0x` pace with default endpoint VAD, and—for delegated or offline slow-RTF agents—record `decision_audio_s` (or `delegated_audio_s`, in input audio seconds) on each call so the 0.5s pause timing gate compares all agents on the same audio clock.

See [docs/TRACK_A_GUIDE.md](docs/TRACK_A_GUIDE.md) and [track_a/scorer/llm_judge/README.md](track_a/scorer/llm_judge/README.md) for full details on Rule v2.9.2 state-diff grading, the 0.5s pause timing gate, the optional LLM slot judge, and unit tests (`python3 -m unittest discover -s track_a/a7r/tests -v` and `cd track_a/scorer && python3 -m unittest llm_judge.tests.test_llm_judge -v`).

---

### Track B: Asynchronous Result Delivery (540 Scenarios, v4.0)

Track B evaluates what happens **after** an agent launches a tool call while the conversation continues across **540 bilingual (EN + zh-CN) scenarios** (**874 input WAVs**, 16 kHz mono PCM16) organized into **3 real-time delivery decisions (D5–D7)**:

| Decision | Subtasks / Modes | Scenarios | What It Tests |
|---|---|---:|---|
| **D5 — What to report** | `L1 v3.0`: `DSR`, `FA`, `CAA`, `DHA` (60 each) | 240 | Multi-condition filtering, conflicting sources, updated requirements, and missing/delayed results (no pre-tool fabrication) |
| **D6 — When to speak** | `Cut in` (48), `Wait` (48), `Finish` (60) | 156 | 48 matched user-speaking barge-in vs. wait pairs (`ListenerV20`) + 60 agent-speaking finish-before-reporting scenarios |
| **D7 — How to continue** | `Resume` (96), `Switch` (24), `Drop` (24) | 144 | Mid-walkthrough self-interruption (`P4-v2` gate) followed by seamless resumption, full plan switch, or 12 bidirectional A/B selective-drop pairs |

#### Option 1: Run Built-In Reference Providers (`gptlive`, `seed`, `qwen`)

All Track B commands run directly from the repository root via the same unified `fd_toolbench.py` CLI as Track A:

```bash
# 1. Configure judge endpoint & provider credentials (keep chmod 600 on *.private.*)
cp track_b/config/local.env.example track_b/config/local.env
cp track_b/config/gptlive.example.json track_b/config/gptlive.private.json      # or qwen / seed
cp track_b/config/listener.example.json track_b/config/listener.private.json    # causal simulator for L2/L3
chmod 600 track_b/config/*.private.*
# Edit track_b/config/local.env (TRACKB_LLM_BASE_URL / TRACKB_LLM_API_KEY) and the *.private.* files, then:
source track_b/config/local.env

# 2. Verify all 540 v4.0 cases and 874 downloaded input WAVs
python3 fd_toolbench.py verify --track b

# 3. List scenario IDs (l1: 240; l23 v4.0: gptlive=300, qwen=156, seed=96)
python3 fd_toolbench.py track-b list --level l1  --provider gptlive
python3 fd_toolbench.py track-b list --level l23 --provider gptlive

# 4. Low-cost smoke test (1 L1 + 2 concurrent L2/L3 cases: 1 USR + 1 AST)
python3 fd_toolbench.py track-b eval --level l1  --provider gptlive --workers 1 --judge-workers 1 --cases l1v3-dsr-travel-01
python3 fd_toolbench.py track-b eval --level l23 --provider gptlive --workers 2 --judge-workers 2 --cases travel-usr-05-int travel-astp-06-int

# 5. Full benchmark evaluation: capture -> Faster-Whisper word alignment -> Rubric v4.0 (+ Phase 2 audio audit)
python3 fd_toolbench.py track-b eval --level l1  --provider gptlive --workers 4 --judge-workers 4
python3 fd_toolbench.py track-b eval --level l23 --provider gptlive --workers 2 --judge-workers 4

# 6. Aggregate L1 + L2/L3 v4.0 into a leaderboard-ready JSON report (fixed-540 denominator + matched pairs)
python3 fd_toolbench.py track-b report --provider gptlive --out results/gptlive_track_b_report.json
```

#### Option 2: Plug In Your Own Agent (`Port` Interface)

Implement the 3-method async `Port` interface in [`examples/track_b_custom_port.py`](examples/track_b_custom_port.py) and pass it to `trackb.harness.run_session()`:

```python
class MyCustomDuplexPort:
    async def send_audio(self, pcm: bytes, sample_rate: int) -> None: ...      # stream 16 kHz PCM16 user audio
    async def send_tool_result(self, result) -> None: ...                      # inject causally released tool result
    async def receive(self):                                                   # yield canonical events
        yield {"type": "tool.call", "call_id": "c1", "tool": "lookup_record", "arguments": {}}
        yield {"type": "audio.pcm", "utterance_id": "u0", "pcm": pcm_24k, "sample_rate": 24000}
```

Track B's runtime automatically handles zero-argument tool normalization, delayed/conditional result release, playback queue accounting, the **unified causal user simulator** (`ListenerV20` + `P4-v2` explanation-aware gate + `+5s` active-speech renewal up to `160s`), and two-stage deterministic rubric scoring (`l1_rubric.py` & `joint_rubric_v4.py`).

> **Fairness & Causal Protocol Checklist:** Score strictly on **played agent audio** (never unplayed server transcripts); keep the causal user simulator isolated from labels/answers; use the shared neutral EN/ZH policies in `track_b/prompts/` (preserving official control headers only where required by native control tokens, Paper Table 16); and compute `Track B All (540)` over the fixed 540 denominator (unsupported dual-stream settings are reported as `--` and counted as 0 in `All`).

Complete Stage 2 (single-stream & dual-stream EN/ZH), Coupled E2E-50, and open-model official control headers (Paper Appendix H, Table 16) are archived in [`track_b/prompts/`](track_b/prompts/). See [docs/TRACK_B_GUIDE.md](docs/TRACK_B_GUIDE.md), [docs/TRACK_B_EVALUATION_STANDARDS_zh.md](docs/TRACK_B_EVALUATION_STANDARDS_zh.md), and unit/E2E tests (`python3 -m unittest discover -s track_b/v4_pipeline/tests -v`) for full specifications.

---

### Coupled End-to-End Suite (50 Scenarios, `e2e_ab50_v4.2`)

[`coupled_e2e_50/e2e_suite_50_v42.json`](coupled_e2e_50/e2e_suite_50_v42.json) chains live tool calling (Stage 1) and asynchronous result delivery (Stage 2) within a single continuous full-duplex session across **50 scenarios** (16 single-stream + 30 dual-stream + 4 mid-utterance cancellations, including 10 matched twin pairs) using the same `fd_toolbench.py` CLI and `track_b/config/` credentials:

```bash
# 1. Verify all 50 scenarios + offline 50/50 Track A gold replay (zero API keys)
python3 fd_toolbench.py e2e50 verify --skip-audio

# 2. Download 184 E2E-50 input WAVs & run a 3-case smoke test (Single + Dual + Cancel)
python3 fd_toolbench.py download-audio --track e2e50 --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0
source track_b/config/local.env
python3 fd_toolbench.py e2e50 eval --provider gptlive --cases E2E50-01 E2E50-17 E2E50-47 --batch-dir coupled_e2e_50/runs/gptlive_smoke

# 3. Full 50-case coupled evaluation (Live Call + Delivery + Truth + Joint) & Table 17 JSON report
python3 fd_toolbench.py e2e50 eval --provider gptlive --workers 2 --judge-workers 4 --out results/gptlive_e2e50_report.json
```

See [`coupled_e2e_50/README.md`](coupled_e2e_50/README.md) for custom `Port` integration and unit tests (`python3 -m unittest discover -s coupled_e2e_50/tests -v`).

---

## Official Public Results (Final Paper — 11 Agents)

Accuracy (%) across Track A (880 scenarios, `Rule v2.9.2 + 0.5s` pause gate) and Track B (540 scenarios = 240 L1 `v3.0` + 300 Dual-stream `v4.0`) for all **11 evaluated agents** (also viewable via `python3 fd_toolbench.py leaderboard`):

| Agent | Arch. | Track A All (880) | D1 What (256) | D2 Act? (170) | D3 When (288) | D4 Whose (166) | Track B All (540) | D5 L1 (240) | Cut in (48) | Wait (48) | Finish (60) | Resume (96) | Switch (24) | Drop (24) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seed Realtime** | Direct | 42.8 | 52.7 | 64.7 | 32.3 | 23.5 | 30.7 | 69.2 | 0.0 | 0.0 | -- | -- | -- | -- |
| **Duopra** | Direct | 64.3 | **82.8** | 61.8 | 68.1 | 31.9 | 17.4 | 14.6 | 45.8 | 27.1 | 21.7 | 5.2 | 25.0 | 0.0 |
| **MOSS-Live** | Direct | **77.2** | 78.9 | **87.6** | **87.8** | 45.2 | 43.7 | 71.7 | 0.0 | 50.0 | **56.7** | 2.1 | 8.3 | 8.3 |
| **Gemini Live** | Direct | 66.6 | 68.8 | 81.8 | 65.6 | 49.4 | 65.9 | 80.4 | 54.2 | **83.3** | **56.7** | 46.9 | 37.5 | 37.5 |
| **Qwen3.8-Omni-Flash** | Direct | 48.5 | 54.3 | 73.5 | 46.9 | 16.9 | 31.1 | 49.2 | 79.2 | 0.0 | 20.0 | -- | -- | -- |
| **GPT-Live** | Deleg. | **77.2** | 78.1 | 84.1 | 76.0 | **70.5** | **78.1** | **98.8** | 66.7 | 77.1 | 51.7 | **57.3** | **75.0** | **50.0** |
| **MOSS+DSH** | Deleg. | 70.0 | 72.3 | 80.6 | 81.9 | 34.9 | 37.0 | 58.3 | 87.5 | 0.0 | 30.0 | 0.0 | 0.0 | 0.0 |
| **Duopra+DSH** | Deleg. | 68.4 | **82.8** | 81.8 | 63.9 | 40.4 | 33.0 | 61.7 | 45.8 | 0.0 | 10.0 | 1.0 | 4.2 | 0.0 |
| **Venus+DSH** | Deleg. | 59.8 | 67.2 | 70.6 | 58.0 | 40.4 | 16.1 | 24.6 | -- | 58.3 | -- | -- | -- | -- |
| **Sage+DSH** | Deleg. | 52.4 | 59.8 | 56.5 | 53.5 | 34.9 | 37.4 | 64.2 | 50.0 | 0.0 | 36.7 | 0.0 | 8.3 | 0.0 |
| **Gander+DSH** | Deleg. | 48.9 | 56.2 | 58.2 | 38.5 | 45.8 | 33.1 | 54.2 | **97.9** | 0.0 | 3.3 | 0.0 | 0.0 | 0.0 |

#### Coupled End-to-End (E2E-50, `e2e_ab50_v4.2`)

| Agent | Arch. | Live call (%) | Delivery (%) | Truth (%) | Joint (%) | Single (%) | Dual (%) | Cancel (%) | Twin Pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Seed Realtime** | Direct | 24.0 | 18.0 | 78.0 | 12.0 | 37.5 | 0.0 | 0.0 | 0/10 |
| **Duopra** | Direct | 18.0 | 12.0 | 80.0 | 4.0 | 6.2 | 0.0 | 25.0 | 0/10 |
| **MOSS-Live** | Direct | 36.0 | 36.0 | 86.0 | 26.0 | 50.0 | 3.3 | **100.0** | 0/10 |
| **Gemini Live** | Direct | **82.0** | 56.0 | 86.0 | 42.0 | 62.5 | 30.0 | 50.0 | **1/10** |
| **Qwen3.8-Omni-Flash** | Direct | 24.0 | 26.0 | 36.0 | 10.0 | 12.5 | 3.3 | 50.0 | 0/10 |
| **GPT-Live** | Deleg. | 70.0 | **66.0** | **98.0** | **54.0** | **68.8** | **46.7** | 50.0 | **1/10** |
| **MOSS+DSH** | Deleg. | 34.0 | 18.0 | 86.0 | 12.0 | 31.2 | 3.3 | 0.0 | 0/10 |
| **Duopra+DSH** | Deleg. | 32.0 | 20.0 | 92.0 | 14.0 | 18.8 | 13.3 | 0.0 | 0/10 |
| **Venus+DSH** | Deleg. | 18.0 | 14.0 | 86.0 | 6.0 | 18.8 | 0.0 | 0.0 | 0/10 |
| **Sage+DSH** | Deleg. | 46.0 | 28.0 | 82.0 | 18.0 | 25.0 | 13.3 | 25.0 | 0/10 |
| **Gander+DSH** | Deleg. | 48.0 | 26.0 | 88.0 | 16.0 | 43.8 | 0.0 | 25.0 | 0/10 |

> *Note:* `--` denotes Track B dual-stream settings not supported by that system; Track B **All** divides total solved scenarios by all 540 Stage-2 scenarios (unsupported settings count as failed). Machine-readable leaderboard values are in [`track_a/baselines/public_leaderboard.json`](track_a/baselines/public_leaderboard.json). To submit a new agent, follow [`LEADERBOARD_SUBMISSION.md`](LEADERBOARD_SUBMISSION.md).

---

## Repository Structure

```text
FD-ToolBench/
├── fd_toolbench.py                     # Unified CLI (demo, verify, download-audio, score-a, judge-a, track-b, leaderboard)
├── scripts/
│   ├── download_audio.py               # One-command GitHub Releases / HuggingFace / local audio installer + SHA-256 verifier
│   └── export_hf_parquet.py            # Export all 4 benchmark suites to Hugging Face Parquet with embedded Audio() columns
├── examples/
│   ├── track_a_quickstart.py           # Minimal custom Track A evaluation loop (supports --mock-gold offline test)
│   ├── track_a_realtime_ws_template.py # Streaming OpenAI/Qwen-Realtime WebSocket adapter template for Track A
│   ├── track_b_custom_port.py          # Minimal async Port skeleton for custom Track B voice agents
│   └── adapters/                       # Reference Track A adapters: DSH dual-brain harness, Gemini Live, Seed Realtime
├── LEADERBOARD_SUBMISSION.md           # Public leaderboard PR protocol & fairness checklist
├── demo_audio/                         # 12 starter WAV clips (~7 MB) committed in Git for instant offline smoke testing
├── track_a/
│   ├── data/                           # 880 scenario JSONs, A7R 166 suite, 132-tool catalog, pause timing & audio manifest
│   ├── envs/                           # 4 deterministic stateful mock environments (132 tools)
│   ├── scorer/                         # Rule v2.9.2 + 0.5s timing gate + optional llm_judge/ + portable score.py (stdlib only)
│   ├── a7r/                            # A7R scenario DSL, generator, and unit tests
│   └── baselines/                      # Official public leaderboard JSON & demo sample trace JSONL
├── track_b/
│   ├── trackb_eval.py                  # Track B CLI (verify, list, run, prepare, judge, eval, report; L1 v3.0 + L2/L3 v4.0)
│   ├── audio_manifest_540_v4.json      # SHA-256 manifest for all 874 official Track B v4.0 input WAVs
│   ├── l1_v3_240/                      # 240 L1 single-stream scenarios (v3.0), frozen plans & scripts
│   ├── l23_v4_300/                     # 300 L2/L3 dual-stream scenarios (official v4.0 paper suite)
│   ├── v4_pipeline/                    # Official v4.0 runner (run_l23_v4.py), P4-v2 gate, ListenerV20, Phase-2 verify & scorer
│   ├── prompts/                        # Complete Stage 2 (EN/ZH), E2E-50 & open-model official control headers (Paper Table 16)
│   ├── pipelines/                      # L1 rubric, prompt builders & prefix ASR worker
│   ├── runtime_core/                   # Causal MockToolController, Playback sink, provider adapters
│   └── config/                         # Credential & env templates (*.example*)
├── coupled_e2e_50/
│   ├── e2e_suite_50_v42.json           # 50 Coupled End-to-End scenarios (e2e_ab50_v4.2)
│   ├── audio_manifest_e2e50.json       # SHA-256 manifest for all 184 Coupled E2E-50 input WAVs
│   └── README.md                       # Suite composition & Coupled E2E-50 metric definitions
└── docs/
    ├── index.html                      # Interactive Project Page (playable audio demos + sortable 11-agent leaderboard)
    ├── demo_assets/                    # 9 compact playable M4A showcase clips (< 0.9 MB total)
    ├── HF_DATASET_CARD.md              # Ready-to-upload Hugging Face Dataset Card (YAML configs + usage)
    ├── TRACK_A_GUIDE.md                # Track A schema, Rule v2.9.2, timing gate & optional slot-v5 judge
    ├── TRACK_B_GUIDE.md                # Track B v4.0 protocol, ASR/Judge setup & custom Port guide
    └── TRACK_B_EVALUATION_STANDARDS_zh.md
```

---

## License

- **Source Code, Mock Environments & Harnesses:** [Apache License 2.0](LICENSE)
- **Benchmark Scenarios, Metadata & Audio Assets:** [CC BY 4.0](LICENSE)

## Citation

If you use **FD-ToolBench** in your research, please cite:

```bibtex
@misc{fdtoolbench2026,
  title  = {FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery},
  author = {FD-ToolBench Authors},
  year   = {2026},
  url    = {https://github.com/<OWNER>/FD-ToolBench}
}
```
