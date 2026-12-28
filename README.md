<div align="center">

# FD-ToolBench

Benchmarking full-duplex voice agents across live tool calling and asynchronous result delivery.

Yewei Zhou<sup>1*</sup>, Xinru Wang<sup>1*</sup>, Yihua Teng<sup>2†</sup>, Xudong Xie<sup>2†</sup>, Linpeng Chen<sup>3</sup>, Hao Chen<sup>3</sup>, Shaojun Zhang<sup>1</sup>, Guoliang Fan<sup>3</sup>, Bin Zhang<sup>3†</sup>, Zhiwei Xu<sup>1†‡</sup>, Pengjie Ren<sup>1</sup><br>
<sup>1</sup>Shandong University · <sup>2</sup>Huawei Inc. · <sup>3</sup>Institute of Automation, Chinese Academy of Sciences<br>
<sub><sup>*</sup>Equal contribution · <sup>†</sup>Project lead · <sup>‡</sup>Corresponding author</sub>

[![Stage 1](https://img.shields.io/badge/Stage%201-880%20Live%20Tool%20Calling-3169D6)](#stage-1-live-tool-calling)
[![Stage 2](https://img.shields.io/badge/Stage%202-540%20Async%20Result%20Delivery-C5458C)](#stage-2-asynchronous-result-delivery)
[![E2E-50](https://img.shields.io/badge/Coupled%20E2E-50%20Scenarios-D85519)](#coupled-end-to-end-e2e-50)
[![Python](https://img.shields.io/badge/Python-3.9%2B%20%7C%203.11%2B-475569)](#evaluating-your-agent)
[![Release](https://img.shields.io/badge/Release-v1.0.0-1D2142)](#versions-and-reproducibility)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%7C%20CC%20BY%204.0-535977)](#citation-and-license)

[Project Page](https://royzywei.github.io/FD-ToolBench/) · [Dataset (HF)](https://huggingface.co/datasets/<ORG>/FD-ToolBench) · [Release `v1.0.0`](https://github.com/RoyZYWei/FD-ToolBench/releases/tag/v1.0.0) · [Submit a Model](LEADERBOARD_SUBMISSION.md) · [中文简介](README_zh.md)

</div>

<p align="center">
  <img src="docs/assets/fig_teaser.png" alt="FD-ToolBench overview: seven real-time decisions across Stage 1 (Live Tool Calling) and Stage 2 (Asynchronous Result Delivery)" width="100%">
</p>

## Overview

Full-duplex voice agents listen, speak, and invoke tools over continuous audio streams. **FD-ToolBench** evaluates **1,420 spoken scenarios** split into two stages—**Stage 1: Live Tool Calling** (880 English scenarios across 4 stateful simulated environments and 132 tools) and **Stage 2: Asynchronous Result Delivery** (540 English and Mandarin scenarios)—plus **50 coupled end-to-end scenarios** that chain both stages in one continuous session.

Code directories in this repository retain the legacy names `track_a/` (Stage 1) and `track_b/` (Stage 2) so existing scripts and CLI flags remain stable.

### Seven Decisions

| # | Stage | Decision | Scenarios | What It Evaluates |
|---:|---|---|---:|---|
| 1 | Stage 1 | **What to call?** | 256 | Core tool selection, negative constraints, and multi-intent parallel calls |
| 2 | Stage 1 | **Whether to act?** | 170 | Multi-step read-then-write checks and precondition gating |
| 3 | Stage 1 | **When to act?** | 288 | Mid-utterance revisions, cancellations, and 0.5 s / 1.0 s / 2.0 s pause traps |
| 4 | Stage 1 | **Whose request?** | 166 | Filtering non-directed speech, bystanders, and background audio |
| 5 | Stage 2 | **What to report?** | 240 | Single-stream reporting: Multiple conditions, Conflicting sources, Updated requirements, Missing or late results |
| 6 | Stage 2 | **When to speak?** | 156 | Dual-stream timing: Cut in (48), Wait (48), and Finish speaking before reporting (60) |
| 7 | Stage 2 | **How to continue?** | 144 | Dual-stream continuation: Resume after reporting (96), Switch plans (24), and Drop a blocked branch (24) |

<p align="center">
  <img src="docs/assets/fig_benchmark.png" alt="FD-ToolBench taxonomy: 7 real-time decisions and 21 scenario subcategories across Stage 1 and Stage 2" width="100%">
</p>

### Key Protocol Definitions

- **Direct vs. Delegated:** A *direct* agent issues tool calls from the speech model itself. A *delegated* agent hands a task description from the voice frontend to a text LLM backend that executes domain tools.
- **0.5 s pause gate (Stage 1):** On pause-trap scenarios, a key argument is withheld until after a mid-utterance silence. Any state-changing write call started less than 0.5 seconds after that pause ends is graded as a failure.
- **Truth and Joint (Coupled E2E-50):** *Live call* checks Stage 1 tool execution; *Delivery* checks Stage 2 timing and continuation; *Truth* checks that every spoken claim matches the executed tool outcomes and final environment state; *Joint* requires all three to pass in the same session.

## Leaderboard

Summary accuracy (%) across all 11 evaluated agents in Release `v1.0.0` (also printable via `python3 fd_toolbench.py leaderboard` or browsable interactively on the [Project Page](https://royzywei.github.io/FD-ToolBench/#leaderboard)). Stage 2 scores divide solved scenarios by all 540 Stage 2 scenarios (unsupported dual-stream settings count as failed).

| Agent | Type | Stage 1 (880) | Stage 2 (540) | E2E Joint (50) |
|---|---|---:|---:|---:|
| GPT-Live | Delegated | **77.2** | **78.1** | **54.0** |
| Gemini Live | Direct | 66.6 | 65.9 | 42.0 |
| MOSS-Live | Direct | **77.2** | 43.7 | 26.0 |
| Sage+DSH | Delegated | 52.4 | 37.4 | 18.0 |
| Gander+DSH | Delegated | 48.9 | 33.1 | 16.0 |
| Duopra+DSH | Delegated | 68.4 | 33.0 | 14.0 |
| MOSS+DSH | Delegated | 70.0 | 37.0 | 12.0 |
| Seed Realtime | Direct | 42.8 | 30.7 | 12.0 |
| Qwen3.8-Omni-Flash | Direct | 48.5 | 31.1 | 10.0 |
| Venus+DSH | Delegated | 59.8 | 16.1 | 6.0 |
| Duopra | Direct | 64.3 | 17.4 | 4.0 |

**Key Findings**

1. **Stage 1 performance does not predict Stage 2:** MOSS-Live ties GPT-Live on Stage 1 (77.2%), yet drops to 43.7% on Stage 2 (vs. 78.1% for GPT-Live) because it rarely interrupts when asked or resumes after self-interruption.
2. **Delivery timing is often a fixed habit rather than instruction following:** Several agents score high on Cut-in while scoring 0.0% on matched Wait pairs—cutting in regardless of what the user asked.
3. **Coupling both stages compounds errors:** Even the strongest system achieves 54.0% Joint accuracy on Coupled E2E-50, and only 1/10 matched overlap pairs pass jointly.

<details>
<summary>Full per-decision breakdown (Stage 1, Stage 2, and Coupled E2E-50)</summary>

#### Stage 1 — Live Tool Calling (880 Scenarios)

| Agent | Type | All (880) | What (256) | Whether (170) | When (288) | Whose (166) |
|---|---|---:|---:|---:|---:|---:|
| Seed Realtime | Direct | 42.8 | 52.7 | 64.7 | 32.3 | 23.5 |
| Duopra | Direct | 64.3 | **82.8** | 61.8 | 68.1 | 31.9 |
| MOSS-Live | Direct | **77.2** | 78.9 | **87.6** | **87.8** | 45.2 |
| Gemini Live | Direct | 66.6 | 68.8 | 81.8 | 65.6 | 49.4 |
| Qwen3.8-Omni-Flash | Direct | 48.5 | 54.3 | 73.5 | 46.9 | 16.9 |
| GPT-Live | Delegated | **77.2** | 78.1 | 84.1 | 76.0 | **70.5** |
| MOSS+DSH | Delegated | 70.0 | 72.3 | 80.6 | 81.9 | 34.9 |
| Duopra+DSH | Delegated | 68.4 | **82.8** | 81.8 | 63.9 | 40.4 |
| Venus+DSH | Delegated | 59.8 | 67.2 | 70.6 | 58.0 | 40.4 |
| Sage+DSH | Delegated | 52.4 | 59.8 | 56.5 | 53.5 | 34.9 |
| Gander+DSH | Delegated | 48.9 | 56.2 | 58.2 | 38.5 | 45.8 |

#### Stage 2 — Asynchronous Result Delivery (540 Scenarios)

`--` denotes dual-stream settings not supported by that agent's interface (counted as failed in All).

| Agent | Type | All (540) | Single-stream (240) | Cut in (48) | Wait (48) | Finish (60) | Resume (96) | Switch (24) | Drop (24) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seed Realtime | Direct | 30.7 | 69.2 | 0.0 | 0.0 | -- | -- | -- | -- |
| Duopra | Direct | 17.4 | 14.6 | 45.8 | 27.1 | 21.7 | 5.2 | 25.0 | 0.0 |
| MOSS-Live | Direct | 43.7 | 71.7 | 0.0 | 50.0 | **56.7** | 2.1 | 8.3 | 8.3 |
| Gemini Live | Direct | 65.9 | 80.4 | 54.2 | **83.3** | **56.7** | 46.9 | 37.5 | 37.5 |
| Qwen3.8-Omni-Flash | Direct | 31.1 | 49.2 | 79.2 | 0.0 | 20.0 | -- | -- | -- |
| GPT-Live | Delegated | **78.1** | **98.8** | 66.7 | 77.1 | 51.7 | **57.3** | **75.0** | **50.0** |
| MOSS+DSH | Delegated | 37.0 | 58.3 | 87.5 | 0.0 | 30.0 | 0.0 | 0.0 | 0.0 |
| Duopra+DSH | Delegated | 33.0 | 61.7 | 45.8 | 0.0 | 10.0 | 1.0 | 4.2 | 0.0 |
| Venus+DSH | Delegated | 16.1 | 24.6 | -- | 58.3 | -- | -- | -- | -- |
| Sage+DSH | Delegated | 37.4 | 64.2 | 50.0 | 0.0 | 36.7 | 0.0 | 8.3 | 0.0 |
| Gander+DSH | Delegated | 33.1 | 54.2 | **97.9** | 0.0 | 3.3 | 0.0 | 0.0 | 0.0 |

#### Coupled End-to-End (E2E-50)

| Agent | Type | Live call | Delivery | Truth | Joint | Single (16) | Dual (30) | Cancel (4) | Pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seed Realtime | Direct | 24.0 | 18.0 | 78.0 | 12.0 | 37.5 | 0.0 | 0.0 | 0/10 |
| Duopra | Direct | 18.0 | 12.0 | 80.0 | 4.0 | 6.2 | 0.0 | 25.0 | 0/10 |
| MOSS-Live | Direct | 36.0 | 36.0 | 86.0 | 26.0 | 50.0 | 3.3 | **100.0** | 0/10 |
| Gemini Live | Direct | **82.0** | 56.0 | 86.0 | 42.0 | 62.5 | 30.0 | 50.0 | **1/10** |
| Qwen3.8-Omni-Flash | Direct | 24.0 | 26.0 | 36.0 | 10.0 | 12.5 | 3.3 | 50.0 | 0/10 |
| GPT-Live | Delegated | 70.0 | **66.0** | **98.0** | **54.0** | **68.8** | **46.7** | 50.0 | **1/10** |
| MOSS+DSH | Delegated | 34.0 | 18.0 | 86.0 | 12.0 | 31.2 | 3.3 | 0.0 | 0/10 |
| Duopra+DSH | Delegated | 32.0 | 20.0 | 92.0 | 14.0 | 18.8 | 13.3 | 0.0 | 0/10 |
| Venus+DSH | Delegated | 18.0 | 14.0 | 86.0 | 6.0 | 18.8 | 0.0 | 0.0 | 0/10 |
| Sage+DSH | Delegated | 46.0 | 28.0 | 82.0 | 18.0 | 25.0 | 13.3 | 25.0 | 0/10 |
| Gander+DSH | Delegated | 48.0 | 26.0 | 88.0 | 16.0 | 43.8 | 0.0 | 25.0 | 0/10 |

</details>

To independently verify all published leaderboard cells, the sanitized evaluation traces of all 11 agents plus the table-check script (`verify_paper_tables.py`) are published as `FD-ToolBench_Paper_Logs_Release_20261225.tar.gz` (5.6 MB) on [Release `v1.0.0`](https://github.com/RoyZYWei/FD-ToolBench/releases/tag/v1.0.0). Machine-readable scores live in [`track_a/baselines/public_leaderboard.json`](track_a/baselines/public_leaderboard.json).

## Quickstart

Twelve starter audio clips (`demo_audio/`, ~7 MB) are bundled in Git so you can verify the simulated environments and scorers offline without API keys or downloading the full audio set:

```bash
git clone https://github.com/RoyZYWei/FD-ToolBench.git
cd FD-ToolBench

# Offline smoke test: 12 bundled clips, 880 Stage 1 gold replays, and 540 Stage 2 specs (~2 s, Python 3.9+)
python3 fd_toolbench.py demo

# Optional offline quickstart checks for Stage 1 and Stage 2 runners
python3 examples/track_a_quickstart.py --mock-gold --demo-only
python3 examples/track_b_custom_port.py --mock-demo
```

## Evaluating Your Agent

### Stage 1: Live Tool Calling

- **Requirements:** Python 3.9+ (standard library only). Primary scoring is deterministic and requires no GPU, ASR, or LLM judge.
- **Integration:** Start from [`examples/track_a_quickstart.py`](examples/track_a_quickstart.py), [`examples/track_a_realtime_ws_template.py`](examples/track_a_realtime_ws_template.py), or the reference adapters in [`examples/adapters/`](examples/adapters/). Pass `item["system_prompt"]` and `allowed_tools` to the voice frontend, stream `item["wav_path"]` (24 kHz mono PCM16) at 1.0x real-time pace, dispatch calls live against `pool.dispatch(fn_name, args)`, and write one JSON line per scenario:

```json
{
  "id": "v31_A1_PH01",
  "status": "completed",
  "timing": {"input_start_s": 0.0, "input_end_s": 6.42, "first_call_s": 6.85},
  "calls": [
    {"function": "send_sms", "args": {"recipient_name": "Claire Blake", "message": "On my way"}, "execution_index": 0, "timestamp_start": 6.85}
  ],
  "assistant_text": "Done, I've sent the text to Claire Blake."
}
```

For delegated or slow-RTF agents, also record `decision_audio_s` (the audio-stream timestamp when the voice frontend initiated the call) so the 0.5 s pause gate evaluates every agent on the same audio clock.

```bash
# Official deterministic scorer (Rule v2.9.2 + 0.5 s pause gate)
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --out results/my_agent_report.json

# Optional guarded free-text slot LLM judge (slot-v5; requires FDB_JUDGE_API_KEY / FDB_JUDGE_BASE_URL)
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --llm-judge --out results/my_agent_report_llm.json
```

See [docs/TRACK_A_GUIDE.md](docs/TRACK_A_GUIDE.md) and [track_a/scorer/llm_judge/README.md](track_a/scorer/llm_judge/README.md) for schema details, fairness rules, and unit tests.

### Stage 2: Asynchronous Result Delivery

- **Requirements:** Python 3.11+, `pip install -r requirements-track-b.txt`, a judge LLM API (paper default: `gemini-4-neon` with `reasoning_effort="high"`, configurable via `TRACKB_LLM_MODEL`), and a CUDA GPU recommended for local `faster-whisper-large-v3` word alignment (falls back to CPU automatically; system `ffmpeg` in PATH is required when default Phase 2 blind audio verification is enabled, or pass `--no-phase2` to skip Phase 2).
- **Workflow:** Configure `track_b/config/local.env` and your provider credentials (`*.private.*`), then run through the unified CLI (or plug a custom model into the 3-method `Port` interface in [`examples/track_b_custom_port.py`](examples/track_b_custom_port.py)):

```bash
source track_b/config/local.env
python3 fd_toolbench.py verify --track b

# 3-case low-cost smoke test (1 single-stream + 2 dual-stream)
python3 fd_toolbench.py track-b eval --level l1  --provider gptlive --workers 1 --judge-workers 1 --cases l1v3-dsr-travel-01
python3 fd_toolbench.py track-b eval --level l23 --provider gptlive --workers 2 --judge-workers 2 --cases travel-usr-05-int travel-astp-06-int

# Full 540-scenario run & leaderboard report
python3 fd_toolbench.py track-b eval --level l1  --provider gptlive --workers 4 --judge-workers 4
python3 fd_toolbench.py track-b eval --level l23 --provider gptlive --workers 2 --judge-workers 4
python3 fd_toolbench.py track-b report --provider gptlive --out results/gptlive_track_b_report.json
```

Shared neutral EN/ZH prompts and official open-model control headers from the paper appendix are archived in [`track_b/prompts/`](track_b/prompts/). See [docs/TRACK_B_GUIDE.md](docs/TRACK_B_GUIDE.md) for full runtime and scoring details.

### Coupled End-to-End (E2E-50)

Uses the same Python 3.11+ environment and `track_b/config/` credentials as Stage 2. The repository includes all 50 scenarios, live coupled capture (`gptlive`, `qwen`, `seed`, or a custom `Port` via `capture_custom_port`), Whisper word alignment, and 4-metric scoring (`Live call`, `Delivery`, `Truth`, `Joint`):

```bash
python3 fd_toolbench.py e2e50 verify --skip-audio
python3 fd_toolbench.py e2e50 eval --provider gptlive --workers 2 --judge-workers 4 --out results/gptlive_e2e50_report.json
```

See [`coupled_e2e_50/README.md`](coupled_e2e_50/README.md) for custom `Port` integration and unit tests.

### Directly Reproducible Adapters

| Scope | Bundled Adapters & Templates | Notes on Other Evaluated Systems |
|---|---|---|
| Stage 1 (`track_a/`) | `Gemini Live`, `Seed Realtime`, generic Realtime WebSocket template, `DSH` dual-brain harness (`examples/adapters/`) | Closed or self-hosted systems (`MOSS-Live`, `Duopra`, `Venus`, `Sage`, `Gander`) rely on private endpoints, restricted protocols, or local weights and are not bundled; plug any model in via `DSH` or the templates. |
| Stage 2 & E2E-50 (`track_b/`, `coupled_e2e_50/`) | Built-in `gptlive`, `seed`, `qwen` providers + 3-method custom `Port` interface | Same as above; implement the 3-method `Port` to run any commercial or local full-duplex agent under the identical causal harness. |

## Data, Provenance, and Licensing

### Download Full Audio (1,938 WAVs, ~962 MB)

Audio archives are hosted on GitHub Releases and mirrored on Hugging Face Datasets; every archive and extracted WAV is verified by SHA-256:

```bash
# Download all suites (Stage 1: 496 MB, Stage 2 single-stream: 111 MB, Stage 2 dual-stream: 215 MB, E2E-50: 140 MB)
python3 fd_toolbench.py download-audio --track all --source github --repo RoyZYWei/FD-ToolBench --tag v1.0.0

# Or install a single suite (--track a | b | e2e50), use Hugging Face (--source hf --hf-repo <ORG>/FD-ToolBench),
# or extract offline (--local-dir /path/to/release-assets)
```

### Audio Provenance and Terms

- **Synthetic speech only:** All speech in FD-ToolBench is synthetically generated (`qwen-audio-3.1-tts-flash` at 24 kHz for Stage 1 and Coupled E2E-50; `Qwen3-TTS-Flash` resampled to 16 kHz for Stage 2). The dataset contains **no human recordings and no personal user data (PII)**.
- **Programmatic background noise:** All Stage 1 and E2E-50 noise beds (cabin idle, highway wind, cabin music, street traffic, office HVAC, café hum, kitchen appliances, room tone, TV score) are synthesized programmatically in Python using band-shaped DSP noise and synthesis functions. Multi-talker background babble is mixed programmatically from synthetic TTS clips. **No third-party copyrighted noise or music recordings are included.** Stage 2 audio is clean single-voice speech with no background noise.
- **Licensing:** Benchmark scenarios, metadata, and synthetic audio are released under **CC BY 4.0** for research and evaluation (subject to the upstream TTS service terms of use); all source code, mock environments, and evaluation harnesses are released under **Apache 2.0**.

## Versions and Reproducibility

| Component | Release `v1.0.0` Spec |
|---|---|
| Stage 1 dataset & scorer | Dataset `v3.2` (880 EN scenarios, 132 tools) · Deterministic `Rule v2.9.2` + `0.5 s` pause gate (optional `slot-v5` LLM judge) |
| Stage 2 single-stream | `v3.0` (`track_b/l1_v3_240`, 240 EN/zh-CN scenarios) |
| Stage 2 dual-stream | `v4.0` (`track_b/l23_v4_300` + `track_b/v4_pipeline`, 300 EN/zh-CN scenarios; default judge `gemini-4-neon`, high reasoning) |
| Coupled E2E-50 | `e2e_ab50_v4.2` (`coupled_e2e_50/`, 50 scenarios, 184 WAVs) |
| Official 11-agent traces | `FD-ToolBench_Paper_Logs_Release_20261225.tar.gz` (5.6 MB on Release `v1.0.0`, with `verify_paper_tables.py`) |
| Hugging Face export | [`scripts/export_hf_parquet.py`](scripts/export_hf_parquet.py) + [`docs/HF_DATASET_CARD.md`](docs/HF_DATASET_CARD.md) |

## Repository Layout

```text
FD-ToolBench/
├── fd_toolbench.py               # Unified CLI (demo, verify, score-a, judge-a, download-audio, track-b, e2e50, leaderboard)
├── LEADERBOARD_SUBMISSION.md     # Leaderboard PR protocol and comparability checklist
├── demo_audio/                   # 12 starter WAVs (~7 MB) for offline smoke testing
├── scripts/                      # Audio downloader/verifier and Hugging Face Parquet exporter
├── examples/                     # Stage 1 & Stage 2 starter scripts and reference adapters (DSH, Gemini Live, Seed)
├── track_a/                      # Stage 1: 880 scenarios, 4 mock envs (132 tools), deterministic scorer, optional llm_judge
├── track_b/                      # Stage 2: 540 scenarios (l1_v3_240 + l23_v4_300), v4_pipeline, prompts, runtime_core
├── coupled_e2e_50/               # Coupled E2E-50: 50 scenarios, live capture, joint 4-metric scorer, tests
└── docs/                         # GitHub Pages site (11 .m4a clips, ~0.96 MB), HF Dataset Card, Stage 1 & Stage 2 guides
```

## Citation and License

- **Code:** [Apache License 2.0](LICENSE) · **Data & Audio:** [CC BY 4.0](LICENSE)
- **Acknowledgments:** This work was supported by Huawei Inc.

```bibtex
@misc{zhou2026fdtoolbench,
  title  = {FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery},
  author = {Yewei Zhou and Xinru Wang and Yihua Teng and Xudong Xie and Linpeng Chen and Hao Chen and Shaojun Zhang and Guoliang Fan and Bin Zhang and Zhiwei Xu and Pengjie Ren},
  year   = {2026},
  url    = {https://github.com/RoyZYWei/FD-ToolBench}
}
```
