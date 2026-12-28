---
license: cc-by-4.0
task_categories:
- automatic-speech-recognition
- audio-to-audio
- question-answering
language:
- en
- zh
pretty_name: FD-ToolBench
size_categories:
- 1K<n<10K
tags:
- full-duplex
- voice-agents
- tool-calling
- speech-interaction
- audio-benchmark
configs:
- config_name: track_a
  data_files:
  - split: test
    path: data/track_a/test-*.parquet
- config_name: track_b_l1
  data_files:
  - split: test
    path: data/track_b_l1/test-*.parquet
- config_name: track_b_l23
  data_files:
  - split: test
    path: data/track_b_l23/test-*.parquet
- config_name: coupled_e2e_50
  data_files:
  - split: test
    path: data/coupled_e2e_50/test-*.parquet
---

# FD-ToolBench Dataset (`v1.0.0`)

**FD-ToolBench** benchmarks full-duplex voice agents across **Live Tool Calling (Stage 1: 880 scenarios)**, **Asynchronous Result Delivery (Stage 2: 540 bilingual EN/ZH scenarios)**, and **Coupled End-to-End Execution (E2E-50: 50 scenarios)**.

- **Code, Mock Environments & Deterministic Scorers:** `https://github.com/RoyZYWei/FD-ToolBench`
- **Project Page & Playable Audio Demos:** `https://royzywei.github.io/FD-ToolBench/`

## Dataset Configurations

| Config | Scenarios | Language | Audio Rate | Description |
|---|---:|---|---:|---|
| `track_a` | 880 | English | 24 kHz | Live tool calling across 4 stateful envs (`phone_v3`, `in_car`, `smart_home`, `customer_service`; 132 tools; A1–A8 incl. pause traps & A7R non-directed speech) |
| `track_b_l1` | 240 | EN + zh-CN | 16 kHz | Single-stream asynchronous result reporting (`DSR`, `FA`, `CAA`, `DHA`) |
| `track_b_l23` | 300 | EN + zh-CN | 16 kHz | Dual-stream timing & continuation (`v4.0`: Cut-in 48, Wait 48, Finish 60, Resume 96, Switch 24, Drop 24) |
| `coupled_e2e_50` | 50 | English | 24 kHz | End-to-end coupled Stage 1 × Stage 2 scenarios (`e2e_ab50_v4.2`, 10 matched twin pairs) |

## Quick Usage (`datasets`)

```python
from datasets import load_dataset

# Stage 1: Live Tool Calling (880 scenarios, playable in HF Dataset Viewer)
ds_a = load_dataset("<ORG>/FD-ToolBench", "track_a", split="test")
print(ds_a[0]["id"], ds_a[0]["environment"], ds_a[0]["transcript"])

# Stage 2: Asynchronous Result Delivery (L1 240 + L2/L3 v4.0 300)
ds_b1 = load_dataset("<ORG>/FD-ToolBench", "track_b_l1", split="test")
ds_b23 = load_dataset("<ORG>/FD-ToolBench", "track_b_l23", split="test")

# Coupled E2E-50 (v4.2)
ds_e2e = load_dataset("<ORG>/FD-ToolBench", "coupled_e2e_50", split="test")
```

To run the official deterministic Track A scorer (**Rule v2.9.2 + 0.5s pause gate**, zero external dependencies) or the full Track B v4.0 causal harness, clone the GitHub repository and see `README.md`.

## Audio Provenance & License

- All speech is synthetically generated (`qwen-audio-3.1-tts-flash` for Stage 1 and Coupled E2E-50; `Qwen3-TTS-Flash` for Stage 2), with no human recordings or PII. All background noise beds, music, and multi-talker babble are synthesized programmatically in Python with no third-party copyrighted audio libraries.
- **Benchmark Scenarios, Metadata & Synthetic Audio:** CC BY 4.0 (research and evaluation, subject to upstream TTS service terms)
- **Evaluation Code & Mock Environments (GitHub):** Apache License 2.0
