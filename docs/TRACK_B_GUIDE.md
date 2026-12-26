# Track B Developer Guide — Asynchronous Result Delivery (540 Scenarios, v4.0)

Track B evaluates full-duplex voice agents **after** a tool call is dispatched: fusing delayed tool results accurately (**L1**, 240 single-stream scenarios), deciding whether to cut in or wait while the user or agent is speaking (**L2**, 156 dual-stream scenarios), and cleanly resuming, switching to a backup plan, or dropping a blocked task after an interruption (**L3**, 144 dual-stream scenarios).

## 1. Suite Structure (Final Paper Version: L1 v3.0 + Dual-Stream v4.0)

| Suite | Directory | Cases | Input WAVs | Languages | Metrics / Modes |
|---|---|---:|---:|---|---|
| **L1 (Single-stream)** | `track_b/l1_v3_240/` | 240 | 340 | EN + zh-CN | `DSR` (60), `FA` (60), `CAA` (60), `DHA` (60) |
| **L2/L3 (Dual-stream v4.0, Official)** | `track_b/l23_v4_300/` | 300 | 534 | EN + zh-CN | `USR_INTERRUPT` (48), `USR_WAIT` (48), `AST_WAIT` (60), `AST_CONTINUE` (96), `AST_DISCARD_FULL` / Switch (24), `AST_DISCARD_PARTIAL` / Drop (24) |
| *L2/L3 (v3.0 Legacy)* | `track_b/l23_v3_300/` | 300 | — | EN + zh-CN | Legacy pre-v4 archive kept for backward compatibility |

- All Track B input WAVs are **16,000 Hz, mono, PCM16**, locked by SHA-256 in **`track_b/audio_manifest_540_v4.json`** (874 WAVs total: 340 L1 + 534 L2/L3 v4.0).
- The official **v4.0** dual-stream runner, causal `P4-v2` gate, `ListenerV20` causal user simulator, and scoring daemon live in **`track_b/v4_pipeline/`** (`run_l23_v4.py`, `joint_rubric_v4.py`, `p4_v2_gate.py`, `listener_semantics_v20.py`, `reactive_inputs_v20.py`, `phase2_audio_verify.py`, `score_v4_daemon.py`, `score_v41.py`).
- Complete Stage 2 (single-stream & dual-stream EN/ZH), Coupled E2E-50, and open-model official control headers from Paper Appendix H (Table 16) are archived in **`track_b/prompts/`**.

## 2. Instant Offline Positive Smoke Test (No API Keys, No Full Audio Needed)

Run the bundled Track B positive mock demo (~2 seconds) to verify live `run_session()` + `MockToolController` + `v20` hooks on bundled demo WAVs and deterministic rubric scoring across L1 + all 6 v4.0 dual-stream modes:

```bash
python3 examples/track_b_custom_port.py --mock-demo
```

Run the v4.0 invariant unit test suite:

```bash
python3 -m unittest discover -s track_b/v4_pipeline/tests -v
```

## 3. Environment Setup (Live Capture & Judging)

> **Python Requirement:** Track B requires **Python 3.11+** (native on Python 3.11–3.12; Python 3.13+ installs `audioop-lts` automatically via `requirements-track-b.txt`).

```bash
pip install -r requirements-track-b.txt
cd track_b
cp config/local.env.example config/local.env
```

Edit `track_b/config/local.env` and set:
1. **Judge LLM:** `TRACKB_LLM_BASE_URL`, `TRACKB_LLM_API_KEY`, and optionally `TRACKB_LLM_MODEL` (default `gemini-4-neon`). Trailing `/v1` is handled automatically.
2. **ASR Model & Audio Tools:** Defaults to Faster-Whisper `large-v3` (and `small.en` / `small` for the causal prefix listener). If a local CTranslate2 directory exists under `track_b/models/` (or is specified via `TRACKB_ASR_MODEL`, `TRACKB_PREFIX_EN_MODEL`, `TRACKB_PREFIX_ZH_MODEL`), it is loaded offline; otherwise Faster-Whisper downloads from Hugging Face automatically. Set `TRACKB_ASR_DEVICE=cuda` (default, with automatic CPU fallback) or `cpu`. Install system `ffmpeg` if running optional Phase 2 blind audio verification (or pass `--no-phase2` to skip Phase 2).
3. **Provider Credentials:** Copy the matching template in `track_b/config/*.example*` to `*.private.*` and run `chmod 600 track_b/config/*.private.*`.
   - For `l23` (`v4.0`), configure `track_b/config/listener.private.json` (DeepSeek API key, or any OpenAI-compatible `base_url` / `model`) for both `USR_*` (`ListenerV20` floor-yielding) and `AST_*` (`P4-v2` explanation-aware release gate).
   - Note: the built-in `gptlive` adapter targets Azure OpenAI Realtime endpoints (`*.openai.azure.com`); for standard OpenAI Realtime or custom local models, implement a `Port` subclass (Section 5).

## 4. Running & Scoring Reference Providers (`trackb_eval.py`)

`trackb_eval.py` dispatches `--level l1` to `l1_v3_240` (240 cases) and `--level l23` to the official **`l23_v4_300` + `v4_pipeline`** (300 cases for `gptlive`, 156 for `qwen`, 96 for `seed`):

```bash
cd track_b
source config/local.env

# 1. Verify all 540 v4.0 cases and 874 downloaded input WAVs
python3 trackb_eval.py verify

# 2. List scenario IDs (l1: 240; l23 v4.0: gptlive=300, qwen=156, seed=96)
python3 trackb_eval.py list --level l1 --provider gptlive
python3 trackb_eval.py list --level l23 --provider gptlive

# 3. Three resumable stages (or run all at once with `eval`):
python3 trackb_eval.py run     --level l1  --provider gptlive --workers 4 --cases l1v3-dsr-travel-01
python3 trackb_eval.py prepare --level l1  --provider gptlive --cases l1v3-dsr-travel-01
python3 trackb_eval.py judge   --level l1  --provider gptlive --judge-workers 4 --cases l1v3-dsr-travel-01

python3 trackb_eval.py run     --level l23 --provider gptlive --workers 2 --cases travel-usr-05-int
python3 trackb_eval.py prepare --level l23 --provider gptlive --cases travel-usr-05-int
python3 trackb_eval.py judge   --level l23 --provider gptlive --judge-workers 4 --cases travel-usr-05-int
```

You can also invoke the v4.0 dual-stream runner and streaming judge daemon directly:

```bash
python3 v4_pipeline/run_l23_v4.py run --provider gptlive --workers 2 --cases travel-usr-05-int
python3 v4_pipeline/score_v4_daemon.py --root l23_v4_300 --providers gptlive --workers 4 --once --cases travel-usr-05-int
```

## 5. Integrating a Custom Voice Agent (`Port` Interface)

Track B decouples agent transport from benchmark timing via `trackb.harness.run_session(port, scenario, input_frames=...)`.

Implement a custom `Port` class (see working template + `--mock-demo` in [`examples/track_b_custom_port.py`](../examples/track_b_custom_port.py)):

1. **`send_audio(pcm: bytes, sample_rate: int)`** — stream incoming 16 kHz mono PCM16 user frames to your model.
2. **`send_tool_result(result: MockResult)`** — inject deterministic mock tool results when Track B's causal `MockToolController` releases them.
3. **`receive()`** — async generator yielding canonical events (`tool.call`, `audio.pcm`, `assistant.interrupted`, `assistant.transcript`).

For full production examples, see:
- `track_b/v4_pipeline/run_l23_v4.py` (official v4.0 `ListenerV20` + `P4-v2` gate integration)
- `track_b/runtime_core/mechanism/workspace/trackb/gptlive_adapter.py`
- `track_b/runtime_core/mechanism/workspace/seed_adapter.py`
- `track_b/runtime_core/mechanism/qwen_adapter.py`

For detailed scoring rules and causal simulator mechanics (in Chinese), see [`TRACK_B_EVALUATION_STANDARDS_zh.md`](TRACK_B_EVALUATION_STANDARDS_zh.md).
