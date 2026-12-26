# Track B Developer Guide — Asynchronous Result Delivery (540 Scenarios, v4.0)

Track B evaluates full-duplex voice agents **after** a tool call is dispatched: fusing delayed tool results accurately (**L1**, 240 single-stream scenarios), deciding whether to cut in or wait while the user or agent is speaking (**L2**, 156 dual-stream scenarios), and cleanly resuming, switching to a backup plan, or dropping a blocked task after an interruption (**L3**, 144 dual-stream scenarios).

## 1. Suite Structure (Latest Paper Version: L1 v3.0 + Dual-Stream v4.0)

| Suite | Directory | Cases | Input WAVs | Languages | Metrics / Modes |
|---|---|---:|---:|---|---|
| **L1 (Single-stream)** | `track_b/l1_v3_240/` | 240 | 340 | EN + zh-CN | `DSR` (60), `FA` (60), `CAA` (60), `DHA` (60) |
| **L2/L3 (Dual-stream v4.0, Official)** | `track_b/l23_v4_300/` | 300 | 534 | EN + zh-CN | `USR_INTERRUPT` (48), `USR_WAIT` (48), `AST_WAIT` (60), `AST_CONTINUE` (96), `AST_DISCARD_FULL` / Switch (24), `AST_DISCARD_PARTIAL` / Drop (24) |
| *L2/L3 (v3.0 Legacy)* | `track_b/l23_v3_300/` | 300 | 532 | EN + zh-CN | Legacy pre-v4 archive kept for backward compatibility |

- All Track B input WAVs are **16,000 Hz, mono, PCM16**, locked by SHA-256 in **`track_b/audio_manifest_540_v4.json`** (874 WAVs total: 340 L1 + 534 L2/L3 v4.0).
- The official **v4.0** scoring rubric, causal `P4-v2` gate, and `ListenerV20` causal user simulator live in **`track_b/v4_pipeline/`** (`joint_rubric_v4.py`, `p4_v2_gate.py`, `listener_semantics_v20.py`, `reactive_inputs_v20.py`, `score_v41.py`, `score_v4_daemon.py`).
- Frozen scenario plans and prompts for reference providers (`gptlive`, `qwen`, `seed`) are stored under `track_b/l1_v3_240/providers/` and `track_b/l23_v4_300/freeze_v4.json`.

## 2. Environment Setup

```bash
pip install -r requirements-track-b.txt
cd track_b
cp config/local.env.example config/local.env
```

Edit `track_b/config/local.env` and set:
1. **Judge LLM:** `TRACKB_LLM_BASE_URL`, `TRACKB_LLM_API_KEY`, and optionally `TRACKB_LLM_MODEL`.
2. **ASR Model:** Defaults to Faster-Whisper `large-v3` (`TRACKB_ASR_DEVICE=cuda` or `cpu`). Override `TRACKB_ASR_MODEL`, `TRACKB_PREFIX_EN_MODEL`, and `TRACKB_PREFIX_ZH_MODEL` to point to local CTranslate2 directories if running offline.
3. **Provider Credentials:** Copy the matching template in `track_b/config/*.example*` to `*.private.*` and run `chmod 600 track_b/config/*.private.*`.
   - For `l23` `USR_*` scenarios, also configure `track_b/config/listener.private.json` for the causal user simulator (`ListenerV20` in `track_b/v4_pipeline/`).

## 3. Running & Scoring Reference Providers

```bash
cd track_b
source config/local.env

# 1. Verify all 540 v4.0 cases and 874 downloaded input WAVs
python3 trackb_eval.py verify

# 2. List scenario IDs
python3 trackb_eval.py list --level l1 --provider gptlive

# 3. Three resumable stages (or run all at once with `eval`):
python3 trackb_eval.py run     --level l1 --provider gptlive --workers 4 --cases l1v3-dsr-travel-01
python3 trackb_eval.py prepare --level l1 --provider gptlive --cases l1v3-dsr-travel-01
python3 trackb_eval.py judge   --level l1 --provider gptlive --judge-workers 4 --cases l1v3-dsr-travel-01
```

## 4. Integrating a Custom Voice Agent (`Port` Interface)

Track B decouples agent transport from benchmark timing via `trackb.harness.run_session(port, scenario, input_frames=...)`.

Implement a custom `Port` class (see starter skeleton in [`examples/track_b_custom_port.py`](../examples/track_b_custom_port.py)):

1. **`send_audio(pcm: bytes, sample_rate: int)`** — stream incoming 16 kHz mono PCM16 user frames to your model.
2. **`send_tool_result(result: MockResult)`** — inject deterministic mock tool results when Track B's causal `MockToolController` releases them.
3. **`receive()`** — async generator yielding canonical events (`tool.call`, `audio.pcm`, `assistant.interrupted`, `assistant.transcript`).

For full production examples, see:
- `track_b/runtime_core/mechanism/workspace/trackb/gptlive_adapter.py`
- `track_b/runtime_core/mechanism/workspace/seed_adapter.py`
- `track_b/runtime_core/mechanism/qwen_adapter.py`

For detailed scoring rules and causal listener mechanics (in Chinese), see [`TRACK_B_EVALUATION_STANDARDS_zh.md`](TRACK_B_EVALUATION_STANDARDS_zh.md).
