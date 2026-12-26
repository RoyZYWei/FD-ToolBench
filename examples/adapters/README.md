# Reference Model Adapters (Track A & Delegated DSH)

This directory provides clean, sanitized reference adapters showing how the architectures evaluated in the FD-ToolBench paper connect to **Track A (880 live tool-calling scenarios)**:

| File | Architecture | Purpose |
|---|---|---|
| [`dsh_delegation_harness.py`](dsh_delegation_harness.py) | **Delegated (DSH)** | Standalone reference implementation of **DeepSeekHarness (DSH)** used across `MOSS+DSH`, `Duopra+DSH`, `Venus+DSH`, `Sage+DSH`, and `Gander+DSH`. Exposes a single `delegate_to_backend(task)` tool to any voice frontend and runs multi-step tool execution via an OpenAI-compatible reasoning backend (`DeepSeek-V4.1-Flash` or any model). Includes `--mock-demo` offline self-test (stdlib-only!). |
| [`gemini_live_adapter.py`](gemini_live_adapter.py) | **Direct (Gemini Live)** | Streaming Track A adapter for Gemini Live API (`google-genai`), resampling 24 kHz WAVs to 16 kHz PCM16, pacing at `1.0x`, dispatching tools live via `pool.dispatch`, and logging `decision_audio_s`. |
| [`seed_realtime_adapter.py`](seed_realtime_adapter.py) | **Direct (Seed Realtime)** | Streaming Track A WebSocket adapter skeleton for Seed Realtime API (env-var configured, live tool dispatch, `decision_audio_s` logging). |
| [`../track_a_realtime_ws_template.py`](../track_a_realtime_ws_template.py) | **Direct (OpenAI / Qwen Realtime WS)** | Streaming WebSocket adapter template for OpenAI Realtime / Qwen-Omni-Realtime compatible endpoints. |
| [`../track_b_custom_port.py`](../track_b_custom_port.py) | **Track B Custom `Port`** | Minimal 3-method async `Port` interface for Track B asynchronous result delivery (`gptlive`, `seed`, and `qwen` production adapters live under `track_b/runtime_core/`). |

## Fairness Alignment Checklist (Required for Comparable Scores)

1. **Full Context Parity:** Pass the complete `item["system_prompt"]` (policy + `user_context`, including `people_present` and `conversation_so_far` on A7R scenarios) to the **voice frontend** for both direct and delegated agents.
2. **Real-Time Pacing & Default VAD:** Stream input audio at `1.0x` real-time pace using the model's default VAD/endpoint settings (do not inject overly aggressive artificial silence thresholds that clip `1.0s`/`2.0s` A8 pause traps).
3. **Unified Audio Clock (`decision_audio_s`):** On every tool call, record `decision_audio_s` (seconds from input audio start when the voice frontend initiated the call or delegation) so the `0.5s` pause timing gate evaluates direct and delegated agents on the exact same audio clock.
