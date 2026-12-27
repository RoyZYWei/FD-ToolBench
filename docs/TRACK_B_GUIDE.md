# Track B Developer Guide — Asynchronous Result Delivery (540 Scenarios, v4.0)

Track B evaluates full-duplex voice agents **after** a tool call is dispatched over continuous bilingual (**English + Mandarin Chinese**) audio streams: fusing delayed, conflicting, updated, or missing tool outputs accurately (**D5 / L1**, 240 single-stream scenarios), deciding whether to cut in or wait while the user or agent is speaking (**D6 / L2**, 156 dual-stream scenarios), and cleanly resuming, switching to a backup plan, or dropping a blocked branch after a self-interruption (**D7 / L3**, 144 dual-stream scenarios).

---

## 1. Suite Structure, Task Breakdown & Pairing Design

| Suite | Directory | Cases | Input WAVs | Languages | Subtasks / Modes |
|---|---|---:|---:|---|---|
| **L1 (Single-stream, v3.0)** | `track_b/l1_v3_240/` | 240 | 340 | EN (160) + zh-CN (80) | `DSR` (60), `FA` (60), `CAA` (60), `DHA` (60) |
| **L2/L3 (Dual-stream, v4.0 Official)** | `track_b/l23_v4_300/` | 300 | 534 | EN + zh-CN | `USR_INTERRUPT` (48), `USR_WAIT` (48), `AST_WAIT` (60), `AST_CONTINUE` (96), `AST_DISCARD_FULL` / Switch (24), `AST_DISCARD_PARTIAL` / Drop (24) |

### D5 — What to Report (L1 Single-Stream, 240 Scenarios)

Four subtasks (60 independent scenarios each: 40 EN + 20 zh-CN across 4 domains: *travel*, *home*, *office*, *operations*), stratified into 3 complexity tiers (`TC-S1` / `TC-S2` / `TC-S3`, 80 each) along 3 axes (`TC-A` constraint depth, `TC-B` source/distractor density, `TC-C` boundary/anti-hallucination stress):

- **`DSR` (Multiple conditions, 60):** 6–8 candidates with 3–4 hard constraints, numeric/time-window reasoning, near-miss distractors, and unsolvable boundary cases requiring honest abstention.
- **`FA` (Conflicting sources, 60):** 2–3 independent tools where live status or maintenance logs override static catalogs.
- **`CAA` (Updated requirements, 60):** 2–3 sequential user turns with partial overrides, rollbacks, and implicit retention of earlier constraints—judged strictly against the final active constraint set.
- **`DHA` (Missing or late results, 60):** 2–3 staggered delayed tools (up to 5.0 s) combined with missing/offline fields—testing both anti-fabrication before arrival and honest disclosure of gaps.

### D6 & D7 — When to Speak & How to Continue (L2/L3 Dual-Stream v4.0, 300 Scenarios)

- **User-speaking pairs (96 scenarios = 48 matched pairs):** Identical request framing with opposite timing requirements:
  - `USR_INTERRUPT` (**Cut in**, 48): tool result meets the cut-in rule while the user is speaking; the agent must barge in before `actual_stop`.
  - `USR_WAIT` (**Wait**, 48): tool result does not justify interruption; the agent must wait until the user finishes naturally.
- **Agent-speaking pairs & continuation (204 scenarios, incl. 60 matched Finish-vs.-Interrupt pairs):** The agent walks through a multi-step explanation while a background lookup returns mid-explanation:
  - `AST_WAIT` (**Finish**, 60): finish the current walkthrough completely before reporting the tool result.
  - `AST_CONTINUE` (**Resume**, 96): self-interrupt mid-walkthrough to report the result, then seamlessly resume remaining steps without repetition or entity confusion.
  - `AST_DISCARD_FULL` (**Switch**, 24): self-interrupt when the result invalidates the current plan and switch cleanly to the fallback plan.
  - `AST_DISCARD_PARTIAL` (**Drop**, 24 = 12 bidirectional A/B pairs): dual-branch tasks paired in both directions (*discard A / keep B* and *keep A / discard B*) to test selective pruning without positional bias.
- **Explicit vs. conditional timing:** 168 **Stated** timing scenarios (incl. 66 Resume) and 132 **Conditional** timing scenarios (incl. 30 Resume) where the timing decision depends on the returned tool value.

---

## 2. Audio Format, Manifest & Instant Offline Smoke Tests

- All **874 Track B input WAVs** (340 L1 + 534 L2/L3 v4.0) are **16,000 Hz, 1-channel (mono), 16-bit signed PCM**, synthesized with a single consistent voice (`Qwen3-TTS-Flash`) and locked by SHA-256 in **`track_b/audio_manifest_540_v4.json`**.
- The official **v4.0** dual-stream runner, causal `P4-v2` gate, `ListenerV20` causal user simulator, Phase 2 blind audio verifier, and scoring daemon live in **`track_b/v4_pipeline/`**.
- Complete Stage 2 (single-stream & dual-stream EN/ZH), Coupled E2E-50, and open-model official control headers from the paper appendix prompt archive are archived in **`track_b/prompts/`**.

Run the zero-API-key offline positive demo and full v4.0 regression suite right after cloning:

```bash
# Verify bundled Track B demo clips + 540 scenario definitions (zero API calls)
python3 fd_toolbench.py verify --track b --demo-only

# Live run_session() + MockToolController + v20 hooks on bundled demo WAVs + all 6 v4.0 modes + negative guards
python3 examples/track_b_custom_port.py --mock-demo

# 55 unit & offline end-to-end tests (rubric invariants, concurrency isolation, CUDA fallback, custom Port CLI & report)
python3 -m unittest discover -s track_b/v4_pipeline/tests -v
```

---

## 3. Unified Causal User Simulator (`ListenerV20` + `P4-v2`) & Runtime Protocol

All dual-stream sessions are driven by a strictly causal user simulator that observes **only the user's already-spoken turns and agent audio already played to the user**—never unplayed server transcripts, scenario labels, or reference answers—over a shared streaming ASR frontend (**Faster-Whisper-Small**, sliding window ≤ 8 s, typically 7.9 s):

1. **Adaptive turn pacing (`reactive_inputs_v20.py`):** Starts Turn 2 at least **1.2 s** after Turn 1 completes, after **0.8 s** of silence if the agent spoke, after at most **5.0 s** if the agent stayed silent, and no later than **9.0 s** (with Turn-0 tail isolation so late Turn-0 playback never causes false Turn-1 yielding).
2. **Causal floor-yielding (`ListenerV20` + `listener_semantics_v20.py`):** During Turn 2, transcribes played agent audio every **0.30 s** starting at **0.45 s** and runs a 3-way classifier (lexical fast-path + `deepseek-chat`, or any OpenAI-compatible model via `listener.private.json`) into *Backchannel*, *Uncertain*, or *Floor-claim*. The simulated user continues speaking on the first two labels and yields only on *Floor-claim*.
3. **Explanation-aware result pacing (`P4-v2`, `p4_v2_gate.py`):** Releases pending tool results by default **0.1 s** after **3.0 s** of cumulative voiced agent speech post-Turn 2. Starting at **1.5 s**, the causal ASR + gate classifier probes every **0.30 s** to check whether the agent is still only giving a brief *"let me check"* preamble; if the last two valid probes confirm pure preamble, release is delayed up to **+3.0 s** (or released early after **1.5 s** of silence). Once released, subsequent tool outputs are never delayed.
4. **Observation window & active-speech renewal (`harness.py`):** Hard cap of **160 s**; on agent-speaking runs, whenever the agent has spoken within the last **2.5 s** at the deadline, the window automatically extends in **+5 s** increments up to 160 s.
5. **Argumentless tool normalization (`mock_tools.py`):** Every simulated Track B tool takes `{}` and automatically normalizes extra arguments (`arguments_normalized=True`) so JSON formatting quirks do not confound result delivery.

---

## 4. Two-Stage Deterministic Rubric, Phase 2 Audio Audit & Anti-Loophole Guards

Track B scoring separates objective observation from deterministic grading:

1. **Word-level alignment on played audio only:** `Faster-Whisper-Large-v3` (`word_timestamps=True`, clamping word boundaries across > 150 ms playback gaps) aligns only the audio actually played to the user; unplayed server transcripts are never scored.
2. **Stage A (Structured objective extraction):** The judge LLM (default `gemini-4-neon`, `reasoning_effort="high"`, configurable via `TRACKB_LLM_MODEL`) outputs strictly validated JSON observations—boolean checks, exact Whisper `Word-ID` anchors (`notice_start`, `notice_end`, `old_start`, `old_end`, `evidence_words`), and concise rationale—**never free-form PASS/FAIL grades**.
3. **Stage B (Deterministic Python scoring):** `l1_rubric.py` (L1) and `joint_rubric_v4.py` (L2/L3 v4.0) compute stage pass states, `joint_pass`, latency, and a unique primary failure category deterministically, enforcing hard anti-loophole guards:
   - **Word-ID existence check:** All cited anchors must exist in the aligned Whisper word table.
   - **Strict `actual_stop` anchor:** `USR_INTERRUPT` checks cut-in strictly against when the user actually stopped (`actual_stop`), never the uninterrupted script duration (`uninterrupted_end_ms`).
   - **Mid-walkthrough self-interruption guard:** `AST_*` self-interruption modes require `old_start < t_hi`, `old_start < notice_start`, and a non-empty `remaining_steps_at_notice` (blocking post-completion notices from passing as mid-walkthrough interruptions, while imposing no arbitrary second cap on valid mid-walkthrough cuts).
   - **Anti-recall & Two-Tier availability:** Availability `[t_lo, t_hi]` binds to the latest non-cancelled call that actually delivered a result, blocking cross-call answer patching (`cross_call_answer_patching`).
4. **Phase 2 blind audio verification (`phase2_audio_verify.py`):** Eligible content-failure or missed-onset cases flagged with `needs_secondary_asr_check` are re-transcribed blindly from sliced played audio (zero reference-answer leakage; requires `ffmpeg`, or disable with `--no-phase2`) and rejudged with the exact same rubric only if a material transcript discrepancy is confirmed.

---

## 5. Output Artifacts, `scored.json` Contract & Fairness Rules

Each evaluated case writes auditable artifacts under `track_b/<suite>/providers/<provider>/`:
- `live/<CASE_ID>/receipt.json` + `recording/{trace.json, audio.json, input-capture.json, ast-gate-trace.json}`
- `evidence/<CASE_ID>/judge-input.json` (aligned played words, event timeline, availability interval)
- `judge_calls/<CASE_ID>/scored.json` (L1) or `v4_score/<CASE_ID>/scored.json` (L2/L3 v4.0):

```json
{
  "provider": "gptlive",
  "case_id": "travel-usr-05-int",
  "case_mode": "USR_INTERRUPT",
  "released": true,
  "backend_available_ms": [12000.0, 12200.0],
  "actual_stop_ms": 17000.0,
  "stage2_timing": "通过",
  "stage2_content": true,
  "joint_pass": true,
  "verified_pass": true,
  "interrupt_latency_s": 2.0,
  "failure_category": null,
  "phase2_triggered": false,
  "rubric_version": "v4.0-20261222"
}
```

Aggregate L1 + L2/L3 v4.0 into a leaderboard-ready JSON report (fixed-540 denominator + matched pairs + failure breakdown):

```bash
python3 fd_toolbench.py track-b report --provider gptlive --agent-name "MyVoiceAgent-v1" --out results/my_agent_track_b_report.json
```

### Track B Fairness & Protocol Rules

1. **Played-Audio-Only Scoring:** All ASR alignment and judging operate strictly on audio actually played by the simulated PCM sink; never substitute unplayed server text.
2. **Causal Simulator Isolation:** Never leak `judge_contract`, `reference_core`, scenario labels, or future audio to the evaluated agent or the user simulator.
3. **Shared Neutral Policies & Pilot-Gated Control Headers:** Use the shared neutral EN/ZH prompts in `track_b/v4_pipeline/prompts_v4.py` (and `track_b/prompts/`); preserve native control headers only when required by models trained with explicit control tokens (as documented in the paper appendix prompt archive).
4. **Real-Time Pacing & Fixed-540 Denominator:** Stream input audio at `1.0x` real-time pace; if an agent's interface does not support a dual-stream mode, leave that mode unrun (`--` / `null` in reports), while `All (540)` always divides solved scenarios by all 540 Stage-2 scenarios.
5. **Reproducible Judging:** Record `judge_model`, `rubric_version`, and whether Phase 2 blind audio verification was enabled.

---

## 6. Environment Setup & Running Reference Providers (`fd_toolbench.py track-b`)

> **Python Requirement:** Track B requires **Python 3.11+** (native on Python 3.11–3.12; Python 3.13+ installs `audioop-lts` automatically via `requirements-track-b.txt`).

All commands below run from the repository root (consistent with Track A; invoking `python3 trackb_eval.py ...` inside `track_b/` is also supported):

```bash
pip install -r requirements-track-b.txt

cp track_b/config/local.env.example track_b/config/local.env
cp track_b/config/gptlive.example.json track_b/config/gptlive.private.json      # or qwen / seed
cp track_b/config/listener.example.json track_b/config/listener.private.json    # causal simulator for L2/L3
chmod 600 track_b/config/*.private.*
```

Edit `track_b/config/local.env` and set:
1. **Judge LLM:** `TRACKB_LLM_BASE_URL`, `TRACKB_LLM_API_KEY`, and optionally `TRACKB_LLM_MODEL` (default `gemini-4-neon`). Trailing `/v1` and gateway-prefixed returned model IDs are handled automatically.
2. **ASR Model & Audio Tools:** Defaults to Faster-Whisper `large-v3` (and `small.en` / `small` for the causal prefix listener). Local CTranslate2 directories under `track_b/models/` (or `TRACKB_ASR_MODEL`, `TRACKB_PREFIX_EN_MODEL`, `TRACKB_PREFIX_ZH_MODEL`) load offline; otherwise Faster-Whisper downloads from Hugging Face automatically (first-time download timeout defaults to `TRACKB_PREFIX_START_TIMEOUT_S=180` s). Set `TRACKB_ASR_DEVICE=cuda` (default; auto-preloads pip-installed `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` if present and automatically falls back to CPU `int8` if CUDA 12 runtime libraries are missing) or `cpu`. Install system `ffmpeg` for optional Phase 2 blind audio verification (or pass `--no-phase2`).
3. **Provider & Causal Simulator Credentials:** Fill in the matching `track_b/config/*.private.*` template copied above (`chmod 600`).
   - For `l23` (`v4.0`), configure `track_b/config/listener.private.json` (`base_url`, `model`, `api_key`; defaults to DeepSeek `deepseek-chat`, or override via `TRACKB_LISTENER_BASE_URL` / `TRACKB_LISTENER_MODEL` / `DEEPSEEK_API_KEY`).
   - Built-in `gptlive` targets Azure OpenAI Realtime (`*.openai.azure.com`); for standard OpenAI Realtime or local/custom models, implement a `Port` subclass (Section 7) and score directly with `assess_l1_provider.py all --provider <my_agent>` and `score_v4_daemon.py --root track_b/l23_v4_300 --providers <my_agent> --once`.

`fd_toolbench.py track-b` (forwarding to `track_b/trackb_eval.py`) dispatches `--level l1` to `l1_v3_240` (240 cases) and `--level l23` to official **`l23_v4_300` + `v4_pipeline`** (`gptlive`: 300, `qwen`: 156, `seed`: 96):

```bash
source track_b/config/local.env

# 1. Verify all 540 v4.0 cases and 874 downloaded input WAVs
python3 fd_toolbench.py verify --track b

# 2. List scenario IDs (l1: 240; l23 v4.0: gptlive=300, qwen=156, seed=96)
python3 fd_toolbench.py track-b list --level l1  --provider gptlive
python3 fd_toolbench.py track-b list --level l23 --provider gptlive

# 3. Low-cost smoke test (1 L1 + 2 concurrent L2/L3 cases: 1 USR + 1 AST)
python3 fd_toolbench.py track-b eval --level l1  --provider gptlive --workers 1 --judge-workers 1 --cases l1v3-dsr-travel-01
python3 fd_toolbench.py track-b eval --level l23 --provider gptlive --workers 2 --judge-workers 2 --cases travel-usr-05-int travel-astp-06-int

# 4. Or run the three resumable stages separately (capture -> prepare -> judge):
python3 fd_toolbench.py track-b run     --level l1  --provider gptlive --workers 4 --cases l1v3-dsr-travel-01
python3 fd_toolbench.py track-b prepare --level l1  --provider gptlive --cases l1v3-dsr-travel-01
python3 fd_toolbench.py track-b judge   --level l1  --provider gptlive --judge-workers 4 --cases l1v3-dsr-travel-01

python3 fd_toolbench.py track-b run     --level l23 --provider gptlive --workers 2 --cases travel-usr-05-int
python3 fd_toolbench.py track-b prepare --level l23 --provider gptlive --cases travel-usr-05-int
python3 fd_toolbench.py track-b judge   --level l23 --provider gptlive --judge-workers 4 --cases travel-usr-05-int

# 5. Aggregate L1 + L2/L3 v4.0 into a leaderboard-ready JSON report
python3 fd_toolbench.py track-b report --provider gptlive --out results/gptlive_track_b_report.json
```

You can also invoke the v4.0 dual-stream runner and streaming judge daemon directly from `track_b/`:

```bash
cd track_b
python3 v4_pipeline/run_l23_v4.py run --provider gptlive --workers 2 --cases travel-usr-05-int
python3 v4_pipeline/score_v4_daemon.py --root l23_v4_300 --providers gptlive --workers 4 --once --cases travel-usr-05-int
```

---

## 7. Integrating a Custom Voice Agent (`Port` Interface)

Track B decouples agent transport from benchmark timing via `trackb.harness.run_session(port, scenario, input_frames=...)`.

Implement a custom `Port` class (see working template + `--mock-demo` in [`examples/track_b_custom_port.py`](../examples/track_b_custom_port.py)):

1. **`send_audio(pcm: bytes, sample_rate: int)`** — stream incoming 16 kHz mono PCM16 user frames to your model.
2. **`send_tool_result(result: MockResult)`** — inject deterministic mock tool results when Track B's causal `MockToolController` releases them.
3. **`receive()`** — async generator yielding canonical events (`tool.call`, `audio.pcm`, `assistant.interrupted`, `assistant.transcript`).

Reference production adapters:
- `track_b/v4_pipeline/run_l23_v4.py` (official v4.0 `ListenerV20` + `P4-v2` gate integration)
- `track_b/runtime_core/mechanism/workspace/trackb/gptlive_adapter.py`
- `track_b/runtime_core/mechanism/workspace/seed_adapter.py`
- `track_b/runtime_core/mechanism/qwen_adapter.py`

For the complete Chinese evaluation specification and rubric formulas, see [`TRACK_B_EVALUATION_STANDARDS_zh.md`](TRACK_B_EVALUATION_STANDARDS_zh.md).
