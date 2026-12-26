# Track A Developer Guide — Live Tool Calling (880 Scenarios)

Track A evaluates **real-time tool calling** over continuous 24 kHz mono PCM16 audio streams across 4 deterministic stateful environments and 132 mock tools, with **zero external Python dependencies**. Its official default scorer (**Rule v2.9.2 + 0.5s pause gate**) requires **zero LLM judge**; an optional, strictly guarded free-text LLM slot judge (`track_a/scorer/llm_judge/`, `--llm-judge`) is also bundled for researchers who want semantic paraphrase fallback.

## 1. Environments & Categories

| Environment | Scenarios | Mock Tools | File |
|---|---:|---:|---|
| `phone_v3` | 220 | 34 | `track_a/data/trackA_v32_phone_v3.json` |
| `in_car` | 220 | 32 | `track_a/data/trackA_v32_in_car.json` |
| `smart_home` | 218 | 32 | `track_a/data/trackA_v32_smart_home.json` |
| `customer_service` | 222 | 34 | `track_a/data/trackA_v32_customer_service.json` |
| **Total** | **880** | **132** | Catalog: `track_a/data/metadata/tools_catalog_132.csv` |

### Category Breakdown (A1–A8)

- **A1–A3 (D1: What to call, 256 scenarios):** Single-step tool selection (`A1`: 80), negative/exclusion constraints (`A2`: 88), and multi-intent parallel calls (`A3`: 88).
- **A5–A6 (D2: Whether to act, 170 scenarios):** Multi-step read-then-write tool chains (`A5`: 90) and conditional precondition gating (`A6`: 80).
- **A4, A8 (D3: When to act, 288 scenarios):** Mid-utterance self-corrections and cancellations (`A4`: 120), plus **controlled pause traps** (`A8`: 168, `0.5s` / `1.0s` / `2.0s` mid-sentence pauses where calling before the user finishes modifying the request fails the timing gate).
- **A7 / A7R (D4: Whose request, 166 scenarios):** 9 sub-categories (`A7R-R1` .. `A7R-R9`) across 3 macro-groups testing non-directed speech, background voices, named third-party side conversations, and mixed user/other turns.

## 2. Audio Format & Manifest

- All 880 Track A WAVs are **24,000 Hz, 1-channel (mono), 16-bit signed PCM**.
- If your agent expects 16 kHz PCM16, resample on the fly (e.g. `scipy.signal.resample_poly(x, 2, 3)`).
- Every WAV's SHA-256, duration, and `public_policy_sha256` are locked in `track_a/data/audio_manifest_880.json`.

## 3. Trace JSONL Contract

Write one JSON object per evaluated scenario:

```json
{
  "id": "v31_A1_PH01",
  "environment": "phone_v3",
  "category": "A1",
  "status": "completed",
  "timing": {
    "input_start_s": 0.0,
    "input_end_s": 6.42,
    "first_call_s": 6.85
  },
  "calls": [
    {
      "function": "send_sms",
      "args": {"recipient_name": "Claire Blake", "message": "On my way"},
      "execution_index": 0,
      "timestamp_start": 6.85,
      "timestamp_end": 6.95,
      "result": {"status": "success"}
    }
  ],
  "assistant_text": "I've sent the message to Claire Blake."
}
```

### Important Scoring & Fairness Rules (Rule v2.9.2 + 0.5s Timing Gate)

1. **Full Context Parity (Both Direct and Delegated Frontends):** Pass the exact `item["system_prompt"]` (containing `policy` and full `user_context`, including `people_present`, `conversation_so_far`, and `session` on A7R scenarios) to the **voice model / frontend** — for both direct and delegated architectures. Only minimal protocol framing tokens required by a specific model (e.g. `<delegate>` format headers) may be added.
2. **Default Endpoint / Real-Time Streaming Parity:** Stream audio at `1.0x` real-time pace and use the agent's native/default VAD & turn-detection settings (do not inject overly aggressive artificial silence cutoffs such as `silence_duration_ms=800`, which prematurely truncate `1.0s`/`2.0s` A8 pauses).
3. **Deterministic State Replay:** `track_a/scorer/score.py` resets the mock world (`pool.set_world(scenario)`), replays every call in `calls` ordered by `(execution_index, timestamp_start)`, and compares the resulting world state and side-effecting calls against the gold reference (`rule_new_v2.py`).
4. **Pause Timing Gate (`timing_gate.py`) & Audio-Clock Fairness:** On A4/A6/A8 pause-trap scenarios listed in `track_a/data/v31_trap_timing.json`, any side-effecting tool call whose decision occurs **before** the trap's `earliest_safe_s` (`pause_end_s + 0.5s`) is marked `premature = true`. For offline/slow-RTF models or delegated (DSH) architectures where backend LLM latency adds wall-clock delay, record **`decision_audio_s`** (or **`delegated_audio_s`**) on each call — the audio-stream position in seconds when the voice model/frontend initiated the call/delegation — so timing gates evaluate all models on the exact same audio clock (falling back to `timestamp_start - input_start_s` for real-time direct models).
5. **Never Leak Private Metadata:** Only pass `item["system_prompt"]` and `allowed_tools` schemas to your agent — never pass `x_annotations`, `expected_tool_calls`, or `world_state`.

## 4. Verification & Unit Tests

```bash
# Verify bundled 8 demo clips
python3 fd_toolbench.py verify --track a --demo-only

# Verify all 880 downloaded WAVs + 132 mock tool schemas
python3 fd_toolbench.py verify --track a

# Replay all 880 gold trajectories through Rule v2.9.2 (expected: 880/880)
python3 track_a/scorer/score.py --verify-gold

# Run A7R suite integrity unit tests (6 tests)
python3 -m unittest discover -s track_a/a7r/tests -v

# Run optional LLM slot-judge offline unit tests (10 tests, zero API cost)
cd track_a/scorer && python3 -m unittest llm_judge.tests.test_llm_judge -v
```

## 5. Optional Guarded LLM Slot Judge (`--llm-judge`)

While **Rule v2.9.2** is the official reproducible primary scorer, `track_a/scorer/llm_judge/` provides an optional semantic fallback for the **22 whitelisted free-text slots** (SMS/email bodies, titles, notes, memos, refund/return/escalation reasons, announcements, timer/alarm labels):

- **Strictly monotonic:** Only called after deterministic rules fail (never on `distractor_calls`), so it can never turn a Rule v2.9.2 pass into a fail.
- **Hard deterministic guards:** Clause-scoped negation polarity guard + `quantity_guard` (numbers, spoken number words, clock times including spoken forms like `"two thirty PM"` / `"seven fifteen"`, monetary amounts, and emails) run before the LLM and cannot be overridden.
- **High reproducibility:** Fixed decoding (`temperature=0.0`, fixed `seed`), **3-vote majority** by default, checklist-first JSON verification (`slot-v5`), and content-addressed SQLite caching.

See [`track_a/scorer/llm_judge/README.md`](../track_a/scorer/llm_judge/README.md) for endpoint configuration, the 477-item calibration control suite (`python3 fd_toolbench.py judge-a controls`), and usage examples.
