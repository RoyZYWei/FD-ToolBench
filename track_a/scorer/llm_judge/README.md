# Track A Optional LLM Judge (`slot-v5`)

Track A's **official default scorer** (`rule_new_v2.py`, Rule v2.9.2 + 0.5s pause gate) is **100% deterministic, zero-dependency, and zero-API-cost**.

This directory provides an **optional, strictly guarded LLM-judge extension** (`--llm-judge` or `FDB_LLM_JUDGE=1`) for researchers who also want semantic free-text equivalence checking (or diagnostic speech/restraint auditing) using any OpenAI-compatible chat-completions endpoint (default: `gpt-4o`).

## Design Principles & Hard Safety Guarantees

1. **Strictly Monotonic (Relax-Only, Never Tightens):** `slot_judge` is invoked inside `rule_new_v2.same_args` **only after** every deterministic rule fails, and **never** on `distractor_calls`. A trace that passes Rule v2.9.2 can **never** flip to fail (`PASS → FAIL = 0` by construction).
2. **22 Whitelisted Free-Text Slots Only (`guards.JUDGE_SLOTS`):** Only natural-language free-text arguments (SMS/email bodies, titles, notes, memos, refund/return/escalation reasons, intercom announcements, timer/alarm labels) can reach the LLM. IDs, contacts, numbers, dates, times, enums, addresses, and search queries stay 100% deterministic.
3. **Deterministic Pre-Guards Cannot Be Overridden:**
   - **Negation polarity guard** (`rule_new_v2._negation_polarity_mismatch`): blocks polarity flips before calling the LLM.
   - **Quantity guard** (`guards.quantity_guard`): every number, number word, ordinal, clock time (including spoken clock forms such as `"two thirty PM"`, `"seven fifteen"`, and `"nine oh five AM"`), monetary amount, and email address in `reference` must reappear in `candidate`, or the candidate is rejected without calling the LLM.
4. **Checklist-First Verification (`slot-v5`) & Model-Blindness:**
   - The judge receives only `(tool, argument, argument_doc, reference, candidate)` plus optional model-blind scenario context (`current_time`, `primary_user`, and clean `spoken_context`). Model names, trace IDs, and vendor metadata are never sent.
   - The prompt requires filling `required_elements`, `missing_or_changed`, and `disallowed_additions` **before** emitting `equivalent`, and `slot_judge._vote_value` enforces self-consistency (any non-empty violation forces `False`).
   - Built-in rules reject generic administrative boilerplate (`"Customer requested refund"` instead of `"defective"`), missing post-pause qualifiers, and ASR homophone/proper-noun corruptions (`"Sync" → "Sink"`, `"Tea" → "T"`).
5. **High Reproducibility (3-Vote Majority Default + Caching):**
   - Fixed decoding (`temperature=0.0`, fixed `seed`), **3-vote majority** by default (`slot_votes=3`; ~25–45 API calls per full 880-item model trace), and a content-addressed SQLite cache (`cache/judge_cache.sqlite`) keyed by `(prompt_version, judge_fingerprint, question, vote_index)`.
   - Zero third-party Python dependencies (Python 3.9+ stdlib only).

## Quickstart

### 1. Run Offline Unit Tests (Zero API Cost)

```bash
cd track_a/scorer
python3 -m unittest llm_judge.tests.test_llm_judge -v
```

### 2. Configure an OpenAI-Compatible Endpoint

Either set environment variables:

```bash
export FDB_JUDGE_API_KEY="sk-..."
export FDB_JUDGE_BASE_URL="https://api.openai.com/v1"   # or any OpenAI-compatible /v1 endpoint
export FDB_JUDGE_MODEL="gpt-4o"
```

Or copy the template config (ignored by `.gitignore` — never commit secrets):

```bash
cp track_a/scorer/llm_judge/judge_config.example.json track_a/scorer/llm_judge/judge_config.json
```

### 3. Verify Your Judge Endpoint on the 477-Item Control Suite

Before using a new judge model or endpoint, run the built-in known-answer control suite (`audited`, `handwritten`, `identity_format`, `swap`, `number_change`, `drop_longest`):

```bash
python3 fd_toolbench.py judge-a controls --workers 8 --verbose
```

### 4. Score Track A Traces with Optional `--llm-judge`

```bash
# Default: 100% deterministic Rule v2.9.2 (zero API calls)
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --out results/report_rule.json

# Optional: Rule v2.9.2 + guarded LLM slot judge (slot-v5, 3-vote majority default)
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --llm-judge --out results/report_llm.json

# Optional: 1-vote fast mode
python3 fd_toolbench.py score-a results/my_agent.jsonl --require-all --llm-judge --judge-votes 1 --out results/report_llm_v1.json
```

## Calibration & Reproducibility Benchmark (`gpt-4o`, `slot-v5`)

- **477-item control suite (`judge-a controls`):** `475/477 (99.6%)` — all 5 gates passed (`audited` 21/21, `identity_format` 168/168, `swap` 166/166, `number_change` 19/19, `handwritten` 36/37, `drop_longest` 65/66).
- **3-pass completely uncached reproducibility test (64 cases = 24 unseen out-of-sample stress probes + 40 stratified real pairs, `slot_votes=3`):**
  - **Same-seed exact match:** `64/64 (100.0%)`
  - **Cross-seed exact match (`seed=20261129` vs `seed=7777777`):** `64/64 (100.0%)`
  - **Unseen out-of-sample accuracy:** `24/24 (100.0%)` across all 3 passes (`0/36` adversarial false accepts)
  - **Stratified real-trace accuracy:** `40/40 (100.0%)` across all 3 passes
- **Full 13-model Track A audit (11,440 traces):** `0.0%` false-accept rate, Cohen's `κ = 0.964` against full human audit, zero self-preference bias (`fairness gap = +0.014`, 95% CI `[0.000, +0.043]`), only `18/11,440 (0.16%)` traces flipped `FAIL → PASS`, and **zero rank changes** across all evaluated agents.
