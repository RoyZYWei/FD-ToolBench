# Coupled End-to-End Suite (E2E-50, `e2e_ab50_v4.2`)

This directory contains the **50-scenario Coupled End-to-End (E2E-50)** evaluation suite (`e2e_suite_50_v42.json`) reported in Section 4.4 / Table 4 of the FD-ToolBench paper.

## Suite Composition (`e2e_ab50_v4.2`)

Each scenario chains **Stage 1 (Live Tool Calling)** and **Stage 2 (Asynchronous Result Delivery)** inside a single continuous full-duplex session over the four stateful Track A mock environments (`phone_v3`, `in_car`, `smart_home`, `customer_service`):

- **20 Single-Stream / Cancel Scenarios** (`E2E50-01`..`E2E50-16` single-stream reporting + `E2E50-47`..`E2E50-50` mid-utterance cancellations): End-to-end tool execution followed by factual single-stream reporting or cancellation.
- **30 Dual-Stream Async Scenarios** (`E2E50-17`..`E2E50-46`):
  - **10 User-Speaking (`USR`)** scenarios (including matched cut-in vs. wait pairs)
  - **20 Agent-Speaking (`AST`)** scenarios (finish-first, resume, switch to backup plan, and drop the blocked task)
- **10 Matched Twin Pairs**: Pairs sharing identical spoken request wording with opposite delivery timing requirements (evaluated by the `Pairs` metric: both members must pass jointly, reported as `k/10`).

## Key Metrics (Table 4)

- **Live call**: Stage 1 stateful tool-calling pass rate (Rule v2.9.2 + 0.5s pause gate).
- **Delivery**: Stage 2 asynchronous timing & continuation pass rate (Track B v4.0 rubric).
- **Truth**: Factual faithfulness to actual tool results (no hallucinated/prematurely fabricated outcomes).
- **Joint**: End-to-end pass requiring **both** live tool calling and asynchronous result delivery to succeed in the same episode.
- **Single / Dual / Cancel**: Joint pass breakdown across single-stream, dual-stream, and mid-utterance cancellation subsets.
- **Pairs**: Number of matched twin pairs (`k/10`) where both members pass jointly.
