# Track B & Coupled E2E-50 Prompts and Official Control Headers

This directory accompanies the **prompt-alignment appendix** of the FD-ToolBench paper and provides the complete, machine-readable archive of:

1. **Stage 2 Dual-Stream Shared Policies (`v4.0`, EN & zh-CN)** — direct and delegated frontend prompts plus backend instructions (from `track_b/v4_pipeline/prompts_v4.py`).
2. **Stage 2 Single-Stream Shared Policies (`L1 v3.0`, EN & zh-CN)** — semantically equivalent single-stream prompts used across the 240 L1 scenarios (from `track_b/pipelines/l23_v3/prompts_v3.py`).
3. **Complete Official Control Headers & Backend Prompts for Open Delegated Agents** — verbatim headers preserved under the pilot-gated prompt alignment policy:
   - **Duopra / Duopra+DSH** (`Streaming Omni Conversation.` + host session-context channel + `assistant.query` workflow + read-only backend prompt, EN & zh-CN)
   - **Venus+DSH** (official `<delegate>` header + native grounded backend tool instructions + spoken-reply oralization prompts, EN & zh-CN)
   - **Sage+DSH** (official `<|listen|>` / `<|speak|>` / `<|delegate|>` header + appended asynchronous delivery paragraph, EN & zh-CN)
   - **Gander+DSH** (official `<listen>` / `<speak>` / `<interrupt>` / `<tool_call>` control header + read-only backend prompt, EN & zh-CN)
4. **Coupled End-to-End (`E2E-50`, `e2e_ab50_v4.2`)** — commercial API / MOSS bridging addendum (direct & delegated) and unified E2E backend policy.

All prompts are stored in [`stage2_and_e2e_prompts.json`](stage2_and_e2e_prompts.json).

## Alignment Summary (Matching the Paper Prompt Appendix)

| Agent | Stage 2 Single-Stream (`L1`, 240) | Stage 2 Dual-Stream (`L2/L3`, 300) | Coupled E2E (`50`) |
|---|---|---|---|
| **Seed Realtime** | Shared EN/ZH + record-specific tool descriptions | Shared EN/ZH v4.0 + record-specific tool descriptions | Stage 1 + Stage 2 policy |
| **Duopra** | Shared EN/ZH (session context) | Shared EN/ZH v4.0 (session context) | Stage 2 async (session context) |
| **MOSS-Live** | Shared EN/ZH (+ tool-list / no-web-search lines) | Shared EN/ZH v4.0 (+ tool-list / no-web-search lines) | Stage 1 + Stage 2 policy |
| **Gemini Live** | Shared EN/ZH | Shared EN/ZH v4.0 | Stage 1 + Stage 2 policy |
| **Qwen3.8-Omni-Flash** | Shared EN/ZH | Shared EN/ZH v4.0 | Stage 1 + Stage 2 policy |
| **GPT-Live** | Shared EN/ZH + capability list / shared backend | Shared EN/ZH v4.0 + capability list / shared backend | Stage 1 + Stage 2 / E2E backend |
| **MOSS+DSH** | Shared EN/ZH + capability list / shared backend | Shared EN/ZH v4.0 + capability list / shared backend | Stage 1 + Stage 2 / E2E backend |
| **Duopra+DSH** | Official header + shared EN/ZH (session context) / read-only backend | Official header + shared EN/ZH v4.0 (session context) / read-only backend | Official header + Stage 2 async (session context) / E2E backend |
| **Venus+DSH** | Official `<delegate>` header / native grounded backend & spoken-reply prompts | Official `<delegate>` header / native grounded backend & spoken-reply prompts | Official `<delegate>` header / native grounded backend |
| **Sage+DSH** | Official `<\|delegate\|>` header + async policy / read-only backend | Official `<\|delegate\|>` header + async policy / read-only backend | Official header + Stage 2 async / E2E backend |
| **Gander+DSH** | Official `<tool_call>` header / read-only backend | Official `<tool_call>` header / read-only backend | Official header / E2E backend |
