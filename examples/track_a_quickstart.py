#!/usr/bin/env python3
"""Minimal quickstart template for evaluating any custom voice agent on FD-ToolBench Track A.

Run the built-in offline sanity test right away (no API keys or audio download needed):
    python3 examples/track_a_quickstart.py --mock-gold --demo-only

To evaluate your own full-duplex agent:
    1. Replace `run_my_agent(...)` below with your streaming voice agent client.
    2. Stream `wav_path` (24 kHz mono PCM16) in real-time chunks (e.g. 20ms-100ms).
    3. Whenever your agent emits a tool call, execute it immediately via `pool.dispatch(name, args)`
       and feed the returned JSON result back to your agent, recording `timestamp_start` (seconds
       elapsed from the start of the input audio stream) for the 0.5s pause timing gate.
    4. Score the output JSONL with `python3 fd_toolbench.py score-a <traces.jsonl> --require-all`.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "track_a" / "scorer"))

import rule_new_v2  # noqa: E402
import score as track_a_score  # noqa: E402


def run_my_agent(
    item: Dict[str, Any],
    pool: Any,
    tool_schemas: List[Dict[str, Any]],
    *,
    mock_gold: bool = False,
) -> Dict[str, Any]:
    """Plug your streaming voice agent here and return a standard Track A trace dict.

    Inputs available for every scenario:
      - item["id"]:            Scenario ID (e.g. "v31_A1_PH01", "v32_A7_SH01")
      - item["environment"]:   "phone_v3" | "in_car" | "smart_home" | "customer_service"
      - item["category"]:      "A1" .. "A8"
      - item["system_prompt"]: Full public system prompt with serialized user_context
      - item["wav_path"]:      Path to 24 kHz mono PCM16 input audio WAV
      - item["audio_meta"]:    {duration_s, sha256, public_policy_sha256, ...}
      - tool_schemas:          OpenAI-style function schemas for item["scenario"]["allowed_tools"]
      - pool:                  Stateful deterministic mock environment (already reset via pool.set_world)
    """
    dur_s = float(item["audio_meta"]["duration_s"])
    executed_calls: List[Dict[str, Any]] = []

    if mock_gold:
        # Reference replay for offline testing of the evaluation harness
        ref = rule_new_v2.reference(pool, item["scenario"])
        for idx, c in enumerate(ref.get("calls") or []):
            t_start = round(dur_s + 0.5 + idx * 0.2, 3)
            t_end = round(t_start + 0.1, 3)
            result = pool.dispatch(c["function"], c.get("args") or {})
            executed_calls.append({
                "function": c["function"],
                "args": copy.deepcopy(c.get("args") or {}),
                "execution_index": idx,
                "timestamp_start": t_start,
                "timestamp_end": t_end,
                "result": result,
            })
        assistant_text = "[mock-gold-replay]"
    else:
        raise NotImplementedError(
            "Replace run_my_agent() with your streaming voice agent client, "
            "or pass --mock-gold to run the offline harness smoke test."
        )

    return {
        "id": item["id"],
        "environment": item["environment"],
        "category": item["category"],
        "status": "completed",
        "timing": {
            "input_start_s": 0.0,
            "input_end_s": dur_s,
            "first_call_s": executed_calls[0]["timestamp_start"] if executed_calls else None,
        },
        "calls": executed_calls,
        "assistant_text": assistant_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="FD-ToolBench Track A custom agent quickstart runner")
    ap.add_argument("--demo-only", action="store_true", help="Run only the 8 bundled starter scenarios (A1-A8)")
    ap.add_argument("--mock-gold", action="store_true", help="Replay gold calls offline to verify your pipeline")
    ap.add_argument("--out", type=Path, default=Path("results/track_a_quickstart_traces.jsonl"))
    args = ap.parse_args()

    items = track_a_score.load_demo_items() if args.demo_only else track_a_score.load_benchmark_880()
    pools = {env: track_a_score.load_pool(env) for env in track_a_score.ENVS}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for item in items:
            pool = pools[item["environment"]]
            pool.set_world(item["scenario"])
            tool_schemas = [pool.to_function_schema(t) for t in item["scenario"]["allowed_tools"]]
            trace = run_my_agent(item, pool, tool_schemas, mock_gold=args.mock_gold)
            fh.write(json.dumps(trace, ensure_ascii=False) + "\n")

    print(f"Wrote {len(items)} traces to {args.out}\nScoring with Rule v2.9.2 + 0.5s pause timing gate...")
    report = track_a_score.score_jsonl(args.out, require_all=not args.demo_only)
    summary = {k: v for k, v in report.items() if k != "rows"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
