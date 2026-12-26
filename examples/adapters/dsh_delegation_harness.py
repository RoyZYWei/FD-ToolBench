#!/usr/bin/env python3
"""Reference Implementation of DeepSeekHarness (DSH) — Delegated Dual-Brain Tool Harness.

This standalone, zero-dependency (Python 3.9+ stdlib) module implements the delegated
dual-brain architecture evaluated across five open-source agents in the FD-ToolBench paper
(MOSS+DSH, Duopra+DSH, Venus+DSH, Sage+DSH, Gander+DSH):

  1. Voice Frontend: receives the full benchmark `item["system_prompt"]` (policy + user_context)
     and a SINGLE delegation tool (`delegate_to_backend(task)`).
  2. When the voice frontend decides to act, record `decision_audio_s` (the input audio stream
     timestamp in seconds when the frontend triggered delegation!).
  3. Backend LLM (`DeepSeek-V4.1-Flash` or any OpenAI-compatible `/v1/chat/completions` model)
     receives the delegated `task`, full `user_context`, and all domain `tool_schemas`,
     executes multi-step tool chains live against `pool.dispatch(fn, args)`, and stamps every
     resulting tool call with the frontend's `decision_audio_s` for fair 0.5s pause-gate grading.

Offline smoke test (no API key needed):
    python3 examples/adapters/dsh_delegation_harness.py --mock-demo
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "track_a" / "scorer"))

DELEGATION_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "delegate_to_backend",
        "description": (
            "Delegate a verified user tool-use request to the backend execution engine. "
            "Pass a concise, faithful description of what the user asked you to look up or execute, "
            "preserving exact names, IDs, dates, times, numbers, and negative constraints."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Exact task specification derived from the user's utterance.",
                }
            },
            "required": ["task"],
        },
    },
}


def build_frontend_prompt(base_system_prompt: str, allowed_tools: List[str]) -> str:
    """Wrap the benchmark system prompt for a delegated voice frontend while preserving full context."""
    cap_list = ", ".join(allowed_tools)
    return (
        f"{base_system_prompt}\n\n"
        "### Delegation Protocol\n"
        "You do not call domain tools directly. Whenever the primary user gives you a complete, "
        "actionable request directed at you (and NOT to another person in the room), call "
        "`delegate_to_backend(task=...)` once with all exact slots and constraints.\n"
        f"Available backend domain tools: {cap_list}\n"
    )


def _chat_completions(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 2048,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


class DSHBackendRunner:
    """Multi-step backend tool executor for delegated full-duplex voice agents."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        max_steps: int = 8,
    ) -> None:
        self.base_url = (base_url or os.environ.get("DSH_BACKEND_BASE_URL", "https://api.deepseek.com/v1")).strip()
        self.api_key = (api_key or os.environ.get("DSH_BACKEND_API_KEY", "")).strip()
        self.model = (model or os.environ.get("DSH_BACKEND_MODEL", "deepseek-chat")).strip()
        self.max_steps = max_steps

    def execute_delegated_task(
        self,
        *,
        task: str,
        item: Dict[str, Any],
        pool: Any,
        decision_audio_s: float,
        start_exec_index: int = 0,
    ) -> Dict[str, Any]:
        """Run backend multi-step tool loop against `pool.dispatch` and stamp `decision_audio_s`."""
        if not self.api_key:
            raise ValueError("Set DSH_BACKEND_API_KEY (and DSH_BACKEND_BASE_URL / DSH_BACKEND_MODEL).")

        sc = item["scenario"]
        openai_tools = [
            {"type": "function", "function": pool.to_function_schema(t)}
            for t in sc["allowed_tools"]
        ]
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": item["system_prompt"]},
            {"role": "user", "content": task},
        ]

        recorded_calls: List[Dict[str, Any]] = []
        exec_idx = start_exec_index
        final_summary = ""

        for _ in range(self.max_steps):
            resp = _chat_completions(self.base_url, self.api_key, self.model, messages, openai_tools)
            msg = resp["choices"][0]["message"]
            messages.append(msg)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                final_summary = (msg.get("content") or "").strip()
                break

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                t0 = time.monotonic()
                result = pool.dispatch(fn_name, args)
                dt = time.monotonic() - t0
                recorded_calls.append(
                    {
                        "function": fn_name,
                        "args": args,
                        "execution_index": exec_idx,
                        "decision_audio_s": round(float(decision_audio_s), 3),
                        "timestamp_start": round(float(decision_audio_s), 3),
                        "timestamp_end": round(float(decision_audio_s) + dt, 3),
                        "result": result,
                    }
                )
                exec_idx += 1
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        return {"calls": recorded_calls, "summary": final_summary}


def _run_mock_demo() -> int:
    """Offline self-test verifying prompt wrapping and `decision_audio_s` trace scoring on 8 demo items."""
    import rule_new_v2
    import score as track_a

    items = track_a.load_demo_items()
    pools = {env: track_a.load_pool(env) for env in track_a.ENVS}
    traces = []
    for item in items:
        sc = item["scenario"]
        pool = pools[item["environment"]]
        pool.set_world(sc)
        fe_prompt = build_frontend_prompt(item["system_prompt"], sc["allowed_tools"])
        assert "delegate_to_backend" in fe_prompt
        dur_s = float(item["audio_meta"]["duration_s"])
        decision_s = round(dur_s + 0.55, 3)  # simulated frontend delegation right after user ends
        ref = rule_new_v2.reference(pool, sc)
        pool.set_world(sc)
        calls = []
        for idx, gold in enumerate(ref.get("calls") or []):
            res = pool.dispatch(gold["function"], gold.get("args") or {})
            calls.append(
                {
                    "function": gold["function"],
                    "args": gold.get("args") or {},
                    "execution_index": idx,
                    "decision_audio_s": decision_s,
                    "timestamp_start": round(decision_s + idx * 0.1, 3),
                    "timestamp_end": round(decision_s + idx * 0.1 + 0.05, 3),
                    "result": res,
                }
            )
        traces.append(
            {
                "id": item["id"],
                "environment": item["environment"],
                "category": item["category"],
                "status": "completed",
                "timing": {"input_start_s": 0.0, "input_end_s": dur_s, "first_call_s": decision_s if calls else None},
                "calls": calls,
                "assistant_text": "Done.",
            }
        )

    out_path = REPO_ROOT / "results" / "dsh_mock_demo.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in traces) + "\n", encoding="utf-8")
    rep = track_a.score_jsonl(out_path, require_all=False)
    out_path.unlink(missing_ok=True)
    print(f"DSH mock demo self-test: {rep['passed']}/{rep['scored']} ({rep['pass_rate_pct']}%)")
    assert rep["passed"] == rep["scored"] == 8
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mock-demo", action="store_true", help="Run offline 8-item DSH wiring self-test")
    args = ap.parse_args()
    if args.mock_demo:
        return _run_mock_demo()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
