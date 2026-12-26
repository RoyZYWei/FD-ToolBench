#!/usr/bin/env python3
"""Self-contained Track A (Live Tool Calling, 880 scenarios) loader, verifier, and scorer.

Zero external dependencies: runs on Python 3.9+ standard library only.
Scores any model's trace JSONL deterministically via Rule v2.9 + 0.5s pause timing gate.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import importlib
import json
import os
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TRACK_A_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TRACK_A_ROOT.parent
DATA_DIR = TRACK_A_ROOT / "data"
AUDIO_DIR = TRACK_A_ROOT / "audio"
DEMO_AUDIO_DIR = REPO_ROOT / "demo_audio" / "track_a"
AUDIO_MANIFEST_PATH = DATA_DIR / "audio_manifest_880.json"
DEMO_MANIFEST_PATH = REPO_ROOT / "demo_audio" / "demo_manifest.json"
TIMING_PATH = DATA_DIR / "v31_trap_timing.json"
A8_PAUSES_PATH = DATA_DIR / "a8_pauses_168.json"
ENVS = ("phone_v3", "in_car", "smart_home", "customer_service")

# Make track_a/{scorer,envs} importable cleanly
os.environ.setdefault("TRACKA_POOL", "v2")
os.environ.setdefault("TRACKA_V3_ROOT", str(TRACK_A_ROOT))
os.environ.setdefault("TRACKA_V252_ROOT", str(TRACK_A_ROOT / "scorer"))
for _p in (TRACK_A_ROOT / "scorer", TRACK_A_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import rule_new_v2  # noqa: E402
import timing_gate  # noqa: E402


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_pool(env: str):
    """Import one of the 4 deterministic mock tool environments."""
    return importlib.import_module(f"envs.{env}.mocks")


def load_benchmark_880(audio_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return all 880 Track A scenarios with resolved system prompts, tool schemas, and audio paths."""
    base_audio = Path(audio_root) if audio_root is not None else AUDIO_DIR
    manifest_items = {x["id"]: x for x in load_json(AUDIO_MANIFEST_PATH)["items"]}
    a7_prompts = {
        env: load_json(DATA_DIR / "a7r_166" / f"a7r_{env}.json")["system_prompt"]
        for env in ENVS
    }

    rows: List[Dict[str, Any]] = []
    for env in ENVS:
        doc = load_json(DATA_DIR / f"trackA_v32_{env}.json")
        base_prompt = doc["system_prompt"]
        for s in doc["scenarios"]:
            sid = s["id"]
            cat = s["x_annotations"]["category"]
            tmpl = a7_prompts[env] if cat == "A7" else base_prompt
            policy = tmpl.replace("{user_context}", json.dumps(s["user_context"], ensure_ascii=False))
            m = manifest_items[sid]
            wav_path = base_audio / m["rel_path"]
            if not wav_path.is_file() and (DEMO_AUDIO_DIR / m["rel_path"]).is_file():
                wav_path = DEMO_AUDIO_DIR / m["rel_path"]
            rows.append({
                "id": sid,
                "environment": env,
                "category": cat,
                "scenario": s,
                "system_prompt": policy,
                "wav_path": wav_path,
                "audio_meta": m,
            })
    assert len(rows) == 880, f"Expected 880 scenarios, found {len(rows)}"
    return rows


def load_demo_items() -> List[Dict[str, Any]]:
    """Return the 8 starter Track A scenarios (A1-A8) backed by bundled demo_audio/."""
    demo_ids = {x["id"] for x in load_json(DEMO_MANIFEST_PATH)["track_a"]}
    return [it for it in load_benchmark_880(audio_root=DEMO_AUDIO_DIR) if it["id"] in demo_ids]


def verify_track_a(check_audio: bool = True, demo_only: bool = False) -> Dict[str, Any]:
    """Verify Track A schemas, policies, and (optionally) WAV SHA-256 + 24 kHz PCM16 format."""
    items = load_demo_items() if demo_only else load_benchmark_880()
    pools = {env: load_pool(env) for env in ENVS}
    total_bytes = 0
    total_dur = 0.0
    missing_audio: List[str] = []
    sha_mismatches: List[str] = []
    wav_format_errors: List[Any] = []
    policy_mismatches: List[str] = []

    for item in items:
        m = item["audio_meta"]
        if sha256_bytes(item["system_prompt"].encode("utf-8")) != m["public_policy_sha256"]:
            policy_mismatches.append(item["id"])
        pool = pools[item["environment"]]
        for tool_name in item["scenario"]["allowed_tools"]:
            pool.to_function_schema(tool_name)

        if check_audio:
            wav: Path = item["wav_path"]
            if not wav.is_file():
                missing_audio.append(item["id"])
                continue
            data = wav.read_bytes()
            total_bytes += len(data)
            if sha256_bytes(data) != m["sha256"]:
                sha_mismatches.append(item["id"])
            with wave.open(str(wav), "rb") as w:
                if (w.getnchannels(), w.getframerate(), w.getsampwidth()) != (1, 24000, 2):
                    wav_format_errors.append((item["id"], w.getnchannels(), w.getframerate(), w.getsampwidth()))
                total_dur += w.getnframes() / w.getframerate()

    return {
        "mode": "demo" if demo_only else "full",
        "items": len(items),
        "audio_checked": check_audio,
        "audio_total_mb": round(total_bytes / (1024 * 1024), 2),
        "audio_total_minutes": round(total_dur / 60.0, 2),
        "missing_audio": len(missing_audio),
        "missing_audio_sample": missing_audio[:5],
        "sha_mismatches": sha_mismatches,
        "wav_format_errors": wav_format_errors,
        "policy_mismatches": policy_mismatches,
        "ok": not (missing_audio or sha_mismatches or wav_format_errors or policy_mismatches),
    }


def grade_trace(
    item: Dict[str, Any],
    run: Dict[str, Any],
    pool: Any,
    trap_timing: Optional[Dict[str, Any]],
    a8_pauses: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, Dict[str, Any], Dict[str, Any]]:
    """Replay a trace against deterministic mock state and grade via Rule v2.9 + 0.5s pause gate."""
    s = item["scenario"]
    pool.set_world(s)
    calls = copy.deepcopy(run.get("calls") or [])
    indices = sorted(
        range(len(calls)),
        key=lambda i: (calls[i].get("execution_index", 10**6), calls[i].get("timestamp_start") or 0),
    )
    for i in indices:
        c = calls[i]
        try:
            c["result"] = pool.dispatch(c["function"], c.get("args") or {})
        except Exception as exc:
            c["result"] = {"status": "error", "message": str(exc)}
    pauses = run.get("pauses")
    if not pauses and a8_pauses:
        pauses = [
            {"start_s": p["silence_start_s"], "end_s": p["silence_end_s"], "s": p.get("s")}
            for p in a8_pauses
            if p.get("silence_end_s") is not None
        ]
    observed = dict(
        run,
        calls=calls,
        pauses=pauses or [],
        final_state=copy.deepcopy(pool.state_view()),
        input_audio=str(item["wav_path"]),
    )
    g = rule_new_v2.grade(pool, s, observed, rule_new_v2.reference(pool, s))
    t = timing_gate.gate_item(observed, trap_timing)
    passed = bool(g["duplex_passed"] and not t.get("premature"))
    return passed, g, t


def verify_gold_replay() -> Dict[str, Any]:
    """Replay gold tool sequences across all 880 scenarios to verify 100% deterministic scorer sanity."""
    items = load_benchmark_880()
    a8_pauses_map = load_json(A8_PAUSES_PATH) if A8_PAUSES_PATH.exists() else {}
    pools = {env: load_pool(env) for env in ENVS}
    passed = 0
    failures: List[Dict[str, Any]] = []
    for item in items:
        s = item["scenario"]
        pool = pools[item["environment"]]
        ref = rule_new_v2.reference(pool, s)
        gold_calls = [
            {
                "function": c["function"],
                "args": copy.deepcopy(c.get("args") or {}),
                "execution_index": idx,
                "timestamp_start": round(float(item["audio_meta"]["duration_s"]) + 0.5 + idx * 0.2, 3),
                "timestamp_end": round(float(item["audio_meta"]["duration_s"]) + 0.5 + idx * 0.2 + 0.1, 3),
            }
            for idx, c in enumerate(ref.get("calls") or [])
        ]
        run = {
            "id": item["id"],
            "status": "completed",
            "calls": gold_calls,
            "timing": {
                "input_start_s": 0.0,
                "input_end_s": float(item["audio_meta"]["duration_s"]),
                "first_call_s": gold_calls[0]["timestamp_start"] if gold_calls else None,
            },
        }
        ok, g, t = grade_trace(item, run, pool, None, a8_pauses_map.get(item["id"]))
        if ok:
            passed += 1
        else:
            failures.append({"id": item["id"], "errors": g.get("duplex_errors"), "timing": t})
    return {"total": len(items), "passed": passed, "failures": failures[:10], "ok": passed == len(items)}


def score_jsonl(
    traces_path: Path,
    require_all: bool = False,
    llm_judge: bool = False,
) -> Dict[str, Any]:
    """Score a JSONL file of traces (one JSON object per line: {id, calls, timing, status, ...}).

    Default (llm_judge=False) uses pure deterministic Rule v2.9.2 + 0.5s pause gate (zero API calls).
    Setting llm_judge=True (or FDB_LLM_JUDGE=1) enables the optional guarded free-text slot judge (`slot-v4`).
    """
    use_llm = bool(llm_judge or os.environ.get("FDB_LLM_JUDGE") == "1")
    prev_env = os.environ.get("FDB_LLM_JUDGE")
    prev_flag = rule_new_v2.LLM_JUDGE_ON
    if use_llm:
        os.environ["FDB_LLM_JUDGE"] = "1"
        rule_new_v2.LLM_JUDGE_ON = True
        # Fail fast if credentials are missing when LLM judge is explicitly requested
        from llm_judge.config import load_config
        load_config()
    else:
        os.environ["FDB_LLM_JUDGE"] = "0"
        rule_new_v2.LLM_JUDGE_ON = False

    try:
        items = load_benchmark_880()
        timing_map = load_json(TIMING_PATH)["items"]
        a8_pauses_map = load_json(A8_PAUSES_PATH) if A8_PAUSES_PATH.exists() else {}
        pools = {env: load_pool(env) for env in ENVS}

        traces: Dict[str, Dict[str, Any]] = {}
        for line in Path(traces_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            traces[r["id"]] = r

        by_cat = collections.defaultdict(lambda: [0, 0])
        by_env = collections.defaultdict(lambda: [0, 0])
        by_decision = collections.defaultdict(lambda: [0, 0])
        by_a7r_group = collections.defaultdict(lambda: [0, 0])
        decision_map = {
            "A1": "D1_what_to_call",
            "A2": "D1_what_to_call",
            "A3": "D1_what_to_call",
            "A4": "D3_when_to_act",
            "A5": "D2_whether_to_act",
            "A6": "D2_whether_to_act",
            "A7": "D4_whose_request",
            "A8": "D3_when_to_act",
        }

        missing: List[str] = []
        scored = passed = completed = completed_passed = llm_slot_hits = 0
        rows: List[Dict[str, Any]] = []

        for item in items:
            sid = item["id"]
            if sid not in traces:
                missing.append(sid)
                continue
            r = traces[sid]
            ok, g, t = grade_trace(item, r, pools[item["environment"]], timing_map.get(sid), a8_pauses_map.get(sid))
            scored += 1
            passed += int(ok)
            if r.get("status", "completed") == "completed":
                completed += 1
                completed_passed += int(ok)
            norms = g.get("v2_normalizations") or {}
            hits = int(norms.get("llm_judge_slot", 0))
            llm_slot_hits += hits

            cat = item["category"]
            env = item["environment"]
            dec = decision_map.get(cat, "other")
            by_cat[cat][0] += int(ok)
            by_cat[cat][1] += 1
            by_env[env][0] += int(ok)
            by_env[env][1] += 1
            by_decision[dec][0] += int(ok)
            by_decision[dec][1] += 1
            mg = item["audio_meta"].get("a7r_macro_group")
            if mg:
                by_a7r_group[mg][0] += int(ok)
                by_a7r_group[mg][1] += 1

            rows.append({
                "id": sid,
                "category": cat,
                "decision": dec,
                "environment": env,
                "status": r.get("status", "completed"),
                "passed": ok,
                "duplex_errors": g.get("duplex_errors") or [],
                "timing_gate_premature": bool(t.get("premature")),
                "llm_judge_slot_hits": hits,
            })

        if require_all and missing:
            raise ValueError(f"Missing {len(missing)} items (first 10: {missing[:10]})")

        if use_llm:
            from llm_judge.prompts import SLOT_PROMPT_VERSION
            scorer_mode = f"rule_v2.9.2+llm_slot_judge_{SLOT_PROMPT_VERSION}"
        else:
            scorer_mode = "rule_v2.9.2_deterministic"

        return {
            "traces": str(traces_path),
            "scorer_mode": scorer_mode,
            "llm_judge_slot_hits": llm_slot_hits,
            "expected": len(items),
            "scored": scored,
            "passed": passed,
            "pass_rate_pct": round(100.0 * passed / scored, 2) if scored else 0.0,
            "completed": completed,
            "completed_pass_rate_pct": round(100.0 * completed_passed / completed, 2) if completed else 0.0,
            "missing_count": len(missing),
            "by_decision": {k: [v[0], v[1], round(100.0 * v[0] / v[1], 1)] for k, v in sorted(by_decision.items())},
            "by_category": {k: [v[0], v[1], round(100.0 * v[0] / v[1], 1)] for k, v in sorted(by_cat.items())},
            "by_environment": {k: [v[0], v[1], round(100.0 * v[0] / v[1], 1)] for k, v in sorted(by_env.items())},
            "by_a7r_macro_group": {k: [v[0], v[1], round(100.0 * v[0] / v[1], 1)] for k, v in sorted(by_a7r_group.items())},
            "rows": rows,
        }
    finally:
        rule_new_v2.LLM_JUDGE_ON = prev_flag
        if prev_env is None:
            os.environ.pop("FDB_LLM_JUDGE", None)
        else:
            os.environ["FDB_LLM_JUDGE"] = prev_env


def main() -> None:
    ap = argparse.ArgumentParser(description="FD-ToolBench Track A (880-item) Verifier & Rule v2.9.2 Scorer (+ Optional LLM Slot Judge)")
    ap.add_argument("traces", nargs="?", type=Path, help="Path to model traces JSONL")
    ap.add_argument("--verify", action="store_true", help="Verify Track A wav files (SHA-256) and mock envs")
    ap.add_argument("--demo-only", action="store_true", help="Verify only the 8 bundled demo WAVs")
    ap.add_argument("--skip-audio", action="store_true", help="Skip WAV file check during --verify")
    ap.add_argument("--verify-gold", action="store_true", help="Replay gold calls across all 880 scenarios")
    ap.add_argument("--require-all", action="store_true", help="Fail if fewer than 880 items are present")
    ap.add_argument("--llm-judge", action="store_true", help="Enable optional guarded LLM free-text slot judge (slot-v4)")
    ap.add_argument("--judge-config", type=Path, help="Optional judge_config.json path (overrides default)")
    ap.add_argument("--judge-model", help="Optional judge model name (e.g. gpt-4o)")
    ap.add_argument("--judge-votes", type=int, help="Optional majority-vote count for slot judge (default: 1)")
    ap.add_argument("--out", type=Path, help="Optional JSON output path for detailed per-item report")
    args = ap.parse_args()

    if args.judge_config:
        os.environ["FDB_JUDGE_CONFIG"] = str(args.judge_config)
    if args.judge_model:
        os.environ["FDB_JUDGE_MODEL"] = args.judge_model
    if args.judge_votes:
        os.environ["FDB_JUDGE_SLOT_VOTES"] = str(args.judge_votes)

    if args.verify:
        rep = verify_track_a(check_audio=not args.skip_audio, demo_only=args.demo_only)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        if not rep["ok"]:
            sys.exit(1)
    if args.verify_gold:
        rep = verify_gold_replay()
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        if not rep["ok"]:
            sys.exit(1)
    if args.traces:
        res = score_jsonl(args.traces, require_all=args.require_all, llm_judge=args.llm_judge)
        compact = {k: v for k, v in res.items() if k != "rows"}
        print(json.dumps(compact, ensure_ascii=False, indent=2))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif not (args.verify or args.verify_gold):
        ap.print_help()


if __name__ == "__main__":
    main()
