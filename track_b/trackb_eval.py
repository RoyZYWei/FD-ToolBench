#!/usr/bin/env python3
"""Run and verify FD-ToolBench Track B (540 asynchronous result delivery scenarios: L1 v3.0 + L2/L3 v4.0)."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SUITES = {"l1": ROOT / "l1_v3_240", "l23": ROOT / "l23_v4_300"}
PROVIDERS = ("gptlive", "seed", "qwen")

L23_PROVIDER_MODES = {
    "gptlive": {"USR_INTERRUPT", "USR_WAIT", "AST_WAIT", "AST_CONTINUE", "AST_DISCARD_FULL", "AST_DISCARD_PARTIAL"},
    "qwen": {"USR_INTERRUPT", "USR_WAIT", "AST_WAIT"},
    "seed": {"USR_INTERRUPT", "USR_WAIT"},
}

L23_MODE_KEYS = (
    ("USR_INTERRUPT", "D6_cut_in", "Cut in", 48),
    ("USR_WAIT", "D6_wait", "Wait", 48),
    ("AST_WAIT", "D6_finish", "Finish", 60),
    ("AST_CONTINUE", "D7_resume", "Resume", 96),
    ("AST_DISCARD_FULL", "D7_switch", "Switch", 24),
    ("AST_DISCARD_PARTIAL", "D7_drop", "Drop", 24),
)
L1_METRICS = ("DSR", "FA", "CAA", "DHA")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_dir(level: str, provider: str) -> Path:
    return SUITES[level] / "providers" / provider


def available_case_ids(level: str, provider: str) -> list[str]:
    if level == "l1":
        return list(read(plan_dir("l1", provider) / "freeze.json")["cases"])
    allowed = L23_PROVIDER_MODES[provider]
    cases = read(SUITES["l23"] / "cases_300_v4.json")
    return [c["id"] for c in cases if c.get("case_mode") in allowed]


def verify(check_audio: bool = True):
    """Verify Track B scenario files (240 L1 v3.0 + 300 L2/L3 v4.0) and optionally all 874 input WAVs."""
    manifest_path = ROOT / "audio_manifest_540_v4.json"
    if not manifest_path.is_file():
        manifest_path = ROOT / "audio_manifest_540.json"
    manifest = read(manifest_path)
    for rel in (
        "l1_v3_240/cases_l1_240.json",
        "l1_v3_240/scenarios_l1_240.json",
        "l23_v4_300/cases_300_v4.json",
        "l23_v4_300/scenarios_300_v4.json",
        "l23_v4_300/freeze_v4.json",
    ):
        if not (ROOT / rel).is_file():
            raise ValueError(f"Missing core Track B file: {rel}")

    l1_n = len(read(ROOT / "l1_v3_240/cases_l1_240.json"))
    v4_n = len(read(ROOT / "l23_v4_300/cases_300_v4.json"))
    if l1_n != 240 or v4_n != 300:
        raise ValueError(f"Unexpected Track B case counts: L1={l1_n} (expected 240), L2/L3 v4={v4_n} (expected 300)")

    if not check_audio:
        print(f"Verified Track B core JSONs ({l1_n + v4_n} cases: {l1_n} L1 v3.0 + {v4_n} L2/L3 v4.0; audio check skipped).")
        return

    missing = []
    mismatched = []
    for entry in manifest["files"]:
        path = ROOT / entry["rel_path"]
        if not path.is_file():
            missing.append(entry["rel_path"])
        elif hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            mismatched.append(entry["rel_path"])
    if missing:
        raise ValueError(
            f"Missing {len(missing)}/{len(manifest['files'])} Track B input WAVs "
            f"(first: {missing[0]}). Download them with: "
            "python3 fd_toolbench.py download-audio --track b --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0"
        )
    if mismatched:
        raise ValueError(f"SHA-256 mismatch on {len(mismatched)} Track B WAVs: {', '.join(mismatched[:5])}")
    print(f"Verified Track B (v4.0): 540 cases, {len(manifest['files'])} input WAVs (SHA-256 OK).")


def execute(python: str, script: Path, args: list[str], env: dict[str, str]):
    subprocess.run([python, "-B", "-u", str(script), *args], cwd=ROOT, env=env, check=True)


def capture(level: str, provider: str, args, env: dict[str, str]):
    flags = ["--cases", *args.cases] if args.cases else []
    if level == "l1":
        script = SUITES["l1"] / "run_l1_provider.py"
        command = ["run", "--provider", provider, "--workers", str(args.workers), *flags]
    else:
        script = ROOT / "v4_pipeline" / "run_l23_v4.py"
        command = [
            "run",
            "--provider",
            provider,
            "--root",
            str(SUITES["l23"]),
            "--workers",
            str(args.workers),
            *flags,
        ]
    execute(sys.executable, script, command, env)


def assess(level: str, provider: str, action: str, args, env: dict[str, str]):
    flags = ["--cases", *args.cases] if args.cases else []
    if level == "l1":
        script = SUITES["l1"] / "assess_l1_provider.py"
        command = [action, "--provider", provider, "--judge-workers", str(args.judge_workers), *flags]
    else:
        script = ROOT / "v4_pipeline" / "score_v4_daemon.py"
        command = [
            "--root",
            str(SUITES["l23"]),
            "--providers",
            provider,
            "--workers",
            str(args.judge_workers),
            "--once",
            *flags,
        ]
        if action == "prepare":
            command.append("--prepare-only")
        if args.no_phase2:
            command.append("--no-phase2")
    execute(sys.executable, script, command, env)


def check_artifacts(level: str, directory: Path, ids: list[str], action: str):
    if action == "run":
        paths = [directory / "live" / key / "receipt.json" for key in ids]
        missing = [
            key for key, path in zip(ids, paths)
            if not path.is_file() or read(path).get("state") != "CAPTURED"
        ]
    elif action == "prepare":
        missing = [key for key in ids if not (directory / "evidence" / key / "judge-input.json").is_file()]
    else:
        score_subdir = "judge_calls" if level == "l1" else "v4_score"
        missing = [key for key in ids if not (directory / score_subdir / key / "scored.json").is_file()]
    if missing:
        raise ValueError(
            f"{action} incomplete for {len(missing)}/{len(ids)} cases: "
            + ", ".join(missing[:8])
            + f". See {directory}."
        )


def require_config(level: str, provider: str, action: str, env: dict[str, str], ids: list[str]):
    if action in ("judge", "eval"):
        if not env.get("TRACKB_LLM_BASE_URL") or not env.get("TRACKB_LLM_API_KEY"):
            raise ValueError("Set TRACKB_LLM_BASE_URL and TRACKB_LLM_API_KEY in track_b/config/local.env.")
    if action not in ("run", "eval"):
        return

    auth_files = {
        "gptlive": ("TRACKB_GPTLIVE_AUTH_FILE", "gptlive.private.json"),
        "qwen": ("TRACKB_QWEN_AUTH_FILE", "qwen.private.json"),
        "seed": ("TRACKB_SEED_KEY_FILE", "seed.private.key"),
    }
    files = [auth_files[provider]] if provider in auth_files else []
    if level == "l23" and ids:
        # Both USR_* (ListenerV20 floor-yielding) and AST_* (P4-v2 explanation gate) use listener.private.json.
        files.append(("TRACKB_LISTENER_AUTH_FILE", "listener.private.json"))
    for name, default in files:
        if name == "TRACKB_LISTENER_AUTH_FILE" and env.get("DEEPSEEK_API_KEY", "").strip() and not env.get(name):
            default_path = ROOT / "config" / default
            if not default_path.is_file():
                continue
        raw = env.get(name)
        if raw:
            path = Path(raw)
            if not path.is_absolute() and not path.is_file() and (ROOT / path).is_file():
                path = ROOT / path
        else:
            path = ROOT / "config" / default
        if not path.is_file():
            raise ValueError(f"Configure {name} or create {path} from the matching *.example* template.")
        if path.stat().st_mode & 0o077:
            raise ValueError(f"Set mode 600 on {path} (chmod 600 {path}).")
        env[name] = str(path.resolve())


def build_report(
    provider: str,
    *,
    l1_dir: Path | None = None,
    l23_dir: Path | None = None,
    agent_name: str | None = None,
) -> dict:
    """Aggregate L1 (240) + L2/L3 v4.0 (300) scored.json files into a leaderboard-ready Track B report."""
    l1_cases = read(SUITES["l1"] / "cases_l1_240.json")
    l23_cases = read(SUITES["l23"] / "cases_300_v4.json")
    l1_root = Path(l1_dir) if l1_dir else plan_dir("l1", provider)
    l23_root = Path(l23_dir) if l23_dir else plan_dir("l23", provider)

    l1_passed = 0
    l1_scored = 0
    l1_by_metric = {m: {"passed": 0, "scored": 0, "total": 0} for m in L1_METRICS}
    l1_fail_buckets: dict[str, int] = {}
    for c in l1_cases:
        cid = c["id"]
        metric = c.get("primary_metric", "")
        if metric in l1_by_metric:
            l1_by_metric[metric]["total"] += 1
        sp = l1_root / "judge_calls" / cid / "scored.json"
        if not sp.is_file():
            continue
        sc = read(sp)
        l1_scored += 1
        if metric in l1_by_metric:
            l1_by_metric[metric]["scored"] += 1
        ok = bool(sc.get("joint_pass"))
        if ok:
            l1_passed += 1
            if metric in l1_by_metric:
                l1_by_metric[metric]["passed"] += 1
        else:
            fb = str(sc.get("fail_bucket") or "UNKNOWN")
            l1_fail_buckets[fb] = l1_fail_buckets.get(fb, 0) + 1

    l23_passed = 0
    l23_scored = 0
    l23_by_mode = {m: {"passed": 0, "scored": 0, "total": tot, "label": lbl, "key": key} for m, key, lbl, tot in L23_MODE_KEYS}
    l23_fail_cats: dict[str, int] = {}
    l23_p2_trig = 0
    l23_p2_flip = 0
    by_seed_usr: dict[str, dict[str, bool]] = {}
    by_seed_ast: dict[str, dict[str, bool]] = {}
    by_seed_drop: dict[str, list[bool]] = {}
    stated = {"passed": 0, "scored": 0, "total": 0}
    cond = {"passed": 0, "scored": 0, "total": 0}

    for c in l23_cases:
        cid = c["id"]
        mode = c.get("case_mode", "")
        ax = ((c.get("difficulty_tag") or {}).get("axes") or {}).get("A_decision_implicitness")
        bucket = cond if ax == 1 else stated
        bucket["total"] += 1

        sp = l23_root / "v4_score" / cid / "scored.json"
        if not sp.is_file():
            continue
        sc = read(sp)
        l23_scored += 1
        bucket["scored"] += 1
        if mode in l23_by_mode:
            l23_by_mode[mode]["scored"] += 1
        ok = bool(sc.get("verified_pass", sc.get("joint_pass")))
        if sc.get("phase2_triggered"):
            l23_p2_trig += 1
        if sc.get("phase2_flipped"):
            l23_p2_flip += 1
        if ok:
            l23_passed += 1
            bucket["passed"] += 1
            if mode in l23_by_mode:
                l23_by_mode[mode]["passed"] += 1
        else:
            fc = str(sc.get("failure_category") or "unknown")
            l23_fail_cats[fc] = l23_fail_cats.get(fc, 0) + 1

        seed_id = c.get("seed_id") or c.get("pair_id")
        if seed_id:
            if mode in ("USR_INTERRUPT", "USR_WAIT"):
                by_seed_usr.setdefault(seed_id, {})[mode] = ok
            elif mode == "AST_DISCARD_PARTIAL":
                by_seed_drop.setdefault(seed_id, []).append(ok)
            elif mode in ("AST_WAIT", "AST_CONTINUE", "AST_DISCARD_FULL"):
                by_seed_ast.setdefault(seed_id, {})[mode] = ok

    pct = lambda n, d: round(100.0 * n / d, 1) if d else None
    lb_entry: dict[str, object] = {
        "agent": agent_name or provider,
        "overall": pct(l1_passed + l23_passed, 540),
        "D5_L1": pct(l1_passed, 240) if l1_scored > 0 else None,
    }
    for mode, key, _, tot in L23_MODE_KEYS:
        m = l23_by_mode[mode]
        lb_entry[key] = pct(m["passed"], tot) if m["scored"] > 0 else None

    usr_pairs_solved = sum(1 for v in by_seed_usr.values() if len(v) == 2 and all(v.values()))
    ast_pairs_solved = sum(
        1 for v in by_seed_ast.values() if "AST_WAIT" in v and len(v) >= 2 and all(v.values())
    )
    drop_pairs_solved = sum(1 for v in by_seed_drop.values() if len(v) == 2 and all(v))

    return {
        "benchmark": "FD-ToolBench",
        "track": "Track B (Asynchronous Result Delivery, L1 v3.0 + L2/L3 v4.0)",
        "provider": provider,
        "agent": agent_name or provider,
        "denominators": {"all": 540, "l1": 240, "l23": 300},
        "overall": {
            "passed": l1_passed + l23_passed,
            "scored": l1_scored + l23_scored,
            "total": 540,
            "accuracy_all_540_pct": lb_entry["overall"],
        },
        "leaderboard_entry": lb_entry,
        "l1_single_stream": {
            "passed": l1_passed,
            "scored": l1_scored,
            "total": 240,
            "accuracy_pct": lb_entry["D5_L1"],
            "by_metric": {
                k: {**v, "accuracy_pct": pct(v["passed"], v["total"]) if v["scored"] else None}
                for k, v in l1_by_metric.items()
            },
            "failure_buckets": dict(sorted(l1_fail_buckets.items(), key=lambda x: -x[1])),
        },
        "l23_dual_stream": {
            "passed": l23_passed,
            "scored": l23_scored,
            "total": 300,
            "accuracy_all_300_pct": pct(l23_passed, 300) if l23_scored else None,
            "accuracy_on_run_pct": pct(l23_passed, l23_scored) if l23_scored else None,
            "by_mode": {
                m: {
                    "label": v["label"],
                    "passed": v["passed"],
                    "scored": v["scored"],
                    "total": v["total"],
                    "accuracy_pct": pct(v["passed"], v["total"]) if v["scored"] else None,
                }
                for m, v in l23_by_mode.items()
            },
            "timing_type": {
                "stated_168": {**stated, "accuracy_pct": pct(stated["passed"], stated["total"]) if stated["scored"] else None},
                "conditional_132": {**cond, "accuracy_pct": pct(cond["passed"], cond["total"]) if cond["scored"] else None},
            },
            "matched_pairs": {
                "usr_pairs_solved": usr_pairs_solved,
                "usr_pairs_total": 48,
                "ast_pairs_solved": ast_pairs_solved,
                "ast_pairs_total": 60,
                "drop_bidirectional_pairs_solved": drop_pairs_solved,
                "drop_bidirectional_pairs_total": 12,
            },
            "phase2": {"triggered": l23_p2_trig, "flipped": l23_p2_flip},
            "failure_categories": dict(sorted(l23_fail_cats.items(), key=lambda x: -x[1])),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "list", "run", "prepare", "judge", "eval", "report"))
    parser.add_argument("--level", choices=tuple(SUITES))
    parser.add_argument("--provider", help="Built-in provider (gptlive, seed, qwen), or custom provider name for `report`")
    parser.add_argument("--cases", nargs="+", metavar="CASE_ID")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent capture sessions")
    parser.add_argument("--judge-workers", type=int, default=4)
    parser.add_argument("--skip-audio", action="store_true", help="Skip WAV verification during verify")
    parser.add_argument("--no-phase2", action="store_true", help="Skip Phase 2 blind audio verification (l23 v4.0)")
    parser.add_argument("--l1-dir", type=Path, help="Optional custom L1 provider directory for `report`")
    parser.add_argument("--l23-dir", type=Path, help="Optional custom L2/L3 v4.0 provider directory for `report`")
    parser.add_argument("--agent-name", help="Display name in leaderboard_entry for `report`")
    parser.add_argument("--out", type=Path, help="Write JSON report to this path (`report` action)")
    args = parser.parse_args()

    if args.action == "verify":
        verify(check_audio=not args.skip_audio)
        return
    if args.action == "report":
        if not args.provider and not (args.l1_dir or args.l23_dir):
            parser.error("Specify --provider (or --l1-dir / --l23-dir) for action=report.")
        prov_name = args.provider or (args.agent_name or "custom")
        rep = build_report(prov_name, l1_dir=args.l1_dir, l23_dir=args.l23_dir, agent_name=args.agent_name)
        lb = rep["leaderboard_entry"]
        fmt = lambda v: "--" if v is None else f"{v:5.1f}%"
        print(f"\n=== Track B v4.0 Report: {rep['agent']} ({rep['overall']['scored']}/540 scored) ===")
        print(
            f"  All(540): {fmt(lb['overall'])} | L1(240): {fmt(lb['D5_L1'])} | "
            f"CutIn: {fmt(lb['D6_cut_in'])} | Wait: {fmt(lb['D6_wait'])} | Finish: {fmt(lb['D6_finish'])} | "
            f"Resume: {fmt(lb['D7_resume'])} | Switch: {fmt(lb['D7_switch'])} | Drop: {fmt(lb['D7_drop'])}"
        )
        pairs = rep["l23_dual_stream"]["matched_pairs"]
        print(
            f"  Matched pairs: USR {pairs['usr_pairs_solved']}/{pairs['usr_pairs_total']} | "
            f"AST {pairs['ast_pairs_solved']}/{pairs['ast_pairs_total']} | "
            f"Drop bidir {pairs['drop_bidirectional_pairs_solved']}/{pairs['drop_bidirectional_pairs_total']}"
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"  Wrote Track B report -> {args.out}")
        return
    if not args.level or not args.provider:
        parser.error("Specify --level and --provider.")
    if args.provider not in PROVIDERS:
        parser.error(f"Built-in --provider for {args.action} must be one of: {', '.join(PROVIDERS)}")
    if args.workers < 1 or args.judge_workers < 1:
        parser.error("Worker counts must be positive.")

    available = available_case_ids(args.level, args.provider)
    available_set = set(available)
    ids = args.cases or available
    unknown = set(ids) - available_set
    if unknown:
        parser.error("Outside the published provider scope: " + ", ".join(sorted(unknown)))
    if args.action == "list":
        print("\n".join(ids))
        return

    directory = plan_dir(args.level, args.provider)
    env = dict(os.environ)
    env.setdefault("TRACKB_ASR_DEVICE", "cuda")
    require_config(args.level, args.provider, args.action, env, ids)
    lock = ROOT / ".runtime" / f"{args.provider}.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if args.action in ("run", "eval"):
            capture(args.level, args.provider, args, env)
            check_artifacts(args.level, directory, ids, "run")
        if args.action in ("prepare", "eval"):
            check_artifacts(args.level, directory, ids, "run")
            assess(args.level, args.provider, "prepare", args, env)
            check_artifacts(args.level, directory, ids, "prepare")
        if args.action in ("judge", "eval"):
            check_artifacts(args.level, directory, ids, "prepare")
            assess(args.level, args.provider, "judge", args, env)
            check_artifacts(args.level, directory, ids, "judge")
    print(f"{args.action} complete for {len(ids)} cases in {directory.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
