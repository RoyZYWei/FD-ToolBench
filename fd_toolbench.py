#!/usr/bin/env python3
"""Unified CLI for FD-ToolBench (Track A: 880 live tool calling + Track B: 540 async result delivery).

Examples:
    python3 fd_toolbench.py demo
    python3 fd_toolbench.py verify --demo-only
    python3 fd_toolbench.py download-audio --track all --source hf --hf-repo <org>/FD-ToolBench
    python3 fd_toolbench.py score-a path/to/traces.jsonl --require-all --out report.json
    python3 fd_toolbench.py track-b list --level l1 --provider gptlive
    python3 fd_toolbench.py leaderboard
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "track_a" / "scorer"))


def cmd_demo() -> int:
    """Zero-API-key smoke test: verifies demo WAVs, 880-item Track A gold replay, and Track B schema integrity."""
    import score as track_a_score

    print("=== FD-ToolBench Offline Smoke Test (No API Keys Required) ===")

    # 1. Verify 12 bundled starter demo clips
    demo_manifest = json.loads((REPO_ROOT / "demo_audio" / "demo_manifest.json").read_text(encoding="utf-8"))
    ta_demo_rep = track_a_score.verify_track_a(check_audio=True, demo_only=True)
    assert ta_demo_rep["ok"], f"Track A demo verification failed: {ta_demo_rep}"
    print(f"[1/5] Track A starter demo audio: OK ({ta_demo_rep['items']} clips, {ta_demo_rep['audio_total_mb']} MB, SHA-256 verified)")

    tb_ok = 0
    for entry in demo_manifest["track_b"]:
        wav = REPO_ROOT / "demo_audio" / entry["rel_path"]
        assert wav.is_file(), f"Missing demo WAV: {wav}"
        assert hashlib.sha256(wav.read_bytes()).hexdigest() == entry["sha256"], f"SHA mismatch: {wav}"
        tb_ok += 1
    print(f"[2/5] Track B starter demo audio: OK ({tb_ok} clips across L1/L2-L3 EN & zh-CN, SHA-256 verified)")

    # 2. Verify all 880 Track A mock environments + deterministic Rule v2.9.2 gold replay
    gold_rep = track_a_score.verify_gold_replay()
    assert gold_rep["ok"], f"Track A gold replay failed: {gold_rep['failures'][:3]}"
    print(f"[3/5] Track A deterministic scorer (Rule v2.9.2) & 132 mock tools: OK ({gold_rep['passed']}/{gold_rep['total']} gold replay passed)")

    # 3. Verify Track B core JSONs (L1 v3 240 + L2/L3 v4 300) & Python module imports
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "track_b" / "trackb_eval.py"), "verify", "--skip-audio"],
        check=True,
    )
    print("[4/5] Track B suite JSONs (240 L1 v3 + 300 L2/L3 v4.0) & CLI: OK")

    # 4. Verify Coupled E2E-50 v4.2 suite JSON
    e2e_path = REPO_ROOT / "coupled_e2e_50" / "e2e_suite_50_v42.json"
    e2e_data = json.loads(e2e_path.read_text(encoding="utf-8"))
    assert len(e2e_data.get("scenarios", [])) == 50, f"Unexpected E2E-50 scenario count: {len(e2e_data.get('scenarios', []))}"
    print(f"[5/5] Coupled E2E-50 suite ({e2e_data.get('version', 'e2e_ab50_v4.2')}): OK (50 scenarios)")

    sample_traces = REPO_ROOT / "track_a" / "baselines" / "sample_traces_demo.jsonl"
    if sample_traces.is_file():
        res = track_a_score.score_jsonl(sample_traces, require_all=False)
        print(f"      Demo trace scoring check ({sample_traces.name}): {res['passed']}/{res['scored']} ({res['pass_rate_pct']}%)")

    print("\nAll offline checks PASSED! Next steps:")
    print("  1. Try the Track A quickstart template:  python3 examples/track_a_quickstart.py --mock-gold")
    print("  2. Try the Track B positive mock demo:   python3 examples/track_b_custom_port.py --mock-demo")
    print("  3. Download full audio (1,938 WAVs):     python3 fd_toolbench.py download-audio --track all --help")
    return 0


def cmd_verify(track: str, demo_only: bool, skip_audio: bool) -> int:
    import score as track_a_score

    ok = True
    if track in ("a", "all"):
        rep = track_a_score.verify_track_a(check_audio=not skip_audio, demo_only=demo_only)
        print("[Track A]", json.dumps(rep, ensure_ascii=False))
        ok = ok and rep["ok"]

    if track in ("b", "all"):
        if demo_only:
            dm = json.loads((REPO_ROOT / "demo_audio" / "demo_manifest.json").read_text(encoding="utf-8"))
            for e in dm["track_b"]:
                p = REPO_ROOT / "demo_audio" / e["rel_path"]
                if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
                    print(f"[Track B] Demo WAV mismatch: {e['rel_path']}")
                    ok = False
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "track_b" / "trackb_eval.py"), "verify", "--skip-audio"],
                check=True,
            )
            print(f"[Track B] Demo audio OK ({len(dm['track_b'])} clips).")
        else:
            cmd = [sys.executable, str(REPO_ROOT / "track_b" / "trackb_eval.py"), "verify"]
            if skip_audio:
                cmd.append("--skip-audio")
            r = subprocess.run(cmd)
            ok = ok and (r.returncode == 0)

    if track in ("e2e50", "all"):
        e2e_root = REPO_ROOT / "coupled_e2e_50"
        suite_path = e2e_root / "e2e_suite_50_v42.json"
        man_path = e2e_root / "audio_manifest_e2e50.json"
        if not suite_path.is_file() or not man_path.is_file():
            print("[E2E-50] Missing coupled_e2e_50 suite or manifest JSON.")
            ok = False
        else:
            suite_obj = json.loads(suite_path.read_text(encoding="utf-8"))
            man_obj = json.loads(man_path.read_text(encoding="utf-8"))
            n_scen = len(suite_obj.get("scenarios", []))
            if n_scen != 50:
                print(f"[E2E-50] Expected 50 scenarios, got {n_scen}")
                ok = False
            elif demo_only or skip_audio:
                print(f"[E2E-50] Suite JSON OK ({n_scen} scenarios, manifest lists {len(man_obj['files'])} WAVs; audio check skipped).")
            else:
                missing, mismatched = [], []
                for e in man_obj["files"]:
                    p = e2e_root / e["rel_path"]
                    if not p.is_file():
                        missing.append(e["rel_path"])
                    elif hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
                        mismatched.append(e["rel_path"])
                if missing or mismatched:
                    print(f"[E2E-50] Audio check failed: missing={len(missing)}, mismatched={len(mismatched)}")
                    ok = False
                else:
                    print(f"[E2E-50] Verified 50 scenarios, {len(man_obj['files'])} input WAVs (SHA-256 OK).")
    return 0 if ok else 1


def cmd_leaderboard() -> int:
    lb = json.loads((REPO_ROOT / "track_a" / "baselines" / "public_leaderboard.json").read_text(encoding="utf-8"))
    rel_ver = lb.get("release_version", "final")
    print(f"\n=== FD-ToolBench Public Leaderboard ({rel_ver} | 11 Evaluated Agents) ===\n")
    print("Track A — Live Tool Calling (880 scenarios, v3.2, Rule v2.9.2 + 0.5s pause gate)")
    print(f"  {'Agent':20s} {'Type':10s} {'All':>6s} {'D1 What':>8s} {'D2 Act?':>8s} {'D3 When':>8s} {'D4 Who':>8s}")
    print("  " + "-" * 72)
    for kind, key in (("Direct", "direct_agents"), ("Delegated", "delegated_agents")):
        for r in lb["track_a_live_tool_calling"][key]:
            print(f"  {r['agent']:20s} {kind:10s} {r['overall']:5.1f}% {r['D1']:7.1f}% {r['D2']:7.1f}% {r['D3']:7.1f}% {r['D4']:7.1f}%")

    print("\nTrack B — Asynchronous Result Delivery (540 scenarios = 240 L1 v3.0 + 300 Dual-stream v4.0)")
    print(f"  {'Agent':20s} {'Type':10s} {'All':>6s} {'L1(240)':>8s} {'CutIn':>7s} {'Wait':>7s} {'Finish':>7s} {'Resume':>7s} {'Switch':>7s} {'Drop':>7s}")
    print("  " + "-" * 92)
    fmt = lambda v: "--" if v is None else f"{v:5.1f}%"
    for kind, key in (("Direct", "direct_agents"), ("Delegated", "delegated_agents")):
        for r in lb["track_b_async_result_delivery"][key]:
            drop_val = r.get("D7_drop", r.get("D7_revise"))
            print(
                f"  {r['agent']:20s} {kind:10s} {fmt(r.get('overall')):>6s} {fmt(r['D5_L1']):>8s} {fmt(r['D6_cut_in']):>7s} "
                f"{fmt(r['D6_wait']):>7s} {fmt(r['D6_finish']):>7s} {fmt(r['D7_resume']):>7s} "
                f"{fmt(r['D7_switch']):>7s} {fmt(drop_val):>7s}"
            )

    if "coupled_e2e_50" in lb:
        print("\nCoupled End-to-End (50 scenarios, e2e_ab50_v4.2)")
        print(f"  {'Agent':20s} {'Type':10s} {'Call':>6s} {'Deliv':>7s} {'Truth':>7s} {'Joint':>7s} {'Single':>7s} {'Dual':>7s} {'Cancel':>7s} {'Pairs':>6s}")
        print("  " + "-" * 90)
        for kind, key in (("Direct", "direct_agents"), ("Delegated", "delegated_agents")):
            for r in lb["coupled_e2e_50"][key]:
                print(
                    f"  {r['agent']:20s} {kind:10s} {r['live_call']:5.1f}% {r['delivery']:6.1f}% {r['truth']:6.1f}% "
                    f"{r['joint']:6.1f}% {r['single_stream']:6.1f}% {r['dual_stream']:6.1f}% {r['cancel']:6.1f}% {r['twin_pairs']:>6s}"
                )
    print()
    return 0


def main() -> None:
    # Forward pass-through subcommands directly so flags like --track or --help work naturally
    if len(sys.argv) >= 2 and sys.argv[1] == "download-audio":
        cmd = [sys.executable, str(REPO_ROOT / "scripts" / "download_audio.py"), *sys.argv[2:]]
        sys.exit(subprocess.call(cmd))
    if len(sys.argv) >= 2 and sys.argv[1] == "track-b":
        cmd = [sys.executable, str(REPO_ROOT / "track_b" / "trackb_eval.py"), *sys.argv[2:]]
        sys.exit(subprocess.call(cmd))
    if len(sys.argv) >= 2 and sys.argv[1] == "judge-a":
        cmd = [sys.executable, "-m", "llm_judge.cli", *sys.argv[2:]]
        sys.exit(subprocess.call(cmd, cwd=str(REPO_ROOT / "track_a" / "scorer")))

    ap = argparse.ArgumentParser(
        prog="fd_toolbench.py",
        description="FD-ToolBench unified CLI (Track A live tool calling + Track B async result delivery)",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run zero-API-key offline smoke test on bundled demo audio + 880 gold replay")

    p_ver = sub.add_parser("verify", help="Verify datasets, mock tools, and audio SHA-256 checksums")
    p_ver.add_argument("--track", choices=("a", "b", "e2e50", "all"), default="all")
    p_ver.add_argument("--demo-only", action="store_true", help="Verify only bundled starter demo audio")
    p_ver.add_argument("--skip-audio", action="store_true", help="Verify JSON/code only, skip full WAV check")

    p_sa = sub.add_parser("score-a", help="Score a Track A trace JSONL file with Rule v2.9.2 + 0.5s gate (optional --llm-judge)")
    p_sa.add_argument("traces", type=Path, help="Path to model traces JSONL")
    p_sa.add_argument("--require-all", action="store_true", help="Require all 880 Track A scenarios")
    p_sa.add_argument("--llm-judge", action="store_true", help="Enable optional guarded LLM free-text slot judge (slot-v5)")
    p_sa.add_argument("--judge-config", type=Path, help="Optional judge_config.json path")
    p_sa.add_argument("--judge-model", help="Optional judge model override (e.g. gpt-4o)")
    p_sa.add_argument("--judge-votes", type=int, help="Optional majority-vote count for slot judge (default: 3)")
    p_sa.add_argument("--out", type=Path, help="Write full per-item JSON report to this path")

    sub.add_parser("judge-a", help="Forward commands to optional Track A llm_judge CLI (controls, slot-pairs, etc.)")
    sub.add_parser("download-audio", help="Download/extract & SHA-256 verify full release audio archives")
    sub.add_parser("track-b", help="Forward commands to track_b/trackb_eval.py")
    sub.add_parser("leaderboard", help="Display official public FD-ToolBench leaderboard")

    args = ap.parse_args()
    if args.command == "demo":
        sys.exit(cmd_demo())
    elif args.command == "verify":
        sys.exit(cmd_verify(args.track, args.demo_only, args.skip_audio))
    elif args.command == "score-a":
        cmd = [sys.executable, str(REPO_ROOT / "track_a" / "scorer" / "score.py"), str(args.traces)]
        if args.require_all:
            cmd.append("--require-all")
        if args.llm_judge:
            cmd.append("--llm-judge")
        if args.judge_config:
            cmd.extend(["--judge-config", str(args.judge_config)])
        if args.judge_model:
            cmd.extend(["--judge-model", args.judge_model])
        if args.judge_votes:
            cmd.extend(["--judge-votes", str(args.judge_votes)])
        if args.out:
            cmd.extend(["--out", str(args.out)])
        sys.exit(subprocess.call(cmd))
    elif args.command == "leaderboard":
        sys.exit(cmd_leaderboard())


if __name__ == "__main__":
    main()
