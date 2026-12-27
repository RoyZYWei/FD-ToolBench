#!/usr/bin/env python3
"""Unified CLI for FD-ToolBench Coupled End-to-End Suite (E2E-50, `e2e_ab50_v4.2`, Paper Table 17).

Examples:
    python3 fd_toolbench.py e2e50 verify --skip-audio
    python3 fd_toolbench.py e2e50 list --block dual
    python3 fd_toolbench.py e2e50 eval --provider gptlive --cases E2E50-01 E2E50-17 E2E50-47 --batch-dir coupled_e2e_50/runs/gptlive_smoke
    python3 fd_toolbench.py e2e50 report --batch-dir coupled_e2e_50/runs/gptlive_smoke --out results/gptlive_e2e50.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

E2E_ROOT = Path(__file__).resolve().parent
REPO_ROOT = E2E_ROOT.parent
TRACK_B = REPO_ROOT / "track_b"

if str(E2E_ROOT) not in sys.path:
    sys.path.insert(0, str(E2E_ROOT))

import e2e_suite

PROVIDERS = ("gptlive", "qwen", "seed")
BLOCK_CASES = {
    "all": e2e_suite.ALL_50_CASES,
    "single": e2e_suite.L1_16_CASES,
    "dual": e2e_suite.ASYNC_30_CASES,
    "cancel": e2e_suite.B8_4_CASES,
}


def verify(check_audio: bool = True) -> None:
    """Verify 50-scenario suite JSON, run 50/50 offline Track A gold replay, and optionally check all 184 WAVs."""
    if not e2e_suite.SUITE.is_file() or not e2e_suite.MANIFEST.is_file():
        raise ValueError("Missing coupled_e2e_50/e2e_suite_50_v42.json or audio_manifest_e2e50.json.")

    gold = e2e_suite.validate_all_gold()
    if not gold["ok"]:
        raise ValueError(f"Coupled E2E-50 Track A gold replay failed: {gold['failures'][:3]}")

    manifest = json.loads(e2e_suite.MANIFEST.read_text(encoding="utf-8"))
    files = manifest["files"]
    if not check_audio:
        print(
            f"Verified Coupled E2E-50 (e2e_ab50_v4.2): 50/50 Track A gold replay OK, "
            f"manifest lists {len(files)} WAVs (audio check skipped)."
        )
        return

    missing, mismatched = [], []
    for entry in files:
        p = E2E_ROOT / entry["rel_path"]
        if not p.is_file():
            missing.append(entry["rel_path"])
        elif hashlib.sha256(p.read_bytes()).hexdigest() != entry["sha256"]:
            mismatched.append(entry["rel_path"])
    if missing:
        raise ValueError(
            f"Missing {len(missing)}/{len(files)} Coupled E2E-50 input WAVs (first: {missing[0]}). "
            "Download them with: "
            "python3 fd_toolbench.py download-audio --track e2e50 --source github --repo <OWNER>/FD-ToolBench --tag v1.0.0"
        )
    if mismatched:
        raise ValueError(f"SHA-256 mismatch on {len(mismatched)} Coupled E2E-50 WAVs: {', '.join(mismatched[:5])}")
    print(f"Verified Coupled E2E-50 (e2e_ab50_v4.2): 50/50 gold replay OK, {len(files)} input WAVs (SHA-256 OK).")


def _require_config(action: str, provider: str | None, cids: list[str], env: dict[str, str]) -> None:
    if action in ("judge", "eval"):
        if not env.get("TRACKB_LLM_BASE_URL") or not env.get("TRACKB_LLM_API_KEY"):
            raise ValueError("Set TRACKB_LLM_BASE_URL and TRACKB_LLM_API_KEY in track_b/config/local.env.")
    if action not in ("run", "eval", "_capture-one"):
        return

    auth_files = {
        "gptlive": ("TRACKB_GPTLIVE_AUTH_FILE", "gptlive.private.json"),
        "qwen": ("TRACKB_QWEN_AUTH_FILE", "qwen.private.json"),
        "seed": ("TRACKB_SEED_KEY_FILE", "seed.private.key"),
    }
    needed = [auth_files[provider]] if provider in auth_files else []
    if any(cid in e2e_suite.ASYNC_30_CASES for cid in cids):
        needed.append(("TRACKB_LISTENER_AUTH_FILE", "listener.private.json"))

    for env_key, default_name in needed:
        if env_key == "TRACKB_LISTENER_AUTH_FILE" and env.get("DEEPSEEK_API_KEY", "").strip() and not env.get(env_key):
            if not (TRACK_B / "config" / default_name).is_file():
                continue
        raw = env.get(env_key, "").strip()
        if raw:
            path = Path(raw)
            if not path.is_absolute() and not path.is_file() and (TRACK_B / path).is_file():
                path = TRACK_B / path
        else:
            path = TRACK_B / "config" / default_name
        if not path.is_file():
            raise ValueError(f"Configure {env_key} or create {path} from the matching *.example* template.")
        if path.stat().st_mode & 0o077:
            raise ValueError(f"Set mode 600 on {path} (chmod 600 {path}).")
        env[env_key] = str(path.resolve())


def _default_batch_dir(provider: str) -> Path:
    return E2E_ROOT / "runs" / f"{provider}_e2e50"


def _run_capture_batch(
    provider: str,
    cids: list[str],
    batch_dir: Path,
    *,
    workers: int,
    force: bool,
    gpu: str | None,
    env: dict[str, str],
) -> None:
    by_id = e2e_suite.load_suite_by_id()
    batch_dir.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        import e2e_capture

        for cid in cids:
            r = e2e_capture.capture_one_case(provider, by_id[cid], batch_dir, gpu=gpu, force=force)
            print(f"[E2E50 Capture]  {cid} -> {r['status']}", flush=True)
            if r["status"] not in ("CAPTURED", "SKIP_CAPTURED"):
                raise RuntimeError(f"Capture failed for {cid}: {r}")
        return

    # Run each concurrent capture in an isolated child process so Track A mock globals & async loops never contend.
    def _spawn(cid: str) -> tuple[str, int]:
        cmd = [
            sys.executable,
            "-B",
            "-u",
            str(Path(__file__).resolve()),
            "_capture-one",
            "--provider",
            provider,
            "--batch-dir",
            str(batch_dir),
            "--cases",
            cid,
        ]
        if force:
            cmd.append("--force")
        if gpu is not None:
            cmd.extend(["--gpu", str(gpu)])
        return cid, subprocess.call(cmd, cwd=str(REPO_ROOT), env=env)

    failed = []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for cid, rc in ex.map(_spawn, cids):
            if rc != 0:
                failed.append(cid)
    if failed:
        raise RuntimeError(f"Capture failed for {len(failed)}/{len(cids)} cases: {', '.join(failed)}")


def _print_summary(rep: dict) -> None:
    lb = rep["leaderboard_entry"]
    o = rep["overall"]
    fmt = lambda v: "--" if v is None else f"{v:5.1f}%"
    print(f"\n=== Coupled E2E-50 Report: {rep['agent']} ({o['n']} cases evaluated) ===")
    print(
        f"  Live Call: {fmt(lb['live_call'])} | Delivery: {fmt(lb['delivery'])} | "
        f"Truth: {fmt(lb['truth'])} | Joint: {fmt(lb['joint'])}"
    )
    print(
        f"  Single(16): {fmt(lb['single_stream'])} | Dual(30): {fmt(lb['dual_stream'])} | "
        f"Cancel(4): {fmt(lb['cancel'])} | Twin Pairs: {lb['twin_pairs']}"
    )
    print(f"  Waterfall: {rep['waterfall']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action",
        choices=("verify", "list", "run", "prepare", "judge", "eval", "report", "_capture-one"),
    )
    ap.add_argument("--provider", choices=PROVIDERS, help="Built-in reference provider (gptlive, qwen, seed)")
    ap.add_argument("--batch-dir", type=Path, help="Output directory for captured runs & scores (default: coupled_e2e_50/runs/<provider>_e2e50)")
    ap.add_argument("--block", choices=("all", "single", "dual", "cancel"), default="all", help="Filter cases by block when --cases is omitted")
    ap.add_argument("--cases", nargs="+", metavar="CASE_ID", help="Explicit case IDs (e.g. E2E50-01 E2E50-17 E2E50-47 or 1 17 47)")
    ap.add_argument("--workers", type=int, default=1, help="Concurrent capture sessions (default: 1)")
    ap.add_argument("--judge-workers", type=int, default=4, help="Concurrent LLM judge workers (default: 4)")
    ap.add_argument("--gpu", default=None, help="Optional CUDA GPU index for local Whisper prefix worker")
    ap.add_argument("--skip-audio", action="store_true", help="Skip WAV verification during verify")
    ap.add_argument("--no-phase2", action="store_true", help="Skip Phase 2 blind audio verification during judge/eval")
    ap.add_argument("--force", action="store_true", help="Force re-capture / re-prepare / re-judge")
    ap.add_argument("--out-subdir", default="trackb_v41", help="Per-batch Stage 2 score subdir (default: trackb_v41)")
    ap.add_argument("--agent-name", help="Display name in leaderboard_entry for judge/report")
    ap.add_argument("--out", type=Path, help="Write Table 17 JSON report to this path")
    ap.add_argument("--verbose", action="store_true", help="Verbose listing for action=list")
    args = ap.parse_args()

    if args.action == "verify":
        verify(check_audio=not args.skip_audio)
        return

    by_id = e2e_suite.load_suite_by_id()
    cids = e2e_suite.normalize_case_ids(args.cases, default_ids=BLOCK_CASES[args.block])
    unknown = [c for c in cids if c not in by_id]
    if unknown:
        ap.error("Unknown Coupled E2E-50 case IDs: " + ", ".join(unknown))

    if args.action == "list":
        for cid in cids:
            sc = by_id[cid]
            if args.verbose:
                print(f"{cid}  {sc['trackB_contract']['mode']:20s}  {sc['environment']:16s}  {sc['title']}")
            else:
                print(cid)
        return

    if args.action in ("run", "eval", "_capture-one") and not args.provider:
        ap.error(f"--provider is required for action={args.action}")
    batch_dir = args.batch_dir.resolve() if args.batch_dir else (_default_batch_dir(args.provider) if args.provider else None)
    if batch_dir is None:
        ap.error(f"--batch-dir (or --provider) is required for action={args.action}")

    env = dict(os.environ)
    env.setdefault("TRACKB_ASR_DEVICE", "cuda")
    _require_config(args.action, args.provider, cids, env)
    os.environ.update(env)

    selected = [by_id[cid] for cid in cids]

    if args.action == "_capture-one":
        import e2e_capture

        r = e2e_capture.capture_one_case(args.provider, selected[0], batch_dir, gpu=args.gpu, force=args.force)
        print(f"[E2E50 Capture]  {selected[0]['id']} -> {r['status']}", flush=True)
        if r["status"] not in ("CAPTURED", "SKIP_CAPTURED"):
            sys.exit(1)
        return

    if args.action in ("judge", "eval") and not args.no_phase2:
        if str(TRACK_B / "v4_pipeline") not in sys.path:
            sys.path.insert(0, str(TRACK_B / "v4_pipeline"))
        from phase2_audio_verify import require_ffmpeg_for_phase2

        require_ffmpeg_for_phase2()

    if args.action in ("run", "eval"):
        _run_capture_batch(
            args.provider, cids, batch_dir, workers=args.workers, force=args.force, gpu=args.gpu, env=env
        )

    if args.action in ("prepare", "eval"):
        import e2e_joint_scorer

        for sc in selected:
            r = e2e_joint_scorer.prepare_one_case(batch_dir, sc, force=args.force)
            print(f"[E2E50 Prepare]  {sc['id']} -> {r['status']} asr={r.get('asr_ready')}", flush=True)
            if r["status"] not in ("ok", "reused"):
                raise RuntimeError(f"Prepare failed for {sc['id']}: {r}")

    if args.action in ("judge", "eval"):
        import e2e_joint_scorer

        rep = e2e_joint_scorer.judge_batch(
            batch_dir,
            selected,
            workers=args.judge_workers,
            force=args.force,
            run_phase2=not args.no_phase2,
            out_subdir=args.out_subdir,
            agent_name=args.agent_name,
        )
        _print_summary(rep)
        if args.out:
            e2e_joint_scorer.write_json(args.out.resolve(), rep)
            print(f"  Wrote Coupled E2E-50 report -> {args.out}")
        return

    if args.action == "report":
        import e2e_joint_scorer

        # When --cases is omitted on report, score any cases that actually exist in batch_dir if partial, else all 50
        report_cases = selected
        if not args.cases and args.block == "all":
            present = [
                sc for sc in selected
                if (batch_dir / sc["id"] / "recording" / "trace.json").is_file()
                or (batch_dir / "tracka_v41" / f"{sc['id']}.json").is_file()
            ]
            if present:
                report_cases = present
        rep = e2e_joint_scorer.aggregate_joint_report(
            batch_dir, report_cases, agent_name=args.agent_name, out_subdir=args.out_subdir
        )
        _print_summary(rep)
        if args.out:
            e2e_joint_scorer.write_json(args.out.resolve(), rep)
            print(f"  Wrote Coupled E2E-50 report -> {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
