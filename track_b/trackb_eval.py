#!/usr/bin/env python3
"""Run and verify FD-ToolBench Track B (540 asynchronous result delivery scenarios)."""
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
SUITES = {"l1": ROOT / "l1_v3_240", "l23": ROOT / "l23_v3_300"}
PROVIDERS = ("gptlive", "seed", "qwen")


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_dir(level: str, provider: str) -> Path:
    suite = SUITES[level]
    if level == "l23" and provider == "gptlive":
        return suite
    return suite / "providers" / provider


def verify(check_audio: bool = True):
    """Verify Track B scenario files (240 L1 v3 + 300 L2/L3 v4.0) and optionally all input WAVs."""
    manifest_path = ROOT / "audio_manifest_540_v4.json"
    if not manifest_path.is_file():
        manifest_path = ROOT / "audio_manifest_540.json"
    manifest = read(manifest_path)
    # Verify core scenario files exist (official v4 dual-stream + L1 v3)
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
            f"(first: {missing[0]}). Download them with: python3 fd_toolbench.py download-audio --track b"
        )
    if mismatched:
        raise ValueError(f"SHA-256 mismatch on {len(mismatched)} Track B WAVs: {', '.join(mismatched[:5])}")
    print(f"Verified Track B (v4.0): 540 cases, {len(manifest['files'])} input WAVs (SHA-256 OK).")


def execute(python: str, script: Path, args: list[str], env: dict[str, str]):
    subprocess.run([python, "-B", "-u", str(script), *args], cwd=ROOT, env=env, check=True)


def capture(level: str, provider: str, args, env: dict[str, str]):
    suite = SUITES[level]
    flags = ["--cases", *args.cases] if args.cases else []
    if level == "l1":
        script = suite / "run_l1_provider.py"
        command = ["run", "--provider", provider]
    elif provider == "gptlive":
        script = suite / "live_300.py"
        command = ["run"]
    else:
        script = suite / "run_provider.py"
        command = ["all", "--provider", provider]
    execute(sys.executable, script, [*command, "--workers", str(args.workers), *flags], env)


def assess(level: str, provider: str, action: str, args, env: dict[str, str]):
    suite = SUITES[level]
    flags = ["--cases", *args.cases] if args.cases else []
    if level == "l1":
        script = suite / "assess_l1_provider.py"
        selectors = ["--provider", provider]
    elif provider == "gptlive":
        script = suite / "assess_300.py"
        selectors = []
    else:
        script = suite / "assess_provider.py"
        selectors = ["--provider", provider]
    execute(sys.executable, script, [action, *selectors, "--judge-workers", str(args.judge_workers), *flags], env)


def check_artifacts(directory: Path, ids: list[str], action: str):
    if action == "run":
        paths = [directory / "live" / key / "receipt.json" for key in ids]
        missing = [
            key for key, path in zip(ids, paths)
            if not path.is_file() or read(path).get("state") != "CAPTURED"
        ]
    elif action == "prepare":
        missing = [key for key in ids if not (directory / "evidence" / key / "judge-input.json").is_file()]
    else:
        missing = [key for key in ids if not (directory / "judge_calls" / key / "scored.json").is_file()]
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
    if level == "l23" and any("-usr-" in key for key in ids):
        files.append(("TRACKB_LISTENER_AUTH_FILE", "listener.private.json"))
    for name, default in files:
        path = Path(env.get(name, ROOT / "config" / default))
        if not path.is_file():
            raise ValueError(f"Configure {name} or create {path} from the matching *.example* template.")
        if path.stat().st_mode & 0o077:
            raise ValueError(f"Set mode 600 on {path} (chmod 600 {path}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "list", "run", "prepare", "judge", "eval"))
    parser.add_argument("--level", choices=tuple(SUITES))
    parser.add_argument("--provider", choices=PROVIDERS)
    parser.add_argument("--cases", nargs="+", metavar="CASE_ID")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent capture sessions")
    parser.add_argument("--judge-workers", type=int, default=4)
    parser.add_argument("--skip-audio", action="store_true", help="Skip WAV verification during verify")
    args = parser.parse_args()

    if args.action == "verify":
        verify(check_audio=not args.skip_audio)
        return
    if not args.level or not args.provider:
        parser.error("Specify --level and --provider.")
    if args.workers < 1 or args.judge_workers < 1:
        parser.error("Worker counts must be positive.")

    directory = plan_dir(args.level, args.provider)
    available = read(directory / "freeze.json")["cases"]
    ids = args.cases or list(available)
    unknown = set(ids) - available.keys()
    if unknown:
        parser.error("Outside the published provider scope: " + ", ".join(sorted(unknown)))
    if args.action == "list":
        print("\n".join(ids))
        return

    env = dict(os.environ)
    env.setdefault("TRACKB_ASR_DEVICE", "cuda")
    require_config(args.level, args.provider, args.action, env, ids)
    lock = ROOT / ".runtime" / f"{args.provider}.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if args.action in ("run", "eval"):
            capture(args.level, args.provider, args, env)
            check_artifacts(directory, ids, "run")
        if args.action in ("prepare", "eval"):
            check_artifacts(directory, ids, "run")
            assess(args.level, args.provider, "prepare", args, env)
            check_artifacts(directory, ids, "prepare")
        if args.action in ("judge", "eval"):
            check_artifacts(directory, ids, "prepare")
            assess(args.level, args.provider, "judge", args, env)
            check_artifacts(directory, ids, "judge")
    print(f"{args.action} complete for {len(ids)} cases in {directory.relative_to(ROOT)}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
