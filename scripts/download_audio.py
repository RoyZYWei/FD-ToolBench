#!/usr/bin/env python3
"""Download (or extract locally) and SHA-256 verify FD-ToolBench full audio archives.

Examples:
    # Download all audio (Track A 880 + Track B v4 874 + Coupled E2E-50 184 = 1,938 WAVs, ~962 MB) from GitHub Releases
    python3 scripts/download_audio.py --track all --source github --repo <org>/FD-ToolBench --tag v1.0.0

    # Download from Hugging Face Datasets mirror
    python3 scripts/download_audio.py --track all --source hf --hf-repo <org>/FD-ToolBench

    # Extract & verify from a local directory containing the release .tar.gz archives (offline / cluster)
    python3 scripts/download_audio.py --track all --local-dir /path/to/FD-ToolBench-release-assets
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent

ASSETS: Dict[str, Dict[str, str]] = {
    "a": {
        "filename": "fd_toolbench_track_a_audio_v32.tar.gz",
        "sha256": "bd83bf3ef95f87a12e2822c794f1fb045dacf177e9d6a7ed67c5eb1ed7bc3b2c",
        "size_hint": "496 MB (880 WAVs, 24 kHz mono PCM16, Track A v3.2)",
        "verify_track": "a",
    },
    "b-l1": {
        "filename": "fd_toolbench_track_b_l1_audio_v3.tar.gz",
        "sha256": "c9ba6dff3b58743a4b992ff39945bfce1398287fc1e7e2de7548980eab7d9c1a",
        "size_hint": "111 MB (340 WAVs, 16 kHz mono PCM16, Track B L1 v3.0)",
        "verify_track": "b",
    },
    "b-l23": {
        "filename": "fd_toolbench_track_b_l23_audio_v4.tar.gz",
        "sha256": "03f4a6fabd6ce1fcff5ef5127cdcff80f92e5b54b1c1c633b37d32df06373a62",
        "size_hint": "215 MB (534 WAVs, 16 kHz mono PCM16, Track B L2/L3 v4.0)",
        "verify_track": "b",
    },
    "e2e50": {
        "filename": "fd_toolbench_coupled_e2e_50_audio_v42.tar.gz",
        "sha256": "93aecb705e2976400fb81eecb9f9a9bd5a1bc9927d7a01bff85bee7fec265789",
        "size_hint": "140 MB (184 WAVs, Coupled E2E-50 v4.2)",
        "verify_track": "e2e50",
    },
}

TRACK_SETS: Dict[str, List[str]] = {
    "a": ["a"],
    "b": ["b-l1", "b-l23"],
    "b-l1": ["b-l1"],
    "b-l23": ["b-l23"],
    "e2e50": ["e2e50"],
    "all": ["a", "b-l1", "b-l23", "e2e50"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    print(f"  Downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "FD-ToolBench-Downloader/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        read_bytes = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            read_bytes += len(chunk)
            if total > 0:
                pct = 100.0 * read_bytes / total
                print(
                    f"\r    {read_bytes / (1024 * 1024):6.1f} / {total / (1024 * 1024):.1f} MB ({pct:5.1f}%)",
                    end="",
                    flush=True,
                )
        print()


def safe_extract_tar(archive: Path, dest_root: Path) -> int:
    """Safely extract tar.gz into repo root, rejecting any path traversal outside dest_root."""
    root_resolved = dest_root.resolve()
    count = 0
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            target = (root_resolved / m.name).resolve()
            if not str(target).startswith(str(root_resolved) + os.sep):
                raise ValueError(f"Unsafe archive entry rejected: {m.name}")
            if m.issym() or m.islnk():
                raise ValueError(f"Symlink entry rejected: {m.name}")
        tf.extractall(root_resolved)
        count = sum(1 for m in members if m.isfile())
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="Download/extract & SHA-256 verify FD-ToolBench full audio archives.")
    ap.add_argument("--track", choices=tuple(TRACK_SETS), default="all", help="Which audio set to install (default: all)")
    ap.add_argument("--source", choices=("github", "hf"), default="github", help="Remote host when --local-dir is not set")
    ap.add_argument("--repo", default=os.environ.get("FD_TOOLBENCH_REPO", ""), help="GitHub repo '<owner>/<repo>' (or set FD_TOOLBENCH_REPO)")
    ap.add_argument("--tag", default=os.environ.get("FD_TOOLBENCH_TAG", "v1.0.0"), help="GitHub Release tag (default: v1.0.0)")
    ap.add_argument("--hf-repo", default=os.environ.get("FD_TOOLBENCH_HF_REPO", ""), help="Hugging Face dataset repo '<org>/<dataset>'")
    ap.add_argument("--local-dir", type=Path, help="Extract archives from a local directory instead of downloading")
    ap.add_argument("--cache-dir", type=Path, help="Optional directory to keep downloaded .tar.gz archives")
    ap.add_argument("--skip-checksum", action="store_true", help="Skip archive SHA-256 check (not recommended)")
    ap.add_argument("--no-verify", action="store_true", help="Skip per-WAV SHA-256 verification after extraction")
    args = ap.parse_args()

    keys = TRACK_SETS[args.track]
    if not args.local_dir:
        if args.source == "github" and not args.repo:
            ap.error("Specify --repo <owner>/<repo> (or set FD_TOOLBENCH_REPO), or use --local-dir / --source hf.")
        if args.source == "hf" and not args.hf_repo:
            ap.error("Specify --hf-repo <org>/<dataset> (or set FD_TOOLBENCH_HF_REPO), or use --local-dir.")

    work_tmp = None
    try:
        if args.cache_dir:
            cache_dir = args.cache_dir
            cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            work_tmp = tempfile.TemporaryDirectory(prefix="fd_toolbench_audio_")
            cache_dir = Path(work_tmp.name)

        for key in keys:
            meta = ASSETS[key]
            fn = meta["filename"]
            print(f"\n[{key}] {fn} — {meta['size_hint']}")
            if args.local_dir:
                archive_path = args.local_dir / fn
                if not archive_path.is_file():
                    raise FileNotFoundError(f"Archive not found in {args.local_dir}: {fn}")
            else:
                archive_path = cache_dir / fn
                if not archive_path.is_file():
                    if args.source == "github":
                        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{fn}"
                    else:
                        url = f"https://huggingface.co/datasets/{args.hf_repo}/resolve/main/{fn}"
                    download_file(url, archive_path)
                else:
                    print(f"  Using cached archive: {archive_path}")

            if not args.skip_checksum:
                got = sha256_file(archive_path)
                if got != meta["sha256"]:
                    raise ValueError(f"SHA-256 mismatch for {fn}!\n  expected: {meta['sha256']}\n  got:      {got}")
                print(f"  Archive SHA-256 OK ({got[:16]}...)")

            n_files = safe_extract_tar(archive_path, REPO_ROOT)
            print(f"  Extracted {n_files} WAV files into {REPO_ROOT}")

        if not args.no_verify:
            if args.track in ("a", "b", "e2e50", "all"):
                print(f"\nRunning full per-WAV SHA-256 verification (track={args.track})...")
                subprocess.run(
                    [sys.executable, str(REPO_ROOT / "fd_toolbench.py"), "verify", "--track", args.track],
                    check=True,
                )
            else:
                print("\nNote: partial Track B subset installed; install both b-l1 and b-l23 for full 874-WAV Track B v4 verification.")
        print("\nAudio setup complete!")
    finally:
        if work_tmp is not None:
            work_tmp.cleanup()


if __name__ == "__main__":
    main()
