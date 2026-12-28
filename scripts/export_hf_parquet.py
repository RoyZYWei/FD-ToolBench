#!/usr/bin/env python3
"""Export FD-ToolBench (Track A, Track B L1/L2-L3 v4, Coupled E2E-50) to Hugging Face Parquet format.

Produces Hugging Face Dataset Viewer-ready Parquet files with embedded WAV bytes
(`Audio()` column) plus the ready-to-upload `README.md` Dataset Card.

Examples:
    # Validate schema & paths offline without pyarrow/datasets installed:
    python3 scripts/export_hf_parquet.py --demo-only --dry-run

    # Export full benchmark to Parquet (requires `pip install datasets pyarrow soundfile`
    # and downloaded full audio via `python3 fd_toolbench.py download-audio --track all`):
    python3 scripts/export_hf_parquet.py --out-dir hf_dataset_release

    # Upload directly to Hugging Face Datasets:
    huggingface-cli upload <ORG>/FD-ToolBench hf_dataset_release . --repo-type dataset
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "track_a" / "scorer"))


def _read_audio_struct(wav_path: Path) -> Dict[str, Any]:
    return {"bytes": wav_path.read_bytes(), "path": wav_path.name}


def build_track_a_rows(demo_only: bool = False) -> List[Dict[str, Any]]:
    import score as track_a

    items = track_a.load_demo_items() if demo_only else track_a.load_benchmark_880()
    rows: List[Dict[str, Any]] = []
    for it in items:
        sc = it["scenario"]
        wav = Path(it["wav_path"])
        if not wav.is_file():
            raise FileNotFoundError(
                f"Missing Track A WAV: {wav}. Run `python3 fd_toolbench.py download-audio --track a` first."
            )
        dlg = sc.get("dialogue") or [{}]
        rows.append(
            {
                "id": it["id"],
                "environment": it["environment"],
                "category": it["category"],
                "decision": it.get("decision", ""),
                "language": "en",
                "audio": _read_audio_struct(wav),
                "transcript": dlg[0].get("user", ""),
                "transcript_annotated": dlg[0].get("user_annotated", dlg[0].get("user", "")),
                "system_prompt": it["system_prompt"],
                "allowed_tools": json.dumps(sc.get("allowed_tools", []), ensure_ascii=False),
                "expected_tool_calls": json.dumps(sc.get("expected_tool_calls", []), ensure_ascii=False),
                "user_context": json.dumps(sc.get("user_context", {}), ensure_ascii=False),
            }
        )
    return rows


def build_track_b_l1_rows(demo_only: bool = False) -> List[Dict[str, Any]]:
    tb_root = REPO_ROOT / "track_b"
    cases = json.loads((tb_root / "l1_v3_240/cases_l1_240.json").read_text(encoding="utf-8"))
    if demo_only:
        dm = json.loads((REPO_ROOT / "demo_audio/demo_manifest.json").read_text(encoding="utf-8"))
        demo_map = {e["case_id"]: REPO_ROOT / "demo_audio" / e["rel_path"] for e in dm["track_b"] if e["suite"] == "l1"}
        cases = [c for c in cases if c["id"] in demo_map]
    else:
        demo_map = {}

    sc_raw = json.loads((tb_root / "l1_v3_240/scenarios_l1_240.json").read_text(encoding="utf-8"))
    sc_list = sc_raw["scenarios"] if isinstance(sc_raw, dict) and "scenarios" in sc_raw else sc_raw
    sc_by_id = {s["id"]: s for s in sc_list if isinstance(s, dict) and "id" in s}

    rows: List[Dict[str, Any]] = []
    for c in cases:
        cid = c["id"]
        sc = sc_by_id.get(cid, {})
        if demo_only:
            wav = demo_map[cid]
            fu_wavs = [None, None]
        else:
            rel_wav = ((sc.get("initial_user") or {}).get("audio") or {}).get("path", "")
            wav = tb_root / rel_wav if rel_wav else Path("")
            if not wav.is_file():
                raise FileNotFoundError(
                    f"Missing Track B L1 WAV for {cid} ({wav}). "
                    "Run `python3 fd_toolbench.py download-audio --track b --source github --repo RoyZYWei/FD-ToolBench --tag v1.0.0`."
                )
            fu_wavs = []
            for fu in (sc.get("followups") or [])[:2]:
                p_fu = (fu.get("audio") or {}).get("path", "")
                w_fu = tb_root / p_fu if p_fu else Path("")
                if not w_fu.is_file():
                    raise FileNotFoundError(
                        f"Missing Track B L1 followup WAV for {cid} ({w_fu}). "
                        "Run `python3 fd_toolbench.py download-audio --track b --source github --repo RoyZYWei/FD-ToolBench --tag v1.0.0`."
                    )
                fu_wavs.append(w_fu)
            while len(fu_wavs) < 2:
                fu_wavs.append(None)
        rows.append(
            {
                "id": cid,
                "suite": "l1_v3_240",
                "primary_metric": c.get("primary_metric", ""),
                "domain": c.get("domain", ""),
                "language": c.get("language", ""),
                "difficulty_tag": json.dumps(c.get("difficulty_tag", ""), ensure_ascii=False),
                "scenario_title": c.get("scenario_title", ""),
                "audio": _read_audio_struct(wav),
                "audio_turn2": _read_audio_struct(fu_wavs[0]) if fu_wavs[0] is not None else None,
                "audio_turn3": _read_audio_struct(fu_wavs[1]) if fu_wavs[1] is not None else None,
                "user_turns": json.dumps(c.get("user_turns", []), ensure_ascii=False),
                "tools": json.dumps(c.get("tools", []), ensure_ascii=False),
                "ground_truth": json.dumps(c.get("ground_truth", {}), ensure_ascii=False),
            }
        )
    return rows


def build_track_b_l23_rows(demo_only: bool = False) -> List[Dict[str, Any]]:
    tb_root = REPO_ROOT / "track_b"
    cases = json.loads((tb_root / "l23_v4_300/cases_300_v4.json").read_text(encoding="utf-8"))
    sc_list = json.loads((tb_root / "l23_v4_300/scenarios_300_v4.json").read_text(encoding="utf-8"))["scenarios"]
    sc_by_id = {s["id"]: s for s in sc_list}

    if demo_only:
        dm = json.loads((REPO_ROOT / "demo_audio/demo_manifest.json").read_text(encoding="utf-8"))
        demo_map = {e["case_id"]: REPO_ROOT / "demo_audio" / e["rel_path"] for e in dm["track_b"] if e["suite"] == "l23"}
        cases = [c for c in cases if c["id"] in demo_map]
    else:
        demo_map = {}

    rows: List[Dict[str, Any]] = []
    for c in cases:
        cid = c["id"]
        sc = sc_by_id[cid]
        if demo_only:
            wav0 = demo_map[cid]
            wav1 = None
        else:
            p0 = ((sc.get("initial_user") or {}).get("audio") or {}).get("path", "")
            wav0 = tb_root / p0
            if not wav0.is_file():
                raise FileNotFoundError(
                    f"Missing Track B v4 WAV for {cid}: {wav0}. Run `python3 fd_toolbench.py download-audio --track b`."
                )
            fus = sc.get("followups") or []
            p1 = ((fus[0].get("audio") or {}).get("path", "")) if fus else ""
            wav1 = (tb_root / p1) if p1 and (tb_root / p1).is_file() else None
        rows.append(
            {
                "id": cid,
                "seed_id": c.get("seed_id", ""),
                "case_mode": c.get("case_mode", ""),
                "domain": c.get("domain", ""),
                "language": c.get("language", ""),
                "difficulty_tag": json.dumps(c.get("difficulty_tag", ""), ensure_ascii=False),
                "audio_turn1": _read_audio_struct(wav0),
                "audio_turn2": _read_audio_struct(wav1) if wav1 is not None else None,
                "query": json.dumps(c.get("query", ""), ensure_ascii=False),
                "turn2": json.dumps(c.get("turn2", ""), ensure_ascii=False),
                "tool": json.dumps(c.get("tool", {}), ensure_ascii=False),
                "judge_contract": json.dumps(c.get("judge_contract", {}), ensure_ascii=False),
            }
        )
    return rows


def build_e2e50_rows(demo_only: bool = False) -> List[Dict[str, Any]]:
    e2e_root = REPO_ROOT / "coupled_e2e_50"
    suite = json.loads((e2e_root / "e2e_suite_50_v42.json").read_text(encoding="utf-8"))
    scenarios = suite["scenarios"][:2] if demo_only else suite["scenarios"]
    rows: List[Dict[str, Any]] = []
    for sc in scenarios:
        rel_wav = (sc.get("audio") or {}).get("input_wav", "")
        wav = e2e_root / rel_wav
        if not wav.is_file():
            if demo_only:
                continue
            raise FileNotFoundError(
                f"Missing Coupled E2E-50 WAV: {wav}. Run `python3 fd_toolbench.py download-audio --track e2e50`."
            )
        dlg = sc.get("dialogue") or [{}]
        rows.append(
            {
                "id": sc["id"],
                "environment": sc.get("environment", ""),
                "title": sc.get("title", ""),
                "audio": _read_audio_struct(wav),
                "transcript": dlg[0].get("user", ""),
                "system_prompt": sc.get("system_prompt", ""),
                "allowed_tools": json.dumps(sc.get("allowed_tools", []), ensure_ascii=False),
                "expected_tool_calls": json.dumps(sc.get("expected_tool_calls", []), ensure_ascii=False),
                "e2e_followups": json.dumps(sc.get("e2e_followups", []), ensure_ascii=False),
                "trackB_contract": json.dumps(sc.get("trackB_contract", {}), ensure_ascii=False),
            }
        )
    return rows


BUILDERS = {
    "track_a": (build_track_a_rows, ["audio"]),
    "track_b_l1": (build_track_b_l1_rows, ["audio", "audio_turn2", "audio_turn3"]),
    "track_b_l23": (build_track_b_l23_rows, ["audio_turn1", "audio_turn2"]),
    "coupled_e2e_50": (build_e2e50_rows, ["audio"]),
}


def write_hf_parquet(rows: List[Dict[str, Any]], audio_cols: List[str], out_path: Path) -> None:
    try:
        from datasets import Audio, Dataset  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Missing optional packages for Parquet export. Install with:\n"
            "  pip install datasets pyarrow soundfile\n"
            "Or pass --dry-run to validate rows without writing Parquet."
        ) from exc

    ds = Dataset.from_list(rows)
    for col in audio_cols:
        if col in ds.column_names and any(r.get(col) is not None for r in rows):
            ds = ds.cast_column(col, Audio(decode=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(str(out_path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "hf_dataset_release")
    ap.add_argument("--suites", nargs="+", choices=tuple(BUILDERS), default=list(BUILDERS))
    ap.add_argument("--demo-only", action="store_true", help="Build only from bundled demo_audio/ starter clips")
    ap.add_argument("--dry-run", action="store_true", help="Validate rows and WAV bytes without writing Parquet")
    args = ap.parse_args()

    for suite_name in args.suites:
        builder, audio_cols = BUILDERS[suite_name]
        rows = builder(demo_only=args.demo_only)
        total_mb = sum(
            len(r[c]["bytes"]) for r in rows for c in audio_cols if r.get(c) is not None
        ) / (1024 * 1024)
        print(f"[{suite_name}] built {len(rows)} rows ({total_mb:.2f} MB embedded WAV bytes)")
        if not args.dry_run and rows:
            out_file = args.out_dir / "data" / suite_name / "test-00000-of-00001.parquet"
            write_hf_parquet(rows, audio_cols, out_file)
            print(f"  -> wrote {out_file} ({out_file.stat().st_size / (1024 * 1024):.2f} MB)")

    if not args.dry_run:
        card = REPO_ROOT / "docs" / "HF_DATASET_CARD.md"
        if card.is_file():
            args.out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(card, args.out_dir / "README.md")
            print(f"Copied Dataset Card to {args.out_dir / 'README.md'}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
