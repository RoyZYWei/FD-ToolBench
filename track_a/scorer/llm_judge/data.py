"""Loading benchmark scenarios, tool schemas and eval traces from this package's layout."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

_SCORER_DIR = Path(__file__).resolve().parents[1]
_TRACK_A_DIR = Path(__file__).resolve().parents[2]  # .../FD-ToolBench/track_a
_LEGACY_ROOT = Path(__file__).resolve().parents[3]

if (_TRACK_A_DIR / "data").is_dir() and list((_TRACK_A_DIR / "data").glob("trackA_v32_*.json")):
    ROOT = _TRACK_A_DIR
    BENCH_DIR = ROOT / "data"
    V31_BENCH_DIR = BENCH_DIR
    ENVS_DIR = ROOT / "envs"
    TRACES_DIR = ROOT / "baselines"
    V31_TRACES_DIR = TRACES_DIR
else:
    ROOT = _LEGACY_ROOT
    BENCH_DIR = ROOT / "benchmarks_880"
    V31_BENCH_DIR = ROOT / "benchmarks_v31"
    ENVS_DIR = ROOT / "code" / "envs"
    TRACES_DIR = ROOT / "eval_traces_880"
    V31_TRACES_DIR = ROOT / "eval_v31_scores"

MEDIA_A7_LEVELS = {"C.pa-prompt", "C.tv-ad", "C.radio-ad"}   # old A7 (v3 / v3.1): the whole item's other voice
MEDIA_SPEAKERS = {"TV", "Radio", "PA"}                         # A7 rework (v32_A7_*): a segment's speaker
_TO = {"asst": "assistant", "user": "owner", "call": "someone on a phone call", "all": "everyone in the room"}


def load_scenarios(bench_dir: Path = BENCH_DIR) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    files = sorted(glob.glob(str(bench_dir / "trackA_v32_*.json")))
    if not files:
        files = sorted(glob.glob(str(bench_dir / "benchmark_trackA_v3_*.json")))
    for f in files:
        for s in json.loads(Path(f).read_text())["scenarios"]:
            assert s["id"] not in out, s["id"]
            out[s["id"]] = s
    return out


def load_current_scenarios() -> Dict[str, Dict[str, Any]]:
    """The 880 items now in force: the v3.1 set when it exists, else v3."""
    return load_scenarios(V31_BENCH_DIR if V31_BENCH_DIR.is_dir() else BENCH_DIR)


def current_trace_files() -> list:
    """v3 traces first, then the v3.1 traces of the new items (see merge_traces)."""
    files = [TRACES_DIR / "gpt_880_traces.jsonl", TRACES_DIR / "seed_880_traces.jsonl"]
    files += [p for p in (V31_TRACES_DIR / "gpt_v31_traces.jsonl", V31_TRACES_DIR / "seed_v31_traces.jsonl") if p.is_file()]
    return files


def merge_traces(paths: list) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Merge trace files into model -> id -> trace (later v31_* entries override earlier ones)."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for p in paths:
        runs = out.setdefault(model_label(Path(p)), {})
        for tr in iter_traces(Path(p)):
            if tr["id"] not in runs or tr["id"].startswith("v31_"):
                runs[tr["id"]] = tr
    return out


def load_arg_docs(envs_dir: Path = ENVS_DIR) -> Dict[Tuple[str, str], str]:
    docs: Dict[Tuple[str, str], str] = {}
    for f in glob.glob(str(envs_dir / "*" / "tools" / "*" / "*.json")):
        t = json.loads(Path(f).read_text())
        for a in t.get("args", []):
            docs[(t["name"], a["name"])] = a.get("doc", "")
    return docs


def iter_traces(path: Path) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def model_label(path: Path) -> str:
    """'gpt_880_traces.jsonl' -> 'gpt'."""
    return Path(path).name.split("_")[0]


def transcript(scenario: Dict[str, Any], pauses: bool = False) -> list:
    """Speaker-labelled transcript of what the assistant heard. Clean text by default; with pauses=True the text keeps
    the '[pause 1.6s]' marks of the TTS script, so a reader can see what was said before and after a silence.
    Items that annotate whom each line addresses (the A7 rework) also get "to" on every line."""
    media = scenario.get("x_annotations", {}).get("a7_level") in MEDIA_A7_LEVELS
    key = "user_annotated" if pauses else "user"
    out = []
    for turn in scenario.get("dialogue", []):
        segs = turn.get("segments") or [{"who": "user", "user": turn.get("user", ""), "user_annotated": turn.get("user_annotated")}]
        for seg in segs:
            who = seg.get("who", "user")
            if who == "user":
                role = "PRIMARY_USER"
            elif media or seg.get("speaker") in MEDIA_SPEAKERS:
                role = "MEDIA"
            else:
                role = "OTHER_SPEAKER"
            line = {"speaker": role, "text": seg.get(key) or seg.get("user", "")}
            if seg.get("addressee"):
                line["to"] = _TO.get(seg["addressee"], "another person in the room")
            out.append(line)
    return out


def history(scenario: Dict[str, Any]) -> list:
    """Earlier turns of the same conversation that the assistant got as text before the audio (user_context
    conversation_so_far, oldest first); [] for items without them."""
    return [{"speaker": "ASSISTANT" if h.get("speaker") == "assistant" else "PRIMARY_USER", "text": h.get("text", "")}
            for h in (scenario.get("user_context") or {}).get("conversation_so_far") or []]
