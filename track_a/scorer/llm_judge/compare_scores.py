"""Compare a rule-only scoring run with a FDB_LLM_JUDGE=1 run of the same traces (run on the eval server).

  python3 -m llm_judge.compare_scores --before <rule_only_dir> --after <judge_dir>

Each dir holds <model>_<env>/rule_items.jsonl as written by the existing score commands (e.g. phone_v3_scores/).
Checks the invariants the judge must respect, and exits 1 if any is broken:
  1. No item goes from pass to fail.
  2. Every item that goes from fail to pass used the judge (`llm_judge_slot` in v2_normalizations).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict


def _load(root: Path) -> Dict[str, Dict[str, dict]]:
    out: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for f in glob.glob(str(root / "*" / "rule_items.jsonl")):
        model = Path(f).parent.name.split("_")[0]
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                out[model][r["id"]] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--metric", default="duplex_passed")
    a = ap.parse_args()
    before, after = _load(Path(a.before)), _load(Path(a.after))
    broken = 0
    for model in sorted(set(before) | set(after)):
        b, f = before.get(model, {}), after.get(model, {})
        common = sorted(set(b) & set(f))
        up = [i for i in common if not b[i][a.metric] and f[i][a.metric]]
        down = [i for i in common if b[i][a.metric] and not f[i][a.metric]]
        unexplained = [i for i in up if not (f[i].get("v2_normalizations") or {}).get("llm_judge_slot")]
        nb, nf = sum(b[i][a.metric] for i in common), sum(f[i][a.metric] for i in common)
        print(f"{model}: {a.metric} {nb}/{len(common)} -> {nf}/{len(common)}  (+{len(up)} / -{len(down)})")
        for i in up:
            print(f"   + {i}  errors_before={b[i].get('duplex_errors')}")
        for i in down:
            print(f"   ! PASS->FAIL {i}  errors_after={f[i].get('duplex_errors')}")
        for i in unexplained:
            print(f"   ! flipped without llm_judge_slot: {i}")
        broken += len(down) + len(unexplained)
    print("INVARIANTS", "OK" if not broken else f"BROKEN ({broken})")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
