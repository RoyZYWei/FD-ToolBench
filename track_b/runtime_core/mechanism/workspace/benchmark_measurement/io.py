"""Atomic public artifacts and reproducible hashes. Credentials never enter manifests."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CATALOGUE = Path(os.environ.get("TRACKB_L23_CATALOGUE", ROOT / "l23_v4_300/scenarios_300_v4.json"))
DEFAULT_RUN = Path(os.environ.get("TRACKB_MEASUREMENT_RUN", ROOT / "l23_v4_300"))

def read(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if path.name in {"runtime.json", "scenarios_l1_240.json", "scenarios_300.json", "scenarios_300_v4.json"}:
        scenarios = data.get("scenarios", [data])
        for scenario in scenarios:
            for turn in [scenario["initial_user"], *scenario.get("followups", [])]:
                audio = turn["audio"]
                audio["path"] = str(ROOT / audio["path"])
    return data

def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def object_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
