"""Independent Seed lane; import the existing frozen benchmark without editing it."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

R = Path(__file__).resolve().parent
B = R.parents[2]
LOCAL = B / 'runtime/open-duplex-v17-20261122-r1'
W = R
DATASET = B / 'data/benchmark-v16-sol-20261121-r3'
AUTH = Path(os.environ.get("TRACKB_SEED_KEY_FILE", Path(__file__).resolve().parents[3] / "config/seed.private.key"))
PYTHON = sys.executable
ROOT = B / 'reports/seed-realtime-v17-20261125-r1'
from trackb.artifacts import write_json, sha256


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def load_key(path=AUTH):
    path = Path(path)
    if path.stat().st_mode & 0o077:
        raise ValueError('Seed credential must have mode 600')
    key = path.read_text().strip()
    if not key or '\n' in key:
        raise ValueError('Expected one private Seed API key')
    return key


def native_snapshot():
    state = read(LOCAL / 'resource-scheduler/state.json', {})
    return dict(utc=utc(), jobs=[{k: v for k, v in job.items()
                 if k in {'model', 'index', 'phase', 'resource_mode', 'parent_pid', 'child_pid'}}
                 for job in state.get('jobs', {}).values()])
