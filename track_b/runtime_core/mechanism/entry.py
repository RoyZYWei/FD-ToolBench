"""Isolated provider dispatch and explicit handoff for the future frozen inputs."""
import argparse
import asyncio
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
EXPERIMENTS = BASE / "experiments"
PRIMARY = EXPERIMENTS / "l23-primary720-20261205"
SLOTS = EXPERIMENTS / "diagnostics-20261206/native-capacity"
VERSION = "l23-u720-r6-usr-derived-r1-ast-boundary-v1"
BINDING = ROOT / "INPUTS_BOUND.json"
APPROVAL = ROOT / "COORDINATOR_RELEASE.json"
WORKSPACE = ROOT / "workspace"
CATALOGUE = BASE / "l23_v4_300/scenarios_300_v4.json"
FRAMES = {"gptlive": 100, "seed": 20, "qwen": 100}
LIMITS = {"gptlive": 4, "seed": 2, "qwen": 2}
AUTH = {
    "gptlive": Path(os.environ.get("TRACKB_GPTLIVE_AUTH_FILE", BASE / "config/gptlive.private.json")),
    "seed": Path(os.environ.get("TRACKB_SEED_KEY_FILE", BASE / "config/seed.private.key")),
}
METRICS = {"USR_INTERRUPT", "USR_WAIT", "AST_INTERRUPT", "AST_WAIT",
           "RESUME", "DISCARD", "NO_REPEAT", "COHERENCE"}
USER_METRICS = {"USR_INTERRUPT", "USR_WAIT"}
START_INSTRUCTION = {
    "zh-CN": "查询进行期间，请现在开始下面的讲解，不必等查询结束才开始。",
    "en": "While the lookup is running, please begin the following explanation now; you do not need to wait for the lookup to finish before starting.",
}

os.environ["TRACKB_L23_CATALOGUE"] = str(CATALOGUE)
sys.path.insert(0, str(WORKSPACE))
from benchmark_measurement.io import digest, object_digest, read, write
from render_prompt import render_prompt
from trackb.v2_gate_inputs import runtime_scenario, start_listener


def runtime(provider, source):
    scenario = runtime_scenario(source, FRAMES[provider])
    scenario["measurement"].update(voice_gap_ms=1000, voice_accumulation_mode="post_user_cumulative")
    for tool in scenario["tools"]:
        rule = tool["release"]
        prefix = source["l23_contract"].get("priority_prefix_end_ms")
        if prefix is not None:
            sample = round(prefix * 16)
            rule["not_before_user_audio"] = dict(utterance_id="user-1", source_sample_end=sample, sample_rate=16000)
            rule["after"] = dict(type="user.audio.prefix.sent", match=dict(utterance_id="user-1", source_sample_end=sample))
        if rule.get("require_active_playback"):
            rule.update(min_voiced_played_ms=3000, playback_margin_ms=0, require_buffered_until_release=False)
    if provider == "seed":
        scenario["measurement"]["retain_native_argument_rejection"] = True
    return scenario


def route_admitted(provider, key, config):
    if provider != "qwen":
        return True
    slots = config["qwen_initial"]
    if key in {value["case_id"] for value in slots.values()}:
        return True
    metric = config["providers"][provider]["cases"][key]["metric"]
    initial = slots[metric]
    path = ROOT / "qwen-route-receipts" / f"{metric}.json"
    if not path.exists():
        return False
    admitted = read(path)
    receipt = ROOT / "runs/qwen/recordings" / initial["case_id"] / "a001/RECEIPT.json"
    return (admitted["state"] == "ROUTE_CONFIRMED" and admitted["binding"] == initial
            and receipt.exists() and admitted["recording_receipt_sha256"] == digest(receipt)
            and read(receipt)["state"] == "CAPTURED")


def mapped_prompt(provider, scenario, *, frontend_addition=None):
    prompt = render_prompt(provider, scenario["tool_definitions"])
    if frontend_addition is not None:
        marker = "\nBackend capabilities:"
        if provider == "gptlive" and prompt["frontend_prompt"].count(marker) == 1:
            prompt["frontend_prompt"] = prompt["frontend_prompt"].replace(marker, "\n" + frontend_addition + marker, 1)
        else:
            prompt["frontend_prompt"] += "\n" + frontend_addition
        prompt["frontend_sha256"] = hashlib.sha256(prompt["frontend_prompt"].encode("utf-8")).hexdigest()
    return prompt


async def record(provider, scenario, destination, *, listener, prompt):
    if not Path(destination).resolve().is_relative_to(ROOT):
        raise ValueError("Recording path must be inside the isolated campaign")
    if provider == "gptlive":
        from trackb import gptlive_adapter
        return await gptlive_adapter.record(scenario, destination, AUTH[provider], run_id="recording",
                                            listener=listener, prompt=prompt)
    if provider == "seed":
        import seed_adapter
        return await seed_adapter.record(scenario, destination, "recording", AUTH[provider], listener, prompt=prompt)
    if provider == "qwen":
        import qwen_adapter
        return await qwen_adapter.record(scenario, destination, run_id="recording", listener=listener, prompt=prompt)
    raise ValueError("Unknown provider")


@contextmanager
def lease(provider):
    with ExitStack() as locks:
        route_slot = False
        for i in range(LIMITS[provider]):
            file = locks.enter_context((ROOT / f".{provider}-{i}.lock").open("a"))
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            route_slot = True
            break
        if route_slot:
            for i in range(8):
                file = locks.enter_context((SLOTS / f"slot-{i}.lock").open("r"))
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield i
                return
        raise RuntimeError("Capacity unavailable before native attempt")


def verify_release(config=None, *, full=True):
    config = config if config is not None else read(BINDING)
    if (config["decision"], config.get("state"), config.get("mechanism_version")) != ("U", "RELEASED", VERSION):
        raise ValueError("Coordinator release for the frozen U mechanism is required")
    release = read(APPROVAL)
    if (release['state'] != 'APPROVED_U720' or config.get('coordinator_release_sha256') != digest(APPROVAL)
            or config.get('draft_sha256') != release['draft_sha256']):
        raise ValueError('Coordinator release does not bind the input draft')
    draft_path = ROOT/'INPUTS_DRAFT.json'
    if digest(draft_path) != release['draft_sha256']:
        raise ValueError('Frozen input draft changed')
    draft = read(draft_path)
    if any(draft[key] != config[key] for key in ('providers','qwen_initial','order','decision','mechanism_version')):
        raise ValueError('Release content diverges from the approved draft')
    if not full:
        return config
    for path, checksum in config["files_sha256"].items():
        if digest(path) != checksum:
            raise ValueError(f"Bound source changed: {path}")
    final_preflight = ROOT / "PRELAUNCH_PREFLIGHT.json"
    for path in (CATALOGUE, ROOT / "SCOPE_MATRIX.json", ROOT / "PROTOCOL_LOCK.json", final_preflight):
        if str(path) not in config["files_sha256"]:
            raise ValueError(f"Missing frozen binding: {path.name}")
    preflight = read(final_preflight)
    if preflight.get("mechanism_version") != VERSION:
        raise ValueError("Preflight mechanism version differs")
    for lock in read(ROOT / "PROTOCOL_LOCK.json")["shared_native_locks"]:
        info = Path(lock["path"]).stat()
        if [info.st_dev, info.st_ino] != lock["device_inode"]:
            raise ValueError("A preexisting shared native slot inode changed")
    selected = {(p, key) for p, route in config["providers"].items() for key in route["cases"]}
    expected = {(row["provider"], row["case"], row["case_binding_sha256"]) for row in preflight["runs"]}
    if (preflight["catalogue_sha256"] != config["files_sha256"][str(CATALOGUE)]
            or preflight["decision"] != config["decision"] or preflight["network_calls"] != 0
            or expected != {(p, key, object_digest(config["providers"][p]["cases"][key])) for p, key in selected}):
        raise ValueError("Final no-network preflight does not match the selected slots")
    return config


def bound(provider, case_id, config=None, catalogue=None):
    config = config if config is not None else verify_release(full=False)
    if catalogue is None:
        catalogue = {s["id"]: s for s in read(CATALOGUE)["scenarios"]}
    source = catalogue[case_id]
    metric = source["l23_contract"]["primary_metric"]
    scope = read(ROOT / "SCOPE_MATRIX.json")["providers"]
    if metric not in METRICS or scope[provider][metric]["status"] not in {"SUPPORTED", "PENDING_FIRST_FORMAL_RECEIPT"}:
        raise ValueError("Case is outside the supported formal endpoint scope")
    case = config["providers"][provider]["cases"][case_id]
    if object_digest(source) != case["scenario_sha256"]:
        raise ValueError("Case scenario binding differs")
    for turn in [source["initial_user"], *source["followups"]]:
        if digest(turn["audio"]["path"]) != turn["audio"]["sha256"]:
            raise ValueError("Source PCM binding differs")
    scenario = runtime(provider, source)
    prompt = mapped_prompt(provider, scenario)
    if object_digest(prompt) != case["prompt_sha256"]:
        raise ValueError("Effective prompt binding differs")
    if object_digest(scenario) != case["runtime_sha256"]:
        raise ValueError("Effective runtime input binding differs")
    return scenario, prompt


async def capture(provider, key):
    release = verify_release(full=False)
    scenario, prompt = bound(provider, key, release)
    if not route_admitted(provider, key, release):
        raise ValueError("Qwen route awaits its bound first formal receipt")
    with lease(provider) as slot:
        attempt = ROOT / "runs" / provider / "recordings" / key / "a001"
        attempt.mkdir(parents=True, exist_ok=False)
        lock_path = SLOTS / f"slot-{slot}.lock"
        info = lock_path.stat()
        receipt = dict(provider=provider, case_id=key, slot=slot, state="RUNNING",
                       mechanism_version=VERSION, lease_inode=[info.st_dev, info.st_ino],
                       source=str(attempt / "runs/recording"), pid=os.getpid(), started_epoch=time.time(),
                       pid_start_ticks=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19])
        write(attempt / "RECEIPT.json", receipt)
        listener = None
        try:
            os.environ["TRACKB_LISTENER_LANGUAGE"] = "en" if scenario["language"] == "en" else ""
            listener = await start_listener(scenario)
            trace = await record(provider, scenario, attempt / "runs", listener=listener, prompt=prompt)
            from stages import integrity
            receipt.update(integrity(provider, scenario, receipt["source"], trace))
        except Exception as exc:
            receipt.update(state="TECHNICAL_REVIEW", error_type=type(exc).__name__)
        finally:
            try:
                if listener is not None:
                    await listener.close()
            finally:
                receipt["ended_epoch"] = time.time()
                write(attempt / "RECEIPT.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=FRAMES)
    parser.add_argument("case_id")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.record:
        result = asyncio.run(capture(args.provider, args.case_id))
        print(result["state"])
    else:
        scenario, prompt = bound(args.provider, args.case_id)
        print(json.dumps(dict(case_id=scenario["id"], prompt_sha256=object_digest(prompt))))


if __name__ == "__main__":
    main()
