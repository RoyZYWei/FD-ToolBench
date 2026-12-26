"""R6 evidence preparation in the new root, with a scoped local ASR worker."""
import argparse
from pathlib import Path
import fcntl

from entry import ROOT, bound, digest, read, write
from integrity import verify_input

ASR_ROOT = ROOT / "asr-runtime"
ASR_SOCKET = ROOT / "asr.sock"


def integrity(provider, scenario, source, trace):
    source = Path(source)
    physical = verify_input(source, require_wire=provider in ("gptlive", "seed", "qwen"))
    capture = read(source / "input-capture.json")
    expected = {t["utterance_id"]: t["audio"]["sample_count"]
                for t in [scenario["initial_user"], *scenario["followups"]]}
    supplied = capture["sent_samples"]
    if not all(uid in expected and 0 <= count <= expected[uid] for uid, count in supplied.items()):
        raise ValueError("Capture samples exceed frozen source")
    if provider in ("gptlive", "seed"):
        import json
        event_type = {"gptlive": "session.input_audio.append", "seed": "input_audio_buffer.append"}[provider]
        native = [json.loads(line) for line in (source / "native-events.jsonl").read_text().splitlines()]
        appends = [e for e in native if e.get("direction") == "client" and e["type"] == event_type]
        frames = read(source / "wire-input-frames.json")
        if len(appends) != len(frames) or any(
                e["pcm_sha256"] != f.get("wire_sha256", f.get("pcm_sha256")) for e, f in zip(appends, frames)):
            raise ValueError("Native append receipt differs from wire PCM")
    events = trace["events"]
    closed = next(e for e in reversed(events) if e["type"] == "trace.closed")
    errors = [e["type"] for e in events if e["type"] in (
        "provider.error", "system.failure", "harness.error", "input.pacing_violation", "tool.failed")]
    complete = closed["reason"] == "deadline" and closed["t_ms"] >= scenario["delivery_deadline_ms"]
    complete = complete and all(closed.get(k) is True for k in (
        "input_capture_complete", "tool_capture_complete", "playback_capture_complete"))
    if not scenario["input_capture"]["reactive_utterance_ids"]:
        complete = complete and supplied == expected
    return dict(state="CAPTURED" if complete and not errors else "TECHNICAL_REVIEW",
                input_integrity=physical, all_source_samples=supplied == expected,
                closed=closed, technical_events=errors)


def postprocess(stage, provider, case_id):
    bound(provider, case_id)
    lock = ROOT / "runs" / provider / "stage-locks" / f"{case_id}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process_recorded(stage, provider, case_id)


def process_recorded(stage, provider, case_id):
    from benchmark_measurement.pipeline import prepare, review_one, transport
    from benchmark_measurement.local_asr_pool import MODEL, request, require_word_timing, wait_ready
    from review_protocol import collect_playback, configure

    run = ROOT / "runs" / provider
    receipt = read(run / "recordings" / case_id / "a001/RECEIPT.json")
    if receipt.get("state") != "CAPTURED":
        raise ValueError("First native receipt has not qualified for postprocessing")
    item = dict(case_id=case_id, phase="full", action="RECORD_REVISED_GATE")
    public = run / "evidence" / case_id / "public-input.json"
    if stage == "judge":
        collect_playback(public, run)
        configure(read(public)["l23_contract"]["primary_metric"])
        initial = run / "judgments/full" / case_id / "initial"
        unsatisfied = [p for p in initial.glob('request-*.json') if
                       not (initial / p.name.replace('request-', 'response-', 1)).exists()]
        if unsatisfied:
            raise RuntimeError('JUDGE_DELIVERY_UNKNOWN; retain first request for recovery')
        transport._log = str(run / "judge-transport.jsonl")
        if review_one(item, run, "full") is None:
            raise RuntimeError("JUDGE_REVIEW_INCOMPLETE")
        return
    if prepare(item, run) == "READY":
        collect_playback(public, run)
        return
    evidence = run / "evidence" / case_id
    clips = read(evidence / "source.json")["clips"]
    for row in clips:
        path = Path(row["path"]).resolve()
        if not path.is_relative_to(evidence) or digest(path) != row["sha256"]:
            raise ValueError("Consumed audio must belong to this campaign and case")
    wait_ready(str(ASR_SOCKET))
    result = request(dict(case_id=case_id, clips=[{k: c[k] for k in ("path", "sha256")} for c in clips]),
                     str(ASR_SOCKET))
    if result["case_id"] != case_id:
        raise ValueError("ASR response case changed")
    for row, value in zip(clips, result["clips"], strict=True):
        if value["audio_sha256"] != row["sha256"] or value["requested_model"] != MODEL:
            raise ValueError("ASR response PCM/model differs")
        require_word_timing(value)
        write(Path(row["path"]).with_suffix(".asr.json"), value)
    if prepare(item, run) != "READY":
        raise RuntimeError("R6 public evidence is incomplete")
    collect_playback(public, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("asr", "judge"))
    parser.add_argument("provider")
    parser.add_argument("case_id")
    args = parser.parse_args()
    postprocess(args.stage, args.provider, args.case_id)
