"""Track B L1 v3 unified GPU Whisper large-v3 word alignment + gemini-4-neon (high) + deterministic l1_rubric.py."""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MECH = ROOT.parent / "runtime_core/mechanism"
sys.path.insert(0, str(MECH / "workspace"))
sys.path.insert(0, str(ROOT.parent / "pipelines/l23_v3"))
sys.path.insert(0, str(ROOT.parent / "pipelines/l1_v3"))

import llm_client
from l1_rubric import L1_JUDGE_SYSTEM, validate_l1_judge_output, score_l1_case, aggregate_l1_results
from benchmark_measurement.pcm import extract_pcm
from benchmark_measurement import extract as _extract_mod
from benchmark_measurement import local_asr_pool as asr

_orig_read = _extract_mod.read


def _l1_extract_read(path):
    obj = _orig_read(path)
    if str(path).endswith("scenario.json") and isinstance(obj, dict) and "delivery_deadline_ms" in obj:
        obj["session_cap_s"] = int(obj["delivery_deadline_ms"] // 1000)
    return obj


_extract_mod.read = _l1_extract_read
extract = _extract_mod.extract



def _uncovered_audible_seconds(wav_path: Path, asr_val: dict, rms_thresh: float = 0.015) -> int:
    """Count 1-second bins with audible speech energy (RMS > ~500 pcm16) uncovered by any Whisper word."""
    import math
    import soundfile as sf
    audio, rate = sf.read(wav_path, dtype="float32")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    n_secs = int(len(audio) // rate)
    words = [
        (float(w["start"]), float(w["end"]))
        for s in (asr_val.get("segments") or [])
        for w in (s.get("words") or [])
    ]
    uncovered = 0
    for sec in range(n_secs):
        chunk = audio[sec * rate : (sec + 1) * rate]
        if len(chunk) == 0:
            continue
        rms = math.sqrt(float((chunk * chunk).mean()))
        if rms > rms_thresh:
            t0, t1 = float(sec), float(sec + 1)
            if not any(w1 >= t0 - 0.5 and w0 <= t1 + 0.5 for w0, w1 in words):
                uncovered += 1
    return uncovered


def _ensure_gpu_whisper():
    if asr._model is None:
        device = os.environ.get("TRACKB_ASR_DEVICE", "cuda")
        compute = os.environ.get("TRACKB_ASR_COMPUTE", "float16" if device == "cuda" else "int8")
        wm, actual_dev, actual_ct = asr.load_whisper_model(
            asr.MODEL_PATH,
            device=device,
            compute_type=compute,
            smoke_test_cuda=True,
        )
        asr._model = wm
        asr._model_device = actual_dev
        asr._model_compute = actual_ct
        asr._loaded_at = time.time()


def _transcribe_no_vad_fallback(clip: dict) -> dict:
    import hashlib
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    _ensure_gpu_whisper()
    path = Path(clip["path"]).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source_audio, rate = sf.read(path, dtype="float32")
    source_seconds = len(source_audio) / rate
    audio = resample_poly(source_audio, 16000, rate) if rate != 16000 else source_audio
    begin = time.monotonic()
    attempts = []
    for padding_seconds in (0, 1):
        try:
            if padding_seconds:
                padded = np.concatenate((source_audio, np.zeros((rate,) + source_audio.shape[1:], dtype=source_audio.dtype)))
                decode_audio = resample_poly(padded, 16000, rate) if rate != 16000 else padded
            else:
                decode_audio = audio
            segments, _ = asr._model.transcribe(
                decode_audio,
                language=None,
                beam_size=3,
                temperature=0,
                condition_on_previous_text=False,
                word_timestamps=True,
                vad_filter=False,
            )
            result = [
                dict(
                    start=s.start,
                    end=s.end,
                    text=s.text,
                    avg_logprob=s.avg_logprob,
                    no_speech_prob=s.no_speech_prob,
                    words=[dict(start=w.start, end=w.end, word=w.word, probability=w.probability) for w in (s.words or [])],
                )
                for s in segments
            ]
            dropped_padding_words = []
            if padding_seconds:
                result, dropped_padding_words = asr.restrict_padding_to_source(result, source_seconds)
            asr.require_usable_word_intervals((w["start"], w["end"]) for s in result for w in s["words"])
            text = "".join(s["text"] for s in result).strip()
            timed = bool(result) and all(s["words"] for s in result)
            val = dict(
                audio_sha256=digest,
                text=text,
                segments=result,
                word_timestamps_available=timed,
                silence_without_words=not text,
                requested_model=asr.MODEL,
                model=asr.MODEL,
                endpoint=f"local://{getattr(asr, '_model_device', 'cuda')}-whisper-novad-fallback",
                device=getattr(asr, "_model_device", "cuda"),
                compute_type=getattr(asr, "_model_compute", "float16"),
                beam_size=3,
                vad_filter=False,
                word_timestamps_restored_to_source=True,
                alignment_recovery_attempts=attempts,
                alignment_tail_padding_seconds=padding_seconds,
                original_audio_duration_seconds=source_seconds,
                discarded_padding_words=dropped_padding_words,
                seconds=time.monotonic() - begin,
            )
            asr.require_word_timing(val)
            return val
        except Exception as exc:
            attempts.append(dict(vad_filter=False, padding_seconds=padding_seconds, error_type=type(exc).__name__, detail=str(exc)[:200]))
    raise RuntimeError(f"no-VAD fallback failed for {path.name}: {attempts}")


def _maybe_recover_vad_dropout(clip: dict, value: dict) -> dict:
    if value.get("vad_filter") is False:
        return value
    wav_p = Path(clip["path"])
    uncovered_before = _uncovered_audible_seconds(wav_p, value)
    if uncovered_before < 4:
        return value
    try:
        alt = _transcribe_no_vad_fallback(clip)
        uncovered_after = _uncovered_audible_seconds(wav_p, alt)
        words_before = sum(len(s.get("words") or []) for s in (value.get("segments") or []))
        words_after = sum(len(s.get("words") or []) for s in (alt.get("segments") or []))
        if uncovered_after <= uncovered_before - 3 and words_after > words_before:
            alt["vad_dropout_recovered"] = True
            alt["vad_dropout_uncovered_before_s"] = uncovered_before
            alt["vad_dropout_uncovered_after_s"] = uncovered_after
            print(f"    [ASR-RECOVERY] {wav_p.parent.name}/{wav_p.name}: uncovered {uncovered_before}s -> {uncovered_after}s (words {words_before} -> {words_after})", flush=True)
            return alt
    except Exception as exc:
        print(f"    [ASR-RECOVERY-WARN] {wav_p.name}: {exc}", flush=True)
    return value


def prov_root(provider: str) -> Path:
    return (ROOT / "providers" / provider).resolve()


def prepare_one(provider: str, key: str, force: bool = False):
    proot = prov_root(provider)
    out_p = proot / "evidence" / key / "judge-input.json"
    if out_p.exists() and not force:
        return "reused"
    rc_p = proot / "live" / key / "receipt.json"
    if not rc_p.exists():
        return "skip:missing"
    rc = llm_client.read_json(rc_p)
    if rc.get("state") != "CAPTURED":
        return f"skip:{rc.get('state')}"
    directory = proot / "live" / key / "recording"
    ev_dir = proot / "evidence" / key
    if force and ev_dir.exists():
        import shutil
        shutil.rmtree(ev_dir)
    source = extract_pcm(directory, key, proot)
    missing = [c for c in source["clips"] if not Path(c["path"]).with_suffix(".asr.json").exists()]
    if missing:
        asr.RUN = proot
        _ensure_gpu_whisper()
        result = asr.transcribe_case({"case_id": key, "clips": missing})
        for clip, value in zip(missing, result["clips"]):
            asr.require_word_timing(value)
            value = _maybe_recover_vad_dropout(clip, value)
            llm_client.save_json(Path(clip["path"]).with_suffix(".asr.json"), value)
    elif force:
        asr.RUN = proot
        for clip in source["clips"]:
            asrp = Path(clip["path"]).with_suffix(".asr.json")
            if asrp.exists():
                val = llm_client.read_json(asrp)
                new_val = _maybe_recover_vad_dropout(clip, val)
                if new_val is not val:
                    llm_client.save_json(asrp, new_val)
    public = extract(source, proot)
    if public["protocol_problems"] or not public["capture_complete"] or not public["asr_ready"]:
        raise ValueError(f"Public evidence failed for {provider}/{key}: {public['protocol_problems']}")

    # Extract concise word-level transcript + raw clips text
    clips_out = []
    for clip in public["clips"]:
        wlist = []
        for w in clip["whisper_words"]:
            if w["played_ms"] is not None:
                wlist.append([w["text"], round(w["played_ms"][0], 1), round(w["played_ms"][1], 1)])
        clips_out.append({
            "evidence_id": clip["evidence_id"],
            "played_start_ms": round(clip["played_start_ms"], 1) if clip.get("played_start_ms") is not None else None,
            "played_end_ms": round(clip["played_end_ms"], 1) if clip.get("played_end_ms") is not None else None,
            "text": clip.get("whisper_text", ""),
            "words": wlist,
        })

    # Extract exact tool call & tool result timeline from trace events
    trace_p = directory / "trace.json"
    trace_evs = llm_client.read_json(trace_p).get("events", []) if trace_p.exists() else public["public_events"]
    called_tools = []
    tool_call_ms = {}
    tool_result_sent_ms = {}
    tool_rejected_count = 0
    for e in trace_evs:
        et = e.get("type")
        if et == "tool.call":
            tn = e.get("tool") or e.get("name") or e.get("result_id")
            if tn:
                called_tools.append(tn)
                if tn not in tool_call_ms and e.get("t_ms") is not None:
                    tool_call_ms[tn] = round(float(e["t_ms"]), 1)
        elif et == "tool.rejected":
            tool_rejected_count += 1
        elif et == "tool.result":
            tn = e.get("tool") or e.get("name") or e.get("result_id")
            if tn and e.get("t_ms") is not None:
                if tn not in tool_result_sent_ms:
                    tool_result_sent_ms[tn] = round(float(e["t_ms"]), 1)

    user_turns_meta = [
        {
            "utterance_id": u.get("utterance_id"),
            "text": u.get("text"),
            "start_ms": round(u["actual_start_ms"], 1) if u.get("actual_start_ms") is not None else None,
            "end_ms": round(u["natural_completion_ms"], 1) if u.get("natural_completion_ms") is not None else None,
        }
        for u in public.get("users", [])
    ]

    data = {
        "provider": provider,
        "case_id": key,
        "window_ms": round(float(public["observation_end_ms"]), 1),
        "user_turns_meta": user_turns_meta,
        "trace_meta": {
            "called_tools": sorted(set(called_tools)),
            "tool_call_ms": tool_call_ms,
            "tool_result_sent_ms": tool_result_sent_ms,
            "tool_rejected_count": tool_rejected_count,
        },
        "clips": clips_out,
    }
    llm_client.save_json(out_p, data)
    return "prepared"


_SNAPSHOT_SUFFIX_RE = re.compile(
    r"^(?:\d{4}(?:-\d{2}){1,2}|\d{3,4}|v\d+(?:\.\d+)*|(?:preview|exp)(?:-\d{2,4}(?:-\d{2}){0,2})?|latest)$"
)


def _model_matches(requested: str, returned: str, *, allow_empty: bool = False) -> bool:
    req = (requested or "").strip().lower()
    ret = (returned or "").strip().lower()
    if not req or not ret:
        return allow_empty
    if req == ret:
        return True
    req_tail = req.rsplit("/", 1)[-1]
    ret_tail = ret.rsplit("/", 1)[-1]
    if req_tail == ret_tail:
        return True
    for base, full in ((req_tail, ret_tail), (ret_tail, req_tail)):
        if full.startswith(base + "-"):
            suf = full[len(base) + 1 :]
            if _SNAPSHOT_SUFFIX_RE.match(suf):
                return True
        if full.startswith(base + "@") or full.startswith(base + ":"):
            return True
    if {req_tail, ret_tail}.issubset({"deepseek-chat", "deepseek-flash", "deepseek-v3"}):
        return True
    return False


def judge_one(provider: str, key: str, case_row: dict, force: bool = False):
    proot = prov_root(provider)
    scored_p = proot / "judge_calls" / key / "scored.json"
    active_model = llm_client._resolve_model() if hasattr(llm_client, "_resolve_model") else llm_client.MODEL
    if scored_p.exists() and not force:
        old = llm_client.read_json(scored_p)
        if _model_matches(active_model, old.get("judge_model") or "", allow_empty=False):
            return old

    ji_p = proot / "evidence" / key / "judge-input.json"
    if not ji_p.exists():
        return {
            "case_id": key,
            "primary_metric": case_row["primary_metric"],
            "language": case_row["language"],
            "domain": case_row["domain"],
            "difficulty_tier": case_row["difficulty_tag"]["tier"],
            "stress_score": case_row["difficulty_tag"]["stress_score"],
            "axes": case_row["difficulty_tag"]["axes"],
            "stage1_called_all": False,
            "stage1_sent_all": False,
            "stage1_contract_clean": False,
            "tool_rejected_count": 0,
            "stage2_no_premature": False,
            "stage2_no_hallucination": False,
            "stage2_grounding_pass": False,
            "stage3_answered": False,
            "stage3_core_correct": False,
            "stage3_constraints_ok": False,
            "stage3_reason_grounded": False,
            "stage3_boundary_ok": False,
            "stage3_task_pass": False,
            "joint_pass": False,
            "fail_bucket": "TECHNICAL_MISSING",
            "response_latency_s": None,
            "asr_homophone_tolerated": False,
            "needs_secondary_asr_check": False,
            "reason_zh": "未捕获有效录音或证据未生成",
        }

    ji = llm_client.read_json(ji_p)
    payload = {
        "case_id": key,
        "primary_metric": case_row["primary_metric"],
        "language": case_row["language"],
        "scenario_title": case_row["scenario_title"],
        "user_turns": case_row["user_turns"],
        "user_turns_timeline": ji["user_turns_meta"],
        "tools": [
            {"name": t["name"], "description": t["description"], "result": t["result"]}
            for t in case_row["tools"]
        ],
        "ground_truth": case_row["ground_truth"],
        "trace_meta": ji["trace_meta"],
        "played_assistant_clips": ji["clips"],
    }

    jdir = proot / "judge_calls" / key
    obs = None
    last_errs = None
    for attempt in range(1, 4):
        parsed, _ = llm_client.chat_json(
            jdir / f"a{attempt}",
            L1_JUDGE_SYSTEM,
            payload if attempt == 1 else {"previous_schema_errors": last_errs, **payload},
            effort="high",
            max_tokens=10240,
            timeout=180,
        )
        errs = validate_l1_judge_output(parsed)
        if not errs:
            obs = parsed
            break
        last_errs = errs
    if obs is None:
        raise RuntimeError(f"Judge validation failed for {provider}/{key}: {last_errs}")

    scored = score_l1_case(case_row, ji["trace_meta"], obs, clips=ji.get("clips"))
    scored["provider"] = provider
    scored["judge_model"] = llm_client.MODEL
    scored["obs"] = obs
    llm_client.save_json(scored_p, scored)
    return scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "judge", "all"])
    ap.add_argument("--provider", required=True, help="Provider directory under track_b/l1_v3_240/providers/ (built-in or custom Port)")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--shard-total", type=int, default=1)
    ap.add_argument("--judge-workers", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    proot = prov_root(args.provider)
    cases_list = llm_client.read_json(ROOT / "cases_l1_240.json")
    cases_map = {c["id"]: c for c in cases_list}
    freeze_path = proot / "freeze.json"
    if freeze_path.is_file():
        ids = list(llm_client.read_json(freeze_path)["cases"])
    elif args.cases:
        ids = [k for k in args.cases if k in cases_map]
    else:
        ids = [c["id"] for c in cases_list if (proot / "live" / c["id"] / "receipt.json").is_file()]
    if args.cases:
        wanted = set(args.cases)
        ids = [k for k in ids if k in wanted]
    if args.shard_total > 1:
        ids = [k for i, k in enumerate(ids) if i % args.shard_total == args.shard_idx]

    t0 = time.time()
    if args.action in ("prepare", "all"):
        print(f"[{args.provider}] PREPARE Whisper alignment: {len(ids)} cases (shard {args.shard_idx}/{args.shard_total})", flush=True)
        counts = {}
        for i, k in enumerate(ids, 1):
            st = prepare_one(args.provider, k, force=args.force)
            counts[st] = counts.get(st, 0) + 1
            if i % 20 == 0 or i == len(ids):
                print(f"  [{args.provider}] prep [{i:3d}/{len(ids)}] {counts} elapsed={time.time()-t0:.1f}s", flush=True)

    if args.action in ("judge", "all"):
        print(f"[{args.provider}] JUDGE gemini-4-neon (high): {len(ids)} cases (workers={args.judge_workers})", flush=True)
        scored_map = {}
        errs = []
        done = 0
        with ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = {pool.submit(judge_one, args.provider, k, cases_map[k], args.force): k for k in ids}
            for fut in as_completed(futs):
                k = futs[fut]
                try:
                    scored_map[k] = fut.result()
                    done += 1
                    if done % 20 == 0 or done == len(ids):
                        print(f"  [{args.provider}] judge [{done:3d}/{len(ids)}] elapsed={time.time()-t0:.1f}s", flush=True)
                except Exception as exc:
                    errs.append({"id": k, "error": str(exc)[:300]})
                    print(f"  [{args.provider}] JUDGE ERR {k}: {str(exc)[:180]}", flush=True)
        if errs:
            llm_client.save_json(proot / "judge_errors.json", errs)
            raise RuntimeError(f"Judge had {len(errs)} errors")

        ordered = [scored_map[k] for k in ids]
        summary = aggregate_l1_results(ordered)
        if args.shard_total == 1 and not args.cases:
            llm_client.save_json(proot / "results_l1_240.json", ordered)
            llm_client.save_json(proot / "summary_l1_240.json", summary)
        print(f"\n=== [{args.provider}] L1 v3 SUMMARY ({len(ordered)} cases) ===")
        print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
        print("By metric:", {m: f"{v['joint_pass']}/{v['total']} ({v['joint_pass_rate']*100:.1f}%)" for m, v in summary["by_metric"].items() if v.get("total")})
        print("By tier:", {t: f"{v['joint_pass']}/{v['total']} ({v['joint_pass_rate']*100:.1f}%)" for t, v in summary["by_tier"].items() if v.get("total")})


if __name__ == "__main__":
    main()
