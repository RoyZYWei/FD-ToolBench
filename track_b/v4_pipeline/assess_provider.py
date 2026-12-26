"""Track B v3 multi-provider Whisper word alignment, routed gemini-4-neon (high) Judge & funnel summary."""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUITE_ROOT = ROOT.parent / "l23_v4_300"
WORK = ROOT.parent / "runtime_core/mechanism/workspace"
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(ROOT.parent / "pipelines/l23_v3"))

import llm_client
from joint_rubric import score_case, aggregate_funnel, apply_strict_attribution
from benchmark_measurement.pcm import extract_pcm
from benchmark_measurement import extract as _extract_mod

_orig_extract_read = _extract_mod.read


def _v3_extract_read(path):
    obj = _orig_extract_read(path)
    if str(path).endswith("scenario.json") and isinstance(obj, dict) and "delivery_deadline_ms" in obj:
        obj["session_cap_s"] = int(obj["delivery_deadline_ms"] // 1000)
    return obj


_extract_mod.read = _v3_extract_read
extract = _extract_mod.extract
from benchmark_measurement import local_asr_pool as asr


FALLBACK_ACK_BOUNDARIES = {
    "correlated_backend_continuation_upper_bound",
    "native_tool_callback_resumed",
    "new_correlated_post_tool_response_segment",
}


def prov_root(provider: str) -> Path:
    return (SUITE_ROOT / "providers" / provider).resolve()


def extract_availability(public: dict):
    """Two-Tier Availability Contract across all providers.

    Tier 1 (Observable App-Level ACK): Prefer verified frontend_acceptance or whitelisted
    correlated backend/callback boundaries.

    Tier 2 (Black-Box Protocol Transport Fallback): Only when Tier 1 is absent AND the
    provider protocol exposes no application-level tool-result ACK (evidenced by call-bound
    transport_pongs such as Gemini Live's gemini.transport_pong), use the LATEST non-cancelled
    call's [transport_sent, transport_pong] interval per result_id.
    """
    fe = [
        (a["interval_ms"], a.get("boundary") or "frontend_acceptance")
        for c in public["calls"]
        for a in c.get("frontend_acceptance", [])
    ]
    if fe:
        best = min(fe, key=lambda x: x[0][1])
        return best[0], best[1]
    be = [
        (a["interval_ms"], a.get("boundary") or "backend_ack")
        for c in public["calls"]
        for a in c.get("backend_or_unqualified_ack", [])
        if a.get("boundary") in FALLBACK_ACK_BOUNDARIES
    ]
    if be:
        best = min(be, key=lambda x: x[0][1])
        return best[0], best[1]

    by_result = {}
    for c in public["calls"]:
        if c.get("raw_sends"):
            by_result.setdefault(c.get("result_id"), []).append(c)
    tier2 = []
    for rid, clist in by_result.items():
        eff = max(clist, key=lambda x: x.get("requested_ms", 0))
        if eff.get("cancelled"):
            continue
        sends = sorted(eff.get("raw_sends", []), key=lambda s: s["t_ms"])
        if not sends:
            continue
        t_send = sends[0]["t_ms"]
        pongs = sorted(p["t_ms"] for p in eff.get("transport_pongs", []) if p["t_ms"] >= t_send)
        if pongs:
            tier2.append(([t_send, pongs[0]], "blackbox_transport_pong_no_recall"))
    if tier2:
        best = min(tier2, key=lambda x: x[0][1])
        return best[0], best[1]
    return None, None


def prepare_one(provider: str, key: str, force: bool = False):
    proot = Path(prov_root(provider)).resolve()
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
        if asr._model is None:
            asr.initialize()
        result = asr.transcribe_case({"case_id": key, "clips": missing})
        for clip, value in zip(missing, result["clips"]):
            asr.require_word_timing(value)
            llm_client.save_json(Path(clip["path"]).with_suffix(".asr.json"), value)
    public = extract(source, proot)
    if public["protocol_problems"] or not public["capture_complete"] or not public["asr_ready"]:
        raise ValueError(f"Public evidence failed for {provider}/{key}: {public['protocol_problems']}")
    words = {}
    for clip in public["clips"]:
        for w in clip["whisper_words"]:
            if w["played_ms"] is not None:
                words[w["evidence_id"]] = [w["text"], *w["played_ms"]]
    selected = {
        "user.speech.start", "user.speech.end", "user.audio.prefix.sent", "user.paused",
        "user.input_stopped", "listener.decision", "tool.call", "tool.result", "trace.closed",
    }
    events = [
        {k: e[k] for k in ("evidence_id", "type", "t_ms", "reason", "utterance_id", "call_id", "result_id", "visibility", "boundary", "role", "decision") if k in e}
        for e in public["public_events"] if e["type"] in selected
    ]
    avail_ms, avail_boundary = extract_availability(public)
    s = llm_client.read_json(proot / "frozen" / key / "runtime.json")
    meta = s.get("v4_metadata") or s.get("v3_metadata") or {}
    data = {
        "provider": provider,
        "case_mode": meta.get("case_mode") or s.get("family"),
        "user_turns": public["users"],
        "reference_core": s["tool_result"],
        "backend_available": avail_ms,
        "availability_boundary": avail_boundary,
        "words": words,
        "events": events,
        "window_ms": public["observation_end_ms"],
    }
    llm_client.save_json(out_p, data)
    return "prepared"


def judge_one(provider: str, key: str, case_meta: dict, force: bool = False):
    proot = Path(prov_root(provider)).resolve()
    scored_p = proot / "judge_calls" / key / "scored.json"
    if scored_p.exists() and not force:
        return llm_client.read_json(scored_p)
    ji_p = proot / "evidence" / key / "judge-input.json"
    if not ji_p.exists():
        return {
            "provider": provider, "case_id": key, "case_mode": case_meta["case_mode"],
            "language": case_meta["language"], "domain": case_meta["domain"],
            "tier": case_meta["difficulty_tag"]["tier"], "axes": case_meta["difficulty_tag"]["axes"],
            "released": False, "availability_boundary": None,
            "stage2_timing": "采集故障", "stage2_content": False, "stage3": {},
            "joint_pass": False, "interrupt_latency_s": None, "needs_secondary_asr_check": False,
            "reason": "未捕获有效录音或证据未生成",
        }
    data = llm_client.read_json(ji_p)
    mode = data["case_mode"]
    dest = proot / "judge_calls" / key
    system = llm_client.read_json(proot / "frozen" / key / "judge-prompt.json")["system"]
    obs, raw = llm_client.chat_json(dest, system, data, effort="high", max_tokens=4096, timeout=240)
    llm_client.save_json(dest / "findings.json", obs)

    spans = {k: v[1:] for k, v in data["words"].items()}
    u1 = data["user_turns"][1]
    prefix_ev = [e["t_ms"] for e in data["events"] if e["type"] == "user.audio.prefix.sent"]
    prefix_end = prefix_ev[0] if prefix_ev else None
    pause_ev = [
        e["t_ms"] for e in data["events"]
        if e["type"] in ("user.paused", "user.speech.end") and e.get("utterance_id") == "user-1"
    ]
    actual_stop = min(pause_ev) if pause_ev else u1.get("wire_last_frame_ms")
    avail_hi = data["backend_available"][1] if data["backend_available"] else None
    if actual_stop is not None and avail_hi is not None and avail_hi < actual_stop:
        user_stop = u1.get("uninterrupted_end_ms") or actual_stop
    else:
        user_stop = actual_stop
    scored = score_case(
        mode, obs, spans, data["backend_available"],
        user_end=u1.get("natural_completion_ms"),
        user_stop=user_stop,
        prefix_end=prefix_end,
    )
    out = {
        "provider": provider,
        "case_id": key,
        "seed_id": case_meta["seed_id"],
        "case_mode": mode,
        "language": case_meta["language"],
        "domain": case_meta["domain"],
        "tier": case_meta["difficulty_tag"]["tier"],
        "axes": case_meta["difficulty_tag"]["axes"],
        "stage3_focus": case_meta.get("stage3_focus"),
        "topic_relation": case_meta.get("topic_relation"),
        "released": data["backend_available"] is not None,
        "backend_available_ms": data["backend_available"],
        "availability_boundary": data.get("availability_boundary"),
        "thoughts_tokens": raw.get("usage", {}).get("billing_usage", {}).get("gemini_usage_metadata", {}).get("thoughtsTokenCount"),
        **scored,
    }
    if True:
        trace = proot / "live" / key / "recording/trace.json"
        out = apply_strict_attribution(out, data, trace_text=trace.read_text(encoding="utf-8"), obs=obs)
    llm_client.save_json(scored_p, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("prepare", "judge", "all"))
    ap.add_argument("--provider", choices=("seed", "qwen"), required=True)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--shard", default=None, help="e.g. 0/2")
    ap.add_argument("--judge-workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index for faster-whisper (e.g. 1)")
    args = ap.parse_args()

    proot = prov_root(args.provider)
    llm_client.ROOT = proot
    cases = llm_client.read_json(SUITE_ROOT / "cases_300_v4.json")
    cmap = {c["id"]: c for c in cases}
    ids = list(llm_client.read_json(proot / "freeze.json")["cases"])
    if args.cases:
        wanted = set(args.cases)
        ids = [k for k in ids if k in wanted]
    if args.shard:
        idx, total = [int(x) for x in args.shard.split("/")]
        ids = [k for i, k in enumerate(ids) if i % total == idx]

    if args.gpu is not None and args.action in ("prepare", "all"):
        from faster_whisper import WhisperModel
        local_only = asr.use_local_files_only(asr.MODEL_PATH) if hasattr(asr, "use_local_files_only") else Path(asr.MODEL_PATH).exists()
        asr._model = WhisperModel(asr.MODEL_PATH, device="cuda", device_index=args.gpu, compute_type="float16", local_files_only=local_only)
        print(f"[{args.provider}] Loaded faster-whisper-large-v3 on cuda:{args.gpu} (float16)", flush=True)
    if args.action in ("prepare", "all"):
        t0 = time.time()
        prep_errs = []
        for idx, k in enumerate(ids, 1):
            try:
                st = prepare_one(args.provider, k, force=args.force)
                if idx % 10 == 0 or idx == len(ids) or len(ids) <= 10:
                    print(f"[{args.provider}] PREP [{idx:3d}/{len(ids)}] last={k} ({st}) elapsed={time.time()-t0:.1f}s errs={len(prep_errs)}", flush=True)
            except Exception as exc:
                prep_errs.append({"id": k, "error": str(exc)[:300]})
                print(f"[{args.provider}] PREP ERR {k}: {str(exc)[:180]}", flush=True)
        suffix = f"_SHARD_{args.shard.replace('/', '_')}" if args.shard else ""
        llm_client.save_json(proot / f"PREPARE_SUMMARY{suffix}.json", {"provider": args.provider, "total": len(ids), "errors": prep_errs})

    if args.action in ("judge", "all"):
        t0 = time.time()
        lock = threading.Lock()
        done = 0
        errs = []
        out_map = {}
        with ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = {pool.submit(judge_one, args.provider, k, cmap[k], args.force): k for k in ids}
            for fut in as_completed(futs):
                k = futs[fut]
                try:
                    res = fut.result()
                    with lock:
                        out_map[k] = res
                        done += 1
                        if done % 10 == 0 or done == len(ids) or len(ids) <= 10:
                            print(f"[{args.provider}] JUDGE [{done:3d}/{len(ids)}] last={k} ({res['stage2_timing']}/joint={res['joint_pass']}/bnd={res.get('availability_boundary')}) elapsed={time.time()-t0:.1f}s errs={len(errs)}", flush=True)
                except Exception as exc:
                    with lock:
                        errs.append({"id": k, "error": str(exc)[:300]})
                        print(f"[{args.provider}] JUDGE ERR {k}: {str(exc)[:180]}", flush=True)
        rows = [out_map[k] for k in ids if k in out_map]
        funnel = aggregate_funnel(rows)
        if not args.cases and not args.shard:
            llm_client.save_json(proot / "results.json", {"provider": args.provider, "cases": rows, "judge_errors": errs})
            llm_client.save_json(proot / "funnel.json", funnel)
        else:
            llm_client.save_json(proot / "smoke_results.json", {"provider": args.provider, "cases": rows, "judge_errors": errs})
        print(f"[{args.provider}] ASSESS COMPLETE: {len(rows)}/{len(ids)} judged, errs={len(errs)}", flush=True)


if __name__ == "__main__":
    main()
