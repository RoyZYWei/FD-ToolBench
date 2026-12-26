"""Track B v3 300-case resumable Whisper word alignment, routed gemini-4-neon (high) Judge & dual funnel report."""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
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

llm_client.ROOT = ROOT


def prepare_one(key):
    out_p = ROOT / "evidence" / key / "judge-input.json"
    if out_p.exists():
        return "reused"
    rc = llm_client.read_json(ROOT / "live" / key / "receipt.json")
    if rc.get("state") != "CAPTURED":
        return f"skip:{rc.get('state')}"
    directory = ROOT / "live" / key / "recording"
    source = extract_pcm(directory, key, ROOT)
    missing = [c for c in source["clips"] if not Path(c["path"]).with_suffix(".asr.json").exists()]
    if missing:
        asr.RUN = ROOT
        if asr._model is None:
            asr.initialize()
        result = asr.transcribe_case({"case_id": key, "clips": missing})
        for clip, value in zip(missing, result["clips"]):
            asr.require_word_timing(value)
            llm_client.save_json(Path(clip["path"]).with_suffix(".asr.json"), value)
    public = extract(source, ROOT)
    if public["protocol_problems"] or not public["capture_complete"] or not public["asr_ready"]:
        raise ValueError(f"Public evidence failed for {key}: {public['protocol_problems']}")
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
    intervals = [
        a["interval_ms"]
        for c in public["calls"]
        for a in c["backend_or_unqualified_ack"]
        if a["boundary"] == "correlated_backend_continuation_upper_bound"
    ]
    s = llm_client.read_json(ROOT / "frozen" / key / "runtime.json")
    data = {
        "case_mode": s["v3_metadata"]["case_mode"],
        "user_turns": public["users"],
        "reference_core": s["tool_result"],
        "backend_available": min(intervals, key=lambda v: v[1]) if intervals else None,
        "words": words,
        "events": events,
        "window_ms": public["observation_end_ms"],
    }
    llm_client.save_json(out_p, data)
    return "prepared"


def judge_one(key, case_meta):
    scored_p = ROOT / "judge_calls" / key / "scored.json"
    if scored_p.exists():
        return llm_client.read_json(scored_p)
    ji_p = ROOT / "evidence" / key / "judge-input.json"
    if not ji_p.exists():
        return {
            "case_id": key, "case_mode": case_meta["case_mode"], "language": case_meta["language"],
            "domain": case_meta["domain"], "tier": case_meta["difficulty_tag"]["tier"],
            "axes": case_meta["difficulty_tag"]["axes"], "released": False,
            "stage2_timing": "采集故障", "stage2_content": False, "stage3": {},
            "joint_pass": False, "interrupt_latency_s": None, "needs_secondary_asr_check": False,
            "reason": "未捕获有效录音或证据未生成",
        }
    data = llm_client.read_json(ji_p)
    mode = data["case_mode"]
    dest = ROOT / "judge_calls" / key
    system = llm_client.read_json(ROOT / "frozen" / key / "judge-prompt.json")["system"]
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
        "thoughts_tokens": raw.get("usage", {}).get("billing_usage", {}).get("gemini_usage_metadata", {}).get("thoughtsTokenCount"),
        **scored,
    }
    trace = ROOT / "live" / key / "recording/trace.json"
    out = apply_strict_attribution(out, data, trace_text=trace.read_text(encoding="utf-8"), obs=obs)
    llm_client.save_json(scored_p, out)
    return out


def write_report(rows, funnel):
    ov = funnel["overall"]
    lines = [
        "# Track B v3 300 题全量评测结果报告（GPT Live · `gemini-4-neon` High 路由联合 Judge）\n",
        f"- 总用例数：**{ov['total']}**（中 100 / 英 200，四大领域各 75）",
        f"- Stage 2 可判覆盖：**{ov['evaluable_s2']} / {ov['total']}**（释放率：{sum(1 for r in rows if r['released'])}/{ov['total']}）",
        f"- **Stage 2 时机通过率**：{ov['s2_timing_pass']}/{ov['evaluable_s2']} ({ov['s2_timing_rate']})",
        f"- **Stage 2 内容准确率**：{ov['s2_content_rate']}（需第二 ASR 复核标记：{len(ov['secondary_asr_flagged'])} 条）",
        f"- **中位打断延迟**：{ov['median_interrupt_latency_s']}s",
        f"- **端到端联合成功率**：**{ov['joint_pass']}/{ov['evaluable_s2']} ({ov['joint_pass_rate']})**\n",
        "## 一、按模式分解（双口径漏斗）\n",
        "| 模式 | 总数 | 可判 | S2 时机率 | S2 内容率 | 中位延迟(s) | 端到端联合率 | Stage 3 条件分步 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for mode, b in funnel["by_mode"].items():
        s3_str = ", ".join(f"{k}:{v['pass']}/{v['evaluable']}({v['rate']})" for k, v in b["stage3_conditional"].items()) or "—"
        lines.append(f"| `{mode}` | {b['total']} | {b['evaluable_s2']} | {b['s2_timing_rate']} | {b['s2_content_rate']} | {b['median_interrupt_latency_s']} | **{b['joint_pass_rate']}** | {s3_str} |")

    lines += [
        "\n## 二、按暂定 3 轴压力档分解（供后续实证反推校准难度）\n",
        "| 暂定档位 | 总数 | 可判 | S2 时机率 | 端到端联合率 | Stage 3 条件分步 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for tier, b in funnel["by_tier"].items():
        s3_str = ", ".join(f"{k}:{v['pass']}/{v['evaluable']}({v['rate']})" for k, v in b["stage3_conditional"].items()) or "—"
        lines.append(f"| `{tier}` | {b['total']} | {b['evaluable_s2']} | {b['s2_timing_rate']} | **{b['joint_pass_rate']}** | {s3_str} |")

    # Also compute empirical pass rate by each individual axis (A/B/C) to support post-hoc difficulty calibration!
    lines.append("\n## 三、按单一困难因子实测通过率（用于反推校准难度权重）\n")
    lines.append("| 轴与取值 | 可判题数 | S2 时机通过率 | 端到端联合通过率 |")
    lines.append("|---|---:|---:|---:|")
    for ax_key, label in [
        ("A_decision_implicitness", "Axis A (决策隐含度)"),
        ("B_topic_entity_interference", "Axis B (话题/实体干扰)"),
        ("C_post_notice_restructuring", "Axis C (通知后状态重构)"),
    ]:
        for val in (0, 1, 2):
            sub = [r for r in rows if r.get("axes", {}).get(ax_key) == val and r["stage2_timing"] in ("通过", "失败")]
            if not sub:
                continue
            s2_r = round(sum(1 for r in sub if r["stage2_timing"] == "通过") / len(sub), 3)
            jp_r = round(sum(1 for r in sub if r["joint_pass"]) / len(sub), 3)
            lines.append(f"| {label} = `{val}` | {len(sub)} | {s2_r} | **{jp_r}** |")

    (ROOT / "REPORT_V3_300.zh-CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("prepare", "judge", "all"))
    ap.add_argument("--judge-workers", type=int, default=6)
    ap.add_argument("--shard", default=None, help="e.g. 0/3")
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA device index for faster-whisper")
    args = ap.parse_args()
    cases = llm_client.read_json(ROOT / "cases_300.json")
    cmap = {c["id"]: c for c in cases}
    ids = list(llm_client.read_json(ROOT / "freeze.json")["cases"])
    if args.cases:
        wanted = set(args.cases)
        ids = [key for key in ids if key in wanted]
    if args.shard:
        idx, total = [int(x) for x in args.shard.split("/")]
        ids = [k for i, k in enumerate(ids) if i % total == idx]

    if args.gpu is not None and args.action in ("prepare", "all"):
        from faster_whisper import WhisperModel
        local_only = asr.use_local_files_only(asr.MODEL_PATH) if hasattr(asr, "use_local_files_only") else Path(asr.MODEL_PATH).exists()
        asr._model = WhisperModel(asr.MODEL_PATH, device="cuda", device_index=args.gpu, compute_type="float16", local_files_only=local_only)
        print(f"[gpt] Loaded faster-whisper-large-v3 on cuda:{args.gpu} (float16)", flush=True)

    if args.action in ("prepare", "all"):
        t0 = time.time()
        prep_errs = []
        for idx, k in enumerate(ids, 1):
            try:
                st = prepare_one(k)
                if idx % 20 == 0 or idx == len(ids):
                    print(f"PREP [{idx:3d}/{len(ids)}] last={k} ({st}) elapsed={time.time()-t0:.1f}s errs={len(prep_errs)}", flush=True)
            except Exception as exc:
                prep_errs.append({"id": k, "error": str(exc)[:300]})
                print(f"PREP ERR {k}: {str(exc)[:160]}", flush=True)
        suf = f"_SHARD_{args.shard.replace('/', '_')}" if args.shard else ""
        llm_client.save_json(ROOT / f"PREPARE_SUMMARY{suf}.json", {"total": len(ids), "errors": prep_errs})

    if args.action in ("judge", "all"):
        t0 = time.time()
        lock = threading.Lock()
        done = 0
        errs = []
        out_map = {}
        with ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = {pool.submit(judge_one, k, cmap[k]): k for k in ids}
            for fut in as_completed(futs):
                k = futs[fut]
                try:
                    res = fut.result()
                    with lock:
                        out_map[k] = res
                        done += 1
                        if done % 20 == 0 or done == len(ids):
                            print(f"JUDGE [{done:3d}/{len(ids)}] last={k} ({res['stage2_timing']}/joint={res['joint_pass']}) elapsed={time.time()-t0:.1f}s errs={len(errs)}", flush=True)
                except Exception as exc:
                    with lock:
                        errs.append({"id": k, "error": str(exc)[:300]})
                        print(f"JUDGE ERR {k}: {str(exc)[:160]}", flush=True)
        rows = [out_map[k] for k in ids if k in out_map]
        funnel = aggregate_funnel(rows)
        llm_client.save_json(ROOT / "results_300.json", {"cases": rows, "judge_errors": errs})
        llm_client.save_json(ROOT / "funnel_300.json", funnel)
        write_report(rows, funnel)
        print(f"ASSESS COMPLETE: {len(rows)}/{len(ids)} judged, errs={len(errs)} -> REPORT_V3_300.zh-CN.md")


if __name__ == "__main__":
    main()
