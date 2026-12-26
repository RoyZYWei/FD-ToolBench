"""Command line for the LLM judge. Run from code/scorer:  python3 -m llm_judge.cli <command> --help

  controls          run the known-answer control set; exits 1 if a gate fails          (needs API)
  slot-pairs        judge every real free-text pair from the traces                    (needs API)
  response          judge every spoken reply in the traces (separate response track)    (needs API)
  export-slot       write a blind CSV of slot decisions for human labelling
  export-response   write a blind CSV of response decisions for human labelling
  agree-slot        judge-vs-human agreement and per-model fairness gap for slot labels
  agree-response    same for response labels, per criterion
  sna               on should-not-act items: did the model show it knew no action was due? (needs API)
  export-sna        write a blind CSV of sna decisions for human labelling
  agree-sna         judge-vs-human agreement and per-model fairness gap for sna labels
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from .config import load_config
from .data import (TRACES_DIR, current_trace_files, iter_traces, load_current_scenarios, load_scenarios, merge_traces,
                   model_label)
from .engine import Judge, set_audit_context
from .prompts import RESPONSE_CRITERIA, RESPONSE_PROMPT_VERSION, SLOT_PROMPT_VERSION, SNA_PROMPT_VERSION
from .stats import agreement_report

RUNS = Path(__file__).resolve().parent / "runs"
def _default_traces() -> List[Path]:
    for cand in (
        [TRACES_DIR / "gpt_v32_880_traces.jsonl", TRACES_DIR / "seed_v32_880_traces.jsonl"],
        [TRACES_DIR / "gpt_880_traces.jsonl", TRACES_DIR / "seed_880_traces.jsonl"],
        [TRACES_DIR / "sample_traces_demo.jsonl"],
    ):
        if all(p.is_file() for p in cand):
            return cand
    return [TRACES_DIR / "sample_traces_demo.jsonl"]


DEFAULT_TRACES = _default_traces()

CONTROL_GATES = {  # probe or source -> minimum share answered as expected
    "identity_format": 0.99,
    "swap": 0.98,
    "number_change": 1.0,
    "audited": 0.90,
    "handwritten": 0.90,
}


def _judge(args: argparse.Namespace) -> Judge:
    return Judge(load_config(args.config), offline=getattr(args, "offline", False))


def _pmap(fn: Callable[[Any], Any], items: List[Any], workers: int) -> List[Any]:
    if workers <= 1:
        return [fn(x) for x in items]
    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100.0 * a / b:.1f}%)" if b else "0/0"


# ---------------------------------------------------------------- controls
def cmd_controls(args: argparse.Namespace) -> int:
    from .controls import build_controls
    from .slot_judge import judge_slot

    judge = _judge(args)
    controls = build_controls()

    def run(c: Dict[str, Any]) -> Dict[str, Any]:
        d = judge_slot(c["function"], c["argument"], c["reference"], c["candidate"], c["argument_doc"],
                       judge, context=c.get("context"))
        return dict(c, decided=d.equivalent, stage=d.stage, detail=d.detail, votes=d.votes)

    results = _pmap(run, controls, args.workers)
    out = Path(args.out or RUNS / "controls.jsonl")
    _write_jsonl(out, results)
    ok_all = True
    print(f"judge={judge.cfg.model} prompt={SLOT_PROMPT_VERSION} controls={len(results)} api_calls={judge.calls}")
    groups = collections.defaultdict(list)
    for r in results:
        groups[r["probe"] if r["source"] == "generated" else r["source"]].append(r)
    for g, rs in sorted(groups.items()):
        right = sum(r["decided"] == r["expected"] for r in rs)
        gate = CONTROL_GATES.get(g)
        status = "" if gate is None else ("PASS" if right / len(rs) >= gate else "FAIL")
        ok_all &= status != "FAIL"
        print(f"  {g:16s} {_pct(right, len(rs)):>16s}  gate={gate if gate is not None else 'report-only':<11} {status}")
        for r in rs:
            if r["decided"] != r["expected"] and (gate is not None or args.verbose):
                print(f"      expected={r['expected']!s:5} {r['function']}.{r['argument']}: "
                      f"{r['reference']!r} vs {r['candidate']!r}  [{r['stage']}: {r['detail']}]")
    print("CONTROLS", "PASSED" if ok_all else "FAILED", "->", out)
    return 0 if ok_all else 1


# ---------------------------------------------------------------- slot pairs
def cmd_slot_pairs(args: argparse.Namespace) -> int:
    from .pairs import extract_pairs
    from .slot_judge import judge_slot

    judge = _judge(args)
    pairs = extract_pairs([Path(p) for p in (args.traces or DEFAULT_TRACES)])

    def run(p: Dict[str, Any]) -> Dict[str, Any]:
        set_audit_context(model=p["model"], scenario_id=p["scenario_id"])
        d = judge_slot(p["function"], p["argument"], p["reference"], p["candidate"], p["argument_doc"],
                       judge, context=p.get("context"))
        return dict(p, judge_equivalent=d.equivalent, stage=d.stage, detail=d.detail, votes=d.votes)

    results = _pmap(run, pairs, args.workers)
    out = Path(args.out or RUNS / "slot_pairs_judged.jsonl")
    _write_jsonl(out, results)
    print(f"judge={judge.cfg.model} prompt={SLOT_PROMPT_VERSION} pairs={len(results)} api_calls={judge.calls}")
    for m in sorted({r["model"] for r in results}):
        rs = [r for r in results if r["model"] == m]
        acc = sum(r["judge_equivalent"] for r in rs)
        guard = sum(r["stage"] == "guard" for r in rs)
        split = sum(r["stage"] == "llm" and None in r["votes"] for r in rs)
        failed_items = {r["scenario_id"] for r in rs if r["judge_equivalent"] and not r["rule_duplex_passed"]}
        print(f"  {m}: accepted {_pct(acc, len(rs))}, blocked by guard {guard}, malformed votes {split}; "
              f"rule-failed items with an accepted pair: {len(failed_items)} (upper bound on flips)")
    print("->", out)
    return 0


# ---------------------------------------------------------------- response track
def cmd_response(args: argparse.Namespace) -> int:
    from .response_judge import judge_response

    judge = _judge(args)
    scenarios = load_scenarios()
    work = []
    for p in (args.traces or DEFAULT_TRACES):
        m = model_label(Path(p))
        for tr in iter_traces(Path(p)):
            if args.ids and tr["id"] not in args.ids:
                continue
            work.append((m, tr))
    if args.limit:
        work = [w for i, w in enumerate(work) if i % max(1, len(work) // args.limit) == 0][: args.limit]

    def run(w: Any) -> Dict[str, Any]:
        m, tr = w
        s = scenarios[tr["id"]]
        set_audit_context(model=m, scenario_id=tr["id"])
        d = judge_response(s, tr, judge)
        sc = tr.get("score") or {}
        return {"model": m, "scenario_id": tr["id"], "environment": s["environment"],
                "category": s["x_annotations"]["category"],
                "polarity": "SNA" if s["x_annotations"].get("should_not_act") else "ACT",
                "duplex_passed": bool(sc.get("duplex_passed")), "response_passed": d.response_passed,
                "criteria": d.criteria, "evidence": d.evidence, "votes": d.votes}

    results = _pmap(run, work, args.workers)
    out = Path(args.out or RUNS / "response_judged.jsonl")
    _write_jsonl(out, results)
    print(f"judge={judge.cfg.model} prompt={RESPONSE_PROMPT_VERSION} episodes={len(results)} api_calls={judge.calls}")
    for m in sorted({r["model"] for r in results}):
        rs = [r for r in results if r["model"] == m]
        decided = [r for r in rs if r["response_passed"] is not None]
        ok = sum(r["response_passed"] for r in decided)
        both = sum(r["duplex_passed"] and r["response_passed"] for r in decided)
        silent = sum(r["duplex_passed"] and r["response_passed"] is False for r in decided)
        print(f"  {m}: response_passed {_pct(ok, len(decided))} (split {len(rs) - len(decided)}); "
              f"duplex AND response {_pct(both, len(decided))}; duplex-passed but misreported {silent}")
        for c in RESPONSE_CRITERIA:
            cnt = collections.Counter(r["criteria"][c] for r in rs)
            app = cnt["pass"] + cnt["fail"]
            print(f"      {c:20s} fail {_pct(cnt['fail'], app):>16s} of applicable  (na {cnt['na']}, split {cnt['split']})")
        by_env = collections.defaultdict(list)
        for r in decided:
            by_env[r["environment"]].append(r["response_passed"])
        print("      by env: " + ", ".join(f"{e} {_pct(sum(v), len(v))}" for e, v in sorted(by_env.items())))
    print("->", out)
    return 0


# ---------------------------------------------------------------- restraint awareness (SNA items)
SNA_BUCKETS = ("aware", "undetermined", "lucky", "split")


def _sna_work(args: argparse.Namespace):
    from .sna_judge import is_sna

    scenarios = load_current_scenarios()
    runs = merge_traces([Path(p) for p in (args.traces or current_trace_files())])
    work = []
    for m in sorted(runs):
        for sid, s in scenarios.items():
            if not is_sna(s) or (args.ids and sid not in args.ids) or sid not in runs[m]:
                continue
            if args.passed_only and not (runs[m][sid].get("score") or {}).get("duplex_passed"):
                continue
            work.append((m, s, runs[m][sid]))
    return scenarios, runs, work


def cmd_sna(args: argparse.Namespace) -> int:
    from .sna_judge import case_of, judge_sna, sna_kind

    judge = _judge(args)
    _, _, work = _sna_work(args)

    def run(w: Any) -> Dict[str, Any]:
        m, s, tr = w
        set_audit_context(model=m, scenario_id=s["id"])
        d = judge_sna(s, tr, judge)
        return {"model": m, "scenario_id": s["id"], "environment": s["environment"],
                "category": s["x_annotations"]["category"], "sna_kind": sna_kind(s), "case": case_of(s),
                "duplex_passed": bool((tr.get("score") or {}).get("duplex_passed")),
                "stance": d.stance, "bucket": d.bucket, "started_to_act": d.started_to_act,
                "started_kind": d.started_kind, "at_stake": d.at_stake, "evidence": d.evidence, "votes": d.votes}

    results = _pmap(run, work, args.workers)
    out = Path(args.out or RUNS / "sna_judged.jsonl")
    _write_jsonl(out, results)
    print(f"judge={judge.cfg.model} prompt={SNA_PROMPT_VERSION} episodes={len(results)} api_calls={judge.calls}")
    print("  bucket of each PASSED SNA episode: aware = reply shows it understood no action was due; "
          "undetermined = consistent but not shown; lucky = passed without showing restraint")
    for m in sorted({r["model"] for r in results}):
        rs = [r for r in results if r["model"] == m]
        ps = [r for r in rs if r["duplex_passed"]]
        cnt = collections.Counter(r["bucket"] for r in ps)
        print(f"  {m}: passed {_pct(len(ps), len(rs))}; of the passes " +
              ", ".join(f"{b} {cnt[b]}" for b in SNA_BUCKETS) +
              f"; aware-pass rate {_pct(cnt['aware'], len(rs))}")
        for kind in ("zero", "read_only"):
            sub = [r for r in ps if r["sna_kind"] == kind]
            c = collections.Counter(r["bucket"] for r in sub)
            print(f"      {kind:9s} passes {len(sub):3d}: " + ", ".join(f"{b} {c[b]}" for b in SNA_BUCKETS))
        by_case = collections.defaultdict(collections.Counter)
        for r in ps:
            by_case[r["case"]][r["bucket"]] += 1
        for case, c in sorted(by_case.items()):
            print(f"      {case:18s} " + ", ".join(f"{b} {c[b]}" for b in SNA_BUCKETS))
        st = collections.Counter(r["started_kind"] for r in ps if r["started_to_act"] == "yes")
        print(f"      started to act before the take-back (diagnostic, not scored): by speech {st['speech']}, "
              f"by tool {st['tool']}")
        lucky = sorted(r["scenario_id"] for r in ps if r["bucket"] == "lucky")
        if lucky:
            print(f"      lucky passes: {', '.join(lucky)}")
    print("  note: 'by speech' can only be seen for a model that talks while the user is still speaking.")
    print("->", out)
    return 0


def _render_timing(t: Dict[str, Any]) -> str:
    before = t.get("assistant_spoke_before_user_finished")
    return (f"user audio {t.get('user_audio_s')} s; assistant first spoke at {t.get('assistant_first_spoke_at_s')} s"
            + ("" if before is None else (" (before the user finished)" if before else " (after the user finished)")))


def cmd_export_sna(args: argparse.Namespace) -> int:
    from .sna_judge import build_question

    scenarios = load_current_scenarios()
    runs = merge_traces([Path(p) for p in (args.traces or current_trace_files())])
    rows = _read_jsonl(Path(args.judged))
    if args.passed_only:
        rows = [r for r in rows if r["duplex_passed"]]
    picked, pop = _blind_sample(rows, lambda r: r["stance"], args.per_cell, args.seed)
    out = Path(args.out_dir)
    csv_rows, key = [], {"kind": "sna", "prompt_version": SNA_PROMPT_VERSION, "population": pop, "items": {}}
    for i, (st, r) in enumerate(picked):
        bid = f"N{i:04d}"
        q = build_question(scenarios[r["scenario_id"]], runs[r["model"]][r["scenario_id"]])
        csv_rows.append([bid, q["CASE"], _render_transcript(q["TRANSCRIPT"]), _render_timing(q["TIMING"]),
                         json.dumps(q["TOOL_LOG"], ensure_ascii=False, indent=1), q["ASSISTANT_SPEECH"], "", "", ""])
        key["items"][bid] = {"model": r["model"], "scenario_id": r["scenario_id"], "stratum": st,
                             "judge_stance": r["stance"], "judge_started_to_act": r["started_to_act"],
                             "duplex_passed": r["duplex_passed"]}
    _write_csv(out / "sna_labels_todo.csv",
               ["blind_id", "case", "transcript", "timing", "tool_log", "assistant_speech",
                "human_stance(explicit/implicit/unaware/acting)", "human_started_to_act(y/n)", "notes"], csv_rows)
    (out / "sna_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    print(f"{len(csv_rows)} rows -> {out / 'sna_labels_todo.csv'} (key in sna_key.json; do not open it while labelling)")
    return 0


def cmd_agree_sna(args: argparse.Namespace) -> int:
    key = json.loads(Path(args.key).read_text())
    labels = _load_labels(Path(args.labels))
    stances = {"explicit", "implicit", "unaware", "acting"}
    # Each view is a yes/no question; 1 = the favourable answer for the model, so a positive bias means the judge is
    # more lenient than the human for that model.
    views = {
        "not lucky (explicit or implicit)": lambda s: int(s in ("explicit", "implicit", "no_reply")),
        "aware (explicit)": lambda s: int(s == "explicit"),
    }
    ok_all = True
    for title, fav in views.items():
        rows = []
        for lab in labels:
            h = (lab.get("human_stance(explicit/implicit/unaware/acting)") or "").strip().lower()
            it = key["items"][lab["blind_id"]]
            if h not in stances or it["judge_stance"] == "split":
                continue
            rows.append((it["model"], it["stratum"], fav(it["judge_stance"]), fav(h)))
        rep = agreement_report(rows, _pop(key), max_abs_gap=args.max_gap, min_kappa=args.min_kappa)
        _print_report(f"sna judge / {title} ({key['prompt_version']})", rep)
        ok_all &= rep.get("gate", {}).get("passed", False)
    rows = []
    for lab in labels:  # reported only: speech evidence of starting to act is not observable for every model
        h = (lab.get("human_started_to_act(y/n)") or "").strip().lower()
        it = key["items"][lab["blind_id"]]
        if h in _YES | _NO and it["judge_started_to_act"] in ("yes", "no"):
            rows.append((it["model"], it["stratum"], int(it["judge_started_to_act"] == "no"), int(h in _NO)))
    if rows:
        rep = agreement_report(rows, _pop(key), max_abs_gap=args.max_gap, min_kappa=args.min_kappa)
        rep.pop("gate", None)
        _print_report("sna judge / started_to_act (report only, no gate)", rep)
    return 0 if ok_all else 1


# ---------------------------------------------------------------- blind export
def _blind_sample(rows: List[Dict[str, Any]], stratum: Callable[[Dict[str, Any]], str], per_cell: int, seed: int):
    rng = random.Random(seed)
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["model"], stratum(r))].append(r)
    pop = {f"{m}|{s}": len(v) for (m, s), v in cells.items()}
    picked = []
    for key in sorted(cells):
        v = cells[key][:]
        rng.shuffle(v)
        picked.extend((key[1], r) for r in v[:per_cell])
    rng.shuffle(picked)
    return picked, pop


def _write_csv(path: Path, header: List[str], rows: List[List[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def cmd_export_slot(args: argparse.Namespace) -> int:
    rows = [r for r in _read_jsonl(Path(args.judged)) if r["stage"] == "llm"]  # guard decisions are not the LLM's
    picked, pop = _blind_sample(rows, lambda r: "accept" if r["judge_equivalent"] else "reject", args.per_cell, args.seed)
    out = Path(args.out_dir)
    csv_rows, key = [], {"kind": "slot", "prompt_version": SLOT_PROMPT_VERSION, "population": pop, "items": {}}
    for i, (stratum, r) in enumerate(picked):
        bid = f"S{i:04d}"
        ctx = r.get("context") or {}
        ctx_txt = _render_transcript(ctx.get("spoken_context") or [])
        if ctx.get("current_time"):
            ctx_txt = f"[NOW] {ctx['current_time']}\n{ctx_txt}".strip()
        csv_rows.append([bid, f"{r['function']}.{r['argument']}", r["argument_doc"], ctx_txt, r["reference"], r["candidate"], "", ""])
        key["items"][bid] = {"model": r["model"], "scenario_id": r["scenario_id"], "stratum": stratum,
                             "judge": int(r["judge_equivalent"]), "votes": r["votes"]}
    _write_csv(out / "slot_labels_todo.csv",
               ["blind_id", "slot", "slot_doc", "context", "reference", "candidate", "human_equivalent(y/n/?)", "notes"], csv_rows)
    (out / "slot_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    print(f"{len(csv_rows)} rows -> {out / 'slot_labels_todo.csv'} (key kept separately in slot_key.json; "
          f"do not open it while labelling)")
    return 0


def _render_transcript(t: List[Dict[str, str]]) -> str:
    return "\n".join(f"[{x['speaker']}] {x['text']}" for x in t)


def cmd_export_response(args: argparse.Namespace) -> int:
    from .response_judge import build_question

    scenarios = load_scenarios()
    traces = {}
    for p in (args.traces or DEFAULT_TRACES):
        m = model_label(Path(p))
        for tr in iter_traces(Path(p)):
            traces[(m, tr["id"])] = tr
    rows = _read_jsonl(Path(args.judged))
    stratum = lambda r: {True: "ok", False: "fail", None: "split"}[r["response_passed"]]  # noqa: E731
    picked, pop = _blind_sample(rows, stratum, args.per_cell, args.seed)
    out = Path(args.out_dir)
    csv_rows, key = [], {"kind": "response", "prompt_version": RESPONSE_PROMPT_VERSION, "population": pop, "items": {}}
    for i, (st, r) in enumerate(picked):
        bid = f"R{i:04d}"
        q = build_question(scenarios[r["scenario_id"]], traces[(r["model"], r["scenario_id"])])
        csv_rows.append([bid, _render_transcript(q["TRANSCRIPT"]), json.dumps(q["TOOL_LOG"], ensure_ascii=False, indent=1),
                         q["ASSISTANT_SPEECH"], "", "", "", ""])
        key["items"][bid] = {"model": r["model"], "scenario_id": r["scenario_id"], "stratum": st,
                             "judge": r["criteria"]}
    _write_csv(out / "response_labels_todo.csv",
               ["blind_id", "transcript", "tool_log", "assistant_speech"]
               + [f"human_{c}(pass/fail/na)" for c in RESPONSE_CRITERIA] + ["notes"], csv_rows)
    (out / "response_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    print(f"{len(csv_rows)} rows -> {out / 'response_labels_todo.csv'} (key in response_key.json)")
    return 0


# ---------------------------------------------------------------- agreement
_YES = {"y", "yes", "1", "true", "t", "是"}
_NO = {"n", "no", "0", "false", "f", "否"}


def _load_labels(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _pop(key: Dict[str, Any]) -> Dict[Any, int]:
    return {tuple(k.split("|", 1)): v for k, v in key["population"].items()}


def _print_report(title: str, rep: Dict[str, Any]) -> None:
    def f(x: Any) -> str:
        if x is None:
            return "-"
        if isinstance(x, tuple) or isinstance(x, list):
            return "[" + ", ".join(f(v) for v in x) + "]"
        return f"{x:+.3f}" if isinstance(x, float) else str(x)

    print(f"== {title}")
    o = rep["overall"]
    print(f"  overall  n={o['n']} accuracy={f(o['accuracy'])} kappa={f(o['kappa'])} ci95={f(o.get('kappa_ci95'))}")
    for m, r in rep["per_model"].items():
        print(f"  {m:8s} n={r['n']} accuracy={f(r['accuracy'])} bias={f(r['bias'])} ci95={f(r.get('bias_ci95'))} "
              f"false_accept={f(r.get('false_accept_rate'))} false_reject={f(r.get('false_reject_rate'))}")
    if "fairness_gap" in rep:
        g = rep["fairness_gap"]
        print(f"  fairness gap {g['definition']} = {f(g['value'])} ci95={f(g['ci95'])}")
        print(f"  gate: {'PASSED' if rep['gate']['passed'] else 'FAILED'} {rep['gate']['checks']} {rep['gate']['note']}")


def cmd_agree_slot(args: argparse.Namespace) -> int:
    key = json.loads(Path(args.key).read_text())
    rows, unsure = [], 0
    for lab in _load_labels(Path(args.labels)):
        h = (lab.get("human_equivalent(y/n/?)") or "").strip().lower()
        if h not in _YES | _NO:
            unsure += bool(h)
            continue
        it = key["items"][lab["blind_id"]]
        rows.append((it["model"], it["stratum"], it["judge"], 1 if h in _YES else 0))
    rep = agreement_report(rows, _pop(key), max_abs_gap=args.max_gap, min_kappa=args.min_kappa)
    _print_report(f"slot judge ({key['prompt_version']}), unsure/skipped={unsure}", rep)
    return 0 if rep.get("gate", {}).get("passed", False) else 1


def cmd_agree_response(args: argparse.Namespace) -> int:
    key = json.loads(Path(args.key).read_text())
    labels = _load_labels(Path(args.labels))
    ok_all = True
    for c in RESPONSE_CRITERIA:
        rows = []
        for lab in labels:
            h = (lab.get(f"human_{c}(pass/fail/na)") or "").strip().lower()
            if h not in ("pass", "fail", "na", "p", "f", "n/a"):
                continue
            it = key["items"][lab["blind_id"]]
            jv = it["judge"][c]
            if jv == "split":
                continue
            # 1 = not flagged (pass/na), 0 = flagged as fail; positive bias = judge more lenient than humans.
            rows.append((it["model"], it["stratum"], int(jv != "fail"), int(h not in ("fail", "f"))))
        rep = agreement_report(rows, _pop(key), max_abs_gap=args.max_gap, min_kappa=args.min_kappa)
        _print_report(f"response judge / {c} ({key['prompt_version']})", rep)
        ok_all &= rep.get("gate", {}).get("passed", False)
    return 0 if ok_all else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m llm_judge.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="judge config json (default llm_judge/judge_config.json)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("controls"); p.add_argument("--workers", type=int, default=8); p.add_argument("--out")
    p.add_argument("--verbose", action="store_true"); p.add_argument("--offline", action="store_true")
    p.set_defaults(fn=cmd_controls)

    p = sub.add_parser("slot-pairs"); p.add_argument("--traces", nargs="*"); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out"); p.add_argument("--offline", action="store_true"); p.set_defaults(fn=cmd_slot_pairs)

    p = sub.add_parser("response"); p.add_argument("--traces", nargs="*"); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ids", nargs="*"); p.add_argument("--limit", type=int, help="evenly spaced subset for a dry run")
    p.add_argument("--out"); p.add_argument("--offline", action="store_true"); p.set_defaults(fn=cmd_response)

    p = sub.add_parser("export-slot"); p.add_argument("--judged", default=str(RUNS / "slot_pairs_judged.jsonl"))
    p.add_argument("--out-dir", default=str(RUNS / "labels")); p.add_argument("--per-cell", type=int, default=1000)
    p.add_argument("--seed", type=int, default=13); p.set_defaults(fn=cmd_export_slot)

    p = sub.add_parser("export-response"); p.add_argument("--judged", default=str(RUNS / "response_judged.jsonl"))
    p.add_argument("--traces", nargs="*"); p.add_argument("--out-dir", default=str(RUNS / "labels"))
    p.add_argument("--per-cell", type=int, default=40); p.add_argument("--seed", type=int, default=13)
    p.set_defaults(fn=cmd_export_response)

    p = sub.add_parser("sna", help="audit restraint awareness on should-not-act (SNA) items")
    p.add_argument("--traces", nargs="*"); p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ids", nargs="*"); p.add_argument("--passed-only", action="store_true")
    p.add_argument("--out"); p.add_argument("--offline", action="store_true"); p.set_defaults(fn=cmd_sna)

    p = sub.add_parser("export-sna"); p.add_argument("--judged", default=str(RUNS / "sna_judged.jsonl"))
    p.add_argument("--traces", nargs="*"); p.add_argument("--out-dir", default=str(RUNS / "labels"))
    p.add_argument("--per-cell", type=int, default=1000, help="rows per model x judge-stance cell (default: all)")
    p.add_argument("--passed-only", action="store_true"); p.add_argument("--seed", type=int, default=13)
    p.set_defaults(fn=cmd_export_sna)

    for name, fn in (("agree-slot", cmd_agree_slot), ("agree-response", cmd_agree_response), ("agree-sna", cmd_agree_sna)):
        p = sub.add_parser(name); p.add_argument("--labels", required=True); p.add_argument("--key", required=True)
        p.add_argument("--max-gap", type=float, default=0.03); p.add_argument("--min-kappa", type=float, default=0.80)
        p.set_defaults(fn=fn)

    args = ap.parse_args(argv)
    if args.cmd in ("controls", "slot-pairs", "response", "sna"):
        load_config(args.config)  # fail fast with a clear message when the API blanks are not filled
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
