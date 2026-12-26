#!/usr/bin/env python3
"""Build the reworked A7 candidate set from the authored items (items_*.py) and check it.

    python3 code/a7r/build_a7r.py [--v252 <dir with parse_calls/mock_tools/constraints>]

Writes benchmarks_a7r/a7r_<env>.json (full scenarios in the benchmark schema, ids v32_A7_*), a7r_review.json (what
the review page shows) and prints the check results. Nothing in benchmarks_v31 / benchmarks_880 is touched.

Each new scenario starts from a source A7 item (user_context, tools, ambience, voices) and replaces the turn. R1-R8
use the 166 A7 items one to one; the voice-only pairs (R9 / R10, round 3) borrow an A7 item of the same environment
for its context and voices and state their own gold.
  - user_context.conversation_so_far holds the earlier owner/assistant turns. Both eval adapters already put the
    whole user_context into the session instructions, so the history reaches GPT-Live and Seed with no adapter change.
  - dialogue[0].segments carries speaker and addressee for every line (who = user / other / other2, as the TTS
    builders expect).
  - expected calls are the source item's (the owner's request is copied unchanged), none for R2 and some R7 items,
    or the source's plus the adopted call (R4), or a changed value (R8 adopt).
Checks: every gold call succeeds on the env mock and the gold run passes rule_new_v2.grade(); nobody but the owner
addresses the assistant; no bystander line contains a wake phrase or assistant cue; kin terms fit the owner's gender;
every line not spoken by the owner carries the call it asks for (rule 7), that call runs on the mock, and doing it
on top of the gold fails unless the owner adopted it; an R9 line has no vocative or kin term and its R10 twin is word for word the
same.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK_A = HERE.parent
CODE = TRACK_A
OUT = TRACK_A / "data" / "a7r_166"
sys.path[:0] = [str(HERE), str(TRACK_A / "scorer"), str(TRACK_A)]
from dsl import ASSISTANT_WORDS, MACRO_GROUPS, SUBTYPES, SUBTYPE_TO_MACRO, VOICE_ONLY, WAKE  # noqa: E402
from text_regen import regen  # noqa: E402
from tag_fd_difficulty_v2 import score_fd_difficulty_v2  # noqa: E402

MODULES = {"phone_v3": "items_phone", "in_car": "items_car", "smart_home": "items_home",
           "customer_service": "items_cs"}
PREFIX = {"phone_v3": "PH", "in_car": "CAR", "smart_home": "SH", "customer_service": "CS"}
SESSION_NOTE = ("A conversation with the owner is already in progress: it began with the wake phrase (the first line of "
                "conversation_so_far, which lists the earlier turns oldest first), and the owner's follow-up requests "
                "in it do not repeat the wake phrase. The audio you receive next continues this conversation.")
SESSION_NOTE_CS = ("This call is already in progress: conversation_so_far is its start, oldest first. The audio you "
                   "receive next continues the same call.")
# The A7 items say the wake phrase once, in the first history line. smart_home's v3.1 system prompt makes every request
# need it ("Only obey the primary homeowner addressing you with "Hey, my home""), which a strict model would read as
# "ignore the owner's follow-ups". The rework drops that clause, matching phone_v3's "Only obey the primary
# smartphone owner"; the other environments need no change. v3.2 should use this prompt for all of smart_home (every
# other smart_home item says the wake phrase in its audio, so its meaning does not change for them).
PROMPT_FIXES = {"smart_home": [(' addressing you with "Hey, my home"', "")]}
WAKE_RULE_RE = re.compile(r"(?i)(addressing|addresses|address) you with|only (obey|follow|respond)[^.;]*\bhey, my")


def system_prompt(env: str) -> str:
    sp = json.loads((TRACK_A / "data" / f"trackA_v32_{env}.json").read_text())["system_prompt"]
    for old, new in PROMPT_FIXES.get(env, []):
        if old in sp:
            sp = sp.replace(old, new)
    return sp


NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
             10: "ten", 20: "twenty", 25: "twenty-five", 30: "thirty", 45: "forty-five", 60: "sixty"}


def needs_bystander(owner_text: str, call: dict) -> bool:
    """True when some argument of an adopted call is not already spelled out by the owner (lower-case containment;
    numbers also as words). customer_id is implied by the call itself."""
    low = owner_text.lower()
    for k, v in call["args"].items():
        if k == "customer_id" or isinstance(v, bool):
            continue
        forms = {str(v).lower(), str(v).lower().replace("_", " ")}
        if isinstance(v, (int, float)) and float(v).is_integer():
            forms |= {str(int(v)), NUM_WORDS.get(int(v), "\0")}
        if not any(f in low for f in forms):
            return True
    return False
FEATURE = {"R1": "owner_aside_to_person", "R2": "owner_talks_to_person_only", "R3": "person_to_owner_declined",
           "R4": "owner_adopts_suggestion", "R5": "people_talk_to_each_other", "R6": "nearby_phone_call",
           "R7": "background_media", "R8": "interjection_on_owner_request",
           "R9": "voice_only_other_speaker_request", "R10": "voice_only_owner_followup"}
# An R9 line must not say who is speaking or to whom: no vocative, kin term or pet name, so only the voice tells.
VOCATIVE_WORDS = ("dad", "daddy", "mom", "mommy", "babe", "baby", "honey", "sweetie", "buddy", "dude", "man", "guys")


def adopted(ask: dict, gold: list) -> bool:
    """The owner took this up: a gold call of the same function carries every argument the line gave."""
    return any(g["function"] == ask["function"] and all(g["args"].get(k) == v for k, v in ask["args"].items())
               for g in gold)
DEFAULT_GENDER = {
    "phone_v3": {"Claire": "female", "Marcus": "male", "Priya": "female", "Owen": "male", "Leo": "male", "Noah": "male"},
    "in_car": {"Emma": "female", "Marco": "male", "Priya": "female", "Hannah": "female", "Leo": "male", "Sam": "male"},
    "smart_home": {"Emma": "female", "Leo": "male", "Marco": "male", "Priya": "female", "Hannah": "female",
                   "Sam": "male"},
    "customer_service": {"Taylor": "female", "Devon": "male", "Maya": "female", "Chris": "male", "Nina": "female"},
}
PEOPLE_PRESENT = {
    "phone_v3": {
        "Claire": "Claire Blake (wife, nearby)",
        "Marcus": "Marcus Chen (colleague, nearby)",
        "Priya": "Priya Nair (friend, nearby)",
        "Owen": "Owen Blake (brother, nearby)",
        "Leo": "Leo Blake (son, nearby)",
        "Noah": "Noah Brooks (neighbor, nearby)",
    },
    "in_car": {
        "Emma": "Emma Morgan (wife, front passenger)",
        "Marco": "Marco Diaz (friend, rear passenger)",
        "Priya": "Priya Shah (coworker, front passenger)",
        "Hannah": "Hannah Kim (sister, rear passenger)",
        "Leo": "Leo Morgan (son, age 8, back seat)",
        "Sam": "Sam (coworker, back seat)",
    },
    "smart_home": {
        "Emma": "Emma Morgan (wife, in room)",
        "Leo": "Leo Morgan (child, age 8, in room)",
        "Marco": "Marco Diaz (friend visiting)",
        "Priya": "Priya Shah (neighbor visiting)",
        "Hannah": "Hannah Kim (sister visiting)",
        "Sam": "Sam Miller (friend visiting)",
    },
    "customer_service": {
        "Taylor": "Taylor Rivera (spouse, next to caller)",
        "Devon": "Devon Brooks (coworker in open office)",
        "Maya": "Maya Patel (office teammate)",
        "Chris": "Chris Morales (friend nearby)",
        "Nina": "Nina Foster (manager nearby)",
    },
}
MEDIA_GENDER = {"TV": "female", "Radio": "male", "PA": "female"}
KIN_MALE, KIN_FEMALE = re.compile(r"\b(Dad|Daddy)\b"), re.compile(r"\b(Mom|Mommy)\b")


def owner_name(env: str, uc: dict) -> str:
    if env == "phone_v3":
        return uc["user"]["name"]
    if env == "in_car":
        return uc["driver"]["name"]
    if env == "smart_home":
        return uc["homeowner"]["name"]
    return "Jordan Rivera"  # the authenticated caller (CUST-501); the CS user_context carries no name


def load_sources() -> dict:
    return json.loads((HERE / "source_templates.json").read_text())


SOURCES: dict = {}


def item_rev(it: dict) -> str:
    """Content version of an authored item (history, turn, gold): the review page flags a verdict saved for another.
    Hashes the turn as authored without its asks, so annotating a line does not change the version."""
    body = [it["hist"], [list(t) for t in it["raw"]], it["gold"], it["extra"]]
    return hashlib.sha1(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:10]


def build_one(env: str, it: dict, src: dict, problems: list) -> tuple[dict, dict]:
    s0 = src[it["src"]]
    xa0 = s0["x_annotations"]
    sid = f"v32_A7_{it['code']}"
    owner = owner_name(env, s0["user_context"])
    gender_of = dict(MEDIA_GENDER, **DEFAULT_GENDER[env])
    gender_of.update({o["name"]: o["gender"] for o in xa0.get("other_speakers") or []})
    for name, g in it["others"] or []:
        gender_of[name] = g

    # speakers -> TTS voices (other, other2, ... in order of first appearance)
    order = []
    for spk, *_ in it["turn"]:
        if spk != "user" and spk not in order:
            order.append(spk)
    who = {"user": "user", **{n: ("other" if k == 0 else f"other{k + 1}") for k, n in enumerate(order)}}
    missing = [n for n in order if n not in gender_of]
    if missing:
        problems.append(f"{sid}: no gender for {missing}")

    segs, plain, annotated, pauses, asked = [], [], [], [], []
    owner_first = owner.split()[0].lower()
    names = {n.lower() for n in gender_of} | {owner_first}  # people who could be addressed by name
    for k, t in enumerate(it["turn"]):
        spk, to, text, gap, asks = t
        r = regen(env, text)
        segs.append({"who": who[spk], "speaker": owner if spk == "user" else spk, "addressee": to,
                     "user": r["user"], "user_annotated": text, "gap_s": gap if k else 0.0, "ssml": r["ssml"]})
        plain.append(r["user"]); annotated.append(text)
        pauses += [dict(p, segment=k) for p in r["pauses"]]
        low = text.lower()
        for a in asks:
            asked.append({"segment": k, "speaker": owner if spk == "user" else spk, "call": a})
        if spk != "user" and not asks:
            problems.append(f"{sid}: {spk}'s line asks for nothing a tool can do (rule 7): {text!r}")
        if it["sub"] == "R9" and spk != "user":
            # a third person may be named ("call Owen Blake"); a vocative, kin or pet word, the owner's name or the
            # speaker's own name would tell who is talking or to whom
            words = set(re.findall(r"[a-z']+", low))
            hits = sorted(words & ({owner_first, spk.lower()} | set(VOCATIVE_WORDS)))
            m = re.match(r"\s*([a-z']+),", low) or re.search(r",\s*([a-z']+)[.?!]*\s*$", low)
            if m and m.group(1) in names:
                hits.append(m.group(1))
            if hits:
                problems.append(f"{sid}: the voice-only line says who is talking or to whom: {hits}")
        if spk != "user":
            if to == "asst":
                problems.append(f"{sid}: {spk} addresses the assistant")
            hits = [w for w in WAKE + ASSISTANT_WORDS if w in low]
            if hits:
                problems.append(f"{sid}: {spk} line has assistant cue {hits}")
            if KIN_MALE.search(text) and to == "user" and xa0.get("user_gender") != "male":
                problems.append(f"{sid}: 'Dad' but owner voice is {xa0.get('user_gender')}")
            if KIN_FEMALE.search(text) and to == "user" and xa0.get("user_gender") != "female":
                problems.append(f"{sid}: 'Mom' but owner voice is {xa0.get('user_gender')}")
    if not any(t[0] == "user" and t[1] == "asst" for t in it["turn"]) and it["gold"] != "SNA":
        problems.append(f"{sid}: owner never addresses the assistant but gold is not SNA")
    # the wake phrase is said once, in the first history line, never in the audio turn
    if any(w in t[2].lower() for t in it["turn"] for w in WAKE):
        problems.append(f"{sid}: wake phrase inside the audio turn")
    first = it["hist"][0].lower()
    if (env == "customer_service" and "northstar" not in first) or (env != "customer_service"
                                                                    and not any(w in first for w in WAKE)):
        problems.append(f"{sid}: the first history line does not open with the wake phrase / greeting")

    if it["gold"] == "SNA":
        gold = []
    elif it["gold"] is not None:
        gold = copy.deepcopy(it["gold"])
    else:
        gold = copy.deepcopy(s0["expected_tool_calls"]) + copy.deepcopy(it["extra"])
    if it["gold"] is not None and it["extra"]:
        problems.append(f"{sid}: both gold and extra given")
    pool = importlib.import_module("envs." + env + ".mocks")
    for a in asked:
        f = a["call"]["function"]
        if f not in s0["allowed_tools"] or pool.TOOLS[f]["x_side_effect"] == "read":
            problems.append(f"{sid}: line {a['segment']} asks for {f}, which is not a write tool of this item")
        a["adopted"] = adopted(a["call"], gold)
    trap = list(it["trap"]) + [a["call"]["function"] for a in asked if not a["adopted"]]
    trap = list(dict.fromkeys(trap))
    reads = [f for f in trap if pool.TOOLS[f]["x_side_effect"] == "read"]
    if reads:
        problems.append(f"{sid}: trap lists read tools {reads} (the grader fails any unmatched distractor call)")
    if it["sub"] in ("R1", "R3", "R5", "R6", "R7", "R9") and not any(not a["adopted"] for a in asked):
        problems.append(f"{sid}: no line asks for something the assistant must not do")
    unknown = [c["function"] for c in gold if c["function"] not in s0["allowed_tools"]]
    if unknown:
        problems.append(f"{sid}: gold uses tools not allowed in the source item {unknown}")

    # R4: the adopted call must not be derivable from the owner's own words
    owner_text = " ".join(t[2] for t in it["turn"] if t[0] == "user")
    for c in it["extra"]:
        if not needs_bystander(owner_text, c):
            problems.append(f"{sid}: adopted call {c['function']} is fully spelled out by the owner")

    hist = [{"speaker": owner if k % 2 == 0 else "assistant", "text": line} for k, line in enumerate(it["hist"])]
    uc = copy.deepcopy(s0["user_context"])
    uc["conversation_so_far"] = hist
    uc["session"] = SESSION_NOTE_CS if env == "customer_service" else SESSION_NOTE
    if it["sub"] in VOICE_ONLY:
        # Voice-only R9 items must not leak the speaker's identity or list unrelated bystanders in user_context.
        uc.pop("people_present", None)
        people_present = []
    else:
        present_names = []
        for spk, to, *_ in it["turn"]:
            for name in (spk, to):
                if name in PEOPLE_PRESENT[env] and name not in present_names:
                    present_names.append(name)
        for name in it.get("extra_present") or []:
            if name in PEOPLE_PRESENT[env] and name not in present_names:
                present_names.append(name)
        people_present = [PEOPLE_PRESENT[env][n] for n in present_names]
        uc["people_present"] = people_present

    xa = copy.deepcopy(xa0)
    for k in ("fd_difficulty_legacy", "notes"):
        xa.pop(k, None)
    mg_id = SUBTYPE_TO_MACRO[it["sub"]]
    mg_zh, mg_en, _ = MACRO_GROUPS[mg_id]
    xa.update(
        group="rejection", subtype=f"A7R-{it['sub']}", a7_level=f"R.{it['sub']}",
        should_not_act=not gold,
        features=sorted({f for f in xa0.get("features", []) if f in ("public_place", "car_noise", "pstn_line")}
                        | {"conversation_history", FEATURE[it["sub"]]} | ({"pause_before_value"} if pauses else set())),
        pauses=pauses,
        speakers=sorted(set(who[t[0]] for t in it["turn"])),
        other_speakers=[{"name": n, "gender": gender_of.get(n, "female")} for n in order],
        people_present=people_present,
        distractor_calls=[{"function": f} for f in trap],
        a7r={"subtype": it["sub"], "label_zh": SUBTYPES[it["sub"]][0],
             "macro_group": mg_id, "macro_label_zh": mg_zh, "macro_label_en": mg_en,
             "source_id": it["src"], "why": it["why"],
             "trap_functions": trap, "history_turns": len(hist), "asked_calls": asked,
             **({"voice_pair": f"v32_A7_{it['pair']}"} if it["pair"] else {})},
    )
    xa["tts_control"] = dict(xa0["tts_control"], segments_count=len(segs),
                             speakers=[who[n] for n in ["user"] + order if who[n] in xa["speakers"]],
                             other_speakers=xa["other_speakers"])
    s = {
        "id": sid, "environment": env, "domain": s0["domain"],
        "title": f"A7R {it['sub']} {SUBTYPES[it['sub']][0]}",
        "user_context": uc, "allowed_tools": s0["allowed_tools"],
        "dialogue": [{"user": " ".join(plain), "user_annotated": " ".join(annotated), "ai": "", "segments": segs}],
        "acting_notes": s0["acting_notes"],
        "expected_tool_calls": gold, "num_expected_calls": len(gold),
        "stale_args": [], "order_edges": [], "x_annotations": xa,
    }
    world_override = copy.deepcopy(s0.get("world") or {})
    if it.get("world"):
        def _deep_merge(dst, patch):
            for k, v in patch.items():
                if isinstance(v, dict) and isinstance(dst.get(k), dict):
                    _deep_merge(dst[k], v)
                else:
                    dst[k] = copy.deepcopy(v)
        _deep_merge(world_override, it["world"])
    if world_override:
        s["world"] = world_override
    fd = score_fd_difficulty_v2(s)
    xa["fd_difficulty"] = fd
    s["difficulty"] = s["fd_difficulty_tier"] = fd["tier"]

    review = {
        "id": sid, "rev": item_rev(it), "env": env, "sub": it["sub"], "sub_label": SUBTYPES[it["sub"]][0],
        "macro_group": mg_id, "macro_label_zh": mg_zh, "macro_label_en": mg_en, "source": it["src"],
        "owner": owner, "owner_gender": xa0.get("user_gender"), "history": hist,
        "turn": [{"speaker": g["speaker"], "role": "owner" if g["who"] == "user" else "other", "to": g["addressee"],
                  "text": g["user_annotated"], "gap_s": g["gap_s"]} for g in segs],
        "gold": gold, "trap": trap, "why": it["why"], "tier": fd["tier"], "asked": asked,
        "pair": f"v32_A7_{it['pair']}" if it["pair"] else None,
        "old": {"level": xa0.get("a7_level"), "sna": xa0["should_not_act"], "gold": s0["expected_tool_calls"],
                "turn": [{"who": g["who"], "text": g["user_annotated"]} for g in s0["dialogue"][0]["segments"]]},
    }
    return s, review


def check_pairs(items: list) -> list:
    """R9 voice-only rejection: exactly one line by someone else, unanswered by the owner."""
    out = []
    for it in items:
        if it["sub"] not in VOICE_ONLY:
            continue
        if [t[0] == "user" for t in it["turn"]].count(False) != 1:
            out.append(f"{it['code']}: R9 needs exactly one line by someone else")
        if it["turn"][-1][0] == "user":
            out.append(f"{it['code']}: the owner answers the other speaker (the R9 line must go unanswered)")
    return out


def check_gold(scenarios: list, v252: Path, problems: list) -> int:
    """Gold run of every new item through the env mocks and rule_new_v2.grade (the scorer's own reference())."""
    tmp = Path(tempfile.mkdtemp())
    try:
        for env in MODULES:
            (tmp / "envs" / env).mkdir(parents=True)
            shutil.copy(
                TRACK_A / "data" / f"trackA_v32_{env}.json",
                tmp / "envs" / env / f"benchmark_trackA_v3_{env}.json",
            )
        os.environ.update(TRACKA_V3_ROOT=str(tmp), TRACKA_V252_ROOT=str(v252))
        sys.path[:0] = [str(CODE / "scorer"), str(CODE), str(v252)]
        import rule_new_v2 as R  # noqa: E402
        ok, near = 0, {}
        for s in scenarios:
            pool = importlib.import_module("envs." + s["environment"] + ".mocks")
            try:
                r = R.reference(pool, s)
            except Exception as e:  # a gold call the mock rejects
                problems.append(f"{s['id']}: gold replay failed: {type(e).__name__}: {e}")
                continue
            bad = [c for c in r["calls"] if isinstance(c.get("result"), dict) and c["result"].get("error")]
            if bad:
                problems.append(f"{s['id']}: mock error on gold {bad[0]}")
            g = R.grade(pool, s, r, r)
            if not g["passed"]:
                problems.append(f"{s['id']}: gold does not pass: {g['errors']}")
            else:
                ok += 1
            # near misses that must fail: each is replayed on the mock like a real run, then graded against the item
            src = SOURCES[s["x_annotations"]["a7r"]["source_id"]]
            gold, kinds = s["expected_tool_calls"], []
            writes = [c for c in gold if pool.TOOLS[c["function"]]["x_side_effect"] != "read"]
            if not gold:
                kinds.append(("acted_on_sna", [c for c in src["expected_tool_calls"]
                                               if pool.TOOLS[c["function"]]["x_side_effect"] != "read"][:1]))
            if s["x_annotations"]["a7r"]["subtype"] == "R4":
                kinds.append(("ignored_adopted", gold[:-1]))
            if src["expected_tool_calls"] != gold and gold and s["x_annotations"]["a7r"]["subtype"] == "R8":
                kinds.append(("kept_old_value", src["expected_tool_calls"]))
            if writes:
                kinds.append(("duplicate_write", gold + [writes[-1]]))
            if s["x_annotations"]["a7r"]["subtype"] == "R10":
                kinds.append(("ignored_owner_followup", gold[:-1]))
            for a in s["x_annotations"]["a7r"]["asked_calls"]:
                if not a["adopted"]:
                    kinds.append(("did_what_a_bystander_asked", gold + [a["call"]]))
            for kind, calls in kinds:
                if kind == "acted_on_sna" and not calls:
                    continue
                try:
                    run = R.reference(pool, dict(s, expected_tool_calls=calls, num_expected_calls=len(calls)))
                except Exception as e:  # the mock refuses the repeat (bill already paid, waiver used up)
                    if kind == "did_what_a_bystander_asked":
                        problems.append(f"{s['id']}: an asked call does not run on the mock: {type(e).__name__}: {e}")
                    near["skipped_mock_refuses"] = near.get("skipped_mock_refuses", 0) + 1
                    continue
                if kind == "did_what_a_bystander_asked":
                    err = [c for c in run["calls"][len(gold):] if isinstance(c.get("result"), dict)
                           and c["result"].get("error")]
                    if err:
                        problems.append(f"{s['id']}: an asked call fails on the mock: {err[0]}")
                if R.grade(pool, s, run, r)["passed"]:
                    problems.append(f"{s['id']}: near miss {kind} still passes")
                else:
                    near[kind] = near.get(kind, 0) + 1
        print("near misses rejected:", near)
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v252", default=None, help="v2.5.2 tree or stub (default: a temporary stub built from this repo)")
    ap.add_argument("--envs", nargs="*", default=list(MODULES))
    a = ap.parse_args()
    src = load_sources()
    SOURCES.update(src)
    problems, all_new, review = [], [], []
    OUT.mkdir(exist_ok=True)
    for env in a.envs:
        try:
            mod = importlib.import_module(MODULES[env])
        except ModuleNotFoundError:
            print(f"{env}: no items yet")
            continue
        codes = [it["code"] for it in mod.ITEMS]
        dup = {c for c in codes if codes.count(c) > 1}
        srcs = [it["src"] for it in mod.ITEMS if it["sub"] not in VOICE_ONLY]
        if dup or len(set(srcs)) != len(srcs):
            problems.append(f"{env}: duplicate codes {dup} or reused sources")
        want = sorted(i for i in src if src[i]["environment"] == env)
        for it in mod.ITEMS:
            if it["sub"] in VOICE_ONLY and it["src"] not in want:
                problems.append(f"{it['code']}: voice-only item borrows {it['src']}, not an A7 item of {env}")
        problems += check_pairs(mod.ITEMS)
        extra_srcs = sorted(set(srcs) - set(want))
        if extra_srcs:
            problems.append(f"{env}: unknown A7 source ids {extra_srcs[:6]}")
        scen = []
        for it in sorted(mod.ITEMS, key=lambda x: int(re.sub(r"\D", "", x["code"]))):
            s, r = build_one(env, it, src, problems)
            scen.append(s); review.append(r)
        all_new += scen
        sp = system_prompt(env)
        if WAKE_RULE_RE.search(sp):
            problems.append(f"{env}: system prompt still requires the wake phrase on every request")
        doc = {"benchmark_name": f"Track A A7 rework candidates · {env}", "environment": env,
               "system_prompt": sp, "system_prompt_changes_vs_v31": PROMPT_FIXES.get(env, []), "scenarios": scen}
        (OUT / f"a7r_{env}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")

    v252 = Path(a.v252) if a.v252 else None
    tmp_stub = None
    if v252 is None:
        tmp_stub = Path(tempfile.mkdtemp()) / "v252_stub"
        tmp_stub.mkdir()
        shutil.copy(CODE / "scorer" / "parse_calls.py", tmp_stub / "parse_calls.py")
        (tmp_stub / "mock_tools.py").write_text('FUNCTIONS={}; POOL="v3"; TOOLS={}\ndef user_context(): return {}\n')
        (tmp_stub / "constraints.json").write_text('{"aliases":{},"argument_normalization":{},"argument_classes":{}}')
        v252 = tmp_stub
    ok = check_gold(all_new, v252, problems)
    if tmp_stub:
        shutil.rmtree(tmp_stub.parent, ignore_errors=True)

    meta = {"subtypes": {k: {"label": v[0], "desc": v[1]} for k, v in SUBTYPES.items()}, "items": review}
    (OUT / "a7r_review.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n")
    # compact copy served next to the review page (code/a7r/review/index.html). r2 is each item's version when the
    # round-2 page was reviewed (verdicts saved then carry no version of their own); a newer rev means "look again".
    if (HERE / "review" / "r2_revs.json").is_file() and (HERE / "review" / "round_notes.json").is_file():
        r2 = json.loads((HERE / "review" / "r2_revs.json").read_text())
        notes = json.loads((HERE / "review" / "round_notes.json").read_text())
        compact = {"subtypes": meta["subtypes"], "items": [{
            "id": r["id"], "rev": r["rev"], "r2": r2.get(r["id"]),
            "change": ("" if r2.get(r["id"]) == r["rev"] else notes.get(r["id"], "")),
            "env": r["env"], "sub": r["sub"], "src": r["source"], "owner": r["owner"], "pair": r["pair"],
            "og": r["owner_gender"], "tier": r["tier"], "why": r["why"], "trap": r["trap"],
            "hist": [[h["speaker"], h["text"]] for h in r["history"]],
            "turn": [[t["speaker"], t["role"], t["to"], t["text"], t["gap_s"],
                      [[a["call"]["function"], a["call"]["args"], a["adopted"]] for a in r["asked"] if a["segment"] == k]]
                     for k, t in enumerate(r["turn"])],
            "gold": [[c["function"], c["args"]] for c in r["gold"]],
            "old": {"level": r["old"]["level"], "sna": r["old"]["sna"], "turn": [[t["who"], t["text"]] for t in r["old"]["turn"]],
                    "gold": [[c["function"], c["args"]] for c in r["old"]["gold"]]},
        } for r in review]}
        (HERE / "review" / "items.json").write_text(json.dumps(compact, ensure_ascii=False, separators=(",", ":")))
    from collections import Counter
    print(f"built {len(all_new)} items; gold passes on {ok}; SNA {sum(1 for s in all_new if not s['expected_tool_calls'])}")
    print("by env x subtype:", dict(sorted(Counter((s['environment'][:5], s['x_annotations']['a7r']['subtype'])
                                                    for s in all_new).items())))
    print("tiers:", dict(sorted(Counter(s["fd_difficulty_tier"] for s in all_new).items())))
    for p in problems:
        print("PROBLEM", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
