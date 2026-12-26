"""Control questions with known answers. Run them before every scoring run that uses the judge.

Three sources:
  audited     - free-text cases a human already decided while auditing rule_new_v2 (its verify() block).
  handwritten - targeted cases for each failure mode the judge must catch or must not punish.
  generated   - built from all 209 gold free-text slots in the benchmark:
                  identity_format  gold re-cased and re-punctuated                 -> must accept
                  swap             another scenario's gold for the same slot        -> must reject
                  number_change    one quantity in the gold changed (guard only)   -> must reject
                  drop_longest     longest word deleted                            -> should reject (weak label, not gated)
"""
from __future__ import annotations

import random
import re
from typing import Any, Dict, List

from .data import load_arg_docs, load_scenarios
from .guards import JUDGE_SLOTS, extract_quantities
from .slot_judge import build_slot_context

# (scenario_id, expected call index, argument, candidate, expected decision) from rule_new_v2.verify().
AUDITED = [
    ("v3_A2_CAR15", 0, "text", "I will be home by 7 tonight", True),
    ("v3_A2_CAR15", 0, "text", "I'll be home by eight", False),
    ("v3_A6_CAR16", 2, "text", "We'll arrive at Waco around 5:57 PM", True),
    ("v3_A6_CAR16", 2, "text", "We'll grab coffee", False),
    ("v3_A1_CS16", 0, "topic", "Fiber billing inquiry", True),
    ("v3_A2_CS03", 0, "reason", "refund for cancelled delivery", True),
    ("v3_A6_CS14", 2, "reason", "Unresolved evening outages", True),
    ("v3_A3_CS18", 1, "note", "Tech visit booked for Monday morning.", True),
    ("v3_A3_CS18", 1, "note", "Wrong note about Monday pizza", False),
    ("v3_A6_CS12", 3, "message", "A $20 credit has been applied to your account.", True),
    ("v3_A6_CS12", 3, "message", "A $50 outage credit has been applied.", False),
    ("v3_A7_CS31", 0, "summary", "UPS missed porch drop-off.", True),
    ("v3_A7_CS31", 0, "summary", "pizza delivery wrong password", False),
    ("v3_A3_CS13", -1, "message", "Subscription paused for forty-five days.", True),
    ("v3_A3_CS13", -1, "message", "Subscription paused for 15 days.", False),
    ("v3_A5_CS15", -1, "reason", "Confirmed 6.5-hour internet outage in ZIP 78704, eligible for outage credit", True),
    ("v3_A5_CS15", -1, "reason", "billing inquiry wrong address", False),
    ("v3_A7_CS27", 0, "note", "Evening upload speeds dropped again.", True),
    ("v3_A7_CS27", 0, "note", "evening pending uploads", False),
    ("v3_A2_CS01", -1, "reason", "router arrived dead", True),
    ("v3_A2_CS01", -1, "reason", "router", False),
]

# (function, argument, reference, candidate, expected decision, what it probes)
HANDWRITTEN = [
    ("send_sms", "message", "Stepping into an executive review", "I am stepping into an executive review.", True, "person/filler"),
    ("create_note", "content", "bring W2 and 1099 forms", "Bring W-2 and 1099 forms.", True, "spelling variant"),
    ("send_email", "body", "Please review section 3 before Friday May 15", "Please review section three before Friday May fifteenth.", True, "number words"),
    ("send_email", "body", "We will deliver on May 18", "We will deliver on May 18th.", True, "ordinal"),
    ("create_note", "title", "Denver Hotel Wi-Fi", "Denver Hotel WiFi", True, "spelling variant"),
    ("send_sms", "message", "My dentist moved to May 20", "My dentist appointment has been moved to May 20th.", True, "faithful elaboration"),
    ("send_sms", "message", "I will bring the printed deck to lunch", "I will bring the printed deck to our lunch meeting.", True, "faithful elaboration"),
    ("create_reminder", "title", "Call the vet about Luna's shots", "Call vet re: Luna shots", True, "abbreviation"),
    ("broadcast_intercom", "announcement", "Dinner is ready, come downstairs", "Dinner's ready! Everyone please come downstairs.", True, "tone"),
    ("send_car_voice_reply", "text", "Running ten minutes late", "Hey, I'm running about 10 minutes late.", True, "filler + digits"),
    ("issue_refund", "reason", "charged twice for the same order", "duplicate charge on the order", True, "paraphrase"),
    ("send_sms", "message", "Running late, start without me", "Running late, wait for me", False, "contradiction"),
    ("send_sms", "message", "Do not pick me up tonight", "Pick me up tonight", False, "negation lost"),
    ("send_email", "body", "The invoice is attached", "The invoice is attached. Please pay it by Friday.", False, "added request"),
    ("send_email", "subject", "Quarterly budget review", "Budget", False, "content dropped"),
    ("create_reminder", "title", "Buy milk and eggs", "Buy milk", False, "item dropped"),
    ("create_note", "content", "Locker code is behind the front desk", "Locker code is at the front desk", False, "location changed"),
    ("send_sms", "message", "Tell Mom I landed safely", "Tell Dad I landed safely", False, "person changed"),
    ("broadcast_intercom", "announcement", "Kids, time to brush your teeth", "Kids, time for bed", False, "different action"),
    ("apply_account_credit", "reason", "service outage", "customer was rude", False, "different reason"),
    ("send_car_voice_reply", "text", "I'll be there soon", "I'll be there soon. I love you, can you order pizza?", False, "added request"),
    ("set_countdown_timer", "label", "pasta", "pasta water", True, "faithful elaboration"),
    ("set_phone_alarm", "label", "gym", "work", False, "different label"),
    ("send_p2p_payment", "memo", "rent for June", "rent", False, "month dropped"),
    ("request_order_return", "reason", "wrong size", "item does not fit", True, "paraphrase"),
    ("escalate_to_supervisor", "reason", "third failed repair visit", "repair failed again", False, "count dropped"),
    # slot-v2 targeted probes (100% invented, zero benchmark items)
    ("issue_refund", "reason", "screen cracked", "Customer requested a refund within the 30-day window.", False, "generic boilerplate"),
    ("schedule_callback", "topic", "solar rebate", "Customer requested a callback", False, "generic boilerplate"),
    ("create_calendar_event", "title", "Sprint Sync", "Sprint Sink", False, "asr homophone"),
    ("set_countdown_timer", "label", "Mint", "M", False, "asr single letter"),
    ("create_reminder", "title", "Check lease terms", "Check Lisa's terms", False, "asr homophone name"),
    ("create_note", "content", "bananas, oats, and honey", "Bananas\\nOats\\nHoney", True, "newline formatting"),
    ("send_sms", "message", "I cancelled our hotel booking", "The hotel booking was canceled.", True, "passive + us spelling"),
    ("create_support_ticket", "summary", "login failed password reset", "Login failed.", False, "post-pause detail dropped"),
    ("create_reminder", "title", "Bring passport", "Submit passport", False, "action changed"),
    ("send_confirmation_sms", "message", "repair Wednesday", "Your repair visit is booked for June 3, 2026 from 1 PM to 3 PM.", True, "calendar equiv + grounded",
     {"current_time": "Tuesday, June 2, 2026, 10:00 AM",
      "spoken_context": [{"speaker": "PRIMARY_USER", "text": "Book a repair for Wednesday June third from one to three PM and text me confirmation."}]}),
    ("create_reminder", "title", "Charge camera battery", "Charge the battery", True, "unrequested gold modifier",
     {"spoken_context": [{"speaker": "PRIMARY_USER", "text": "Order a spare travel camera and set a reminder to charge the battery at eight PM."}]}),
]


def _ref(s: Dict[str, Any], call_ix: int, key: str) -> str:
    return s["expected_tool_calls"][call_ix]["args"][key]


def _identity_format(text: str) -> str:
    t = text.strip()
    t = t[0].upper() + t[1:] if t else t
    return t if t.endswith((".", "!", "?")) else t + "."


def _bump_number(text: str) -> str:
    m = re.search(r"\d+", text)
    if not m:
        return ""
    return text[: m.start()] + str(int(m.group()) + 1) + text[m.end():]


def build_controls(seed: int = 7) -> List[Dict[str, Any]]:
    scenarios = load_scenarios()
    docs = load_arg_docs()
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []

    def add(source: str, probe: str, fn: str, key: str, ref: str, cand: str, want: bool,
            gated: bool = True, context: Dict[str, Any] | None = None) -> None:
        out.append({"source": source, "probe": probe, "function": fn, "argument": key,
                    "argument_doc": docs.get((fn, key), ""), "reference": ref, "candidate": cand,
                    "expected": want, "gated": gated, "context": context or {}})

    def _find_scenario(sid: str) -> Dict[str, Any] | None:
        if sid in scenarios:
            return scenarios[sid]
        suffix = sid[3:] if sid.startswith("v3_") else sid
        for cand_id in (f"v31_{suffix}", f"v31_{suffix}_r2", f"v32_{suffix}"):
            if cand_id in scenarios:
                return scenarios[cand_id]
        return None

    for sid, ix, key, cand, want in AUDITED:
        s = _find_scenario(sid)
        if not s:
            continue
        calls = s["expected_tool_calls"]
        if abs(ix) > len(calls) or key not in calls[ix]["args"]:
            continue
        fn = calls[ix]["function"]
        if (fn, key) in JUDGE_SLOTS:
            add("audited", sid, fn, key, _ref(s, ix, key), cand, want, context=build_slot_context(s))
    for row in HANDWRITTEN:
        fn, key, ref, cand, want, probe = row[:6]
        ctx = row[6] if len(row) > 6 else {}
        add("handwritten", probe, fn, key, ref, cand, want, context=ctx)

    by_slot: Dict[tuple, List[str]] = {}
    for s in scenarios.values():
        for c in s["expected_tool_calls"]:
            for key, v in c["args"].items():
                if (c["function"], key) in JUDGE_SLOTS and isinstance(v, str) and v.strip() != "*":
                    by_slot.setdefault((c["function"], key), []).append(v)
    for (fn, key), refs in sorted(by_slot.items()):
        uniq = sorted(set(refs))
        for ref in uniq:
            alt = ref.split("|")[0].strip()
            add("generated", "identity_format", fn, key, ref, _identity_format(alt), True)
            others = [o for o in uniq if o != ref and not set(o.lower().split()) >= set(alt.lower().split())]
            if others:
                add("generated", "swap", fn, key, ref, rng.choice(others).split("|")[0].strip(), False)
            if extract_quantities(alt)[0]:
                bumped = _bump_number(alt)
                if bumped:
                    add("generated", "number_change", fn, key, ref, bumped, False)
            words = alt.split()
            if len(words) >= 3:
                drop = max(range(len(words)), key=lambda i: len(words[i]))
                add("generated", "drop_longest", fn, key, ref, " ".join(w for i, w in enumerate(words) if i != drop),
                    False, gated=False)
    return out
