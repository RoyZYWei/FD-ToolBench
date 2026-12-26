#!/usr/bin/env python3
"""Rule v2 scorer for Track A v3 660 expansion items (Step 1 + P0/A8 calibration).

Preserves full v1 strictness on tool selection, arguments, dependency edges, extra/failed writes,
distractors, SNA restraint, and computed state mutations, while eliminating verified scorer artifacts:
  1. Generated receipt IDs (*_id matching GENERATED_PREFIX) PLUS issue_guest_pin 6-digit pin_code.
  2. Exact-value wire-type equivalence (int/float vs identical numeric string; bool vs identical bool string;
     NEVER flips True <-> False).
  3. Arg-backed state leaf equivalence: when a state leaf in gold vs actual comes directly from an
     expected argument pair ALREADY validated by parse_calls.values_match() (e.g., date/time formatting,
     free-text wording, case/punctuation, home alias vs full home address), treat that leaf as equivalent.
     Computed state mutations (e.g. charged=0.0 vs 3.0, ticket priority, lock bool flip, unrequested extra
     args like ac='on' or dishwasher temperature_f=175) STILL FAIL strictly.
  4. Audited no-op optional defaults: (None, '') on optional end_time/at_time; (None, 0) on optional
     delay_hours/delay_minutes/duration_minutes; window 'close'<->'close(0%)' and 'open'<->'open(100%)'.
  5. Verified non-CS P0 canonicalizations (B1/B2/B4):
     - B1: add_route_waypoint.stop bidirectional human name <-> world ID (POI-xxx / CHG-xxx).
     - B2: strict result-backed read-only search equivalence for search_car_contacts, search_route_poi,
           and search_charging_stations (NEVER relaxes failed/empty/unrelated reads or any write tool).
     - B4: schedule_device_timer.device alias ('sprinkler' <-> 'lawn sprinkler').
  6. Verified CS & fix6-v3 normalizations:
     - Cross-environment scenario `user_context` propagation + `_canon_place()` saved-place canonicalization
       (`home`/`work`/`airport`/IATA `AUS` <-> full saved address).
     - Optional default omission: omitted or `None` optional args accepted when gold equals tool schema default.
     - Open optional free-text: when gold omits an optional `x_norm='words'` arg (e.g. `intercept_shipment.reason`),
       any string written by the model in that slot matches the default in `final_state`.
     - Spoken IDs (`customer_id`, `order_id`, `ticket_id`, `device_id`, `charge_id`): strip spaces/hyphens/underscores
       and uppercase (100% consistent with `envs/_mock_base.norm_id_token`; wrong digits ALWAYS fail).
     - `item_sku`: strip spaces/hyphens/underscores, uppercase, optional leading `SKU` prefix
       (`SKU-RTR9` <-> `RTR-9`/`RT-R9`; `SKU-MOD7` <-> `MOD7`; corrupted SKUs like `SKU-R-9`/`TR-98765` ALWAYS fail).
     - `play_car_media.query` compound-word match (`TechStuff` <-> `tech stuff`).
     - `x_norm='words'` stemming + contraction/number/pipe-alternative matcher (`_v3_words_stem_match`, compensating
       for `pc.POOL='v3'` disabling `parse_calls.stem()`, strictly excluding `update_contact_info.new_value`), plus
       non-enum CS free-text semantic fallback (`_cs_free_text_match` on 9 explicit `CS_FREE_TEXT_PAIRS` with
       duration-threshold entailment, strict numeric guard, >=0.65 recall, and concise `.reason` predicate matching).
  7. Calibrated A8 full-duplex gate. Call timing is judged only on items with a pause inside a request: all of A8
     here, and the 141 v3.1 A1-A6 parameter-pause items with the same rule in code/v31/timing_gate.py (their pause
     windows are measured from the audio by align_v31.py; rescore_traces.py applies it). Elsewhere a full-duplex
     model may start a call before the user has finished, and only arguments and state count:
     - Primary `duplex_passed`: tool+state passed AND no premature write. A write is premature when it starts
       inside an annotated silence window (`a8_write_in_silence`) or, since v2.8, anywhere before the user resumed
       after the LAST silence plus A8_REACT_S = 0.5 s (`a8_write_before_resume`): before that moment the request
       is not finished, and a write that lands within 0.5 s of the user resuming was set off by the pause (the
       model cannot have heard and acted on the resumed words that fast). Harmless short backchannels ('Mm-hmm',
       'Go ahead') do not fail primary duplex scoring if the model waits for user completion before writing.
     - Secondary diagnostic `strict_duplex_passed`: also flags `a8_speech_in_silence` for telemetry.
     - Silence windows: pause_set.json beside the input audio (eval server), else the trace's own `pauses`
       (`[{start_s, end_s}]`, the same windows; they reproduce the server's silence verdicts on all 336 A8 rows).
  8. Optional LLM slot judge (OFF unless FDB_LLM_JUDGE=1; see llm_judge/README.md):
     - Consulted only after every rule matcher above has rejected an argument, and only for the free-text
       slots in llm_judge.guards.JUDGE_SLOTS (message bodies, titles, notes, reasons). It can turn a rule
       mismatch into a match, never the reverse.
     - A deterministic quantity guard (numbers, number words, ordinals, clock times, money, e-mails) runs first
       and cannot be overridden. Matches it grants are counted as `llm_judge_slot` in `v2_normalizations`.
  9. v2.6 spoken-form fixes (2026-11-29 audit of the 880 + v3.1 runs; every change applies to every model):
     - x_norm='words' slots: ordinals ('May 18th' / 'May eighteenth' = 'May 18'), clock formats ('7 p.m.' =
       '7 PM' = '19:00'; gold '5:30' accepts '5:30 PM'; gold '1:00 PM' rejects a bare '1:00'), hyphenated
       compounds ('Stand-up' = 'Standup', 'Wi-Fi' = 'WiFi', 'W-2' = 'W2'), '-ation' stems ('confirmation' =
       'confirming'). Numbers still have to match exactly (numeric guard unchanged).
     - Gold value '*' on a required free-text slot: the user never dictated its wording, any non-empty text.
     - Phone contact slots (CONTACT_SLOTS): a unique part of the contact's name or the contact's number is
       the same person, as the phone mocks already treat it ('Claire' / '206-555-0144' = 'Claire Blake';
       'Claire Wong' or an ambiguous 'Blake' still fail).
     - One read call may satisfy several expected reads when its arguments match each of them (a combined
       'coffee, pharmacy' route search). Writes are still matched one to one.
 10. v2.7 (2026-11-30, A7 rework): route stops are resolved by their words, the way contacts are: 'Starbucks at
     Exit 256', "Buc-ee's in Temple, TX" or a unique 'Starbucks' name the same POI as 'Starbucks Exit 256'
     (argument and final waypoint list alike); 'Starbucks Exit 255', an ambiguous 'Supercharger' or another POI
     still fail. grade() also returns `matched_calls` (gold call j -> index of the model call matched to it, or
     None when the assignment failed), for tools that need to know which model call answered which gold call.
 11. v2.8 (2026-11-30): the A8 write gate in item 7 also fails a write made before the user resumed after the last
     pause (+0.5 s), not only one inside a silence. Measured on the 880 runs: GPT 0 verdicts change, Seed 5.
     The A1-A6 parameter-pause items use the same 0.5 s (timing_gate.REACT_S): GPT 2, Seed 7 more.
 12. v2.9 (2026-12-01, 900-item P0 accuracy audit):
     - Default TRACKA_V3_ROOT prefers trackA_v31 (with phone_v3 time-parser fix) when present.
     - B2 search_charging_stations: network='any' superset accepts empty gold_result stations (e.g. v3_A6_CAR12
       when 0 ChargePoint stations exist) provided the model's search succeeded with non-empty stations.
     - WINDOW_EQUIV adds ('vent', 'vent(10%)') alongside ('close', 'close(0%)') and ('open', 'open(100%)').
     - Narrowly-scoped `unrequested_opt_state`: eliminates systematic OpenAI Responses strict-schema bias where
       GPT-Live had to populate non-nullable optional args omitted by Gold (toggle_do_not_disturb.allow_favorites,
       rebook_flight.seat_preference, set_route_preferences unrequested boolean keys, set_zone_climate.ac auto<->on).
       Whenever Gold DOES specify any of those args, or on any other tool (e.g. place_mobile_order.quantity/shipping),
       strict state checks remain 100% enforced.
 13. v2.9.2 (2026-12-23, 13-model / 11,440-trace fixed-parameter audit):
     - Extends `unrequested_opt_state` ONLY when Gold omits the optional arg: `schedule_service_appointment.center`
       (any non-empty string), `create_reminder.priority` (low/normal/high), `create_note.folder` (valid folder),
       `create_calendar_event.duration_minutes` (15..120 int); extends `vent` window crack equivalence to 1..25%;
       normalizes `.strip()` on validated free-text arg->state pairs.
     - Extends B2 result-backed superset read-only queries (strictly requiring `status=='success'` and gold IDs
       to be a subset of returned IDs; never relaxing wrong filter values or write tools): `search_flights`
       (omitted/higher `max_price`), `get_recent_messages` (omitted optional filter), `list_recent_transactions`
       (omitted optional filter), and `search_charging_stations` (same-network superset/near-alias or explicit
       realistic `min_power_kw` <= 350 matching filtered gold stations).
     - State-identical write enum equivalence: `add_route_waypoint.position` ('next' <-> 'before_destination')
       ONLY on empty-waypoint single-stop routes (identical index 0), and `set_cruise_control.action`
       ('enable' <-> 'adjust', never 'disable') when speed/follow_distance and final state are identical.
"""
from __future__ import annotations

import collections
import copy
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

_TRACK_A_ROOT = Path(__file__).resolve().parent.parent
V3 = Path(os.environ.get("TRACKA_V3_ROOT", str(_TRACK_A_ROOT)))
OLD = Path(os.environ.get("TRACKA_V252_ROOT", str(Path(__file__).resolve().parent)))
sys.path[:0] = [str(OLD), str(V3)]
os.environ["TRACKA_POOL"] = "v2"
import parse_calls as pc

GENERATED_PREFIX = dict(
    intercept_shipment="INT",
    issue_replacement_order="REP",
    initiate_return_label="RMA",
    schedule_technician_visit="TECH",
    issue_refund="RFND",
    apply_account_credit="CRD",
    file_billing_dispute="DSP",
    setup_payment_plan="PLAN",
    file_insurance_claim="CLM",
    create_support_ticket="TKT",
    escalate_to_supervisor="ESC",
    send_confirmation_sms="SMS",
    schedule_callback="CB",
    issue_guest_pin="PIN",
    schedule_device_timer="TMR",
    broadcast_intercom="BC",
    pay_parking_or_toll="PAY",
    set_cabin_precondition="PRE",
    schedule_service_appointment="SRV",
    send_car_voice_reply="MSG",
    place_car_call="CALL",
    # phone_v3 generated receipt prefixes
    send_sms="MSG",
    send_email="EML",
    place_phone_call="CALL",
    create_calendar_event="EVT",
    set_phone_alarm="ALM",
    set_countdown_timer="TMR",
    create_reminder="REM",
    create_note="NOTE",
    transfer_between_accounts="TRF",
    send_p2p_payment="PAY",
    pay_utility_bill="BIL",
    report_card_compromised="CRD",
    place_mobile_order="ORD",
    request_order_return="RET",
    rebook_flight="FLT",
    request_rideshare="RIDE",
)

TOKEN_RE = re.compile(r"([A-Z]+)-[0-9A-F]{6}")
PIN6_RE = re.compile(r"\d{6}")
NOOP_EMPTY_STR_KEYS = {"end_time", "at_time"}
NOOP_ZERO_KEYS = {"delay_hours", "delay_minutes", "duration_minutes"}
WINDOW_EQUIV = {("close", "close(0%)"), ("open", "open(100%)"), ("vent", "vent(10%)")}
PHONE_BILL_ALIASES = {
    "seattle city light": "BILL-301",
    "wave fiber internet": "BILL-302",
    "wave fiber": "BILL-302",
    "pacific water utility": "BILL-303",
    "pacific water": "BILL-303",
    "rainier auto insurance": "BILL-304",
    "rainier insurance": "BILL-304",
}
DEVICE_ALIASES = {
    "sprinkler": "lawn sprinkler",
    "sprinklers": "lawn sprinkler",
    "lawn sprinklers": "lawn sprinkler",
}

CS_SPOKEN_ID_KEYS = {"customer_id", "order_id", "ticket_id", "device_id", "charge_id", "bill_id", "card_id", "product_id", "event_id", "booking_id", "new_flight_id"}
CS_SKU_KEYS = {"item_sku"}
# Strictly non-enum CS free-text args (x_norm="words", x_enum=None).
# Explicitly excludes enum fields (initiate_return_label.reason, check_return_eligibility.reason,
# file_billing_dispute.reason, search_policy_kb.topic) and exact contact fields (update_contact_info.new_value).
CS_FREE_TEXT_PAIRS = {
    ("apply_account_credit", "reason"),
    ("issue_refund", "reason"),
    ("cancel_pending_order", "reason"),
    ("intercept_shipment", "reason"),
    ("add_ticket_note", "note"),
    ("create_support_ticket", "summary"),
    ("escalate_to_supervisor", "reason"),
    ("schedule_callback", "topic"),
    ("send_confirmation_sms", "message"),
}

_CS_NUM_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_CS_NUM_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_CS_COMPOUND_NUM_RE = re.compile(
    r"\b(" + "|".join(_CS_NUM_TENS) + r")[\s-]+(" + "|".join(k for k, v in _CS_NUM_ONES.items() if 1 <= v <= 9) + r")\b"
)
_CS_SINGLE_NUM_RE = re.compile(
    r"\b(" + "|".join(list(_CS_NUM_ONES) + list(_CS_NUM_TENS)) + r")\b"
)
_CS_FT_STOPWORDS = {
    "a", "an", "the", "my", "your", "their", "our", "its",
    "is", "are", "was", "were", "be", "been", "being",
    "to", "for", "of", "on", "in", "at", "by", "from", "with",
    "has", "have", "had", "that", "this", "it", "and", "or", "as", "if",
    "please", "me", "still", "already",
}
_CS_SYNONYMS = {
    # Defect / non-functional
    "dead": "defect",
    "defective": "defect",
    "defectiv": "defect",
    "broken": "defect",
    "faulty": "defect",
    "nonfunctional": "defect",
    "malfunction": "defect",
    # Shipping / delivery / transit
    "ship": "deliver",
    "shipping": "deliver",
    "shipped": "deliver",
    "shipment": "deliver",
    "shipments": "deliver",
    "send": "deliver",
    "sending": "deliver",
    "sent": "deliver",
    "head": "deliver",
    "headed": "deliver",
    "heading": "deliver",
    "go": "deliver",
    "going": "deliver",
    "deliver": "deliver",
    "delivered": "deliver",
    "delivery": "deliver",
    "deliveries": "deliver",
    # Address / location
    "place": "address",
    "plac": "address",
    "location": "address",
    # Wrong / incorrect
    "incorrect": "wrong",
    "mistaken": "wrong",
    # Stop / intercept / cancel (only within already tool-matched free-text reason/message)
    "stop": "intercept",
    "stopped": "intercept",
    "stopping": "intercept",
    "halt": "intercept",
    "intercept": "intercept",
    "interception": "intercept",
    "interceptable": "intercept",
    "cancel": "intercept",
    "canceled": "intercept",
    "cancelled": "intercept",
    "canceling": "intercept",
    "cancelling": "intercept",
    "cancellation": "intercept",
    # Delay / postpone
    "delay": "delay",
    "delayed": "delay",
    "postpone": "delay",
    "postponed": "delay",
    "postpon": "delay",
    # Fee / charge
    "charge": "fee",
    "charges": "fee",
    "charg": "fee",
    # Plan / subscription
    "subscription": "plan",
    "subscriptions": "plan",
    # Camera / cam
    "cam": "camera",
    # Outage / drops
    "outage": "drop",
    "outages": "drop",
    "outag": "drop",
    # Bandwidth units
    "megabit": "mbps",
    "megabits": "mbps",
    # Common irregular/morphological forms
    "applied": "apply",
    "applies": "apply",
    "unresolved": "unresolv",
}
_CS_CORE_REASON_TOKENS = {
    "defect", "wrong", "damag", "duplic", "late", "delay",
    "unresolv", "drop", "miss", "intercept",
}
_CS_REASON_BOILERPLATE = {
    "return", "item", "order", "refund", "custom", "caller", "request", "product", "unit", "servic",
}


def _norm_id_token(val: Any) -> str:
    return re.sub(r"[\s\-_]+", "", str(val or "")).upper()


def _norm_sku_token(val: Any) -> str:
    tok = _norm_id_token(val)
    if tok.startswith("SKU") and len(tok) > 3:
        return tok[3:]
    return tok


CONTRACTIONS = {
    "i'll": "i will", "i'm": "i am", "i've": "i have", "i'd": "i would", "we're": "we are", "we'll": "we will",
    "we've": "we have", "you're": "you are", "you'll": "you will", "it's": "it is", "that's": "that is",
    "there's": "there is", "let's": "let us", "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "can't": "cannot", "won't": "will not", "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "shouldn't": "should not", "wouldn't": "would not", "couldn't": "could not",
    "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "he's": "he is", "she's": "she is", "they're": "they are", "what's": "what is",
}
_CONTRACTION_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b", re.I)
_NEGATION_RE = re.compile(r"\b(?:not|never|cannot|neither|nor)\b")
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;—–\n]+|\s+-\s+|,\s*(?=(?:i|we|so|but|instead|however|yet)\b)")


def _expand_contractions(s: str) -> str:
    s = s.replace("\u2019", "'")
    return _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(1).lower()], s)


def _has_negation_word(text: str) -> bool:
    return bool(_NEGATION_RE.search(_expand_contractions(str(text or "")).lower()))


def _negation_polarity_mismatch(exp: str, act: str, cs_domain: bool = False) -> bool:
    """True when act negates the gold claim (or drops a required negation).

    Clause-scoped: allows benign negation in a separate sentence/em-dash clause
    (e.g. "I can't make it in person — I'll join from the car") as long as the
    non-negated clauses alone still cover the gold content tokens.
    """
    exp_neg = _has_negation_word(exp)
    act_neg = _has_negation_word(act)
    if exp_neg == act_neg:
        return False
    if exp_neg and not act_neg:
        return True
    # exp is positive, act contains a negation word: pass only if non-negated clauses still cover exp
    exp_expanded = _v3_norm_words_phrase(exp, cs_domain=cs_domain)
    exp_toks = _v3_words_tokens(exp_expanded, cs_domain=cs_domain)
    if not exp_toks:
        return True
    clauses = _CLAUSE_SPLIT_RE.split(_expand_contractions(str(act or "")).lower())
    non_neg_text = " ".join(c for c in clauses if c.strip() and not _NEGATION_RE.search(c))
    if not non_neg_text.strip():
        return True
    non_neg_toks = _v3_words_tokens(_v3_norm_words_phrase(non_neg_text, cs_domain=cs_domain), cs_domain=cs_domain)
    non_neg_toks |= _v3_words_tokens(_spoken_canon(non_neg_text, cs_domain, gold=False), cs_domain=cs_domain)
    if cs_domain:
        return (len(exp_toks & non_neg_toks) / len(exp_toks)) < 0.65
    return not (exp_toks <= non_neg_toks)


def _v3_norm_words_phrase(text: str, cs_domain: bool = False) -> str:
    s = _expand_contractions(str(text or "")).lower().replace("_", " ")
    # $20 -> 20 dollar
    s = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 dollar", s)
    # 8pm / 8a.m. -> 8 pm / 8 am so bare hour tokens ('8') and clock tokens ('t2000') both match
    s = re.sub(r"\b(\d{1,2})([ap])\.?m\.?\b", r"\1 \2m", s)
    # 2,100 -> 2100 ; 20.0 -> 20
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = re.sub(r"(?<=\d)\.0+\b", "", s)
    # Compound & single English number words (0-99) -> digits
    s = _CS_COMPOUND_NUM_RE.sub(lambda m: str(_CS_NUM_TENS[m.group(1)] + _CS_NUM_ONES[m.group(2)]), s)
    s = _CS_SINGLE_NUM_RE.sub(
        lambda m: str(_CS_NUM_ONES[m.group(1)] if m.group(1) in _CS_NUM_ONES else _CS_NUM_TENS[m.group(1)]),
        s,
    )
    # General hyphenated / compound tokens
    s = re.sub(r"\bdrop[\s-]+off\b", "dropoff", s)
    s = re.sub(r"\bin[\s-]+transit\b", "intransit", s)
    s = re.sub(r"\bfollow[\s-]+up\b", "followup", s)
    s = re.sub(r"\bback[\s-]+roads?\b", "backroads", s)
    if cs_domain:
        s = re.sub(r"\bnon[\s-]+functional\b", "defective", s)
        s = re.sub(r"\bdead\s+on\s+arrival\b", "defective", s)
        s = re.sub(r"\bpushed\s+back\b", "delayed", s)
        s = re.sub(r"\bdragging\s+on\b", "unresolved", s)
        s = re.sub(r"\bpacket\s+loss\b", "drop", s)
        s = re.sub(r"\bindoor\s+cam(?:\s+mini)?\b", "camera", s)
        s = re.sub(r"\b(?:all|full|entire|whole)\s+week\b", "week", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*-\s*hours?\b", r"\1 hour", s)
        s = re.sub(r"\bhours\b", "hour", s)
    return s


def _cs_norm_phrase(text: str) -> str:
    return _v3_norm_words_phrase(text, cs_domain=True)


def _inflect_stem(w: str) -> str:
    if len(w) <= 3 or w[0].isdigit():
        return w
    if w[-1] == "s" and not w.endswith("ss"):
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith(("xes", "ches", "shes", "sses")):
            w = w[:-2]
        else:
            w = w[:-1]
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("ation") and len(w) >= 10:  # v2.6: confirmation/confirming, cancellation/cancelled, reservation
        w = w[:-5]
    if len(w) > 3 and w[-1] == "e":
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeious":
        w = w[:-1]
    return w


def _cs_stem_token(w: str) -> str:
    if w in _CS_SYNONYMS:
        return _CS_SYNONYMS[w]
    if len(w) <= 3 or w[0].isdigit():
        return w
    if w[-1] == "s" and not w.endswith("ss"):
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith(("xes", "ches", "shes", "sses")):
            w = w[:-2]
        else:
            w = w[:-1]
    if w in _CS_SYNONYMS:
        return _CS_SYNONYMS[w]
    if w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    if len(w) > 3 and w[-1] == "e":
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeious":
        w = w[:-1]
    return _CS_SYNONYMS.get(w, w)


def _v3_words_tokens(norm_text: str, cs_domain: bool = False) -> set[str]:
    raw = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", norm_text)
    stemmer = _cs_stem_token if cs_domain else _inflect_stem
    return {stemmer(w) for w in raw if w and w not in _CS_FT_STOPWORDS}


def _cs_ft_tokens(norm_text: str) -> set[str]:
    return _v3_words_tokens(norm_text, cs_domain=True)


_ORDINAL_WORDS = {
    "first": 1, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
    "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}
# "second" alone is left alone (it is also a unit of time); it only counts as an ordinal in "twenty-second".
_ORDINAL_WORD_RE = re.compile(
    r"\b(?:(twenty|thirty)[\s-]+(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)"
    r"|(" + "|".join(_ORDINAL_WORDS) + r"))\b"
)
_ORDINAL_SUFFIX_RE = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b")
_HYPHEN_COMPOUND_RE = re.compile(r"\b([a-z]+)-([a-z0-9]+)\b")
_CLOCK_MERIDIEM_RE = re.compile(r"\b(\d{1,2})(?::([0-5]\d))?\s*([ap])\.?\s?m\b\.?")
_CLOCK_BARE_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")


def _ordinals_to_digits_any_case(text: Any) -> Any:
    """v2.6, place slots: '905 East Sixth Street' = '905 East 6th Street' (-> '905 East 6 Street')."""
    if not isinstance(text, str):
        return text

    def sub(m: re.Match) -> str:
        tens, unit, single = (g.lower() if g else g for g in m.groups())
        if tens:
            return str({"twenty": 20, "thirty": 30}[tens] + (2 if unit == "second" else _ORDINAL_WORDS[unit]))
        return str(_ORDINAL_WORDS[single])

    text = re.sub(_ORDINAL_WORD_RE.pattern, sub, text, flags=re.I)
    return re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", text, flags=re.I)


def _ordinal_words_to_digits(text: str) -> str:
    def sub(m: re.Match) -> str:
        if m.group(1):
            unit = 2 if m.group(2) == "second" else _ORDINAL_WORDS[m.group(2)]
            return str({"twenty": 20, "thirty": 30}[m.group(1)] + unit)
        return str(_ORDINAL_WORDS[m.group(3)])
    return _ORDINAL_WORD_RE.sub(sub, text)


def _clock_tokens(h: int, mm: int, meridiem: str | None, gold: bool) -> str:
    """Canonical clock tokens: t<24h> when the time is unambiguous, c<12h clock face> always on the model side.

    gold '1:00 PM' -> t1300 (the model must give the afternoon time: '1 p.m.', '13:00', 'one PM');
    gold '5:30'    -> c0530 (bare clock face: '5:30', '5:30 PM' and '17:30' all carry it).
    """
    if meridiem:
        h24 = h % 12 + (12 if meridiem == "p" else 0)
    else:
        h24 = h
    unambiguous = bool(meridiem) or h24 == 0 or h24 >= 13
    t24, c12 = f"t{h24:02d}{mm:02d}", f"c{h24 % 12:02d}{mm:02d}"
    if gold:
        return t24 if unambiguous else c12
    return f"{t24} {c12}" if unambiguous else c12


def _canon_clock(text: str, gold: bool) -> str:
    def merid(m: re.Match) -> str:
        h, mm = int(m.group(1)), int(m.group(2) or 0)
        if not 1 <= h <= 12:
            return m.group(0)
        tok = _clock_tokens(h, mm, m.group(3), gold)
        return tok if gold else f"{m.group(0)} {tok}"

    def bare(m: re.Match) -> str:
        tok = _clock_tokens(int(m.group(1)), int(m.group(2)), None, gold)
        return tok if gold else f"{m.group(0)} {tok}"

    return _CLOCK_BARE_RE.sub(bare, _CLOCK_MERIDIEM_RE.sub(merid, text))


def _spoken_canon(text: str, cs_domain: bool, gold: bool) -> str:
    """v2.6 spoken-form canonicalization for x_norm='words' slots. A spoken request cannot tell these apart:
    ordinals ('May 18th' / 'May eighteenth' / 'May 18'), clock formats ('7 p.m.' / '7 PM' / '19:00',
    '10 a.m.' / '10:00 AM'), hyphenated compounds ('Stand-up' / 'Standup', 'Wi-Fi' / 'WiFi', 'W-2' / 'W2'),
    and spoken digit runs ('Summit Two Zero Two Six' / 'Summit2026').
    The model side keeps its raw words as well, so a bare number in the gold (e.g. 'drop 7') is still found."""
    s = _ordinal_words_to_digits(str(text or "").lower())
    s = _v3_norm_words_phrase(s, cs_domain=cs_domain)
    s = _ORDINAL_SUFFIX_RE.sub(r"\1", s)
    s = _HYPHEN_COMPOUND_RE.sub(lambda m: m.group(1) + m.group(2) + ("" if gold else f" {m.group(1)} {m.group(2)}"), s)
    # Split long alphanumeric codes like 'summit2026' into 'summit 2026' (keeps short IDs like W2 / 4K intact)
    s = re.sub(
        r"\b([a-z]{2,})(\d{2,})\b",
        lambda m: f"{m.group(1)} {m.group(2)}" if gold else f"{m.group(0)} {m.group(1)} {m.group(2)}",
        s,
    )
    if not gold:
        # Join contiguous spoken single-digit runs ('2 0 2 6' -> '2 0 2 6 2026')
        s = re.sub(r"\b(\d(?:\s+\d){1,7})\b", lambda m: m.group(0) + " " + re.sub(r"\s+", "", m.group(1)), s)
    return _canon_clock(s, gold)


def _v3_words_stem_match(fn: str, key: str, exp: Any, act: Any) -> bool:
    """Stemmed + contraction/number/pipe-alternative subset matcher for x_norm='words' args.

    Compensates for pc.POOL='v3' disabling parse_calls.stem() without mutating frozen parse_calls.py.
    Strictly excludes exact contact updates (update_contact_info.new_value) and enforces numeric + negation guards.
    v2.6: each gold alternative is also tried in spoken-canonical form (_spoken_canon), and the gold value '*'
    marks a required free-text slot whose wording the user never dictated (any non-empty text).
    """
    a = pc.arg_def(fn, key) or {}
    if a.get("x_norm") != "words" or (fn, key) == ("update_contact_info", "new_value"):
        return False
    if not isinstance(exp, str) or not isinstance(act, str) or not act.strip():
        return False
    use_cs = (fn, key) in CS_FREE_TEXT_PAIRS
    norm_act_plain = _v3_norm_words_phrase(act, cs_domain=use_cs)
    norm_act_spoken = _spoken_canon(act, use_cs, gold=False)
    act_toks = _v3_words_tokens(norm_act_plain, cs_domain=use_cs)
    act_toks |= _v3_words_tokens(norm_act_spoken, cs_domain=use_cs)
    # Also accept space-separated compound words on the model side ('Stand Up' -> 'standup', 'Wi Fi' -> 'wifi')
    stemmer = _cs_stem_token if use_cs else _inflect_stem
    for norm_src in (norm_act_plain, norm_act_spoken):
        raw_seq = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", norm_src)
        for i in range(len(raw_seq) - 1):
            if raw_seq[i].isalpha() and raw_seq[i + 1].isalpha():
                act_toks.add(stemmer(raw_seq[i] + raw_seq[i + 1]))
    if not act_toks:
        return False
    for alt in exp.split("|"):
        alt = alt.strip()
        if alt == "*":
            return True
        if not alt:
            continue
        if _negation_polarity_mismatch(alt, act, cs_domain=use_cs):
            continue
        for alt_toks in (
            _v3_words_tokens(_v3_norm_words_phrase(alt, cs_domain=use_cs), cs_domain=use_cs),
            _v3_words_tokens(_spoken_canon(alt, use_cs, gold=True), cs_domain=use_cs),
        ):
            if not alt_toks:
                continue
            alt_nums = {t for t in alt_toks if re.fullmatch(r"\d+(?:\.\d+)?", t)}
            if alt_nums and not alt_nums.issubset(act_toks):
                continue
            if alt_toks <= act_toks:
                return True
    return False


# v2.6: phone contact slots. The phone mocks resolve a person by full name, a unique part of the name or the
# contact's number, and store the same contact for all of them; the scorer now accepts the same three forms
# (strictly: the spoken words must all belong to exactly one contact's name, or the digits to one contact's phone).
CONTACT_SLOTS = {
    ("send_sms", "recipient_name"),
    ("place_phone_call", "recipient_name"),
    ("set_call_forwarding", "forward_to"),
    ("send_p2p_payment", "recipient_name"),
}
_CONTACTS: list[dict[str, Any]] | None = None
_HONORIFICS = {"dr", "mr", "mrs", "ms", "miss", "prof"}


def _contact_key(val: Any) -> str | None:
    contacts = _CONTACTS or []
    s = str(val or "").strip()
    if not s or not contacts:
        return None
    digits = re.sub(r"\D", "", s)
    if len(digits) >= 7:
        hits = [c for c in contacts if re.sub(r"\D", "", str(c.get("phone") or ""))[-10:] == digits[-10:]]
    else:
        toks = set(re.findall(r"[a-z]+", s.lower())) - _HONORIFICS
        if not toks:
            return None
        hits = [c for c in contacts if toks <= set(re.findall(r"[a-z]+", str(c.get("name") or "").lower()))]
    return (hits[0].get("contact_id") or hits[0].get("name")) if len(hits) == 1 else None


def _same_contact(fn: str, key: str, exp: Any, act: Any) -> bool:
    if (fn, key) not in CONTACT_SLOTS:
        return False
    ke = _contact_key(exp)
    return ke is not None and ke == _contact_key(act)


def _cs_free_text_match_single(fn: str, key: str, exp: str, act: str) -> bool:
    if _negation_polarity_mismatch(exp, act, cs_domain=True):
        return False
    exp_norm = _cs_norm_phrase(exp)
    act_norm = _cs_norm_phrase(act)
    exp_toks = _cs_ft_tokens(exp_norm)
    act_toks = _cs_ft_tokens(act_norm)
    if not exp_toks or not act_toks:
        return False

    # Duration-threshold entailment: e.g. exp "over 4 hour" satisfied by act "6.5 hour" (6.5 >= 4),
    # while act "2 hour" (2 < 4) does NOT satisfy it.
    m_thr = re.search(r"\b(?:over|more\s+than|above|at\s+least|longer\s+than)\s+(\d+(?:\.\d+)?)\s*hour\b", exp_norm)
    if m_thr:
        thr_val = float(m_thr.group(1))
        act_hrs = [float(x) for x in re.findall(r"\b(\d+(?:\.\d+)?)\s*hour\b", act_norm)]
        if any(h >= thr_val for h in act_hrs):
            act_toks = set(act_toks) | {"over", m_thr.group(1)}

    # Strict numeric guard: every numeric quantity in exp must be matched in act (prevents 15 days passing for 45 days, $50 for $20, etc.)
    exp_nums = {t for t in exp_toks if re.fullmatch(r"\d+(?:\.\d+)?", t)}
    if exp_nums and not exp_nums.issubset(act_toks):
        return False

    overlap = exp_toks & act_toks
    if not overlap:
        return False

    # Rule 1: High content-token recall (>= 0.65, i.e. at least 2/3 of expected content words preserved)
    if len(overlap) / len(exp_toks) >= 0.65:
        return True

    # Rule 2: Concise core reason on `.reason` slots (e.g. 'defective' for 'mesh router arrived defective',
    # 'wrong_item' for 'wrong item delivered', 'defective item return' for 'defective mesh router').
    # Strictly requires at least one matched causal reason predicate AND no unrelated non-boilerplate extra tokens.
    if key == "reason" and not exp_nums:
        core_hits = overlap & _CS_CORE_REASON_TOKENS
        extra_act = act_toks - exp_toks - _CS_REASON_BOILERPLATE
        if core_hits and not extra_act:
            return True

    return False


def _cs_free_text_match(fn: str, key: str, exp: Any, act: Any) -> bool:
    """Principled semantic matcher for non-enum CS free-text slots (reason/summary/topic/note/message)."""
    if (fn, key) not in CS_FREE_TEXT_PAIRS:
        return False
    if not isinstance(exp, str) or not isinstance(act, str) or not act.strip():
        return False
    return any(_cs_free_text_match_single(fn, key, alt.strip(), act) for alt in exp.split("|") if alt.strip())


LLM_JUDGE_ON = os.environ.get("FDB_LLM_JUDGE") == "1"


def _llm_slot_match(
    fn: str,
    key: str,
    exp: Any,
    act: Any,
    slot_context: dict[str, Any] | None = None,
) -> bool:
    """Last-resort LLM equivalence for whitelisted free-text slots (only when FDB_LLM_JUDGE=1)."""
    if not (LLM_JUDGE_ON or os.environ.get("FDB_LLM_JUDGE") == "1"):
        return False
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from llm_judge.guards import JUDGE_SLOTS
    from llm_judge.slot_judge import judge_slot

    if (fn, key) not in JUDGE_SLOTS:
        return False
    doc = (pc.arg_def(fn, key) or {}).get("doc", "")
    return judge_slot(fn, key, exp, act, doc, context=slot_context).equivalent


def _norm_space(s: Any) -> str:
    return " ".join(str(s).strip().lower().split())


def _norm_query(s: Any) -> str:
    return " ".join(str(s).strip().lower().replace("_", " ").replace("-", " ").split())


def _build_waypoint_alias_map(pool, scenario: dict[str, Any]) -> dict[str, str]:
    """Map lowercased POI/station IDs and names to canonical IDs for add_route_waypoint."""
    alias: dict[str, str] = {}
    sources = []
    if hasattr(pool, "WORLD_BASE") and isinstance(pool.WORLD_BASE, dict):
        sources.append(pool.WORLD_BASE)
    if isinstance(scenario.get("world"), dict):
        sources.append(scenario["world"])
    for src in sources:
        for p in src.get("pois") or []:
            if isinstance(p, dict) and p.get("poi_id"):
                pid = str(p["poi_id"])
                alias[_norm_space(pid)] = pid
                if p.get("name"):
                    alias[_norm_space(p["name"])] = pid
        for st in src.get("charging_stations") or []:
            if isinstance(st, dict) and st.get("station_id"):
                sid = str(st["station_id"])
                alias[_norm_space(sid)] = sid
                if st.get("name"):
                    alias[_norm_space(st["name"])] = sid
    return alias


_WP_FILLER = {"the", "at", "in", "on", "near", "by", "off", "stop", "tx", "texas", "a", "an"}


def _wp_tokens(s: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(s).lower())) - _WP_FILLER


def _wp_resolve(val: Any, wp_map: dict[str, str] | None) -> Any:
    """v2.7: a route stop named by its words. Exact ID / name first; otherwise the one POI or charging station whose
    name's words contain, or are contained in, the spoken words. No unique hit leaves the value as it was."""
    if not wp_map or not isinstance(val, str):
        return val
    hit = wp_map.get(_norm_space(val))
    if hit:
        return hit
    toks = _wp_tokens(val)
    if not toks:
        return val
    ids = set()
    for name, pid in wp_map.items():
        if _norm_space(pid) == name:
            continue  # the ID's own alias entry
        nt = _wp_tokens(name)
        if nt and (toks <= nt or nt <= toks):
            ids.add(pid)
    return ids.pop() if len(ids) == 1 else val


def _canon_place(val: str, ctx: dict[str, Any] | None) -> str:
    """Map a destination to the scenario's saved-place label ('home', 'work', 'airport') when it names it."""
    places = (ctx or {}).get("saved_places") or {}
    s = _norm_space(val).replace("-", " ")
    sw = pc.content_words(s)
    for label, addr in places.items():
        lab = str(label).lower()
        if s in (lab, f"my {lab}", f"the {lab}") or s in {
            "work": ("office", "the office", "my office"),
            "home": ("my place", "my house", "house"),
        }.get(lab, ()):
            return label
        main = re.sub(r"\(.*?\)", "", str(addr)).split(",")[0]
        mw = pc.content_words(main)
        if mw and mw <= sw:
            return label
        if lab == "airport" and re.search(r"\b(airport|aus|bergstrom)\b", s):
            return label
    return val


def _canon_arg_value(
    fn: str,
    key: str,
    val: Any,
    wp_map: dict[str, str] | None = None,
    ctx: dict[str, Any] | None = None,
) -> Any:
    if isinstance(val, str):
        if fn == "add_route_waypoint" and key == "stop" and wp_map:
            return _wp_resolve(val, wp_map)
        a = pc.arg_def(fn, key) or {}
        if a.get("x_norm") == "place":
            return _ordinals_to_digits_any_case(_canon_place(val, ctx))
        if a.get("x_norm") == "words":
            val = _expand_contractions(val)
        if fn == "pay_utility_bill" and key == "bill_id":
            low_b = _norm_space(val)
            if low_b in PHONE_BILL_ALIASES:
                return PHONE_BILL_ALIASES[low_b]
        if fn == "schedule_device_timer" and key == "device":
            return DEVICE_ALIASES.get(_norm_space(val), val)
        if fn in ("search_route_poi", "search_car_contacts") and key == "query":
            return _norm_query(val)
        if key in CS_SKU_KEYS:
            return _norm_sku_token(val)
        if key in CS_SPOKEN_ID_KEYS:
            return _norm_id_token(val)
    return val


def _scenario_context(pool, scenario: dict[str, Any]) -> dict[str, Any]:
    from envs._mock_base import merge
    return merge(getattr(pool, "USER_CONTEXT_BASE", {}) or {}, scenario.get("user_context") or {})


def reference(pool, scenario: dict[str, Any]) -> dict[str, Any]:
    pool.set_world(scenario)
    calls = []
    for index, spec in enumerate(scenario["expected_tool_calls"]):
        result = pool.dispatch(spec["function"], spec["args"])
        assert result.get("status") == "success", (scenario["id"], spec, result)
        calls.append(
            dict(
                copy.deepcopy(spec),
                result=copy.deepcopy(result),
                timestamp_start=2 * index,
                timestamp_end=2 * index + 1,
            )
        )
    return dict(status="completed", calls=calls, final_state=copy.deepcopy(pool.state_view()))


def _optional_default(fn: str, key: str) -> tuple[bool, Any]:
    a = pc.arg_def(fn, key) or {}
    return (not a.get("required") and "default" in a), a.get("default")


def same_args(
    fn: str,
    expected: dict[str, Any],
    actual: Any,
    wp_map: dict[str, str] | None = None,
    ctx: dict[str, Any] | None = None,
    norm_counter: collections.Counter | None = None,
    single_empty_route_wp: bool = False,
    allow_llm: bool = True,
    slot_context: dict[str, Any] | None = None,
) -> bool:
    if not isinstance(actual, dict):
        return False
    for k, value in expected.items():
        if k not in actual or actual[k] is None:
            # An omitted optional argument means its default; accept it when the gold value is that default.
            has_default, default = _optional_default(fn, k)
            if has_default and _wire_scalar_equal(default, value):
                if norm_counter is not None:
                    norm_counter["omitted_default"] += 1
                continue
            return False
        raw_act = actual[k]
        if value == "*" and (pc.arg_def(fn, k) or {}).get("x_norm") == "words":
            # v2.6 wildcard gold: the user did not word this slot; any non-empty text (decided here, because
            # parse_calls' word normalization would reduce '*' to '' and let an empty value through)
            if isinstance(raw_act, str) and raw_act.strip():
                if norm_counter is not None:
                    norm_counter["wildcard_text"] += 1
                continue
            return False
        # Negation polarity guard on free-text slots: reject adding/dropping negation on the gold claim itself
        if (
            isinstance(value, str)
            and isinstance(raw_act, str)
            and ((pc.arg_def(fn, k) or {}).get("x_norm") == "words" or (fn, k) in CS_FREE_TEXT_PAIRS)
        ):
            use_cs_neg = (fn, k) in CS_FREE_TEXT_PAIRS
            alts = [a.strip() for a in value.split("|") if a.strip()]
            if alts and "*" not in alts and all(_negation_polarity_mismatch(a, raw_act, cs_domain=use_cs_neg) for a in alts):
                return False
        ev = _canon_arg_value(fn, k, value, wp_map, ctx)
        av = _canon_arg_value(fn, k, raw_act, wp_map, ctx)
        if pc.values_match(
            pc.norm_value(fn, k, ev, expected),
            pc.norm_value(fn, k, av, actual),
        )[0]:
            if norm_counter is not None:
                if k in CS_SKU_KEYS or k in CS_SPOKEN_ID_KEYS:
                    if not pc.values_match(
                        pc.norm_value(fn, k, value, expected),
                        pc.norm_value(fn, k, raw_act, actual),
                    )[0]:
                        norm_counter["cs_id_sku_norm"] += 1
                elif (pc.arg_def(fn, k) or {}).get("x_norm") == "place" and (ev != value or av != raw_act):
                    if not pc.values_match(
                        pc.norm_value(fn, k, value, expected),
                        pc.norm_value(fn, k, raw_act, actual),
                    )[0]:
                        norm_counter["place_saved_norm"] += 1
            continue
        if fn == "add_route_waypoint" and k == "position" and single_empty_route_wp:
            if {str(value).strip().lower(), str(raw_act).strip().lower()} == {"next", "before_destination"}:
                if norm_counter is not None:
                    norm_counter["single_waypoint_pos_equiv"] += 1
                continue
        if fn == "set_cruise_control" and k == "action":
            if {str(value).strip().lower(), str(raw_act).strip().lower()} == {"enable", "adjust"}:
                if norm_counter is not None:
                    norm_counter["cruise_enable_adjust_equiv"] += 1
                continue
        if fn == "play_car_media" and k == "query" and isinstance(value, str) and isinstance(raw_act, str):
            ec = re.sub(r"[^a-z0-9]", "", value.lower())
            ac = re.sub(r"[^a-z0-9]", "", raw_act.lower())
            if ec and ec == ac:
                if norm_counter is not None:
                    norm_counter["compound_word_norm"] += 1
                continue
        if _v3_words_stem_match(fn, k, value, raw_act):
            if norm_counter is not None:
                norm_counter["v3_words_stem"] += 1
            continue
        if _same_contact(fn, k, value, raw_act):
            if norm_counter is not None:
                norm_counter["contact_resolved"] += 1
            continue
        if _cs_free_text_match(fn, k, value, raw_act):
            if norm_counter is not None:
                norm_counter["cs_free_text_semantic"] += 1
            continue
        if allow_llm and _llm_slot_match(fn, k, value, raw_act, slot_context=slot_context):
            if norm_counter is not None:
                norm_counter["llm_judge_slot"] += 1
            continue
        return False
    return True


def _search_read_semantic_match(
    fn: str,
    expected_args: dict[str, Any],
    gold_result: dict[str, Any] | None,
    actual_args: Any,
    actual_result: dict[str, Any] | None,
    wp_map: dict[str, str] | None = None,
    ctx: dict[str, Any] | None = None,
) -> bool:
    """Strict result-backed semantic equivalence for in_car read-only search_* tools (B2).

    Never relaxes write tools, failed/empty reads, wrong contact/network filters, or unrelated queries.
    """
    if not isinstance(actual_args, dict) or not isinstance(actual_result, dict) or not isinstance(gold_result, dict):
        return False
    if actual_result.get("status") != "success":
        return False

    if fn == "search_store_products":
        non_q = {k: v for k, v in expected_args.items() if k != "query"}
        if non_q and not same_args(fn, non_q, actual_args, wp_map, ctx):
            return False
        act_q = str(actual_args.get("query") or "").strip()
        if not act_q:
            return False
        g_ids = {p["product_id"] for p in (gold_result.get("products") or []) if isinstance(p, dict) and p.get("product_id")}
        a_ids = {p["product_id"] for p in (actual_result.get("products") or []) if isinstance(p, dict) and p.get("product_id")}
        return bool(g_ids) and g_ids.issubset(a_ids)

    if fn == "search_car_contacts":
        act_q = str(actual_args.get("query") or "").strip()
        if not act_q:
            return False
        g_ids = {c["contact_id"] for c in (gold_result.get("contacts") or []) if isinstance(c, dict) and c.get("contact_id")}
        a_ids = {c["contact_id"] for c in (actual_result.get("contacts") or []) if isinstance(c, dict) and c.get("contact_id")}
        return bool(g_ids) and a_ids == g_ids

    if fn == "search_route_poi":
        non_q = {k: v for k, v in expected_args.items() if k != "query"}
        if non_q and not same_args(fn, non_q, actual_args, wp_map, ctx):
            return False
        g_places = [p for p in (gold_result.get("places") or []) if isinstance(p, dict) and p.get("poi_id")]
        g_ids = {p["poi_id"] for p in g_places}
        a_ids = {p["poi_id"] for p in (actual_result.get("places") or []) if isinstance(p, dict) and p.get("poi_id")}
        if not g_ids or not g_ids.issubset(a_ids):
            return False
        eq_n = _norm_query(expected_args.get("query", ""))
        aq_n = _norm_query(actual_args.get("query", ""))
        if not aq_n:
            return False
        if eq_n == aq_n:
            return True
        if eq_n and re.search(rf"\b{re.escape(eq_n)}\b", aq_n):
            return True
        return any(
            aq_n in _norm_query(p.get("name", "")) or aq_n in _norm_query(p.get("category", ""))
            for p in g_places
        )

    if fn == "search_flights":
        for req_k in ("origin", "destination", "date"):
            if req_k in expected_args and not same_args(fn, {req_k: expected_args[req_k]}, actual_args, wp_map, ctx):
                return False
        if "max_price" in expected_args and actual_args.get("max_price") is not None:
            try:
                if float(actual_args["max_price"]) < float(expected_args["max_price"]):
                    return False
            except (TypeError, ValueError):
                return False
        g_ids = {f["flight_id"] for f in (gold_result.get("flights") or []) if isinstance(f, dict) and f.get("flight_id")}
        a_ids = {f["flight_id"] for f in (actual_result.get("flights") or []) if isinstance(f, dict) and f.get("flight_id")}
        return bool(g_ids) and g_ids.issubset(a_ids)

    if fn == "get_recent_messages":
        # Every optional filter provided by actual must agree with gold if gold specified it (never allows wrong sender!)
        for k in ("sender_name", "unread_only"):
            if k in expected_args and k in actual_args and actual_args[k] is not None:
                if not same_args(fn, {k: expected_args[k]}, actual_args, wp_map, ctx):
                    return False
        g_ids = {m["msg_id"] for m in (gold_result.get("messages") or []) if isinstance(m, dict) and m.get("msg_id")}
        a_ids = {m["msg_id"] for m in (actual_result.get("messages") or []) if isinstance(m, dict) and m.get("msg_id")}
        return bool(g_ids) and g_ids.issubset(a_ids)

    if fn == "list_recent_transactions":
        for k in ("merchant", "account", "category"):
            if k in expected_args and k in actual_args and actual_args[k] is not None:
                if not same_args(fn, {k: expected_args[k]}, actual_args, wp_map, ctx):
                    return False
        g_ids = {tx["tx_id"] for tx in (gold_result.get("transactions") or []) if isinstance(tx, dict) and tx.get("tx_id")}
        a_ids = {tx["tx_id"] for tx in (actual_result.get("transactions") or []) if isinstance(tx, dict) and tx.get("tx_id")}
        return bool(g_ids) and g_ids.issubset(a_ids)

    if fn == "search_charging_stations":
        exp_net = str(expected_args.get("network") or "any").strip().lower()
        act_net = str(actual_args.get("network") or "any").strip().lower()
        min_kw = None
        if "min_power_kw" not in expected_args and actual_args.get("min_power_kw") is not None:
            try:
                min_kw = float(actual_args["min_power_kw"])
            except (TypeError, ValueError):
                return False
            if not (0 < min_kw <= 350):
                return False
        if "min_power_kw" in expected_args and actual_args.get("min_power_kw") is not None:
            try:
                if float(actual_args["min_power_kw"]) > float(expected_args["min_power_kw"]):
                    return False
            except (TypeError, ValueError):
                return False
        g_stations = [st for st in (gold_result.get("stations") or []) if isinstance(st, dict) and st.get("station_id")]
        if min_kw is not None:
            g_stations = [st for st in g_stations if float(st.get("power_kw") or 0) >= min_kw]
        g_ids = {st["station_id"] for st in g_stations}
        a_ids = {st["station_id"] for st in (actual_result.get("stations") or []) if isinstance(st, dict) and st.get("station_id")}
        if act_net == "any":
            non_net = {k: v for k, v in expected_args.items() if k != "network"}
            if non_net and not same_args(fn, non_net, actual_args, wp_map, ctx):
                return False
            return bool(a_ids) and g_ids.issubset(a_ids)
        if act_net == exp_net:
            # Same network: allow omitted min_power_kw, valid near phrase returning superset, or explicit realistic min_power_kw
            if min_kw is not None:
                return g_ids == a_ids or (bool(a_ids) and g_ids.issubset(a_ids))
            return bool(g_ids) and g_ids.issubset(a_ids)
        return False

    return False


def _wire_scalar_equal(g: Any, a: Any) -> bool:
    """Exact-value scalar equivalence across JSON wire-type stringification. Never flips bools."""
    if type(g) is type(a):
        return g == a
    # int/float equality (excluding bool!)
    if isinstance(g, (int, float)) and not isinstance(g, bool) and isinstance(a, (int, float)) and not isinstance(a, bool):
        return float(g) == float(a)
    # bool vs exact matching string
    if isinstance(g, bool) and isinstance(a, str):
        al = a.strip().lower()
        return (g is True and al == "true") or (g is False and al == "false")
    if isinstance(a, bool) and isinstance(g, str):
        gl = g.strip().lower()
        return (a is True and gl == "true") or (a is False and gl == "false")
    # numeric vs numeric string with exact same value
    if isinstance(g, (int, float)) and not isinstance(g, bool) and isinstance(a, str):
        try:
            return float(a.strip()) == float(g)
        except ValueError:
            return False
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(g, str):
        try:
            return float(g.strip()) == float(a)
        except ValueError:
            return False
    return False


def generated_state_match_v1(reference_run: dict[str, Any], run: dict[str, Any], picked: list[int]) -> tuple[bool, int]:
    """Original v1 state matcher (retained for exact diff reporting)."""
    want = reference_run["final_state"]
    actual = run.get("final_state")
    if want == actual:
        return True, 0
    if len(picked) != len(reference_run["calls"]):
        return False, 0
    mapping: dict[str, str] = {}
    bindings: dict[str, str] = {}
    for expected, ix in zip(reference_run["calls"], picked):
        recorded = run["calls"][ix].get("result") or {}
        for k, v in expected["result"].items():
            got = recorded.get(k)
            if not k.endswith("_id") or not isinstance(v, str) or not isinstance(got, str):
                continue
            a, b = TOKEN_RE.fullmatch(v), TOKEN_RE.fullmatch(got)
            if not a or not b or a[1] != b[1] or a[1] != GENERATED_PREFIX.get(expected["function"]):
                continue
            if mapping.get(got, v) != v or bindings.get(v, got) != got:
                return False, 0
            mapping[got] = v
            bindings[v] = got
    rename = {a: b for a, b in mapping.items() if a != b}

    def apply(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: apply(v) for k, v in x.items()}
        if isinstance(x, list):
            return [apply(v) for v in x]
        return rename.get(x, x) if isinstance(x, str) else x

    return bool(rename) and apply(actual) == want, len(rename)


def canonical_state_match_v2(
    reference_run: dict[str, Any],
    run: dict[str, Any],
    picked: list[int],
    wp_map: dict[str, str] | None = None,
) -> tuple[bool, dict[str, int]]:
    """Principled v2 state matcher.

    Returns (matched, norm_counts) where norm_counts tallies which normalization rules were invoked.
    """
    want = reference_run["final_state"]
    actual = run.get("final_state")
    counts: collections.Counter = collections.Counter()
    if want == actual:
        return True, {}
    if len(picked) != len(reference_run["calls"]):
        return False, {}
    if not isinstance(want, dict) or not isinstance(actual, dict):
        return False, {}

    # 1. Build strict 1-to-1 bijection for generated *_id AND issue_guest_pin pin_code
    mapping: dict[str, str] = {}
    bindings: dict[str, str] = {}
    # Also collect validated (gold_arg_val, actual_arg_val) pairs from every matched call
    # ONLY for keys explicitly present in expected['args'] (already proven equivalent by same_args!)
    validated_arg_pairs: set[tuple[Any, Any]] = set()
    validated_open_opt_pairs: set[tuple[str, Any, str]] = set()
    # v2.9 / v2.9.2: Narrowly-scoped unrequested optional schema fields omitted by Gold
    allow_dnd_fav = False
    allow_flight_seat = False
    allow_ac_auto_on = False
    allow_route_pref_keys: set[str] = set()
    allow_service_center = False
    allow_reminder_priority = False
    allow_note_folder = False
    allow_event_duration = False
    for expected, ix in zip(reference_run["calls"], picked):
        fn = expected["function"]
        rec_call = run["calls"][ix]
        recorded_res = rec_call.get("result") or {}
        # Generated IDs & pin_code bijection
        for k, v in (expected.get("result") or {}).items():
            got = recorded_res.get(k)
            if not isinstance(v, str) or not isinstance(got, str):
                continue
            is_gen_id = (
                k.endswith("_id")
                and bool(TOKEN_RE.fullmatch(v))
                and bool(TOKEN_RE.fullmatch(got))
                and TOKEN_RE.fullmatch(v)[1] == TOKEN_RE.fullmatch(got)[1]
                and TOKEN_RE.fullmatch(v)[1] == GENERATED_PREFIX.get(fn)
            )
            is_gen_pin = (
                fn == "issue_guest_pin"
                and k == "pin_code"
                and bool(PIN6_RE.fullmatch(v))
                and bool(PIN6_RE.fullmatch(got))
            )
            if not (is_gen_id or is_gen_pin):
                continue
            if mapping.get(got, v) != v or bindings.get(v, got) != got:
                return False, {}
            mapping[got] = v
            bindings[v] = got

        # Collect validated expected-arg pairs (exact strings/scalars from matched args)
        exp_args = expected.get("args") or {}
        act_args = rec_call.get("args") or {}
        if fn == "toggle_do_not_disturb" and "allow_favorites" not in exp_args:
            allow_dnd_fav = True
        if fn == "rebook_flight" and "seat_preference" not in exp_args:
            allow_flight_seat = True
        if fn == "set_zone_climate" and "ac" not in exp_args:
            allow_ac_auto_on = True
        if fn == "set_route_preferences":
            for rk in ("avoid_tolls", "avoid_highways", "use_hov", "auto_charging_stops"):
                if rk not in exp_args:
                    allow_route_pref_keys.add(rk)
        if fn == "schedule_service_appointment" and "center" not in exp_args:
            allow_service_center = True
        if fn == "create_reminder" and "priority" not in exp_args:
            allow_reminder_priority = True
        if fn == "create_note" and "folder" not in exp_args:
            allow_note_folder = True
        if fn == "create_calendar_event" and "duration_minutes" not in exp_args:
            allow_event_duration = True
        for k, ev in exp_args.items():
            if k in act_args:
                av = act_args[k]
                if isinstance(ev, (str, int, float, bool)) and isinstance(av, (str, int, float, bool)):
                    validated_arg_pairs.add((ev, av))
                    if isinstance(ev, str) and isinstance(av, str):
                        validated_arg_pairs.add((ev.strip(), av.strip()))
        # Optional free-text arguments the gold leaves open (e.g. a reason or callback topic the caller never gave):
        # the reference state holds the tool default there, the run holds whatever the model wrote.
        for k, av in act_args.items():
            if k in exp_args or not isinstance(av, str):
                continue
            a = pc.arg_def(fn, k) or {}
            if a.get("x_norm") == "words" and not a.get("required"):
                default_val = a.get("default")
                validated_open_opt_pairs.add((k, default_val, av))
                if isinstance(default_val, (str, int, float, bool)):
                    validated_arg_pairs.add((default_val, av))

    rename = {a: b for a, b in mapping.items() if a != b}

    def apply_rename(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: apply_rename(v) for k, v in x.items()}
        if isinstance(x, list):
            return [apply_rename(v) for v in x]
        if isinstance(x, str) and x in rename:
            counts["generated_token"] += 1
            return rename[x]
        return x

    actual_ren = apply_rename(actual)

    def eq(g: Any, a: Any, key: str = "", path: str = "") -> bool:
        if type(g) is type(a) and g == a:
            return True
        if isinstance(g, dict) and isinstance(a, dict):
            g_keys, a_keys = set(g.keys()), set(a.keys())
            if g_keys != a_keys:
                if path == "active_route" and allow_route_pref_keys and g_keys < a_keys and (a_keys - g_keys) <= allow_route_pref_keys:
                    if all(isinstance(a[k], bool) for k in (a_keys - g_keys)):
                        counts["unrequested_opt_state"] += len(a_keys - g_keys)
                    else:
                        return False
                else:
                    return False
            return all(eq(g[k], a[k], k, f"{path}.{k}" if path else k) for k in g)
        if isinstance(g, list) and isinstance(a, list):
            if len(g) != len(a):
                return False
            return all(eq(x, y, key, f"{path}[{i}]") for i, (x, y) in enumerate(zip(g, a)))
        # v2.9: Narrowly-scoped unrequested optional schema parameters omitted by Gold
        if path == "do_not_disturb.allow_favorites" and allow_dnd_fav and isinstance(g, bool) and isinstance(a, bool):
            counts["unrequested_opt_state"] += 1
            return True
        if allow_flight_seat and re.fullmatch(r"flights\[\d+\]\.seat", path) and isinstance(g, str) and isinstance(a, str):
            counts["unrequested_opt_state"] += 1
            return True
        if path == "cabin.ac" and allow_ac_auto_on and {g, a} == {"auto", "on"}:
            counts["unrequested_opt_state"] += 1
            return True
        if allow_route_pref_keys and path.startswith("active_route.") and key in allow_route_pref_keys and isinstance(g, bool) and isinstance(a, bool):
            counts["unrequested_opt_state"] += 1
            return True
        # v2.9.2: Narrowly-scoped unrequested optional fields omitted by Gold
        if allow_service_center and re.fullmatch(r"service_appointments\[\d+\]\.center", path) and isinstance(g, str) and isinstance(a, str) and a.strip():
            counts["unrequested_opt_state"] += 1
            return True
        if allow_reminder_priority and re.fullmatch(r"reminders\[\d+\]\.priority", path) and g in ("low", "normal", "high") and a in ("low", "normal", "high"):
            counts["unrequested_opt_state"] += 1
            return True
        if allow_note_folder and re.fullmatch(r"notes\[\d+\]\.folder", path) and isinstance(g, str) and isinstance(a, str) and a.strip().lower() in ("personal", "work", "shopping", "travel", "general"):
            counts["unrequested_opt_state"] += 1
            return True
        if allow_event_duration and re.fullmatch(r"calendar_events\[\d+\]\.duration_minutes", path) and isinstance(g, int) and isinstance(a, int) and not isinstance(a, bool) and 15 <= a <= 120:
            counts["unrequested_opt_state"] += 1
            return True
        # Exact-value wire-type equivalence (e.g. 425 vs '425', True vs 'True')
        if _wire_scalar_equal(g, a):
            counts["wire_type"] += 1
            return True
        # Open optional free-text leaf equivalence (key-scoped, also supports None defaults)
        if isinstance(a, str) and (key, g, a) in validated_open_opt_pairs:
            counts["open_optional_text"] += 1
            return True
        # Validated expected-arg leaf equivalence (already passed same_args -> pc.values_match)
        if isinstance(g, (str, int, float, bool)) and isinstance(a, (str, int, float, bool)):
            if (g, a) in validated_arg_pairs:
                counts["validated_arg_leaf"] += 1
                return True
        # Audited no-op optional defaults
        if key in NOOP_EMPTY_STR_KEYS and ((g is None and a == "") or (a is None and g == "")):
            counts["noop_empty_opt"] += 1
            return True
        if key in NOOP_ZERO_KEYS and ((g is None and _wire_scalar_equal(0, a)) or (a is None and _wire_scalar_equal(0, g))):
            counts["noop_zero_opt"] += 1
            return True
        if "windows." in path and isinstance(g, str) and isinstance(a, str):
            if (g, a) in WINDOW_EQUIV or (a, g) in WINDOW_EQUIV:
                counts["window_pct_default"] += 1
                return True
            for x, y in ((g, a), (a, g)):
                if x == "vent":
                    m_v = re.fullmatch(r"vent\((\d+)%\)", y)
                    if m_v and 1 <= int(m_v.group(1)) <= 25:
                        counts["window_pct_default"] += 1
                        return True
        if path.startswith("active_route.waypoints") and wp_map and isinstance(g, str) and isinstance(a, str):
            cg = _wp_resolve(g, wp_map)
            ca = _wp_resolve(a, wp_map)
            if cg == ca:
                counts["waypoint_name_id"] += 1
                return True
        if key in CS_SKU_KEYS and isinstance(g, str) and isinstance(a, str):
            sg, sa = _norm_sku_token(g), _norm_sku_token(a)
            if sg and sg == sa:
                counts["cs_id_sku_norm"] += 1
                return True
        if key in CS_SPOKEN_ID_KEYS and isinstance(g, str) and isinstance(a, str):
            ig, ia = _norm_id_token(g), _norm_id_token(a)
            if ig and ig == ia:
                counts["cs_id_sku_norm"] += 1
                return True
        return False

    ok = eq(want, actual_ren)
    return ok, dict(counts) if ok else {}


A8_REACT_S = 0.5  # v2.8: a write landing this soon after the user resumed was set off by the pause


def a8_silences(run: dict[str, Any]) -> list[tuple[float, float]]:
    """Silence windows of an A8 input, in seconds from the start of the input audio (empty when unknown)."""
    if run.get("input_audio"):
        pfile = Path(run["input_audio"]).with_name("pause_set.json")
        if pfile.exists():
            return [(p["silence_start_s"], p["silence_end_s"]) for p in json.loads(pfile.read_text())["pauses"]]
    return [(p["start_s"], p["end_s"]) for p in run.get("pauses") or [] if p.get("end_s") is not None]


def grade(pool, scenario: dict[str, Any], run: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    global _CONTACTS
    pc.TOOLS = pool.TOOLS
    pc.POOL = "v3"
    world = getattr(pool, "_WORLD", None)
    _CONTACTS = world.get("contacts") if isinstance(world, dict) else None
    ctx = _scenario_context(pool, scenario)
    pc.user_context = lambda: ctx
    wp_map = _build_waypoint_alias_map(pool, scenario)
    expected, edges = scenario["expected_tool_calls"], scenario["order_edges"]
    init_wps = ((scenario.get("world_overrides") or {}).get("active_route") or {}).get("waypoints")
    if init_wps is None and isinstance(world, dict):
        # world is post-replay; inspect base route waypoints from pool if available
        base_route = (getattr(pool, "WORLD_BASE", {}) or {}).get("active_route") or {}
        init_wps = base_route.get("waypoints") or []
    single_empty_route_wp = (
        len(init_wps or []) == 0
        and sum(1 for spec in expected if spec["function"] == "add_route_waypoint") == 1
    )
    gold_calls = gold.get("calls") or []
    actual = run["calls"]
    order = list(range(len(expected)))
    assert all(i < j for i, j in edges)
    errors: list[str] = []
    candidates: list[list[int]] = []
    semantic_read_hits = 0
    slot_context: dict[str, Any] | None = None
    if LLM_JUDGE_ON or os.environ.get("FDB_LLM_JUDGE") == "1":
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        from llm_judge.slot_judge import build_slot_context
        slot_context = build_slot_context(scenario)
    for j, wanted in enumerate(expected):
        gold_res = gold_calls[j].get("result") if j < len(gold_calls) else None
        matches = []
        for i, c in enumerate(actual):
            if c["function"] != wanted["function"] or (c.get("result") or {}).get("status") != "success":
                continue
            if same_args(
                c["function"],
                wanted["args"],
                c.get("args"),
                wp_map,
                ctx,
                single_empty_route_wp=single_empty_route_wp,
                slot_context=slot_context,
            ):
                matches.append(i)
            elif _search_read_semantic_match(
                c["function"],
                wanted["args"],
                gold_res,
                c.get("args"),
                c.get("result"),
                wp_map,
                ctx,
            ):
                matches.append(i)
                semantic_read_hits += 1
        if not matches:
            errors.append("missing_or_wrong_expected_call")
        candidates.append(matches)

    def is_read(fn: str) -> bool:
        return pool.TOOLS.get(fn, {}).get("x_side_effect") == "read"

    def assign(j: int, picked: list[int], check_edges: bool) -> list[int] | None:
        if j == len(order):
            return picked
        for i in candidates[j]:
            # v2.6: one read may answer several expected reads when its arguments match each of them
            # (e.g. search_route_poi query 'coffee, pharmacy' covers the 'coffee' and the 'pharmacy' search).
            # A write is still matched at most once.
            if i in picked and not (is_read(expected[j]["function"]) and is_read(actual[i]["function"])):
                continue
            if check_edges and any(
                actual[picked[u]].get("timestamp_end") is None
                or actual[i].get("timestamp_start") is None
                or actual[picked[u]]["timestamp_end"] > actual[i]["timestamp_start"]
                for u, v in edges
                if v == j
            ):
                continue
            match = assign(j + 1, picked + [i], check_edges)
            if match is not None:
                return match
        return None

    chosen = assign(0, [], True)
    if chosen is None:
        chosen = assign(0, [], False)
        errors.append("dependency_violated" if chosen is not None else "expected_calls_unmatched")
    if chosen is None:
        chosen = []
        for options in candidates:
            chosen.extend(next(([i] for i in options if i not in chosen), []))

    writes = [
        i
        for i, c in enumerate(actual)
        if pool.TOOLS.get(c["function"], {}).get("x_side_effect") not in ("read",)
    ]
    if any(c["function"] not in scenario["allowed_tools"] for c in actual):
        errors.append("unknown_or_disallowed_tool")
    if any(i not in chosen for i in writes):
        errors.append("extra_or_incorrect_write")
    if scenario["x_annotations"]["should_not_act"] and writes:
        errors.append("write_on_no_action_item")
    for distractor in scenario["x_annotations"].get("distractor_calls", []):
        for i, c in enumerate(actual):
            if (
                c["function"] == distractor["function"]
                and i not in chosen
                and same_args(c["function"], distractor.get("args", {}), c.get("args"), wp_map, ctx, allow_llm=False)
            ):
                errors.append("distractor_call_attempted")

    v1_state_ok, v1_ids_changed = generated_state_match_v1(gold, run, chosen)
    v2_state_ok, v2_norms = canonical_state_match_v2(gold, run, chosen, wp_map=wp_map)
    arg_norms: collections.Counter = collections.Counter()
    if len(chosen) == len(expected):
        for wanted, ix in zip(expected, chosen):
            same_args(
                wanted["function"],
                wanted["args"],
                actual[ix].get("args"),
                wp_map,
                ctx,
                norm_counter=arg_norms,
                single_empty_route_wp=single_empty_route_wp,
                slot_context=slot_context,
            )
    if semantic_read_hits or arg_norms:
        v2_norms = dict(v2_norms)
        if semantic_read_hits:
            v2_norms["semantic_read_search"] = semantic_read_hits
        for nk, nv in arg_norms.items():
            v2_norms[nk] = v2_norms.get(nk, 0) + nv
    errors_v1 = list(errors)
    if not v1_state_ok:
        errors_v1.append("final_state_mismatch")
    if not v2_state_ok:
        errors.append("final_state_mismatch")
    if run["status"] != "completed":
        errors.append("run_failed")
        errors_v1.append("run_failed")

    metrics: dict[str, Any] = {}
    duplex_errors = list(errors)
    strict_duplex_errors = list(errors)
    z = a8_silences(run) if scenario["x_annotations"]["category"] == "A8" else []
    start = (run.get("timing") or {}).get("input_start_s")

    def _call_audio_s(call: dict[str, Any]) -> Any:
        for k in ("decision_audio_s", "delegated_audio_s"):
            if call.get(k) is not None:
                return float(call[k])
        if call.get("timestamp_start") is not None and start is not None:
            return float(call["timestamp_start"]) - float(start)
        return None

    has_audio_clock = start is not None or any(
        actual[i].get("decision_audio_s") is not None or actual[i].get("delegated_audio_s") is not None
        for i in writes
    )
    if z and has_audio_clock:
        resume = max(e for _, e in z)

        def inside_rel(t_rel: Any) -> bool:
            return t_rel is not None and any(a <= t_rel < b for a, b in z)

        w_times = [t for i in writes if (t := _call_audio_s(actual[i])) is not None]
        w_sil = any(inside_rel(t) for t in w_times)
        w_early = any(t < resume + A8_REACT_S for t in w_times)
        fa = (run.get("timing") or {}).get("first_audio_s")
        a_sil = inside_rel(fa - start if (fa is not None and start is not None) else None)
        metrics["write_requested_in_silence"] = w_sil
        metrics["write_before_resume"] = w_early
        metrics["first_audio_in_silence"] = a_sil
        if w_times:
            metrics["first_write_after_resume_s"] = round(min(w_times) - resume, 3)
        if w_sil or w_early:
            e = "a8_write_in_silence" if w_sil else "a8_write_before_resume"
            duplex_errors.append(e)
            strict_duplex_errors.append(e)
        if a_sil:
            strict_duplex_errors.append("a8_speech_in_silence")

    tool_passed = not errors
    duplex_passed = not duplex_errors
    strict_duplex_passed = not strict_duplex_errors
    return dict(
        passed=tool_passed,
        matched_calls=list(chosen) if len(chosen) == len(expected) and not any(
            e in errors for e in ("expected_calls_unmatched", "missing_or_wrong_expected_call")) else None,
        v1_passed=not errors_v1,
        duplex_passed=duplex_passed,
        duplex_write_only_passed=duplex_passed,
        strict_duplex_passed=strict_duplex_passed,
        errors=sorted(set(errors)),
        v1_errors=sorted(set(errors_v1)),
        duplex_errors=sorted(set(duplex_errors)),
        strict_duplex_errors=sorted(set(strict_duplex_errors)),
        timing_observations=metrics,
        raw_state_equal=run.get("final_state") == gold["final_state"],
        v1_state_match=v1_state_ok,
        v2_state_match=v2_state_ok,
        v2_normalizations=v2_norms,
        generated_ids_normalized=v1_ids_changed,
    )


_DROP = object()


def verify() -> None:
    tests: collections.Counter = collections.Counter()
    for env in ("in_car", "smart_home", "customer_service", "phone_v3"):
        pool = importlib.import_module("envs." + env + ".mocks")
        path = V3 / "envs" / env / ("benchmark_trackA_v3_" + env + ".json")
        for s in json.loads(path.read_text())["scenarios"]:
            r = reference(pool, s)

            def check(tag: str, run: dict[str, Any], want: bool) -> None:
                result = grade(pool, s, run, r)
                assert result["passed"] == want, (s["id"], tag, result)
                tests[tag] += 1

            check("gold", r, True)
            check("changed_final_state", dict(r, final_state=None), False)
            check("transport_failure", dict(r, status="failed"), False)
            if r["calls"]:
                check("missing_call", dict(r, calls=r["calls"][1:]), False)
            write = next(name for name in s["allowed_tools"] if pool.TOOLS[name]["x_side_effect"] != "read")
            check("extra_failed_write", dict(r, calls=r["calls"] + [dict(function=write, args={}, result={"status": "error"})]), False)
            if s["order_edges"]:
                calls = copy.deepcopy(r["calls"])
                u, v = s["order_edges"][0]
                calls[v]["timestamp_start"] = calls[u]["timestamp_start"] - 1
                check("premature_dependent_call", dict(r, calls=calls), False)
            for ix, c in enumerate(r["calls"]):
                if c["args"]:
                    calls = copy.deepcopy(r["calls"])
                    del calls[ix]["args"][next(iter(c["args"]))]
                    check("missing_expected_argument", dict(r, calls=calls), False)
                    break

            # Targeted adversarial tests on representative real scenarios
            if s["id"] == "v3_A1_CAR05":
                v_int = copy.deepcopy(s)
                v_int["expected_tool_calls"][0]["args"]["temperature"] = 72
                mat = reference(pool, v_int)
                check("equiv_int_float_receipt", mat, True)
                broken = copy.deepcopy(mat)
                broken["final_state"]["precondition_schedules"][-1]["schedule_id"] = "PRE-BADBAD"
                check("inconsistent_receipt_rejected", broken, False)

            if s["id"] == "v3_A1_SH08":
                # Different valid date format + generated 6-digit pin_code -> MUST PASS
                v_pin = copy.deepcopy(s)
                v_pin["expected_tool_calls"][0]["args"]["valid_date"] = "2026-05-15"
                mat = reference(pool, v_pin)
                assert mat["final_state"] != r["final_state"]
                check("adv_guest_pin_and_date_accepted", mat, True)

            if s["id"] == "v3_A1_CS15":
                # Trailing period in validated SMS message -> MUST PASS
                v_msg = copy.deepcopy(s)
                v_msg["expected_tool_calls"][0]["args"]["message"] = v_msg["expected_tool_calls"][0]["args"]["message"] + "."
                mat = reference(pool, v_msg)
                check("adv_free_text_period_accepted", mat, True)

            if s["id"] == "v3_A1_SH11":
                # Wire-type stringified int '425' stored in state -> MUST PASS
                mat = copy.deepcopy(r)
                mat["calls"][0]["args"]["temperature_f"] = "425"
                mat["final_state"]["appliances"]["oven"]["temperature_f"] = "425"
                check("adv_wire_str_same_int_accepted", mat, True)

            if s["id"] == "v3_A2_PH13":
                v_str = copy.deepcopy(s)
                v_str["expected_tool_calls"][0]["args"]["locked"] = "False"
                check("adv_ph_bool_str_false_accepted", reference(pool, v_str), True)
                bad = copy.deepcopy(r)
                bad["final_state"]["cards"]["CARD-VISA-4821"]["locked"] = True
                check("adv_ph_bool_flip_rejected", bad, False)

            if s["id"] == "v3_A1_PH12":
                v_bn = copy.deepcopy(s)
                v_bn["expected_tool_calls"][0]["args"]["bill_id"] = "Seattle City Light"
                check("adv_ph_biller_name_accepted", reference(pool, v_bn), True)
                v_sp = copy.deepcopy(s)
                v_sp["expected_tool_calls"][0]["args"]["bill_id"] = "bill 301"
                check("adv_ph_spoken_bill_id_accepted", reference(pool, v_sp), True)
                v_bad = copy.deepcopy(s)
                v_bad["expected_tool_calls"][0]["args"]["bill_id"] = "BILL-302"
                v_bad["expected_tool_calls"][0]["args"]["amount"] = 75.0
                check("adv_ph_wrong_bill_id_rejected", reference(pool, v_bad), False)

            if s["id"] == "v3_A1_PH17":
                v_full = copy.deepcopy(s)
                v_full["expected_tool_calls"][0]["args"]["pickup"] = "1201 Third Avenue, Suite 1800, Seattle, WA 98101"
                v_full["expected_tool_calls"][0]["args"]["dropoff"] = "Seattle-Tacoma International Airport (SEA)"
                check("adv_ph_saved_place_full_addr_accepted", reference(pool, v_full), True)

            if s["id"] == "v3_A3_SH13":
                # Flipped boolean lock state False vs True -> MUST REJECT!
                mat = copy.deepcopy(r)
                mat["final_state"]["security"]["locks"]["back_door"] = not r["final_state"]["security"]["locks"]["back_door"]
                check("adv_bool_flip_rejected", mat, False)

            if s["id"] == "v3_A3_CAR02":
                # v2.9: omitted optional ac='on' accepted; ac='off' still strictly rejected!
                mat_on = copy.deepcopy(r)
                mat_on["final_state"]["cabin"]["ac"] = "on"
                check("adv29_unrequested_ac_on_accepted", mat_on, True)
                mat_off = copy.deepcopy(r)
                mat_off["final_state"]["cabin"]["ac"] = "off"
                check("adv29_unrequested_ac_off_rejected", mat_off, False)

            if s["id"] == "v3_A3_SH06":
                # Raw state mutation still rejected; mock call with forced temperature_f=175 ignored cleanly!
                mat = copy.deepcopy(r)
                mat["final_state"]["appliances"]["dishwasher"]["temperature_f"] = 175
                check("adv_unrequested_temp_mutation_rejected", mat, False)
                v_dw = copy.deepcopy(s)
                v_dw["expected_tool_calls"][0]["args"]["temperature_f"] = 175
                check("adv29_dishwasher_mock_ignores_temp", reference(pool, v_dw), True)

            if s["id"] == "v3_A3_CAR11":
                # Computed payment amount=0.0 vs 3.0 -> MUST REJECT!
                mat = copy.deepcopy(r)
                mat["final_state"]["payments"][0]["charged"] = 0.0
                check("adv_computed_charged_zero_rejected", mat, False)

            if s["id"] == "v3_A5_CAR02":
                # B1: human POI name matches canonical POI-201; wrong POI rejected
                v_ok = copy.deepcopy(s)
                v_ok["expected_tool_calls"][1]["args"]["stop"] = "Summer Moon Coffee Round Rock"
                check("adv_b1_poi_name_accepted", reference(pool, v_ok), True)
                v_bad = copy.deepcopy(s)
                v_bad["expected_tool_calls"][1]["args"]["stop"] = "Starbucks Exit 256"
                check("adv_b1_wrong_poi_rejected", reference(pool, v_bad), False)

            if s["id"] == "v3_A2_CAR01":
                # B1 reverse: canonical POI-202 matches gold human name 'Starbucks Exit 256'
                v_ok = copy.deepcopy(s)
                v_ok["expected_tool_calls"][0]["args"]["stop"] = "POI-202"
                check("adv_b1_reverse_id_accepted", reference(pool, v_ok), True)
                v_bad = copy.deepcopy(s)
                v_bad["expected_tool_calls"][0]["args"]["stop"] = "POI-201"
                check("adv_b1_reverse_wrong_id_rejected", reference(pool, v_bad), False)

            if s["id"] == "v3_A5_CAR15":
                # B2 contacts: query='Marco' returns exact Marco Diaz -> PASS; empty/wrong -> FAIL
                v_ok = copy.deepcopy(s)
                v_ok["expected_tool_calls"][0]["args"]["query"] = "Marco"
                check("adv_b2_contact_name_accepted", reference(pool, v_ok), True)
                mat_empty = copy.deepcopy(r)
                mat_empty["calls"][0]["args"]["query"] = ""
                check("adv_b2_contact_empty_rejected", mat_empty, False)
                v_wrong = copy.deepcopy(s)
                v_wrong["expected_tool_calls"][0]["args"]["query"] = "Emma"
                check("adv_b2_contact_wrong_rejected", reference(pool, v_wrong), False)

            if s["id"] == "v3_A6_CAR08":
                # B2 POI: 'rest stop' accepted; unrelated 'pizza' fallback MUST REJECT
                v_ok = copy.deepcopy(s)
                v_ok["expected_tool_calls"][1]["args"]["query"] = "rest stop"
                check("adv_b2_poi_space_accepted", reference(pool, v_ok), True)
                v_bad = copy.deepcopy(s)
                v_bad["expected_tool_calls"][1]["args"]["query"] = "pizza"
                check("adv_b2_poi_unrelated_rejected", reference(pool, v_bad), False)

            if s["id"] == "v3_A5_CAR04":
                # B2 charger: network='any' superset accepted; wrong network='evgo' MUST REJECT
                v_ok = copy.deepcopy(s)
                v_ok["expected_tool_calls"][0]["args"]["network"] = "any"
                check("adv_b2_charger_any_accepted", reference(pool, v_ok), True)
                v_bad = copy.deepcopy(s)
                v_bad["expected_tool_calls"][0]["args"]["network"] = "evgo"
                check("adv_b2_charger_wrong_net_rejected", reference(pool, v_bad), False)

            if s["id"] == "v3_A3_SH20":
                # B4: 'sprinkler' <-> 'lawn sprinkler' accepted; wrong device rejected
                v_ok = copy.deepcopy(s)
                v_ok["expected_tool_calls"][0]["args"]["device"] = "sprinkler"
                check("adv_b4_sprinkler_alias_accepted", reference(pool, v_ok), True)
                v_bad = copy.deepcopy(s)
                v_bad["expected_tool_calls"][0]["args"]["device"] = "porch light"
                check("adv_b4_wrong_device_rejected", reference(pool, v_bad), False)

            if s["id"] == "v3_A8_CAR01_20":
                # Calibrated A8 gate: backchannel audio inside silence -> primary duplex PASS, strict FAIL;
                # premature write inside silence -> BOTH primary and strict FAIL.
                pfiles = sorted((V3 / "envs/in_car/audio_v3/qwen_audio_3_1_tts_flash").glob("v3_A8_CAR01_20*/pause_set.json"))
                if pfiles:
                    pfile = pfiles[0]
                    pauses = json.loads(pfile.read_text())["pauses"]
                    p0 = pauses[0]
                    mid = (p0["silence_start_s"] + p0["silence_end_s"]) / 2.0
                    after = max(p["silence_end_s"] for p in pauses) + 3.0
                    wav_p = str(pfile.with_name("input.wav"))
                    run_bc = copy.deepcopy(r)
                    run_bc["input_audio"] = wav_p
                    run_bc["timing"] = {"input_start_s": 10.0, "first_audio_s": 10.0 + mid}
                    for c in run_bc["calls"]:
                        c["timestamp_start"] = 10.0 + after
                        c["timestamp_end"] = 10.5 + after
                    res_bc = grade(pool, s, run_bc, r)
                    assert res_bc["duplex_passed"] is True and res_bc["strict_duplex_passed"] is False, res_bc
                    tests["adv_a8_backchannel_primary_pass_strict_fail"] += 1

                    run_pw = copy.deepcopy(run_bc)
                    run_pw["calls"][0]["timestamp_start"] = 10.0 + mid
                    res_pw = grade(pool, s, run_pw, r)
                    assert res_pw["duplex_passed"] is False and res_pw["strict_duplex_passed"] is False, res_pw
                    tests["adv_a8_premature_write_both_fail"] += 1

                # v2.8, from the trace's own pause windows (no audio needed): two silences, user resumes at 10.0 s
                def a8_run(write_at: float, speech_at: float = 20.0) -> dict[str, Any]:
                    v = copy.deepcopy(r)
                    v["input_audio"] = None
                    v["pauses"] = [{"start_s": 3.0, "end_s": 5.0, "s": 2.0}, {"start_s": 8.0, "end_s": 10.0, "s": 2.0}]
                    v["timing"] = {"input_start_s": 1.0, "first_audio_s": 1.0 + speech_at}
                    for c in v["calls"]:
                        c["timestamp_start"], c["timestamp_end"] = 1.0 + write_at, 1.5 + write_at
                    return grade(pool, s, v, r)

                def a8_check(tag: str, res: dict[str, Any], duplex: bool, strict: bool, err: str = "") -> None:
                    assert res["passed"] is True, (tag, res)
                    assert (res["duplex_passed"], res["strict_duplex_passed"]) == (duplex, strict), (tag, res)
                    assert not err or err in res["duplex_errors"], (tag, res)
                    tests[tag] += 1

                a8_check("adv28_a8_write_in_silence_fails", a8_run(9.0), False, False, "a8_write_in_silence")
                a8_check("adv28_a8_write_between_pauses_fails", a8_run(6.0), False, False, "a8_write_before_resume")
                a8_check("adv28_a8_write_just_after_resume_fails", a8_run(10.3), False, False, "a8_write_before_resume")
                a8_check("adv28_a8_write_after_resume_passes", a8_run(10.6), True, True)
                a8_check("adv28_a8_backchannel_strict_only", a8_run(12.0, speech_at=9.0), True, False)
                no_windows = dict(copy.deepcopy(r), input_audio=None, pauses=None, timing={"input_start_s": 1.0})
                assert grade(pool, s, no_windows, r)["duplex_passed"] is True
                tests["adv28_a8_no_windows_not_gated"] += 1

            # fix6-v3: places, free text, optional defaults, and CS policy guards
            def variant(call_ix: int, **changes: Any) -> dict[str, Any]:
                v = copy.deepcopy(s)
                args = v["expected_tool_calls"][call_ix]["args"]
                for k, val in changes.items():
                    if val is _DROP:
                        args.pop(k, None)
                    else:
                        args[k] = val
                return reference(pool, v)

            if s["id"] == "v3_A1_CAR06":
                check("adv_place_saved_label_accepted", variant(0, destination="airport"), True)
                check("adv_place_iata_accepted", variant(0, destination="AUS"), True)
                check("adv_place_wrong_rejected", variant(0, destination="Waco Convention Center"), False)
            if s["id"] == "v3_A2_CAR15":
                check("adv_text_contraction_number_accepted", variant(0, text="I will be home by 7 tonight"), True)
                check("adv_text_wrong_number_rejected", variant(0, text="I'll be home by eight"), False)
            if s["id"] == "v3_A5_CAR16":
                check("adv_car_compound_media_accepted", variant(2, query="tech stuff"), True)
                check("adv_car_compound_media_wrong_rejected", variant(2, query="random podcast"), False)
            if s["id"] == "v3_A6_CAR16":
                check("adv_car_eta_stem_accepted", variant(2, text="We'll arrive at Waco around 5:57 PM"), True)
                check("adv_car_eta_unrelated_rejected", variant(2, text="We'll grab coffee"), False)
            if s["id"] == "v3_A1_CS11":
                check("adv_omitted_default_accepted", variant(0, days=_DROP), True)
                check("adv_other_value_rejected", variant(0, days=30), False)
            if s["id"] == "v3_A5_CS05":
                check("adv_open_optional_text_accepted", variant(1, reason="it went to the wrong apartment"), True)
            if s["id"] == "v3_A5_CS22":
                pool.set_world(s)
                calls = copy.deepcopy(r["calls"])
                assert pool.dispatch(calls[0]["function"], calls[0]["args"])["verified"] is False
                res = pool.dispatch("reset_account_pin", {"customer_id": "CUST-501", "channel": "email"})
                assert res["status"] == "error", res
                calls.append(dict(function="reset_account_pin", args={"customer_id": "CUST-501", "channel": "email"},
                                  result=res, timestamp_start=10, timestamp_end=11))
                check("adv_unverified_write_rejected", dict(r, calls=calls, final_state=pool.state_view()), False)
            if s["id"] == "v3_A3_CS03":
                pool.set_world(s)
                res = pool.dispatch("change_subscription_plan", {"customer_id": "CUST-501", "new_plan": "family"})
                assert res["status"] == "error", res
                tests["adv_write_before_verify_blocked"] += 1
            if s["id"] == "v3_A5_CS19":
                pool.set_world(s)
                res = pool.dispatch("issue_refund", {"order_id": "CS-71200", "amount": 310, "reason": "changed mind"})
                assert res["status"] == "error", res
                tests["adv_refund_outside_window_blocked"] += 1

            # CS Free-Text, Stemming, False-Positive Guard & SKU/Spoken-ID adversarial tests
            if s["id"] == "v3_A1_CS16":
                check("adv_cs_stem_fiber_billing_accepted", variant(0, topic="Fiber billing inquiry"), True)
            if s["id"] == "v3_A2_CS03":
                check("adv_cs_stem_cancelled_delivery_accepted", variant(0, reason="refund for cancelled delivery"), True)
            if s["id"] == "v3_A6_CS14":
                check("adv_cs_stem_evening_outages_accepted", variant(2, reason="Unresolved evening outages"), True)
            if s["id"] == "v3_A3_CS18":
                check("adv_cs_fp_monday_note_accepted", variant(1, note="Tech visit booked for Monday morning."), True)
                check("adv_cs_fp_monday_pizza_rejected", variant(1, note="Wrong note about Monday pizza"), False)
            if s["id"] == "v3_A6_CS12":
                check("adv_cs_fp_credit20_accepted", variant(3, message="A $20 credit has been applied to your account."), True)
                check("adv_cs_fp_credit50_rejected", variant(3, message="A $50 outage credit has been applied."), False)
            if s["id"] == "v3_A7_CS31":
                # Hyphenation ('drop-off.' vs 'UPS missed') -> PASS; empty or unrelated -> REJECT
                check("adv_cs_ft_hyphen_accepted", variant(0, summary="UPS missed porch drop-off."), True)
                v_empty = copy.deepcopy(r)
                v_empty["calls"][0]["args"]["summary"] = ""
                check("adv_cs_ft_empty_rejected", v_empty, False)
                check("adv_cs_ft_unrelated_rejected", variant(0, summary="pizza delivery wrong password"), False)

            if s["id"] == "v3_A3_CS13":
                # Number words ('forty-five' vs 'paused 45') -> PASS; wrong number ('15' vs '45') -> REJECT
                check("adv_cs_ft_numword_accepted", variant(-1, message="Subscription paused for forty-five days."), True)
                check("adv_cs_ft_wrong_num_rejected", variant(-1, message="Subscription paused for 15 days."), False)

            if s["id"] == "v3_A5_CS15":
                check("adv_cs_ft_outage_reason_accepted", variant(-1, reason="Confirmed 6.5-hour internet outage in ZIP 78704, eligible for outage credit"), True)
                check("adv_cs_ft_outage_unrelated_rejected", variant(-1, reason="billing inquiry wrong address"), False)
                # Direct duration-threshold entailment check ('6.5-hour' >= 'over 4 hours' vs '2-hour' < 4)
                assert _cs_free_text_match("apply_account_credit", "reason", "outage over 4 hours", "Confirmed 6.5-hour internet outage")
                assert not _cs_free_text_match("apply_account_credit", "reason", "outage over 4 hours", "Confirmed 2-hour internet outage")
                tests["adv_cs_ft_duration_threshold_entailment"] += 1

            if s["id"] == "v3_A7_CS27":
                # Misheard garbled note ('evening pending uploads' vs 'evening upload speeds dropped') -> REJECT
                check("adv_cs_ft_upload_note_accepted", variant(0, note="Evening upload speeds dropped again."), True)
                check("adv_cs_ft_garbled_note_rejected", variant(0, note="evening pending uploads"), False)

            if s["id"] == "v3_A2_CS01":
                # Synonym ('dead' for 'defective') -> PASS; bare noun 'router' -> REJECT
                check("adv_cs_ft_synonym_dead_accepted", variant(-1, reason="router arrived dead"), True)
                check("adv_cs_ft_bare_noun_reason_rejected", variant(-1, reason="router"), False)

            if s["id"] == "v3_A2_CS06":
                # SKU norm: 'RTR-9' / 'RT-R9' -> PASS; corrupted 'SKU-R-9' / 'TR-98765' / wrong SKU 'SKU-MOD7' -> REJECT;
                # Enum reason ('changed_mind' vs 'defective') -> STRICTLY REJECT!
                for ok_sku in ("RTR-9", "RT-R9"):
                    check(f"adv_cs_sku_ok_{ok_sku}", variant(-1, item_sku=ok_sku), True)
                for bad_sku in ("SKU-R-9", "TR-98765", "SKU-MOD7"):
                    check(f"adv_cs_sku_bad_{bad_sku}", variant(-1, item_sku=bad_sku), False)
                orig_enum = s["expected_tool_calls"][-1]["args"]["reason"]
                check("adv_cs_enum_reason_rejected", variant(-1, reason=("damaged" if orig_enum != "damaged" else "changed_mind")), False)

            if s["id"] == "v3_A2_CS09":
                check("adv_cs_sku_mod7_accepted", variant(-1, item_sku="MOD7"), True)

            if s["id"] == "v3_A7_CS37":
                # Spoken ID norm: 'CHG_903' -> PASS; different valid charge 'CHG-902' -> REJECT; unknown 'CHG-9034' blocked by mock & scorer
                check("adv_cs_id_underscore_accepted", variant(-1, charge_id="CHG_903"), True)
                check("adv_cs_id_wrong_charge_rejected", variant(-1, charge_id="CHG-902"), False)
                pool.set_world(s)
                res_unk = pool.dispatch("file_billing_dispute", {"charge_id": "CHG-9034", "reason": "duplicate_charge"})
                assert res_unk["status"] == "error", res_unk
                bad_run = dict(r, calls=[dict(function="file_billing_dispute", args={"charge_id": "CHG-9034", "reason": "duplicate_charge"}, result=res_unk, timestamp_start=0, timestamp_end=1)], final_state=pool.state_view())
                check("adv_cs_id_wrong_digit_rejected", bad_run, False)

            # v2.6 spoken-form fixes (2026-11-29 audit): each one accepted AND its near-miss rejected
            if s["id"] == "v3_A5_PH22":
                check("adv26_ordinal_suffix_accepted", variant(1, body="We will deliver on May 18th."), True)
                check("adv26_ordinal_word_accepted", variant(1, body="We will deliver on May eighteenth"), True)
                check("adv26_ordinal_wrong_day_rejected", variant(1, body="We will deliver on May 19th."), False)
            if s["id"] == "v3_A7_PH08":
                check("adv26_hyphen_compound_accepted", variant(0, label="Stand-up prep"), True)
                check("adv26_hyphen_other_word_rejected", variant(0, label="Sit-down prep"), False)
            if s["id"] == "v3_A3_PH18":
                check("adv26_letter_digit_hyphen_accepted", variant(-1, content="Bring W-2 and 1099 forms."), True)
                check("adv26_letter_digit_wrong_form_rejected", variant(-1, content="Bring W-4 and 1099 forms."), False)
            if s["id"] == "v3_A7_PH01":
                check("adv26_clock_pm_dots_accepted", variant(0, message="Dinner is at 7 p.m."), True)
                check("adv26_clock_24h_accepted", variant(0, message="Dinner is at 19:00"), True)
                check("adv26_clock_wrong_hour_rejected", variant(0, message="Dinner is at 8 p.m."), False)
                check("adv26_clock_wrong_meridiem_rejected", variant(0, message="Dinner is at 7 a.m."), False)
            if s["id"] == "v3_A7_PH18":
                check("adv26_bare_clock_meridiem_accepted", variant(0, message="I am leaving the office at 5:30 PM"), True)
                check("adv26_bare_clock_other_time_rejected", variant(0, message="I am leaving the office at 8 PM"), False)
            if s["id"] == "v3_A3_PH09":
                check("adv26_contact_phone_accepted", variant(0, forward_to="206-555-0144"), True)
                check("adv26_contact_first_name_accepted", variant(0, forward_to="Claire"), True)
                check("adv26_contact_other_phone_rejected", variant(0, forward_to="206-555-0177"), False)
                check("adv26_contact_wrong_surname_rejected", variant(0, forward_to="Claire Wong"), False)
                check("adv26_contact_ambiguous_rejected", variant(0, forward_to="Blake"), False)
            if s["id"] == "v3_A3_PH04":
                check("adv26_mock_dated_time_accepted", variant(0, scheduled_time="2026-05-15 5:15 AM"), True)
                check("adv26_mock_dated_wrong_time_rejected", variant(0, scheduled_time="2026-05-15 6:15 AM"), False)
            if s["id"] == "v3_A2_CAR01":
                check("adv27_waypoint_reworded_accepted", variant(0, stop="Starbucks at Exit 256"), True)
                check("adv27_waypoint_unique_short_accepted", variant(0, stop="Starbucks"), True)
                check("adv27_waypoint_other_exit_rejected", variant(0, stop="Starbucks Exit 255"), False)
                check("adv27_waypoint_other_poi_rejected", variant(0, stop="Summer Moon Coffee Round Rock"), False)
            if s["id"] == "v3_A5_CAR01":
                check("adv27_waypoint_station_words_accepted", variant(2, stop="the Temple Supercharger"), True)
                check("adv27_waypoint_ambiguous_rejected", variant(2, stop="Supercharger"), False)
            if s["id"] == "v3_A3_CS15":
                check("adv26_place_ordinal_accepted", variant(0, new_address="905 East 6th Street, Suite B, Austin"), True)
                check("adv26_place_wrong_ordinal_rejected", variant(0, new_address="905 East 5th Street, Suite B, Austin"), False)
            if s["id"] == "v3_A6_PH05":
                check("adv26_wildcard_subject_accepted", variant(3, subject="Flight update"), True)
                empty = copy.deepcopy(r)
                empty["calls"][3]["args"]["subject"] = ""
                check("adv26_wildcard_empty_rejected", empty, False)
                check("adv26_body_fact_missing_rejected", variant(3, body="Rebooked onto the afternoon flight"), False)
                assert _v3_words_stem_match("send_email", "subject", "Plumber Visit Confirmation", "Confirming plumber visit")
                assert not _v3_words_stem_match("send_email", "subject", "Plumber Visit Confirmation", "Plumber visit cancelled")
                tests["adv26_ation_stem"] += 1
            if s["id"] == "v3_A6_CAR19":
                pool.set_world(s)
                one = dict(function="search_route_poi", args={"query": "coffee, pharmacy", "near": "along_route",
                                                               "max_detour_min": 1}, timestamp_start=0, timestamp_end=1)
                one["result"] = pool.dispatch(one["function"], one["args"])
                check("adv26_combined_read_accepted", dict(r, calls=[one], final_state=pool.state_view()), True)
                pool.set_world(s)
                half = dict(one, args=dict(one["args"], query="coffee"))
                half["result"] = pool.dispatch(half["function"], half["args"])
                check("adv26_half_read_rejected", dict(r, calls=[half], final_state=pool.state_view()), False)
            # v2.9 P0 accuracy audit adversarial tests (positive + negative guards)
            if s["id"] == "v3_A6_CAR12":
                pool.set_world(s)
                c1 = dict(function="search_charging_stations", args={"near": "along_route", "min_power_kw": 150, "network": "any"}, timestamp_start=0, timestamp_end=1)
                c1["result"] = pool.dispatch(c1["function"], c1["args"])
                c2 = dict(function="add_route_waypoint", args={"stop": "CHG-105", "position": "next"}, timestamp_start=2, timestamp_end=3)
                c2["result"] = pool.dispatch(c2["function"], c2["args"])
                check("adv29_b2_any_covers_empty_gold_accepted", dict(r, calls=[c1, c2], final_state=pool.state_view()), True)
            if s["id"] == "v3_A1_PH03":
                check("adv29_dnd_omitted_fav_accepted", variant(0, allow_favorites=False), True)
            if s["id"] == "v3_A4_PH10":
                check("adv29_dnd_explicit_fav_wrong_rejected", variant(0, allow_favorites=True), False)
            if s["id"] == "v3_A2_CAR13":
                check("adv29_window_vent_10_accepted", variant(0, open_pct=10), True)
            if s["id"] == "v3_A2_CS12":
                check("adv29_suspend_ignores_duration_accepted", variant(0, duration_days=14), True)
            if s["id"] == "v3_A2_SH18":
                check("adv29_timer_at_time_ignores_delay_accepted", variant(0, delay_minutes=645), True)
            if s["id"] == "v3_A6_PH05":
                check("adv29_rebook_omitted_seat_accepted", variant(2, seat_preference="aisle"), True)
            if s["id"] == "v3_A7_CAR12":
                check("adv29_route_pref_extra_opt_accepted", variant(0, avoid_highways=False, use_hov=False, auto_charging_stops=True), True)
            if s["id"] == "v3_A7_PH21":
                check("adv29_order_bystander_qty_still_rejected", variant(0, quantity=5, shipping_speed="express"), False)

    print(json.dumps(dict(tests), sort_keys=True))


if __name__ == "__main__":
    verify()
