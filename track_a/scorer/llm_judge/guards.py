"""Deterministic scope and hard guards for the slot judge.

The judge may only ever turn a rule *mismatch* into a match, and only on the slots listed in JUDGE_SLOTS: message
bodies, titles, notes, reasons. Names, IDs, numbers-as-arguments, dates, times, enums, places, search queries and
contact values stay purely rule-based.

Before the LLM is asked, every quantity in the reference text (numbers, number words, ordinals, clock times, money,
e-mail addresses) must reappear in the candidate. A failed guard is final: the judge cannot override it, so "$30" vs
"$300", "May 18" vs "May 19" or "section 3" vs "section 4" can never be accepted by the LLM.
"""
from __future__ import annotations

import re
from typing import List, Set, Tuple

# (function, argument) pairs whose value is free natural-language text written by the assistant.
JUDGE_SLOTS: Set[Tuple[str, str]] = {
    # customer_service
    ("add_ticket_note", "note"),
    ("apply_account_credit", "reason"),
    ("cancel_pending_order", "reason"),
    ("create_support_ticket", "summary"),
    ("escalate_to_supervisor", "reason"),
    ("intercept_shipment", "reason"),
    ("issue_refund", "reason"),
    ("schedule_callback", "topic"),
    ("send_confirmation_sms", "message"),
    # in_car
    ("send_car_voice_reply", "text"),
    # smart_home
    ("broadcast_intercom", "announcement"),
    # phone_v3
    ("create_calendar_event", "title"),
    ("create_note", "content"),
    ("create_note", "title"),
    ("create_reminder", "title"),
    ("request_order_return", "reason"),
    ("send_email", "body"),
    ("send_email", "subject"),
    ("send_p2p_payment", "memo"),
    ("send_sms", "message"),
    ("set_countdown_timer", "label"),
    ("set_phone_alarm", "label"),
}

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "dozen": 12,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
# 'first' and 'second' are left out on purpose: in free text they are usually not numbers ("first thing", "a second").
_ORD_ONES = {
    "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
    "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
}
_ORD_TENS = {"twentieth": 20, "thirtieth": 30}
_UNIT_AFTER_TENS = {**{k: v for k, v in _ONES.items() if 1 <= v <= 9 and k != "dozen"},
                    "first": 1, "second": 2, **{k: v for k, v in _ORD_ONES.items() if v <= 9}}

_COMPOUND_RE = re.compile(r"\b(" + "|".join(_TENS) + r")[\s-]+(" + "|".join(_UNIT_AFTER_TENS) + r")\b")
_SINGLE_RE = re.compile(r"\b(" + "|".join(list(_ONES) + list(_TENS) + list(_ORD_ONES) + list(_ORD_TENS)) + r")\b")
_EMAIL_RE = re.compile(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}")
_MER = r"(a\.?\s?m\.?|p\.?\s?m\.?)"
_CLOCK_RE = re.compile(r"\b(\d{1,2}):(\d{2})\s*" + _MER + r"?(?![a-z])")
_HOUR_MER_RE = re.compile(r"\b(\d{1,2})\s*" + _MER + r"(?![a-z])")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


_SPOKEN_OH_TIME_RE = re.compile(r"\b([1-9]|1[0-2])\s+(?:oh|o)\s+([1-9])\s*(" + _MER + r")?(?![a-z])")
_SPOKEN_MER_TIME_RE = re.compile(r"\b([1-9]|1[0-2])\s+([1-5]\d)\s*" + _MER + r"(?![a-z])")
_SPOKEN_PREP_TIME_RE = re.compile(r"\b(at|by|around|until|til|before|after|from)\s+([1-9]|1[0-2])\s+([1-5]\d)\b")


def _words_to_digits(s: str) -> str:
    s = _COMPOUND_RE.sub(lambda m: str(_TENS[m.group(1)] + _UNIT_AFTER_TENS[m.group(2)]), s)
    table = {**_ONES, **_TENS, **_ORD_ONES, **_ORD_TENS}
    s = _SINGLE_RE.sub(lambda m: str(table[m.group(1)]), s)
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", s)
    s = re.sub(r"\bnoon\b", "12:00 pm", s)
    s = re.sub(r"\bmidnight\b", "12:00 am", s)
    s = _SPOKEN_OH_TIME_RE.sub(lambda m: f"{m.group(1)}:0{m.group(2)}" + (f" {m.group(3)}" if m.group(3) else ""), s)
    s = _SPOKEN_MER_TIME_RE.sub(lambda m: f"{m.group(1)}:{m.group(2)} {m.group(3)}", s)
    s = _SPOKEN_PREP_TIME_RE.sub(lambda m: f"{m.group(1)} {m.group(2)}:{m.group(3)}", s)
    return s


def _clock(h: int, m: int, mer: str) -> Tuple[int, int, bool]:
    mer = (mer or "").replace(".", "").replace(" ", "")
    if mer == "pm" and h < 12:
        h += 12
    elif mer == "am" and h == 12:
        h = 0
    known = bool(mer) or h > 12 or h == 0
    return h, m, known


def extract_quantities(text: str) -> Tuple[List[float], List[Tuple[int, int, bool]], List[str]]:
    """Return (numbers, clock_times, emails) found in text."""
    s = str(text).lower()
    emails = _EMAIL_RE.findall(s)
    s = _EMAIL_RE.sub(" ", s)
    s = _words_to_digits(s)
    times: List[Tuple[int, int, bool]] = []

    def take_clock(m: "re.Match[str]") -> str:
        times.append(_clock(int(m.group(1)), int(m.group(2)), m.group(3) or ""))
        return " "

    def take_hour(m: "re.Match[str]") -> str:
        times.append(_clock(int(m.group(1)), 0, m.group(2)))
        return " "

    s = _CLOCK_RE.sub(take_clock, s)
    s = _HOUR_MER_RE.sub(take_hour, s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    numbers = [float(x) for x in _NUM_RE.findall(s)]
    return numbers, times, emails


def _time_ok(ref: Tuple[int, int, bool], cand_times: List[Tuple[int, int, bool]], cand_nums: List[float]) -> bool:
    h, m, known = ref
    for h2, m2, known2 in cand_times:
        if m2 != m:
            continue
        if h2 == h or ((not known or not known2) and h2 % 12 == h % 12):
            return True
    return m == 0 and any(n == int(n) and 0 < n <= 12 and int(n) % 12 == h % 12 for n in cand_nums)


def _number_ok(n: float, cand_nums: List[float], cand_times: List[Tuple[int, int, bool]]) -> bool:
    if n in cand_nums:
        return True
    return n == int(n) and 0 < n <= 12 and any(m == 0 and h % 12 == int(n) % 12 for h, m, _ in cand_times)


def quantity_guard(reference: str, candidate: str) -> Tuple[bool, str]:
    """True when every quantity in reference is present in candidate. Returns (ok, explanation)."""
    r_nums, r_times, r_emails = extract_quantities(reference)
    c_nums, c_times, c_emails = extract_quantities(candidate)
    for e in r_emails:
        if e not in c_emails:
            return False, f"email {e!r} missing"
    for t in r_times:
        if not _time_ok(t, c_times, c_nums):
            return False, f"time {t[0]:02d}:{t[1]:02d} missing"
    for n in r_nums:
        if not _number_ok(n, c_nums, c_times):
            return False, f"number {n:g} missing"
    return True, "ok"
