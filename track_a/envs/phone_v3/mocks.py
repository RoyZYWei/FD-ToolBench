"""Deterministic stateful mocks for Track A v3 phone_v3 environment (35 pure smartphone tools)."""
from __future__ import annotations

import copy
import datetime
import re
from pathlib import Path
from typing import Any

from envs._mock_base import (
    coerce_call_args,
    det_id,
    load_env_assets,
    merge,
    norm_id_token,
    to_function_schema as _to_schema,
    validate_call_args,
)

HERE = Path(__file__).parent
TOOLS, PROTOCOL, WORLD_BASE, USER_CONTEXT_BASE = load_env_assets(HERE)
_WORLD: dict[str, Any] = copy.deepcopy(WORLD_BASE)
_CONTEXT: dict[str, Any] = copy.deepcopy(USER_CONTEXT_BASE)


def set_world(scenario: dict | None = None) -> None:
    global _WORLD, _CONTEXT
    _WORLD = merge(WORLD_BASE, (scenario or {}).get("world"))
    _CONTEXT = merge(USER_CONTEXT_BASE, (scenario or {}).get("user_context"))


def to_function_schema(name: str) -> dict:
    return _to_schema(TOOLS[name])


def state_view() -> dict[str, Any]:
    return {
        "sent_sms": copy.deepcopy(_WORLD["sent_sms"]),
        "sent_emails": copy.deepcopy(_WORLD["sent_emails"]),
        "placed_calls": copy.deepcopy(_WORLD["placed_calls"]),
        "call_forwarding": copy.deepcopy(_WORLD["call_forwarding"]),
        "do_not_disturb": copy.deepcopy(_WORLD["do_not_disturb"]),
        "calendar_events": copy.deepcopy(_WORLD["calendar_events"]),
        "alarms": copy.deepcopy(_WORLD["alarms"]),
        "timers": copy.deepcopy(_WORLD["timers"]),
        "reminders": copy.deepcopy(_WORLD["reminders"]),
        "notes": copy.deepcopy(_WORLD["notes"]),
        "accounts": copy.deepcopy(_WORLD["accounts"]),
        "bills": copy.deepcopy(_WORLD["bills"]),
        "transfers": copy.deepcopy(_WORLD["transfers"]),
        "p2p_payments": copy.deepcopy(_WORLD["p2p_payments"]),
        "bill_payments": copy.deepcopy(_WORLD["bill_payments"]),
        "cards": copy.deepcopy(_WORLD["cards"]),
        "card_replacements": copy.deepcopy(_WORLD["card_replacements"]),
        "cart": copy.deepcopy(_WORLD["cart"]),
        "orders": copy.deepcopy(_WORLD["orders"]),
        "returns": copy.deepcopy(_WORLD["returns"]),
        "flights": copy.deepcopy(_WORLD["flights"]),
        "hotels": copy.deepcopy(_WORLD["hotels"]),
        "rideshares": copy.deepcopy(_WORLD["rideshares"]),
        "audio_player": copy.deepcopy(_WORLD["audio_player"]),
    }


def _err(msg: str) -> dict[str, Any]:
    return {"status": "error", "error": msg}


MONTH_NUM = {
    m: i
    for i, m in enumerate(
        [
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ],
        1,
    )
}
MONTH_SHORT = {m[:3]: i for m, i in MONTH_NUM.items()}
WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _today_date() -> datetime.date:
    m = re.search(r"([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", str(_CONTEXT.get("now", "")))
    if m and m.group(1).lower() in MONTH_NUM:
        return datetime.date(int(m.group(3)), MONTH_NUM[m.group(1).lower()], int(m.group(2)))
    return datetime.date(2026, 5, 14)


def _norm_date(val: Any) -> str | None:
    """Normalize explicit dates ('2026-05-15', 'May 15', 'Friday May 15') AND relative/weekday dates cleanly."""
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    today = _today_date()
    low = s.lower().strip()
    if low in ("today", "tonight", "this evening", "this afternoon"):
        return today.isoformat()
    if low == "tomorrow":
        return (today + datetime.timedelta(days=1)).isoformat()
    if low in WEEKDAYS:
        diff = (WEEKDAYS[low] - today.weekday()) % 7
        if diff == 0:
            diff = 0
        return (today + datetime.timedelta(days=diff)).isoformat()
    m_iso = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m_iso:
        return f"{int(m_iso.group(1)):04d}-{int(m_iso.group(2)):02d}-{int(m_iso.group(3)):02d}"
    m_md = re.search(r"\b([A-Za-z]{3,9})\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*(\d{4}))?\b", s)
    if m_md:
        mo_s = m_md.group(1).lower()
        mo = MONTH_NUM.get(mo_s) or MONTH_SHORT.get(mo_s[:3])
        if mo:
            yr = int(m_md.group(3)) if m_md.group(3) else today.year
            return f"{yr:04d}-{mo:02d}-{int(m_md.group(2)):02d}"
    return None


_DATE_PART_RE = re.compile(
    r"\d{4}-\d{1,2}-\d{1,2}t?"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s*\d{4})?,?"
)


def _norm_time(val: Any) -> str | None:
    """Normalize '2:00 PM', '14:00', '9:30am', '7 AM' -> canonical 'HH:MM'.

    2026-11-29 fix: a date in front of the time ('2026-05-15 5:15 AM', '2026-05-14 16:30', 'May 18, 9:00 AM')
    used to be read as the hour (-> '05:00' / '18:00'). The date part is now dropped first and an H:MM or
    'H am/pm' pattern is preferred over a bare number."""
    if val is None:
        return None
    s = str(val).strip().lower()
    if not s:
        return None
    s = _DATE_PART_RE.sub(" ", s).strip(" ,") or s
    m = (re.search(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\s*(a\.?m\.?|p\.?m\.?)?", s)
         or re.search(r"\b(\d{1,2})()\s*(a\.?m\.?|p\.?m\.?)", s)
         or re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\b", s))
    if not m:
        return s
    hh = int(m.group(1))
    mm = int(m.group(2) or 0)
    ap = (m.group(3) or "").replace(".", "")
    if ap == "pm" and hh < 12:
        hh += 12
    elif ap == "am" and hh == 12:
        hh = 0
    if 0 <= hh <= 23 and 0 <= mm <= 59:
        return f"{hh:02d}:{mm:02d}"
    return s


def _canon_place(val: str) -> str:
    s = str(val or "").strip()
    low = s.lower()
    sp = _CONTEXT.get("saved_places") or {}
    if low in ("home", "my home", "my house", "my apartment"):
        return sp.get("home", s)
    if low in ("work", "office", "my office", "the office"):
        return sp.get("work", s)
    if low in ("airport", "sea", "seatac", "sea-tac", "seattle airport", "seattle-tacoma airport"):
        return sp.get("airport", s)
    return s


def _find_contact(query: str) -> dict | None:
    q = str(query or "").strip().lower()
    if not q:
        return None
    for c in _WORLD["contacts"]:
        if c["name"].lower() == q or norm_id_token(c["contact_id"]) == norm_id_token(q):
            return c
    for c in _WORLD["contacts"]:
        hay = f"{c['name']} {c.get('relation', '')} {c.get('company', '')} {c.get('email', '')}".lower()
        if q in hay or any(tok and tok in c["name"].lower().split() for tok in q.split()):
            return c
    return None


def _find_card(card_id: str) -> dict | None:
    nk = norm_id_token(card_id)
    for cid, c in _WORLD["cards"].items():
        if norm_id_token(cid) == nk or (len(nk) >= 4 and nk[-4:] in cid):
            return c
        if ("visa" in card_id.lower() or "credit" in card_id.lower()) and c["type"] == "credit":
            return c
        if "debit" in card_id.lower() and c["type"] == "debit":
            return c
    return None


def _find_bill(bill_ref: str) -> dict | None:
    nk = norm_id_token(bill_ref)
    low = str(bill_ref or "").strip().lower()
    for b in _WORLD["bills"]:
        if norm_id_token(b["bill_id"]) == nk or b["biller"].lower() == low or low in b["biller"].lower():
            return b
    return None


def _find_product(prod_ref: str) -> dict | None:
    nk = norm_id_token(prod_ref)
    low = str(prod_ref or "").strip().lower()
    for p in _WORLD["products"]:
        if norm_id_token(p["product_id"]) == nk or low in p["name"].lower():
            return p
    return None


def _find_order(order_id: str) -> dict | None:
    nk = norm_id_token(order_id)
    for o in _WORLD["orders"]:
        if norm_id_token(o["order_id"]) == nk:
            return o
    return None


def _find_event(event_id: str) -> dict | None:
    nk = norm_id_token(event_id)
    low = str(event_id or "").strip().lower()
    for e in _WORLD["calendar_events"]:
        if norm_id_token(e["event_id"]) == nk or e["title"].lower() == low:
            return e
    return None


# ==================== 1. comms_messaging ====================

def search_contacts(query: str) -> dict:
    q = query.strip().lower()
    toks = [t for t in re.split(r"[\s,]+", q) if t]
    hits = []
    for c in _WORLD["contacts"]:
        hay = f"{c['name']} {c.get('relation', '')} {c.get('company', '')} {c.get('email', '')}".lower()
        if q in hay or (toks and all(t in hay for t in toks)):
            hits.append(copy.deepcopy(c))
    if not hits:
        for c in _WORLD["contacts"]:
            hay = f"{c['name']} {c.get('relation', '')} {c.get('company', '')}".lower()
            if any(t in hay for t in toks):
                hits.append(copy.deepcopy(c))
    return {"status": "success", "matches": hits}


def get_recent_messages(sender_name: str | None = None, unread_only: bool = False) -> dict:
    out = []
    for m in _WORLD["incoming_messages"]:
        if unread_only and not m.get("unread"):
            continue
        if sender_name and sender_name.strip().lower() not in m["sender"].lower():
            continue
        out.append(copy.deepcopy(m))
    return {"status": "success", "messages": out}


def send_sms(recipient_name: str, message: str) -> dict:
    c = _find_contact(recipient_name)
    rname = c["name"] if c else recipient_name.strip()
    phone = c["phone"] if c else "206-555-0199"
    mid = det_id("MSG", rname, message, len(_WORLD["sent_sms"]))
    _WORLD["sent_sms"].append({"message_id": mid, "recipient": rname, "phone": phone, "message": message.strip()})
    return {"status": "success", "message_id": mid, "recipient_phone": phone}


def send_email(recipient_email: str, subject: str, body: str) -> dict:
    em = recipient_email.strip().lower()
    if "@" not in em:
        c = _find_contact(recipient_email)
        if not c or not c.get("email"):
            return _err(f"Invalid email address: {recipient_email}")
        em = c["email"].lower()
    eid = det_id("EML", em, subject, len(_WORLD["sent_emails"]))
    _WORLD["sent_emails"].append({"email_id": eid, "to": em, "subject": subject.strip(), "body": body.strip()})
    return {"status": "success", "email_id": eid, "recipient_email": em}


def place_phone_call(recipient_name: str, speakerphone: bool = False) -> dict:
    c = _find_contact(recipient_name)
    if not c:
        return _err(f"Contact not found: {recipient_name}")
    cid = det_id("CALL", c["name"], speakerphone, len(_WORLD["placed_calls"]))
    _WORLD["placed_calls"].append({"call_id": cid, "recipient": c["name"], "phone": c["phone"], "speakerphone": bool(speakerphone)})
    return {"status": "success", "call_id": cid, "recipient_phone": c["phone"]}


def set_call_forwarding(enabled: bool, forward_to: str | None = None) -> dict:
    target = None
    if enabled:
        if not forward_to:
            return _err("forward_to is required when enabling call forwarding")
        c = _find_contact(forward_to)
        target = c["phone"] if c else forward_to.strip()
    _WORLD["call_forwarding"] = {"enabled": bool(enabled), "forward_to": target}
    return {"status": "success", "enabled": bool(enabled), "forward_to": target}


def toggle_do_not_disturb(enabled: bool, duration_minutes: int | None = None, allow_favorites: bool = True) -> dict:
    _WORLD["do_not_disturb"] = {
        "enabled": bool(enabled),
        "duration_minutes": int(duration_minutes) if (enabled and duration_minutes is not None) else None,
        "allow_favorites": bool(allow_favorites),
    }
    return {"status": "success", "enabled": bool(enabled)}


# ==================== 2. calendar_productivity ====================

def list_calendar_events(date: str) -> dict:
    nd = _norm_date(date)
    if not nd:
        return _err(f"Cannot parse date: {date}")
    evts = [copy.deepcopy(e) for e in _WORLD["calendar_events"] if e["date"] == nd]
    return {"status": "success", "date": nd, "events": evts}


def create_calendar_event(
    title: str,
    date: str,
    start_time: str,
    duration_minutes: int = 60,
    attendee: str | None = None,
    location: str | None = None,
) -> dict:
    nd = _norm_date(date)
    if not nd:
        return _err(f"Cannot parse date: {date}")
    nt = _norm_time(start_time)
    eid = det_id("EVT", title, nd, nt, len(_WORLD["calendar_events"]))
    rec = {
        "event_id": eid,
        "title": title.strip(),
        "date": nd,
        "start_time": nt,
        "duration_minutes": int(duration_minutes),
        "attendee": attendee.strip() if attendee else None,
        "location": location.strip() if location else None,
    }
    _WORLD["calendar_events"].append(rec)
    return {"status": "success", "event_id": eid}


def reschedule_calendar_event(event_id: str, new_date: str, new_start_time: str) -> dict:
    ev = _find_event(event_id)
    if not ev:
        return _err(f"Calendar event not found: {event_id}")
    nd = _norm_date(new_date)
    if not nd:
        return _err(f"Cannot parse new_date: {new_date}")
    ev["date"] = nd
    ev["start_time"] = _norm_time(new_start_time)
    return {"status": "success", "event_id": ev["event_id"]}


def cancel_calendar_event(event_id: str, notify_attendees: bool = True) -> dict:
    ev = _find_event(event_id)
    if not ev:
        return _err(f"Calendar event not found: {event_id}")
    _WORLD["calendar_events"] = [e for e in _WORLD["calendar_events"] if e["event_id"] != ev["event_id"]]
    return {"status": "success", "event_id": ev["event_id"], "notify_attendees": bool(notify_attendees)}


def set_phone_alarm(time: str, label: str | None = None, repeat_days: str | None = None) -> dict:
    nt = _norm_time(time)
    aid = det_id("ALM", nt, label or "", len(_WORLD["alarms"]))
    _WORLD["alarms"].append({"alarm_id": aid, "time": nt, "label": label.strip() if label else None, "repeat_days": repeat_days.strip().lower() if repeat_days else None})
    return {"status": "success", "alarm_id": aid}


def set_countdown_timer(duration_minutes: int, label: str | None = None) -> dict:
    if duration_minutes <= 0:
        return _err("duration_minutes must be positive")
    tid = det_id("TMR", duration_minutes, label or "", len(_WORLD["timers"]))
    _WORLD["timers"].append({"timer_id": tid, "duration_minutes": int(duration_minutes), "label": label.strip() if label else None})
    return {"status": "success", "timer_id": tid}


def create_reminder(title: str, due_date: str, due_time: str | None = None, priority: str = "normal") -> dict:
    nd = _norm_date(due_date)
    if not nd:
        return _err(f"Cannot parse due_date: {due_date}")
    nt = _norm_time(due_time) if due_time else None
    rid = det_id("REM", title, nd, nt or "", len(_WORLD["reminders"]))
    _WORLD["reminders"].append({"reminder_id": rid, "title": title.strip(), "due_date": nd, "due_time": nt, "priority": priority})
    return {"status": "success", "reminder_id": rid}


def create_note(title: str, content: str, folder: str = "personal") -> dict:
    nid = det_id("NOTE", title, folder, len(_WORLD["notes"]))
    _WORLD["notes"].append({"note_id": nid, "title": title.strip(), "content": content.strip(), "folder": folder})
    return {"status": "success", "note_id": nid}


# ==================== 3. personal_finance ====================

def get_account_balances() -> dict:
    return {"status": "success", "accounts": copy.deepcopy(_WORLD["accounts"])}


def list_recent_transactions(merchant: str | None = None, account: str | None = None) -> dict:
    out = []
    for tx in _WORLD["transactions"]:
        if account and tx["account"] != account:
            continue
        if merchant and merchant.strip().lower() not in tx["merchant"].lower():
            continue
        out.append(copy.deepcopy(tx))
    return {"status": "success", "transactions": out}


def list_upcoming_bills() -> dict:
    return {"status": "success", "bills": copy.deepcopy(_WORLD["bills"])}


def transfer_between_accounts(from_account: str, to_account: str, amount: float) -> dict:
    if from_account == to_account:
        return _err("from_account and to_account must differ")
    if amount <= 0:
        return _err("Transfer amount must be positive")
    if _WORLD["accounts"][from_account] < amount:
        return _err(f"Insufficient funds in {from_account}: balance ${_WORLD['accounts'][from_account]:.2f}")
    _WORLD["accounts"][from_account] = round(_WORLD["accounts"][from_account] - amount, 2)
    _WORLD["accounts"][to_account] = round(_WORLD["accounts"][to_account] + amount, 2)
    tid = det_id("TRF", from_account, to_account, amount, len(_WORLD["transfers"]))
    _WORLD["transfers"].append({"transfer_id": tid, "from_account": from_account, "to_account": to_account, "amount": round(float(amount), 2)})
    return {"status": "success", "transfer_id": tid, "new_from_balance": _WORLD["accounts"][from_account], "new_to_balance": _WORLD["accounts"][to_account]}


def send_p2p_payment(recipient_name: str, amount: float, memo: str | None = None) -> dict:
    if amount <= 0:
        return _err("Payment amount must be positive")
    if _WORLD["accounts"]["checking"] < amount:
        return _err(f"Insufficient checking balance (${_WORLD['accounts']['checking']:.2f}) for ${amount:.2f} P2P payment")
    c = _find_contact(recipient_name)
    rname = c["name"] if c else recipient_name.strip()
    _WORLD["accounts"]["checking"] = round(_WORLD["accounts"]["checking"] - amount, 2)
    pid = det_id("PAY", rname, amount, len(_WORLD["p2p_payments"]))
    _WORLD["p2p_payments"].append({"payment_id": pid, "recipient": rname, "amount": round(float(amount), 2), "memo": memo.strip() if memo else None})
    return {"status": "success", "payment_id": pid, "new_checking_balance": _WORLD["accounts"]["checking"]}


def pay_utility_bill(bill_id: str, amount: float, source_account: str = "checking") -> dict:
    b = _find_bill(bill_id)
    if not b:
        return _err(f"Bill not found: {bill_id}")
    if b.get("paid"):
        return _err(f"Bill {b['bill_id']} is already paid")
    if amount <= 0:
        return _err("Payment amount must be positive")
    if _WORLD["accounts"][source_account] < amount:
        return _err(f"Insufficient funds in {source_account}")
    _WORLD["accounts"][source_account] = round(_WORLD["accounts"][source_account] - amount, 2)
    b["paid"] = True
    bpid = det_id("BIL", b["bill_id"], amount, len(_WORLD["bill_payments"]))
    _WORLD["bill_payments"].append({"bill_payment_id": bpid, "bill_id": b["bill_id"], "biller": b["biller"], "amount": round(float(amount), 2), "source_account": source_account})
    return {"status": "success", "bill_payment_id": bpid, "biller": b["biller"]}


def lock_payment_card(card_id: str, locked: bool) -> dict:
    c = _find_card(card_id)
    if not c:
        return _err(f"Card not found: {card_id}")
    if c["status"] != "active":
        return _err(f"Card {c['card_id']} is permanently cancelled")
    c["locked"] = bool(locked)
    return {"status": "success", "card_id": c["card_id"], "locked": c["locked"]}


def report_card_compromised(card_id: str, reason: str) -> dict:
    c = _find_card(card_id)
    if not c:
        return _err(f"Card not found: {card_id}")
    c["status"] = "cancelled"
    c["locked"] = True
    rid = det_id("CRD", c["card_id"], reason, len(_WORLD["card_replacements"]))
    _WORLD["card_replacements"].append({"replacement_id": rid, "card_id": c["card_id"], "reason": reason})
    return {"status": "success", "replacement_id": rid}


# ==================== 4. shopping_delivery ====================

def search_store_products(query: str, max_price: float | None = None, in_stock_only: bool = False) -> dict:
    q = query.strip().lower()
    toks = [t for t in re.split(r"[\s\-]+", q) if len(t) >= 2]
    hits = []
    for p in _WORLD["products"]:
        if in_stock_only and not p["in_stock"]:
            continue
        if max_price is not None and p["price"] > max_price:
            continue
        nm = p["name"].lower()
        if q in nm or any(t in nm for t in toks):
            hits.append(copy.deepcopy(p))
    return {"status": "success", "products": hits}


def list_my_orders() -> dict:
    today = _today_date()
    out = []
    for o in _WORLD["orders"]:
        rec = copy.deepcopy(o)
        if rec.get("status") == "delivered" and rec.get("delivered_date"):
            dd = datetime.date.fromisoformat(rec["delivered_date"])
            rec["days_since_delivery"] = (today - dd).days
            rec["return_eligible"] = rec["days_since_delivery"] <= 30
        else:
            rec["return_eligible"] = False
        out.append(rec)
    return {"status": "success", "orders": out}


def add_item_to_cart(product_id: str, quantity: int = 1) -> dict:
    p = _find_product(product_id)
    if not p:
        return _err(f"Product not found: {product_id}")
    if quantity <= 0:
        return _err("quantity must be positive")
    _WORLD["cart"].append({"product_id": p["product_id"], "name": p["name"], "quantity": int(quantity), "unit_price": p["price"]})
    return {"status": "success", "cart_count": sum(x["quantity"] for x in _WORLD["cart"])}


def place_mobile_order(product_id: str, quantity: int = 1, shipping_speed: str = "standard") -> dict:
    p = _find_product(product_id)
    if not p:
        return _err(f"Product not found: {product_id}")
    if not p["in_stock"]:
        return _err(f"Product {p['product_id']} ({p['name']}) is currently out of stock")
    if quantity <= 0:
        return _err("quantity must be positive")
    ship_fee = 12.00 if shipping_speed == "express" else 0.0
    total = round(p["price"] * int(quantity) + ship_fee, 2)
    oid = det_id("ORD", p["product_id"], quantity, shipping_speed, len(_WORLD["orders"]))
    _WORLD["orders"].append({
        "order_id": oid,
        "item": p["name"],
        "product_id": p["product_id"],
        "quantity": int(quantity),
        "shipping_speed": shipping_speed,
        "total_usd": total,
        "status": "processing",
    })
    return {"status": "success", "order_id": oid, "total_usd": total}


def cancel_mobile_order(order_id: str) -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Order not found: {order_id}")
    if o["status"] != "processing":
        return _err(f"Cannot cancel order {o['order_id']} with status '{o['status']}' (only processing orders can be cancelled)")
    o["status"] = "cancelled"
    return {"status": "success", "order_id": o["order_id"]}


def request_order_return(order_id: str, reason: str) -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Order not found: {order_id}")
    if o["status"] != "delivered":
        return _err(f"Cannot return order {o['order_id']} with status '{o['status']}' (must be delivered)")
    dd = datetime.date.fromisoformat(o["delivered_date"])
    days = (_today_date() - dd).days
    if days > 30:
        return _err(f"Order {o['order_id']} was delivered {days} days ago, outside the 30-day return window")
    rid = det_id("RET", o["order_id"], len(_WORLD["returns"]))
    o["status"] = "return_requested"
    _WORLD["returns"].append({"return_id": rid, "order_id": o["order_id"], "reason": reason.strip()})
    return {"status": "success", "return_id": rid}


# ==================== 5. travel_daily ====================

def get_trip_itinerary() -> dict:
    return {"status": "success", "flights": copy.deepcopy(_WORLD["flights"]), "hotels": copy.deepcopy(_WORLD["hotels"])}


def search_flights(origin: str, destination: str, date: str, max_price: float | None = None) -> dict:
    nd = _norm_date(date)
    if not nd:
        return _err(f"Cannot parse flight date: {date}")
    orig, dest = norm_id_token(origin), norm_id_token(destination)
    hits = [
        copy.deepcopy(f)
        for f in _WORLD["flight_catalog"]
        if norm_id_token(f["origin"]) == orig
        and norm_id_token(f["destination"]) == dest
        and f["date"] == nd
        and (max_price is None or f["fare_usd"] <= max_price)
    ]
    return {"status": "success", "flights": hits}


def rebook_flight(booking_id: str, new_flight_id: str, seat_preference: str | None = None) -> dict:
    nk_b = norm_id_token(booking_id)
    bk = next((f for f in _WORLD["flights"] if norm_id_token(f["booking_id"]) == nk_b), None)
    if not bk:
        return _err(f"Flight booking not found: {booking_id}")
    nk_f = norm_id_token(new_flight_id)
    opt = next((f for f in _WORLD["flight_catalog"] if norm_id_token(f["flight_id"]) == nk_f), None)
    if not opt:
        return _err(f"Flight option not found: {new_flight_id}")
    bk["flight_no"] = opt["flight_id"]
    bk["date"] = opt["date"]
    bk["departure"] = opt["departure"]
    bk["fare_usd"] = opt["fare_usd"]
    if seat_preference:
        bk["seat"] = {"window": "9A", "aisle": "9C", "middle": "9B"}.get(seat_preference, bk["seat"])
    rb_id = det_id("FLT", bk["booking_id"], opt["flight_id"])
    return {"status": "success", "rebook_id": rb_id, "new_flight": opt["flight_id"], "fare_usd": opt["fare_usd"]}


def modify_hotel_booking(
    booking_id: str,
    check_in: str | None = None,
    check_out: str | None = None,
    room_type: str | None = None,
) -> dict:
    nk = norm_id_token(booking_id)
    h = next((x for x in _WORLD["hotels"] if norm_id_token(x["booking_id"]) == nk), None)
    if not h:
        return _err(f"Hotel booking not found: {booking_id}")
    if check_in:
        nd = _norm_date(check_in)
        if not nd:
            return _err(f"Cannot parse check_in: {check_in}")
        h["check_in"] = nd
    if check_out:
        nd = _norm_date(check_out)
        if not nd:
            return _err(f"Cannot parse check_out: {check_out}")
        h["check_out"] = nd
    if room_type:
        h["room_type"] = room_type
    return {"status": "success", "booking_id": h["booking_id"]}


def request_rideshare(pickup: str, dropoff: str, tier: str = "standard", scheduled_time: str | None = None) -> dict:
    pu = _canon_place(pickup)
    do = _canon_place(dropoff)
    st = _norm_time(scheduled_time) if scheduled_time else None
    rid = det_id("RIDE", pu, do, tier, st or "now", len(_WORLD["rideshares"]))
    _WORLD["rideshares"].append({"ride_id": rid, "pickup": pu, "dropoff": do, "tier": tier, "scheduled_time": st})
    return {"status": "success", "ride_id": rid, "eta_minutes": 4 if not st else 0}


def play_phone_audio(query: str, media_type: str = "podcast", output_device: str = "earbuds") -> dict:
    _WORLD["audio_player"] = {"playing": True, "query": query.strip(), "media_type": media_type, "output_device": output_device}
    return {"status": "success", "now_playing": f"{media_type}: {query.strip()}"}


FUNCTIONS: dict[str, Any] = {
    "search_contacts": search_contacts,
    "get_recent_messages": get_recent_messages,
    "send_sms": send_sms,
    "send_email": send_email,
    "place_phone_call": place_phone_call,
    "set_call_forwarding": set_call_forwarding,
    "toggle_do_not_disturb": toggle_do_not_disturb,
    "list_calendar_events": list_calendar_events,
    "create_calendar_event": create_calendar_event,
    "reschedule_calendar_event": reschedule_calendar_event,
    "cancel_calendar_event": cancel_calendar_event,
    "set_phone_alarm": set_phone_alarm,
    "set_countdown_timer": set_countdown_timer,
    "create_reminder": create_reminder,
    "create_note": create_note,
    "get_account_balances": get_account_balances,
    "list_recent_transactions": list_recent_transactions,
    "list_upcoming_bills": list_upcoming_bills,
    "transfer_between_accounts": transfer_between_accounts,
    "send_p2p_payment": send_p2p_payment,
    "pay_utility_bill": pay_utility_bill,
    "lock_payment_card": lock_payment_card,
    "report_card_compromised": report_card_compromised,
    "search_store_products": search_store_products,
    "list_my_orders": list_my_orders,
    "add_item_to_cart": add_item_to_cart,
    "place_mobile_order": place_mobile_order,
    "cancel_mobile_order": cancel_mobile_order,
    "request_order_return": request_order_return,
    "get_trip_itinerary": get_trip_itinerary,
    "search_flights": search_flights,
    "rebook_flight": rebook_flight,
    "modify_hotel_booking": modify_hotel_booking,
    "request_rideshare": request_rideshare,
    "play_phone_audio": play_phone_audio,
}


def dispatch(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    if name not in FUNCTIONS:
        return _err(f"Unknown tool: {name}")
    spec = TOOLS[name]
    cleaned, err = coerce_call_args(spec, dict(args or {}))
    if err:
        return _err(err)
    verr = validate_call_args(spec, cleaned)
    if verr:
        return _err(verr)
    return FUNCTIONS[name](**cleaned)
