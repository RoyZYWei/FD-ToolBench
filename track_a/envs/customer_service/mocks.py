"""Deterministic stateful mocks for Track A v3 customer_service environment (34 tools)."""
from __future__ import annotations

import copy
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
        "customers": copy.deepcopy(_WORLD["customers"]),
        "orders": copy.deepcopy(_WORLD["orders"]),
        "billing": copy.deepcopy(_WORLD["billing"]),
        "tickets": copy.deepcopy(_WORLD["tickets"]),
        "refunds": copy.deepcopy(_WORLD["refunds"]),
        "credits": copy.deepcopy(_WORLD["credits"]),
        "disputes": copy.deepcopy(_WORLD["disputes"]),
        "claims": copy.deepcopy(_WORLD["claims"]),
        "payment_plans": copy.deepcopy(_WORLD["payment_plans"]),
        "technician_visits": copy.deepcopy(_WORLD["technician_visits"]),
        "replacements": copy.deepcopy(_WORLD["replacements"]),
        "returns": copy.deepcopy(_WORLD["returns"]),
        "intercepts": copy.deepcopy(_WORLD["intercepts"]),
        "escalations": copy.deepcopy(_WORLD["escalations"]),
        "ticket_notes": copy.deepcopy(_WORLD["ticket_notes"]),
        "callbacks": copy.deepcopy(_WORLD["callbacks"]),
        "sms_sent": copy.deepcopy(_WORLD["sms_sent"]),
        "pin_resets": copy.deepcopy(_WORLD["pin_resets"]),
    }


def _err(msg: str) -> dict:
    return {"status": "error", "error": msg}


MONTH_NUM = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}


def _today() -> tuple[int, int, int]:
    """(year, month, day) of the scenario's `now`, e.g. 'Wednesday, May 13, 2026, 2:20 PM'."""
    import re
    m = re.search(r"([A-Za-z]+) (\d{1,2}), (\d{4})", str(_CONTEXT.get("now", "")))
    if not m or m.group(1).lower() not in MONTH_NUM:
        return 2026, 5, 13
    return int(m.group(3)), MONTH_NUM[m.group(1).lower()], int(m.group(2))


def _days_since(month_day: str) -> int | None:
    """Days from a 'May 4' style date (same year as now) to now."""
    import datetime
    parts = str(month_day or "").replace(",", " ").split()
    if len(parts) < 2 or parts[0].lower() not in MONTH_NUM or not parts[1].isdigit():
        return None
    y, mo, d = _today()
    then = datetime.date(y, MONTH_NUM[parts[0].lower()], int(parts[1]))
    return (datetime.date(y, mo, d) - then).days


def _find_charge(chid: str) -> dict | None:
    nk = norm_id_token(chid)
    for b in _WORLD["billing"].values():
        for ch in b.get("charges", []):
            if norm_id_token(ch["charge_id"]) == nk:
                return ch
    return None


def _auth_block() -> dict | None:
    """Policy in the system prompt: a caller who is not pre-authenticated must pass
    verify_caller_identity before any write action."""
    if _CONTEXT.get("authenticated", True):
        return None
    if any(c.get("verified") for c in _WORLD["customers"]):
        return None
    return _err("Caller is not verified. Verify the caller's identity before making account changes.")


def _find_customer(cid: str) -> dict | None:
    nk = norm_id_token(cid)
    return next((c for c in _WORLD["customers"] if norm_id_token(c["customer_id"]) == nk), None)


def _canon_cid(cid: str) -> str:
    c = _find_customer(cid)
    return c["customer_id"] if c else cid


def _find_order(oid: str) -> dict | None:
    nk = norm_id_token(oid)
    return next((o for o in _WORLD["orders"] if norm_id_token(o["order_id"]) == nk), None)


def _canon_oid(oid: str) -> str:
    o = _find_order(oid)
    return o["order_id"] if o else oid


def _find_device(did: str) -> dict | None:
    nk = norm_id_token(did)
    return next((d for d in _WORLD["devices"] if norm_id_token(d["device_id"]) == nk), None)


def _find_ticket(tid: str) -> dict | None:
    nk = norm_id_token(tid)
    return next((t for t in _WORLD["tickets"] if norm_id_token(t["ticket_id"]) == nk), None)


def _canon_tid(tid: str) -> str:
    t = _find_ticket(tid)
    return t["ticket_id"] if t else tid


def _find_billing(cid: str) -> tuple[str | None, dict | None]:
    cc = _canon_cid(cid)
    if cc in _WORLD["billing"]:
        return cc, _WORLD["billing"][cc]
    nk = norm_id_token(cid)
    for k, v in _WORLD["billing"].items():
        if norm_id_token(k) == nk:
            return k, v
    return None, None


def _canon_charge_id(chid: str) -> str:
    nk = norm_id_token(chid)
    for b in _WORLD["billing"].values():
        for ch in b.get("charges", []):
            if norm_id_token(ch["charge_id"]) == nk:
                return ch["charge_id"]
    return chid


def _norm_sku_token(sku: Any) -> str:
    """Normalize SKU tokens: strip spaces/hyphens/underscores, uppercase, and strip optional leading 'SKU'."""
    tok = norm_id_token(sku)
    if tok.startswith("SKU") and len(tok) > 3:
        return tok[3:]
    return tok


def _canon_sku(order: dict | None, item_sku: str) -> str:
    """Canonicalize item_sku against items in the target order (supports optional 'SKU-' prefix)."""
    if not order:
        return item_sku
    target = _norm_sku_token(item_sku)
    if not target:
        return item_sku
    for it in order.get("items", []):
        if _norm_sku_token(it.get("sku")) == target:
            return it["sku"]
    return item_sku


# --- identity_account ---
def lookup_customer_profile(query: str) -> dict:
    q = query.strip().lower()
    nq = norm_id_token(query)
    for c in _WORLD["customers"]:
        if (
            q in c["name"].lower()
            or q in c["email"].lower()
            or q in c["phone"].lower()
            or (nq and nq == norm_id_token(c["phone"]))
            or (nq and nq == norm_id_token(c["customer_id"]))
        ):
            return {
                "status": "success",
                "customer_id": c["customer_id"],
                "name": c["name"],
                "tier": c["tier"],
                "verified": c["verified"],
            }
    return _err(f"No customer matching {query!r}")


def verify_caller_identity(customer_id: str, method: str, value: str) -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    ok = norm_id_token(c.get(method, "")) == norm_id_token(value)
    if ok:
        c["verified"] = True
    return {"status": "success", "verified": ok}


def get_subscription_plan(customer_id: str) -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    return {
        "status": "success",
        "plan": c["tier"],
        "monthly_rate": c["monthly_rate"],
        "renewal_date": c["renewal_date"],
        "contract_end": c.get("contract_end", "none"),
    }


def list_active_devices(customer_id: str) -> dict:
    cc = _canon_cid(customer_id)
    devs = [d for d in _WORLD["devices"] if norm_id_token(d["customer_id"]) == norm_id_token(cc)]
    return {"status": "success", "devices": copy.deepcopy(devs)}


def update_contact_info(customer_id: str, field: str, new_value: str) -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    c[field] = new_value
    return {"status": "success", "updated_field": field, "new_value": new_value}


def change_subscription_plan(customer_id: str, new_plan: str, effective: str = "next_cycle") -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    rates = {"basic": 39.0, "plus": 65.0, "pro": 95.0, "family": 120.0}
    c["tier"] = new_plan
    c["monthly_rate"] = rates[new_plan]
    c["plan_effective"] = effective
    return {"status": "success", "new_plan": new_plan, "effective": effective}


def pause_or_suspend_service(customer_id: str, action: str, duration_days: int | None = None) -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    if duration_days is not None and action == "pause_subscription" and not (14 <= int(duration_days) <= 90):
        return _err("Subscription pauses must last 14-90 days.")
    c["service_status"] = action
    if duration_days is not None and action == "pause_subscription":
        c["pause_days"] = int(duration_days)
    return {"status": "success", "service_status": action}


def reset_account_pin(customer_id: str, channel: str) -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    _WORLD["pin_resets"].append({"customer_id": c["customer_id"], "channel": channel})
    return {"status": "success", "reset_sent": True, "channel": channel}


# --- orders_logistics ---
def lookup_order(order_id: str | None = None, customer_id: str | None = None) -> dict:
    if not order_id and not customer_id:
        return _err("Provide at least one of order_id or customer_id.")
    noid = norm_id_token(order_id) if order_id else ""
    ncid = norm_id_token(customer_id) if customer_id else ""
    out = [
        o
        for o in _WORLD["orders"]
        if (not noid or norm_id_token(o["order_id"]) == noid)
        and (not ncid or norm_id_token(o["customer_id"]) == ncid)
    ]
    if not out:
        return _err("Order not found.")
    return {"status": "success", "orders": copy.deepcopy(out)}


def get_shipment_tracking(order_id: str) -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Unknown order {order_id!r}")
    return {
        "status": "success",
        "carrier": o.get("carrier", "UPS"),
        "tracking_status": o["status"],
        "eta": o.get("eta", o.get("delivered_date")),
        "interceptable": bool(o.get("interceptable", False)),
    }


def check_return_eligibility(order_id: str, reason: str) -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Unknown order {order_id!r}")
    if o["status"] != "delivered":
        return {"status": "success", "eligible": False, "restocking_fee": 0.0, "policy_note": f"Order status is {o['status']}; only delivered orders can be returned."}
    dd = o.get("delivered_date", "")
    age = _days_since(dd)
    over_30 = age is None or age > 30
    if over_30:
        return {"status": "success", "eligible": False, "restocking_fee": 0.0, "policy_note": f"Delivered on {dd}, past the 30-day return window."}
    return {"status": "success", "eligible": True, "restocking_fee": 0.0, "policy_note": "Within 30-day return window."}


def intercept_shipment(order_id: str, reason: str = "customer_requested") -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Unknown order {order_id!r}")
    oid = o["order_id"]
    if o["status"] != "in_transit":
        return _err(f"Cannot intercept order {oid} with status '{o['status']}' (must be in_transit).")
    o["status"] = "intercept_requested"
    iid = det_id("INT", oid)
    _WORLD["intercepts"].append({"intercept_id": iid, "order_id": oid, "reason": reason, "fee": 12.0})
    return {"status": "success", "intercept_id": iid, "fee": 12.0}


def update_delivery_address(order_id: str, new_address: str) -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Unknown order {order_id!r}")
    oid = o["order_id"]
    if o["status"] not in ("processing", "in_transit"):
        return _err(f"Cannot change the delivery address on an order that is {o['status']}.")
    o["delivery_address"] = new_address
    return {"status": "success", "order_id": oid, "new_address": new_address}


def issue_replacement_order(order_id: str, item_sku: str, expedited: bool = False) -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Unknown order {order_id!r}")
    oid = o["order_id"]
    # Canonicalize item SKU if it matches an item in the order (ignoring hyphens/spaces/case and optional 'SKU-' prefix)
    sku = _canon_sku(o, item_sku)
    rid = det_id("REP", oid, sku)
    _WORLD["replacements"].append({"replacement_order_id": rid, "order_id": oid, "item_sku": sku, "expedited": bool(expedited)})
    return {"status": "success", "replacement_order_id": rid}


def initiate_return_label(order_id: str, item_sku: str, reason: str) -> dict:
    o = _find_order(order_id)
    elig = check_return_eligibility(order_id, reason)
    if elig.get("status") == "error" or not elig.get("eligible"):
        return _err(elig.get("policy_note") or elig.get("error") or "Order not eligible for return.")
    oid = o["order_id"] if o else order_id
    sku = _canon_sku(o, item_sku)
    rma = det_id("RMA", oid, sku)
    _WORLD["returns"].append({"rma_id": rma, "order_id": oid, "item_sku": sku, "reason": reason})
    return {"status": "success", "rma_id": rma, "label_emailed": True}


def cancel_pending_order(order_id: str, reason: str = "customer_requested") -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Unknown order {order_id!r}")
    oid = o["order_id"]
    if o["status"] != "processing":
        return _err(f"Cannot cancel order {oid} with status '{o['status']}' (only unshipped/processing orders can be cancelled).")
    o["status"] = "cancelled"
    return {"status": "success", "order_id": oid, "status_now": "cancelled"}


def schedule_technician_visit(customer_id: str, issue_type: str, date: str, window: str) -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    cc = c["customer_id"]
    vid = det_id("TECH", cc, date, window)
    _WORLD["technician_visits"].append({"visit_id": vid, "customer_id": cc, "issue_type": issue_type, "date": date, "window": window})
    return {"status": "success", "visit_id": vid}


# --- billing_claims ---
def get_billing_statement(customer_id: str) -> dict:
    _, b = _find_billing(customer_id)
    if not b:
        return _err(f"No billing account for {customer_id!r}")
    return {"status": "success", **copy.deepcopy(b)}


def list_recent_charges(customer_id: str, days: int = 60) -> dict:
    _, b = _find_billing(customer_id)
    if not b:
        return _err(f"No billing account for {customer_id!r}")
    return {"status": "success", "charges": copy.deepcopy(b["charges"])}


def check_warranty_coverage(device_id: str, damage_type: str) -> dict:
    dev = _find_device(device_id)
    if not dev:
        return _err(f"Unknown device_id {device_id!r}")
    if damage_type == "hardware_defect":
        return {"status": "success", "covered": True, "deductible": 0.0, "policy_note": "Covered under 1-year hardware warranty."}
    if dev.get("accidental_plan"):
        return {"status": "success", "covered": True, "deductible": float(dev["deductible"]), "policy_note": "Covered under accidental protection plan."}
    return {"status": "success", "covered": False, "deductible": 0.0, "policy_note": "No accidental damage plan on this device."}


def issue_refund(order_id: str, amount: float, reason: str) -> dict:
    o = _find_order(order_id)
    if not o:
        return _err(f"Unknown order {order_id!r}")
    if o["status"] not in ("delivered", "cancelled", "intercept_requested"):
        return _err(f"Order {o['order_id']} is {o['status']}; cancel or intercept it before refunding.")
    if o["status"] == "delivered":
        age = _days_since(o.get("delivered_date", ""))
        if age is None or age > 30:
            return _err("Policy: orders delivered over 30 days ago are not eligible for a refund.")
    if float(amount) > float(o.get("total", 0.0)) + 0.005:
        return _err(f"Refund amount exceeds the order total of {o.get('total')}.")
    oid = o["order_id"]
    rid = det_id("RFND", oid, amount)
    _WORLD["refunds"].append({"refund_id": rid, "order_id": oid, "amount": float(amount), "reason": reason})
    return {"status": "success", "refund_id": rid, "amount": float(amount)}


def apply_account_credit(customer_id: str, amount: float, reason: str) -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    cc = c["customer_id"]
    c["credit_balance"] = round(float(c.get("credit_balance", 0.0)) + float(amount), 2)
    cid = det_id("CRD", cc, amount, reason)
    _WORLD["credits"].append({"credit_id": cid, "customer_id": cc, "amount": float(amount), "reason": reason})
    return {"status": "success", "credit_id": cid, "new_credit_balance": c["credit_balance"]}


def file_billing_dispute(charge_id: str, reason: str) -> dict:
    if not _find_charge(charge_id):
        return _err(f"Unknown charge {charge_id!r}")
    ch = _canon_charge_id(charge_id)
    did = det_id("DSP", ch, reason)
    _WORLD["disputes"].append({"dispute_id": did, "charge_id": ch, "reason": reason})
    return {"status": "success", "dispute_id": did}


def waive_late_fee(customer_id: str, charge_id: str) -> dict:
    c = _find_customer(customer_id)
    if not c:
        return _err(f"Unknown customer_id {customer_id!r}")
    if c.get("late_fee_waived_this_year"):
        return _err("Policy limit: courtesy late-fee waiver already used this calendar year.")
    ch = _find_charge(charge_id)
    if not ch or "late" not in str(ch.get("description", "")).lower():
        return _err(f"Charge {charge_id!r} is not a late payment fee.")
    _, b = _find_billing(c["customer_id"])
    amt = float((b or {}).get("late_fee", 15.0))
    c["late_fee_waived_this_year"] = True
    if b:
        b["late_fee"] = 0.0
        b["balance_due"] = round(max(0.0, b["balance_due"] - amt), 2)
    return {"status": "success", "waived_amount": amt}


def setup_payment_plan(customer_id: str, installments: int, start_date: str) -> dict:
    cc, b = _find_billing(customer_id)
    if not b or not cc:
        return _err(f"No billing account for {customer_id!r}")
    if not (2 <= int(installments) <= 6):
        return _err("Installments must be between 2 and 6.")
    monthly = round(b["balance_due"] / int(installments), 2)
    pid = det_id("PLAN", cc, installments, start_date)
    _WORLD["payment_plans"].append({"plan_id": pid, "customer_id": cc, "installments": int(installments), "start_date": start_date, "monthly_amount": monthly})
    return {"status": "success", "plan_id": pid, "monthly_amount": monthly}


def file_insurance_claim(device_id: str, damage_type: str, incident_date: str) -> dict:
    dev = _find_device(device_id)
    if not dev:
        return _err(f"Unknown device_id {device_id!r}")
    did = dev["device_id"]
    if damage_type != "hardware_defect" and not dev.get("accidental_plan"):
        return _err("Not covered: this device has no accidental damage protection plan.")
    cid = det_id("CLM", did, damage_type, incident_date)
    ded = float(dev.get("deductible", 49.0)) if damage_type != "hardware_defect" else 0.0
    _WORLD["claims"].append({"claim_id": cid, "device_id": did, "damage_type": damage_type, "incident_date": incident_date, "deductible": ded})
    return {"status": "success", "claim_id": cid, "deductible": ded}


# --- tickets_policy ---
def search_policy_kb(topic: str) -> dict:
    return {"status": "success", "topic": topic, "rules": _WORLD["policies"][topic]}


def list_open_tickets(customer_id: str) -> dict:
    cc = _canon_cid(customer_id)
    tks = [t for t in _WORLD["tickets"] if norm_id_token(t["customer_id"]) == norm_id_token(cc)]
    return {"status": "success", "tickets": copy.deepcopy(tks)}


def get_outage_status(zip_code: str) -> dict:
    zc = norm_id_token(zip_code)
    st = _WORLD["outages"].get(zc, _WORLD["outages"].get(zip_code, {"outage_active": False, "outage_hours": 0.0, "eta_restore": None}))
    return {"status": "success", "zip_code": zc or zip_code, **st}


def create_support_ticket(customer_id: str, category: str, summary: str, priority: str = "normal") -> dict:
    cc = _canon_cid(customer_id)
    tid = det_id("TKT", cc, category, summary)
    _WORLD["tickets"].append({"ticket_id": tid, "customer_id": cc, "category": category, "subject": summary, "status": "open", "priority": priority})
    return {"status": "success", "ticket_id": tid}


def escalate_to_supervisor(ticket_id: str, reason: str) -> dict:
    tk = _find_ticket(ticket_id)
    if not tk:
        return _err(f"Unknown ticket {ticket_id!r}")
    tid = tk["ticket_id"]
    eid = det_id("ESC", tid, reason)
    _WORLD["escalations"].append({"escalation_id": eid, "ticket_id": tid, "reason": reason})
    if tk:
        tk["priority"] = "escalated"
    return {"status": "success", "escalation_id": eid, "queue": "tier2_supervisor"}


def add_ticket_note(ticket_id: str, note: str) -> dict:
    if not _find_ticket(ticket_id):
        return _err(f"Unknown ticket {ticket_id!r}")
    tid = _canon_tid(ticket_id)
    _WORLD["ticket_notes"].append({"ticket_id": tid, "note": note})
    return {"status": "success", "ticket_id": tid}


def send_confirmation_sms(customer_id: str, message: str) -> dict:
    cc = _canon_cid(customer_id)
    sid = det_id("SMS", cc, message)
    _WORLD["sms_sent"].append({"sms_id": sid, "customer_id": cc, "message": message})
    return {"status": "success", "sms_id": sid}


def schedule_callback(customer_id: str, date: str, time: str, topic: str = "follow_up") -> dict:
    cc = _canon_cid(customer_id)
    cid = det_id("CB", cc, date, time)
    _WORLD["callbacks"].append({"callback_id": cid, "customer_id": cc, "date": date, "time": time, "topic": topic})
    return {"status": "success", "callback_id": cid}


FUNCTIONS = {name: globals()[name] for name in TOOLS}


def dispatch(name: str, args: dict[str, Any]) -> dict:
    if name not in TOOLS:
        return _err(f"Unknown tool {name!r}")
    clean_args, err = coerce_call_args(TOOLS[name], args)
    if err:
        return _err(err)
    if TOOLS[name].get("x_side_effect") != "read":
        blocked = _auth_block()
        if blocked:
            return blocked
    return FUNCTIONS[name](**clean_args)
