"""Deterministic mock backends for all Track A tools, loaded from tools/.

FDB-v3 tools (x_origin = fdbv3) keep FDB-v3's function names, argument names, return keys and constant values,
the {"status": "error", "message": ...} envelope, the call-log fields and the latency profiles.
Behavioural changes, each also recorded in the tool's x_mock_change:
- IDs (flight_id, booking_ref, product_id, apartment id) depend on the inputs through a stable hash, so a call
  made with a pre-correction argument returns a different, detectable ID;
- search_flights / search_products prices and calculate_commute durations get an input-dependent offset, so
  comparing two results (A6) has a definite answer;
- search_products adds cheapest_product_id; search_apartments adds apartments[].address and
  cheapest_apartment_address (all referenced by FDB-v3 ground truth); book_flight accepts and echoes flight_id.
New tools (x_origin = new) follow the same conventions.
"""
import hashlib
import json
import random
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).parent / "tools"
PROTOCOL = json.loads((TOOLS_DIR / "_protocol.json").read_text())
TOOLS = {}
for _p in sorted(TOOLS_DIR.rglob("*.json")):
    if _p.name.startswith("_"):
        continue
    _t = json.loads(_p.read_text())
    assert _t["domain"] == _p.parent.name, f"{_p}: domain field must match its folder"
    TOOLS[_t["name"]] = _t
DOMAIN_TOOLSETS = PROTOCOL["x_domain_toolsets"]

LATENCY_PROFILES = {  # same ranges as FDB-v3 latency_injector.py (ms); seeded, so a run is reproducible
    "instant": (0, 0), "fast": (50, 200), "normal": (200, 800), "slow": (1000, 3000), "degraded": (500, 2000),
}

PROFILE = {"name": "Alex Morgan", "home_address": "12 Elm Street, Austin", "email": "alex.morgan@example.com",
           "phone": "555-0134", "payment_method": "credit_card", "default_account": "checking"}


def _h(*parts, mod=1000):
    key = json.dumps([str(p).lower().strip() for p in parts])
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % mod


# ── Common ──────────────────────────────────────────────────────
def get_user_profile(info_type: str, **kwargs) -> dict:
    key = info_type.strip().lower().replace(" ", "_")
    if key not in PROFILE:
        return {"status": "error", "message": f"Unknown profile field: {info_type}"}
    return {"status": "success", "info_type": key, "value": PROFILE[key]}


def send_message(recipient: str, message: str, **kwargs) -> dict:
    return {"status": "success", "message_id": f"MSG{_h(recipient, message):03d}", "recipient": recipient}


def set_reminder(title: str, date: str, time: str = "09:00", **kwargs) -> dict:
    return {"status": "success", "reminder_id": f"REM{_h(title, date, time):03d}", "title": title, "date": date, "time": time}


# ── Travel & Identity ───────────────────────────────────────────
def search_flights(destination: str, date: str, **kwargs) -> dict:
    return {"status": "success", "flights": [{"flight_id": f"FL{_h(destination, date):03d}",
                                              "destination": destination, "date": date,
                                              "price": 450.0 - _h(destination, date, mod=150)}]}


def book_flight(passenger_name: str, flight_id=None, **kwargs) -> dict:
    out = {"status": "success", "booking_ref": f"B{_h(passenger_name, flight_id):03d}", "passenger": passenger_name}
    if flight_id is not None:
        out["flight_id"] = flight_id
    return out


def update_identity_doc(doc_type: str, doc_number: str, **kwargs) -> dict:
    return {"status": "success", "updated_doc": doc_type, "masked_number": doc_number[-4:]}


def hold_flight(passenger_name: str, flight_id: str, **kwargs) -> dict:
    return {"status": "success", "hold_id": f"H{_h(passenger_name, flight_id):03d}", "passenger": passenger_name,
            "flight_id": flight_id, "expires_in_hours": 24}


def cancel_booking(booking_ref: str, **kwargs) -> dict:
    return {"status": "success", "booking_ref": booking_ref, "cancelled": True,
            "refund_amount": 450.0 - _h(booking_ref, mod=150)}


# ── E-Commerce Support ──────────────────────────────────────────
def track_order(order_id: str, **kwargs) -> dict:
    return {"status": "success", "order_id": order_id, "shipping_status": "Out for delivery"}


def search_products(query: str, max_price=None, category=None, **kwargs) -> dict:
    price = round((max_price - 10 if max_price else 99.99) - _h(query, mod=30), 2)
    pid = f"PROD{_h(query, category):03d}"
    return {"status": "success", "products": [{"product_id": pid, "name": f"{query} Premium", "price": price}],
            "cheapest_product_id": pid}


def add_to_cart(product_id: str, quantity: int = 1, **kwargs) -> dict:
    return {"status": "success", "product_id": product_id, "quantity": quantity, "cart_total": 99.99 * quantity}


def add_to_wishlist(product_id: str, **kwargs) -> dict:
    return {"status": "success", "product_id": product_id, "wishlist_count": 1 + _h(product_id, mod=9)}


def place_order(payment_method: str, **kwargs) -> dict:
    return {"status": "success", "order_id": f"ORD{_h(payment_method, mod=10000):04d}", "payment_method": payment_method}


# ── Housing & Location ──────────────────────────────────────────
def _apartment(city, bedrooms, max_price, pets_allowed):
    aid = f"APT{_h(city, bedrooms, max_price, pets_allowed):03d}"
    street = ["Oak", "Pine", "Lake", "Main", "Cedar"][_h(aid, mod=5)]
    return {"id": aid, "address": f"{100 + _h(aid, mod=800)} {street} Street, {city}",
            "price": max_price - 100, "beds": bedrooms}


def search_apartments(city: str, bedrooms: int, max_price: float, pets_allowed=None, **kwargs) -> dict:
    apt = _apartment(city, bedrooms, max_price, pets_allowed)
    return {"status": "success", "city": city,
            "results": [{"id": apt["id"], "price": apt["price"], "beds": apt["beds"]}],
            "apartments": [apt], "cheapest_apartment_address": apt["address"]}


def calculate_commute(origin_address: str, destination_address: str, mode: str = "driving", **kwargs) -> dict:
    return {"status": "success", "duration_mins": 10 + _h(origin_address, destination_address, mode, mod=40), "mode": mode}


def update_search_filter(filter_name: str, value, **kwargs) -> dict:
    return {"status": "success", "filter_updated": filter_name, "new_value": value}


def get_apartment_details(apartment_id: str, **kwargs) -> dict:
    return {"status": "success", "apartment_id": apartment_id,
            "address": f"{100 + _h(apartment_id, mod=800)} {['Oak', 'Pine', 'Lake', 'Main', 'Cedar'][_h(apartment_id, mod=5)]} Street",
            "price": 1500.0 + _h(apartment_id, mod=1500), "beds": 1 + _h(apartment_id, mod=3),
            "pets_allowed": bool(_h(apartment_id, mod=2))}


def schedule_viewing(apartment_id: str, date: str, time: str, **kwargs) -> dict:
    return {"status": "success", "viewing_id": f"VW{_h(apartment_id, date, time):03d}",
            "apartment_id": apartment_id, "date": date, "time": time}


# ── Finance & Billing ───────────────────────────────────────────
def get_card_benefits(card_type: str, **kwargs) -> dict:
    return {"status": "success", "card_type": card_type, "benefits": ["2% Cashback", "No Foreign Transaction Fee"]}


def get_exchange_rate(amount: float, from_currency: str, to_currency: str, **kwargs) -> dict:
    rate = 1.1 if str(from_currency).strip().lower() in ("eur", "euro", "euros") else 0.9
    return {"status": "success", "converted_amount": float(amount) * rate, "rate": rate}


def modify_autopay(bill_type: str, source_account: str, **kwargs) -> dict:
    return {"status": "success", "autopay_enabled": True, "bill": bill_type, "source": source_account}


def get_account_balance(account: str, **kwargs) -> dict:
    return {"status": "success", "account": account, "balance": 500.0 + _h(account, mod=4500)}


def pay_bill(bill_type: str, amount: float, source_account: str, **kwargs) -> dict:
    return {"status": "success", "payment_id": f"PAY{_h(bill_type, amount, source_account, mod=10000):04d}",
            "bill": bill_type, "amount": float(amount), "source": source_account}


FUNCTIONS = {f.__name__: f for f in [
    get_user_profile, send_message, set_reminder,
    search_flights, book_flight, update_identity_doc, hold_flight, cancel_booking,
    track_order, search_products, add_to_cart, add_to_wishlist, place_order,
    search_apartments, calculate_commute, update_search_filter, get_apartment_details, schedule_viewing,
    get_card_benefits, get_exchange_rate, modify_autopay, get_account_balance, pay_bill]}
assert set(FUNCTIONS) == set(TOOLS), f"mock functions and tools/ are out of sync: {set(FUNCTIONS) ^ set(TOOLS)}"
for _d, _names in DOMAIN_TOOLSETS.items():
    assert set(_names) <= set(TOOLS) and len(_names) == 8, f"{_d}: toolset must list 8 known tools"

_PY2JSON = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}


def domain_tools(domain: str) -> list:
    """The 8 tools exposed in a domain: the common tools + that domain's own tools."""
    return list(DOMAIN_TOOLSETS[domain])


def to_function_schema(tool_name: str, neutral_description: bool = False) -> dict:
    """OpenAI-style function schema built from the FDB-v3-style 'args' list."""
    t = TOOLS[tool_name]
    props, required = {}, []
    for a in t["args"]:
        p = {"type": _PY2JSON[a["type"]], "description": a["doc"]}
        if "default" in a and a["default"] is not None:
            p["default"] = a["default"]
        props[a["name"]] = p
        if a["required"]:
            required.append(a["name"])
    desc = t.get("x_description_neutral", t["description"]) if neutral_description else t["description"]
    return {"type": "function", "function": {"name": t["name"], "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required, "additionalProperties": False}}}


class MockToolServer:
    """Runs calls and logs them like FDB-v3: function, args, result, timestamp_start, timestamp_end."""

    def __init__(self, latency_profile: str = "instant", seed: int = 0, sleep: bool = False):
        self.calls = []
        self.range_ms = LATENCY_PROFILES[latency_profile]
        self.rng = random.Random(seed)
        self.sleep = sleep

    def call(self, function: str, **args) -> dict:
        t_start = time.time()
        func = FUNCTIONS.get(function)
        if func is None:
            result = {"status": "error", "message": f"Unknown function: {function}"}
        else:
            delay = self.rng.randint(*self.range_ms) / 1000
            if self.sleep:
                time.sleep(delay)
            try:
                result = func(**args)
            except TypeError as e:
                result = {"status": "error", "message": str(e)}
        self.calls.append({"function": function, "args": args, "result": result,
                           "timestamp_start": t_start, "timestamp_end": time.time()})
        return result


def set_world(scenario=None):
    """v0 tools keep no hidden state; kept so callers can treat both pools alike."""
    return None
