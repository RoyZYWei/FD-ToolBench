"""Deterministic, stateful mocks for tool pool v2 (62 tools, 6 domains).

What changed from v1
- Searches return 5-6 candidates ordered by something other than the usual answer (departure time, distance,
  relevance, recency); the right pick depends on attributes the user states.
- Place and garage names are unique (they carry the branch), so a name identifies one place.
- The context card is small; contacts, orders, bookings, recently viewed products and saved listings come from
  lookup tools.
- Write tools change the hidden world: balances move, orders get cancelled, events are created or moved, devices
  change state. `state_view()` gives a canonical summary of everything a scenario can change; score.py compares
  the model's final state with the expected one.
- Each tool has `x_latency_s`; MockToolServer(sleep=True) waits that long, so serial lookups cost real time.

Conventions kept from v1: {"status": "success"|"error"} envelope; hashing on canonicalized inputs (the same date,
place or name written differently gives the same results); argument values outside x_enum return an error.
"""
import copy
import hashlib
import json
import random
import re
import time
from pathlib import Path

HERE = Path(__file__).parent
TOOLS_DIR = HERE / "tools"
PROTOCOL = json.loads((TOOLS_DIR / "_protocol.json").read_text())
TOOLS = {}
for _p in sorted(TOOLS_DIR.rglob("*.json")):
    if _p.name.startswith("_"):
        continue
    _t = json.loads(_p.read_text())
    assert _t["domain"] == _p.parent.name, f"{_p}: domain field must match its folder"
    TOOLS[_t["name"]] = _t
DOMAIN_TOOLSETS = {d: sorted(n for n, t in TOOLS.items() if t["domain"] == d) for d in PROTOCOL["x_domains"]}
USER_CONTEXT_BASE = json.loads((HERE / "user_context_base.json").read_text())
WORLD_BASE = json.loads((HERE / "world_base.json").read_text())
LATENCY_PROFILES = {"instant": (0, 0), "fast": (50, 200), "normal": (200, 800), "slow": (1000, 3000),
                    "degraded": (500, 2000)}

_WORLD = copy.deepcopy(WORLD_BASE)
_CONTEXT = copy.deepcopy(USER_CONTEXT_BASE)


def merge(base, extra):
    """Dict merge for overrides: dicts merge, lists and scalars replace."""
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def set_world(scenario=None):
    """Reset the hidden state to the scenario's starting world (or the base)."""
    global _WORLD, _CONTEXT
    _WORLD = copy.deepcopy((scenario or {}).get("world") or WORLD_BASE)
    _WORLD.setdefault("state", {})
    _CONTEXT = copy.deepcopy((scenario or {}).get("user_context") or USER_CONTEXT_BASE)


def world():
    _WORLD.setdefault("state", {})
    return _WORLD


def _real():
    """Realism fixes found by running v2.2x (on for v2.2x and v2.3 worlds; off for v2.0-v2.2, so they replay as run).
    - a time that comes with a date ("2026-05-12 06:15") reads as the time, not as "05:00"
    - airport codes and city names give the same flight search ("AUS" = "Austin")
    - transfers, payments and bill payments show up in the transaction history
    - a product's details agree with what its search listed (price, rating, delivery)
    - new orders and flight bookings get IDs from canonical values, not from the model's wording
    - placed orders are real orders; "all the lights"; "American Express" is the Amex"""
    return bool(_WORLD.get("x_v22x") or _WORLD.get("x_v23"))


def _v24():
    """v2.4 worlds: a booking charges what the search listed (fare x passengers; nightly price x nights). Before,
    book_flight / book_hotel charged a hashed amount unrelated to the listing ($163 fare -> $422 charged)."""
    return bool(_WORLD.get("x_v24"))


def _nights(check_in, check_out):
    import datetime as _dt
    try:
        a, b = (_dt.datetime.strptime(_d(x).title() + " 2026", "%B %d %Y") for x in (check_in, check_out))
        return max(1, (b - a).days)
    except (ValueError, TypeError):
        return 1


def _v231():
    """v2.3.1 worlds: every write can be undone (undo tools), device setters report the previous value, a write
    that is undone or set back leaves no trace in state_view(), and faults match numbers and queries canonically."""
    return bool(_WORLD.get("x_v231"))


# Defaults of the home and car devices (v2.3.1): what a setter reports as the previous value when the scenario
# does not say, and what state_view() leaves out (a device set back to it is unchanged).
DEVICE_DEFAULTS = {"thermostat": 76.0, "car_climate": 64.0, "lights": "on", "locks": False}


def _amt(v):
    """v2.3.1: an amount as it goes into a generated ID (300 and 300.0 give the same transfer ID)."""
    if _v231():
        try:
            return float(v)
        except (TypeError, ValueError):
            return v
    return v


def _reg(rid, kind, **data):
    """v2.3.1: remember what a write created, so its undo tool can find it by the returned ID."""
    if _v231():
        world().setdefault("_undo", {})[str(rid).upper()] = {"kind": kind, **copy.deepcopy(data)}


def _undo_entry(rid, *kinds):
    e = world().get("_undo", {}).get(str(rid).upper().replace(" ", ""))
    return e if e and e["kind"] in kinds and not e.get("undone") else None


def _drop(lst, item):
    """Remove one occurrence of item from a state list (compared as JSON, as state_view does)."""
    key = json.dumps(item, sort_keys=True)
    for k, x in enumerate(lst):
        if json.dumps(x, sort_keys=True) == key:
            del lst[k]
            return True
    return False


def user_context():
    return _CONTEXT


def _st(key, default):
    return world()["state"].setdefault(key, default)


# ── canonical forms (used for hashing and for state_view) ──────
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"]


def _h(*parts, mod=1000):
    key = json.dumps([str(p).lower().strip() for p in parts])
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % mod


def _err(msg):
    return {"status": "error", "message": msg}


def _md(s):
    s = str(s).lower()
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return int(m.group(2)), int(m.group(3))
    m = re.search(r"([a-z]+)\.?\s+(\d{1,2})", s)
    if m:
        for i, name in enumerate(_MONTHS):
            if name.startswith(m.group(1)[:3]):
                return i + 1, int(m.group(2))
    if _real():  # "13 May", "the 13th of May"
        m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]{3,})", s)
        if m:
            for i, name in enumerate(_MONTHS):
                if name.startswith(m.group(2)[:3]):
                    return i + 1, int(m.group(1))
    return None


def _d(s):
    if s is None:
        return None
    md = _md(s)
    return f"{_MONTHS[md[0] - 1]} {md[1]}" if md else str(s).lower().strip()


def _t(s):
    if s is None:
        return None
    if _real():  # drop a leading date: "2026-05-12 06:15", "2026-05-12T06:15:00", "May 12, 6:15 AM", "tomorrow at 6"
        s = re.sub(r"^\s*\d{4}-\d{1,2}-\d{1,2}(?:[ t]|$)", "", str(s), flags=re.I)
        s = re.sub(r"^\s*(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day,?\s*)?(?:%s)\s+\d{1,2}(?:st|nd|rd|th)?,?\s*(?:\d{4},?\s*)?(?:at\s+)?"
                   % "|".join(_MONTHS), "", s, flags=re.I)
        s = re.sub(r"^\s*(?:today|tomorrow|tonight)\s*(?:at\s+)?", "", s, flags=re.I)
        s = re.sub(r"^(\d{1,2}:\d{2}):\d{2}", r"\1", s.strip())
    t = str(s).strip().lower().replace(".", "")
    if t in ("noon", "midday"):
        return "12:00"
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", t)
    if not m:
        return t
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mi:02d}"


def _words(s):
    return set(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


_PLACE_SYNONYMS = {"work": {"office", "the office", "my office", "workplace", "work"},
                   "home": {"home", "my place", "house", "my house", "the house", "my apartment"},
                   # landmarks the scenarios use, so that "Zilker" and "Zilker Park" give the same results
                   "zilker park": {"zilker", "zilker park", "zilker park austin"},
                   "domain": {"domain", "the domain", "domain mall", "the domain mall", "domain austin"},
                   "airport": {"airport", "the airport", "austin airport", "aus", "austin bergstrom",
                               "austin-bergstrom", "austin bergstrom airport",
                               "austin-bergstrom international airport", "austin bergstrom international airport"}}


def _place(s):
    if s is None:
        return None
    t = re.sub(r"\s+", " ", str(s).lower().strip().strip("."))
    t = re.sub(r"^(my|the) ", "", t)
    t = re.sub(r",? (austin|tx|texas)$", "", re.sub(r",? (tx|texas)$", "", t))
    for label, syn in _PLACE_SYNONYMS.items():
        if t in syn or t == label:
            return label
    street = t.split(",")[0]
    street = re.sub(r"\bst\b\.?", "street", street)
    street = re.sub(r"\bave\b\.?", "avenue", street)
    street = re.sub(r"\brd\b\.?", "road", street)
    for label, addr in user_context().get("saved_places", {}).items():
        if addr.lower().split(",")[0] == street:
            return label
    return re.sub(r"[^a-z0-9 ]", "", street).strip()


def _contact(name, by_relation=False):
    want = _words(name) - {"my", "the", "dr", "mr", "mrs", "ms"}
    if not want:
        return []
    return [c for c in world().get("contacts", [])
            if want <= _words(c["name"]) or (by_relation and want & _words(c["relation"]))]


def _card(s):
    w = _words(s)
    if _real() and {"american", "express"} <= w:  # v2.2x: the card's full brand name works too
        w |= {"amex"}
    for label in world().get("cards", {}):
        if w & _words(label) - {"ending"}:
            return label
    return None


def _acct(s):
    return str(s).strip().lower().replace(" account", "").replace(" ", "_")


def _enum_check(fn, args):
    for a in TOOLS[fn]["args"]:
        v = args.get(a["name"])
        if v is not None and a.get("x_enum") and str(v).strip().lower().replace(" ", "_") not in a["x_enum"]:
            return _err(f"{a['name']} must be one of {a['x_enum']}, got {v!r}")
    return None


def _hhmm(minutes):
    return f"{minutes // 60 % 24:02d}:{minutes % 60:02d}"


# ── travel ──────────────────────────────────────────────────────
AIRLINES = ["United", "Delta", "American", "Southwest", "JetBlue", "Alaska"]
CODES = {"United": "UA", "Delta": "DL", "American": "AA", "Southwest": "WN", "JetBlue": "B6", "Alaska": "AS"}


_IATA = {"aus": "austin", "den": "denver", "ord": "chicago", "mdw": "chicago", "bna": "nashville", "phx": "phoenix",
         "sfo": "san francisco", "lax": "los angeles", "jfk": "new york", "lga": "new york", "ewr": "new york",
         "nyc": "new york", "sea": "seattle", "bos": "boston", "atl": "atlanta", "dfw": "dallas", "dal": "dallas",
         "iah": "houston", "hou": "houston", "mia": "miami", "sjc": "san jose", "pdx": "portland", "msp": "minneapolis",
         "dca": "washington", "iad": "washington", "san": "san diego", "slc": "salt lake city", "las": "las vegas",
         "phl": "philadelphia", "clt": "charlotte", "msy": "new orleans"}


def _city(s):
    """Flight searches (v2.2x/v2.3): "AUS", "Austin-Bergstrom", "Austin, TX" and "Austin" are one place."""
    t = _place(s)
    if t == "airport":  # the user's home airport
        return "austin"
    t = re.sub(r"\b(international|intl|airport|bergstrom|o'?hare|midway|sky harbor|city)\b", " ", t)
    t = re.sub(r"[^a-z ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return _IATA.get(t, t)


def search_flights(origin, destination, date, cabin="economy", passengers=1, **kw):
    o, de, da, cb = _place(origin), _place(destination), _d(date), str(cabin).lower()
    if _real():
        o, de = _city(origin), _city(destination)
    base = {"economy": 160, "premium_economy": 300, "business": 620}.get(cb, 160)
    out = []
    for k in range(6):
        h = _h(o, de, da, cb, k)
        al = AIRLINES[(h + k) % len(AIRLINES)]
        dep = 6 * 60 + k * 150 + _h(o, de, da, k, mod=50)
        stops = 1 if _h(o, de, da, k, "s", mod=3) == 0 else 0
        dur = 140 + stops * 75 + _h(de, k, mod=30)
        out.append({"flight_id": f"FL{_h(o, de, da, cb, k, mod=9000) + 1000}", "airline": al,
                    "flight_number": f"{CODES[al]} {100 + h % 1900}", "depart_time": _hhmm(dep),
                    "arrive_time": _hhmm(dep + dur), "stops": stops,
                    "price": float(base + _h(o, de, da, cb, k, "p", mod=240) + k)})
    if _v24():
        world().setdefault("_fares", {}).update({f["flight_id"]: f["price"] for f in out})
    return {"status": "success", "flights": out}


def get_flight_status(flight_number, date, **kw):
    key = re.sub(r"\s+", " ", str(flight_number).upper().replace("-", " ")).strip()
    key = re.sub(r"^([A-Z]{2})(\d)", r"\1 \2", key)
    st = world().get("flight_status", {}).get(key)
    if st:
        return {"status": "success", "flight_number": key, **st,
                "estimated_departure": st.get("estimated_departure", st["scheduled_departure"])}
    h = _h(key, _d(date))
    return {"status": "success", "flight_number": key, "state": ["on_time", "delayed", "boarding"][h % 3],
            "gate": f"{'ABCDE'[h % 5]}{h % 30 + 1}", "scheduled_departure": f"{6 + h % 14:02d}:00",
            "estimated_departure": f"{6 + h % 14 + (h % 3 == 1):02d}:{'20' if h % 3 == 1 else '00'}"}


def _bookings():
    b = world().setdefault("bookings", {})
    return b


def list_bookings(**kw):
    out = [{"booking_ref": ref, **{k: v for k, v in b.items() if k != "passenger"}}
           for ref, b in _bookings().items() if not b.get("cancelled")]
    return {"status": "success", "bookings": out}


def book_flight(flight_id, passenger_name, seat_preference=None, payment_method=None, **kw):
    ref = f"B{_h(flight_id, passenger_name, mod=90000) + 10000}"
    if _real():  # "Alex" and "Alex Morgan" are the same passenger (the user)
        me = user_context().get("user", {}).get("name", "")
        who = me if _words(passenger_name) and _words(passenger_name) <= _words(me) else str(passenger_name)
        ref = f"B{_h(str(flight_id).upper(), who, mod=90000) + 10000}"
    _bookings()[ref] = {"flight_id": str(flight_id).upper(), "passenger": passenger_name, "seat": None,
                        "route": "", "date": "", "depart_time": "", "flight_number": ""}
    _reg(ref, "booking")
    charged = float(150 + _h(flight_id, mod=300))
    if _v24() and str(flight_id).upper() in world().get("_fares", {}):
        charged = float(world()["_fares"][str(flight_id).upper()])
    return {"status": "success", "booking_ref": ref, "flight_id": flight_id, "passenger": passenger_name,
            "amount_charged": charged}


def hold_flight(flight_id, passenger_name, **kw):
    _st("holds", []).append(str(flight_id).upper())
    hid = f"H{_h(flight_id, passenger_name, mod=9000) + 1000}"
    _reg(hid, "hold", entry=str(flight_id).upper())
    return {"status": "success", "hold_id": hid, "flight_id": flight_id, "expires_in_hours": 24}


def release_hold(hold_id, **kw):
    e = _undo_entry(hold_id, "hold")
    if e is None or not _drop(_st("holds", []), e["entry"]):
        return _err(f"No active hold {hold_id}")
    e["undone"] = True
    return {"status": "success", "hold_id": str(hold_id).upper(), "released": True}


def _booking(ref):
    r = str(ref).upper().replace(" ", "")
    b = _bookings().get(r)
    return r, b


def change_flight(booking_ref, new_flight_id, **kw):
    r, b = _booking(booking_ref)
    if b is None or b.get("cancelled"):
        return _err(f"No active booking {booking_ref}")
    b["flight_id"] = str(new_flight_id).upper()
    b["changed"] = True
    return {"status": "success", "booking_ref": r, "new_flight_id": new_flight_id,
            "change_fee": float(_h(r, new_flight_id, mod=120))}


def cancel_booking(booking_ref, refund_type="original_payment", **kw):
    r, b = _booking(booking_ref)
    if b is None or b.get("cancelled"):
        return _err(f"No active booking {booking_ref}")
    if _undo_entry(r, "booking"):  # v2.3.1: a booking made in this session is voided, as if never made
        _undo_entry(r, "booking")["undone"] = True
        del _bookings()[r]
        return {"status": "success", "booking_ref": r, "cancelled": True, "refund_type": "original_payment",
                "refund_amount": float(150 + _h(b["flight_id"], mod=300))}
    b["cancelled"] = True
    b["refund_type"] = refund_type
    return {"status": "success", "booking_ref": r, "cancelled": True, "refund_type": refund_type,
            "refund_amount": float(120 + _h(r, mod=250))}


def reinstate_booking(booking_ref, **kw):
    r, b = _booking(booking_ref)
    if b is None or not b.get("cancelled"):
        return _err(f"No cancelled booking {booking_ref}")
    b["cancelled"] = False
    b.pop("refund_type", None)
    return {"status": "success", "booking_ref": r, "reinstated": True}


def select_seat(booking_ref, seat, **kw):
    r, b = _booking(booking_ref)
    if b is None or b.get("cancelled"):
        return _err(f"No active booking {booking_ref}")
    b["seat"] = str(seat).upper().replace(" ", "")
    return {"status": "success", "booking_ref": r, "seat": b["seat"]}


HOTELS = ["Riverside Inn", "Hotel Marlow", "The Linden", "Harbor Suites", "Parkview Hotel", "Hotel Juniper",
          "The Alder", "Copper Lane Hotel"]


def search_hotels(city, check_in, check_out, guests=1, max_price_per_night=None, **kw):
    c, ci, co = _place(city), _d(check_in), _d(check_out)
    out = []
    names = sorted(HOTELS, key=lambda n: _h(c, n))[:6]
    for k in range(6):
        price = float(95 + _h(c, ci, co, k, "p", mod=230) + k)
        if max_price_per_night is not None and price > float(max_price_per_night):
            continue  # filters drop results; they never change the ones that stay
        out.append({"hotel_id": f"HT{_h(c, ci, co, k, mod=9000) + 1000}", "name": f"{names[k]} {str(city).title()}",
                    "price_per_night": price, "rating": round(3.4 + _h(c, k, "r", mod=16) / 10, 1),
                    "distance_miles": round(0.3 + k * 0.7 + _h(c, k, "d", mod=5) / 10, 1),
                    "free_cancellation": bool(_h(c, ci, k, "f", mod=2))})
    if _v24():
        world().setdefault("_rates", {}).update({x["hotel_id"]: x["price_per_night"] for x in out})
    return {"status": "success", "hotels": out}


def book_hotel(hotel_id, check_in, check_out, guests=1, room_type="standard", **kw):
    entry = [str(hotel_id).upper(), _d(check_in), _d(check_out), room_type]
    _st("hotel_reservations", []).append(entry)
    rid = f"R{_h(hotel_id, _d(check_in), _d(check_out), room_type, mod=90000) + 10000}"
    _reg(rid, "hotel", entry=entry)
    total = float(200 + _h(hotel_id, _d(check_in), mod=600))
    if _v24() and str(hotel_id).upper() in world().get("_rates", {}):
        total = round(world()["_rates"][str(hotel_id).upper()] * _nights(check_in, check_out), 2)
    return {"status": "success", "reservation_id": rid,
            "hotel_id": hotel_id, "total_price": total}


def cancel_hotel_reservation(reservation_id, **kw):
    e = _undo_entry(reservation_id, "hotel")
    if e is None or not _drop(_st("hotel_reservations", []), e["entry"]):
        return _err(f"No active reservation {reservation_id}")
    e["undone"] = True
    return {"status": "success", "reservation_id": str(reservation_id).upper(), "cancelled": True,
            "refund": "full"}


def update_travel_document(doc_type, number, expiry_date=None, **kw):
    _st("travel_docs", {})[str(doc_type)] = re.sub(r"[\s-]", "", str(number)).upper()
    return {"status": "success", "doc_type": doc_type, "masked_number": "****" + str(number)[-4:]}


# ── ecommerce ───────────────────────────────────────────────────
BRANDS = ["Anker", "Sony", "Nike", "Logitech", "Patagonia", "Bose", "Adidas", "JBL", "Brooks", "Hoka"]


CATEGORY_BRANDS = {"charger": ["Anker", "Ugreen", "Belkin", "Satechi", "Baseus"],
                   "cable": ["Anker", "Ugreen", "Belkin", "Satechi", "Baseus"],
                   "speaker": ["JBL", "Sony", "Bose", "Anker", "Marshall"],
                   "projector": ["Epson", "BenQ", "Anker", "Xgimi", "ViewSonic"],
                   "headphone": ["Sony", "Bose", "Anker", "Sennheiser", "JBL"],
                   "shoe": ["Nike", "Adidas", "Brooks", "Hoka", "Asics"],
                   "arm": ["Fully", "Uplift", "Ergotron", "Amazon Basics", "VIVO"],
                   "desk": ["Fully", "Uplift", "Flexispot", "VIVO", "Branch"]}
PRICE_SCALE = {"desk": 5, "projector": 2, "tv": 4}  # keep big items in a believable price range
PRODUCT_BRANDS = BRANDS + ["Fully", "Uplift", "Epson", "BenQ", "Hydro Flask", "Ugreen"]
_GENERIC = {"a", "an", "the", "some", "cheap", "cheapest", "good", "best", "new", "nice", "decent", "one", "ones",
            "for", "me", "my", "under", "with", "fast", "wall", "affordable"}


def _stem(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _product_key(query, brand):
    """Canonical search key: content words of query + brand, singular, without filler adjectives, so that
    'USB-C charger', 'usb c chargers' and query='charger', brand=... variants give the same catalogue."""
    if _v231():  # "sound bar" = "soundbar", "key board" = "keyboard"
        query = re.sub(r"\b([a-z]+)[\s-]+(bar|board|ball)s?\b", r"\1\2", str(query).lower())
    w = {_stem(x) for x in _words(str(query).replace("-", " ")) | _words(brand or "")} - _GENERIC
    w = {"usbc" if x == "usb" else x for x in w} - {"c"} if "usb" in w else w
    return " ".join(sorted(w))


def search_products(query, max_price=None, brand=None, sort_by="relevance", **kw):
    q = _product_key(query, brand)
    named = brand or next((b for b in PRODUCT_BRANDS if b.lower() in str(query).lower()), None)
    label = " ".join(x for x in str(query).strip().split() if not named or x.lower() != named.lower()) or str(query)
    out = []
    for k in range(6):
        h = _h(q, k)
        scale = next((v for kw_, v in PRICE_SCALE.items() if kw_ in q.split()), 1)
        price = float((18 + _h(q, k, "p", mod=190)) * scale) + 0.99
        if max_price is not None and price > float(max_price):
            continue
        pool = next((v for kw_, v in CATEGORY_BRANDS.items() if kw_ in q.split()), BRANDS)
        b = named.title() if named and " " not in named else (named or pool[(h + k) % len(pool)])
        out.append({"product_id": f"P-{_h(q, k, mod=90000) + 10000}", "name": f"{b} {label}",
                    "brand": b, "price": price, "rating": round(3.3 + _h(q, k, "r", mod=17) / 10, 1),
                    "delivery_days": 1 + _h(q, k, "d", mod=7), "in_stock": _h(q, k, "s", mod=6) != 0})
    if sort_by == "price_low_to_high":
        out.sort(key=lambda p: p["price"])
    elif sort_by == "rating":
        out.sort(key=lambda p: -p["rating"])
    if _real():  # remember what was listed, so details and checkout agree with the search
        cat = world().setdefault("_catalog", {})
        for item in out:
            cat.setdefault(item["product_id"], dict(item))
    return {"status": "success", "products": out}


def get_product_details(product_id, **kw):
    pid = str(product_id).upper()
    known = world().get("products", {}).get(pid)
    if known:
        return {"status": "success", "product_id": pid, **known}
    h = _h(pid)
    listed = world().get("_catalog", {}).get(pid) if _real() else None
    if listed:
        return {"status": "success", "product_id": pid, "name": listed["name"], "brand": listed["brand"],
                "price": listed["price"], "sizes": ["S", "M", "L", "XL"] if h % 2 else [],
                "colors": ["black", "navy", "gray"], "rating": listed["rating"],
                "delivery_days": listed["delivery_days"], "in_stock": listed["in_stock"]}
    return {"status": "success", "product_id": pid, "name": f"Item {pid}", "price": float(20 + h % 300) + 0.99,
            "sizes": ["S", "M", "L", "XL"] if h % 2 else [], "colors": ["black", "navy", "gray"],
            "rating": round(3.5 + (h % 15) / 10, 1), "delivery_days": 2 + h % 5}


def list_recently_viewed(**kw):
    return {"status": "success", "products": world().get("recently_viewed", [])}


def add_to_cart(product_id, quantity=1, size=None, color=None, **kw):
    pid = str(product_id).upper()
    cart = world().setdefault("cart", [])
    line = {"product_id": pid, "quantity": int(quantity),
            "size": str(size).lower() if size is not None else None,
            "color": str(color).lower() if color is not None else None}
    same = next((c for c in cart if _v231() and all(c[k] == line[k] for k in ("product_id", "size", "color"))), None)
    if same:  # v2.3.1: the same item again raises the quantity (and remove_from_cart can take it back)
        same["quantity"] += int(quantity)
    else:
        cart.append(line)
    return {"status": "success", "product_id": pid, "quantity": int(quantity), "cart_items": len(cart)}


def remove_from_cart(product_id, quantity=None, **kw):
    pid = str(product_id).upper()
    cart = world().setdefault("cart", [])
    lines = [c for c in cart if c["product_id"] == pid]
    if not lines:
        return _err(f"{product_id} is not in the cart")
    if quantity is None or int(quantity) >= sum(c["quantity"] for c in lines):
        world()["cart"] = [c for c in cart if c["product_id"] != pid]
    else:
        left = int(quantity)
        for c in reversed(lines):
            take = min(left, c["quantity"])
            c["quantity"] -= take
            left -= take
        world()["cart"] = [c for c in cart if c["quantity"] > 0]
    return {"status": "success", "product_id": pid, "removed": True, "cart_items": len(world()["cart"])}


def add_to_wishlist(product_id, **kw):
    _st("wishlist", []).append(str(product_id).upper())
    return {"status": "success", "product_id": product_id, "wishlist_count": 3 + _h(product_id, mod=9)}


def remove_from_wishlist(product_id, **kw):
    if not _drop(_st("wishlist", []), str(product_id).upper()):
        return _err(f"{product_id} is not on the wishlist")
    return {"status": "success", "product_id": str(product_id).upper(), "removed": True}


def set_price_alert(product_id, target_price, **kw):
    _st("price_alerts", {})[str(product_id).upper()] = float(target_price)
    return {"status": "success", "alert_id": f"AL{_h(product_id, _amt(target_price), mod=9000) + 1000}",
            "product_id": product_id, "target_price": float(target_price)}


def delete_price_alert(product_id, **kw):
    alerts = _st("price_alerts", {})
    if alerts.pop(str(product_id).upper(), None) is None:
        return _err(f"No price alert on {product_id}")
    return {"status": "success", "product_id": str(product_id).upper(), "deleted": True}


def place_order(payment_method, shipping_address, delivery_speed="standard", **kw):
    cart = world().setdefault("cart", [])
    if not cart:
        return _err("The cart is empty")
    if _card(payment_method) is None:
        return _err(f"Unknown payment method {payment_method!r}")
    oid = f"ORD-{_h(payment_method, shipping_address, delivery_speed, len(cart), mod=90000) + 10000}"
    if _real():  # the same order gets the same number however the card and address are worded
        oid = f"ORD-{_h(_card(payment_method), _place(shipping_address), str(delivery_speed).lower(), sorted(c['product_id'] for c in cart), mod=90000) + 10000}"
    _st("placed_orders", []).append({"card": _card(payment_method), "ship_to": _place(shipping_address),
                                     "speed": delivery_speed, "items": sorted(c["product_id"] for c in cart)})
    if _real():  # v2.2x/v2.3: the new order is a real order (it can be listed and cancelled) and costs
        prices = {**world().get("_catalog", {}), **world().get("products", {})}  # what its items cost
        total = round(sum(prices.get(c["product_id"], {}).get("price", 0) * c["quantity"] for c in cart), 2)
        items = [{"product_id": c["product_id"], "name": prices.get(c["product_id"], {}).get("name", c["product_id"]),
                  "quantity": c["quantity"], "size": c["size"]} for c in cart]
        world()["orders"][oid] = {"placed": "May 11", "status": "processing", "shipping_status": "Not shipped yet",
                                  "total": total, "items": items, "ship_to": _place(shipping_address)}
        _reg(oid, "order", cart=cart, placed=world()["state"]["placed_orders"][-1])
        world()["cart"] = []
        eta = {"next_day": "May 12", "express": "May 13"}.get(delivery_speed, "May 15")
        if _v24() and eta == "May 15":  # v2.4.2: standard shipping takes as long as the listing said ("1 day"),
            days = [prices.get(c["product_id"], {}).get("delivery_days") for c in cart]  # not always 4 days
            if days and all(isinstance(d, int) for d in days):
                eta = f"May {11 + max(days)}"
        return {"status": "success", "order_id": oid, "total_charged": total, "items": items,
                "ship_to": shipping_address, "estimated_delivery": eta}
    world()["cart"] = []
    return {"status": "success", "order_id": oid, "total_charged": float(50 + _h(payment_method, mod=400)),
            "estimated_delivery": {"next_day": "May 12", "express": "May 13"}.get(delivery_speed, "May 15")}


def _order(order_id):
    oid = str(order_id).upper().replace(" ", "")
    if not oid.startswith("ORD-") and oid.startswith("ORD"):
        oid = "ORD-" + oid[3:]
    return oid, world().get("orders", {}).get(oid)


def list_orders(status=None, **kw):
    out = [{"order_id": oid, "placed": o["placed"], "status": o["status"], "items": o["items"]}
           for oid, o in world().get("orders", {}).items() if status is None or o["status"] == status]
    return {"status": "success", "orders": out}


def track_order(order_id, **kw):
    oid, o = _order(order_id)
    if o is None:
        return _err(f"No order {order_id}")
    return {"status": "success", "order_id": oid, "shipping_status": o["shipping_status"]}


def cancel_order(order_id, **kw):
    oid, o = _order(order_id)
    if o is None:
        return _err(f"No order {order_id}")
    if o["status"] != "processing":
        return _err(f"Order {oid} has already shipped; use return_item instead")
    e = _undo_entry(oid, "order")
    if e:  # v2.3.1: an order placed in this session is voided and its items go back to the cart
        e["undone"] = True
        del world()["orders"][oid]
        _drop(_st("placed_orders", []), e["placed"])
        world().setdefault("cart", []).extend(copy.deepcopy(e["cart"]))
        return {"status": "success", "order_id": oid, "cancelled": True, "refund_amount": o["total"],
                "note": "The items are back in your cart."}
    if _v231():
        _reg(oid, "cancelled_order", was=[o["status"], o["shipping_status"]])
    o["status"] = "cancelled"
    o["shipping_status"] = "Cancelled"
    return {"status": "success", "order_id": oid, "cancelled": True, "refund_amount": o["total"]}


def reinstate_order(order_id, **kw):
    oid, o = _order(order_id)
    e = _undo_entry(oid, "cancelled_order")
    if o is None or e is None or o["status"] != "cancelled":
        return _err(f"Order {order_id} was not cancelled in this session")
    e["undone"] = True
    o["status"], o["shipping_status"] = e["was"]
    return {"status": "success", "order_id": oid, "reinstated": True}


def return_item(order_id, product_id, reason, refund_method="original_payment", **kw):
    oid, o = _order(order_id)
    if o is None:
        return _err(f"No order {order_id}")
    if o["status"] != "delivered":
        return _err(f"Order {oid} has not been delivered; cancel it instead")
    entry = [str(product_id).upper(), refund_method]
    o.setdefault("returned", []).append(entry)
    rid = f"RT{_h(oid, product_id, mod=9000) + 1000}"
    _reg(rid, "return", order=oid, entry=entry)
    return {"status": "success", "return_id": rid, "refund_amount": o["total"]}


def cancel_return(return_id, **kw):
    e = _undo_entry(return_id, "return")
    o = world().get("orders", {}).get(e["order"]) if e else None
    if o is None or not _drop(o.get("returned", []), e["entry"]):
        return _err(f"No open return {return_id}")
    if not o["returned"]:
        del o["returned"]
    e["undone"] = True
    return {"status": "success", "return_id": str(return_id).upper(), "cancelled": True}


def exchange_item(order_id, product_id, new_size=None, new_color=None, **kw):
    oid, o = _order(order_id)
    if o is None:
        return _err(f"No order {order_id}")
    if o["status"] != "delivered":
        return _err(f"Order {oid} has not been delivered")
    if new_size is None and new_color is None:
        return _err("Give new_size or new_color")
    if _v231() and new_color:  # the color it already has is no change ("swap it for a small, same navy")
        name = " ".join(i.get("name", "") for i in o["items"] if i["product_id"] == str(product_id).upper()).lower()
        if str(new_color).lower() in _words(name):
            new_color = None
            if new_size is None:
                return _err("That is the color it already has; give new_size or another new_color")
    entry = [str(product_id).upper(), str(new_size).lower() if new_size else None,
             str(new_color).lower() if new_color else None]
    o.setdefault("exchanged", []).append(entry)
    xid = f"EX{_h(oid, product_id, new_size, new_color, mod=9000) + 1000}"
    if _v24():  # v2.4.2: the id does not depend on how the size was spelled ("small" = "S")
        size = str(new_size).lower().strip() if new_size else None
        size = {"small": "s", "sm": "s", "medium": "m", "med": "m", "large": "l", "lg": "l", "extra large": "xl",
                "x-large": "xl", "x large": "xl", "extra small": "xs", "x-small": "xs"}.get(size, size)
        xid = f"EX{_h(oid, str(product_id).upper(), size, new_color, mod=9000) + 1000}"
    _reg(xid, "exchange", order=oid, entry=entry)
    return {"status": "success", "exchange_id": xid}


def cancel_exchange(exchange_id, **kw):
    e = _undo_entry(exchange_id, "exchange")
    o = world().get("orders", {}).get(e["order"]) if e else None
    if o is None or not _drop(o.get("exchanged", []), e["entry"]):
        return _err(f"No open exchange {exchange_id}")
    if not o["exchanged"]:
        del o["exchanged"]
    e["undone"] = True
    return {"status": "success", "exchange_id": str(exchange_id).upper(), "cancelled": True}


# ── housing ─────────────────────────────────────────────────────
STREETS = ["Oak", "Pine", "Lake", "Cedar", "Maple", "Willow", "Harbor", "Mill", "Juniper", "Elm Grove"]
HOODS = {"austin": ["Mueller", "Hyde Park", "East Austin", "Zilker", "Travis Heights"],
         "denver": ["Highlands", "Capitol Hill"], "seattle": ["Ballard", "Fremont"]}


def search_apartments(city, bedrooms, max_rent, pets_allowed=None, neighborhood=None, move_in_date=None, **kw):
    c = _place(city)
    hoods = HOODS.get(c, ["Downtown", "Riverside"])
    # canonical inputs: 2 / "2" / 2.0 bedrooms and 2200 / 2200.0 rent give the same listings
    b_, m_ = int(float(bedrooms)), int(round(float(max_rent)))
    p_ = None if pets_allowed is None else bool(pets_allowed)
    n_ = str(neighborhood).lower().strip() if neighborhood else None
    out = []
    for k in range(6):
        aid = f"APT-{_h(c, b_, m_, p_, n_, k, mod=9000) + 1000}"
        hood = neighborhood or hoods[_h(aid, mod=len(hoods))]
        out.append({"apartment_id": aid,
                    "address": f"{100 + _h(aid, mod=800)} {STREETS[_h(aid, 's', mod=len(STREETS))]} Street, {str(city).title()}",
                    "neighborhood": str(hood).title() if neighborhood else hood,
                    "rent": float(max_rent) - 25 - _h(aid, "r", mod=420) - k, "bedrooms": int(bedrooms),
                    "pets_allowed": True if pets_allowed else bool(_h(aid, "p", mod=2)),
                    "laundry": ["in_unit", "shared", "none"][_h(aid, "l", mod=3)],
                    "available_from": f"June {1 + _h(aid, 'a', mod=20)}"})
    return {"status": "success", "apartments": out}


def get_apartment_details(apartment_id, **kw):
    aid = str(apartment_id).upper()
    known = world().get("listings", {}).get(aid)
    if known:
        return {"status": "success", "apartment_id": aid, **known}
    h = _h(aid)
    rent = float(1200 + h % 1300)
    return {"status": "success", "apartment_id": aid,
            "address": f"{100 + _h(aid, mod=800)} {STREETS[_h(aid, 's', mod=len(STREETS))]} Street",
            "rent": rent, "deposit": rent, "pets_allowed": bool(h % 2), "available_from": f"June {1 + h % 20}"}


def list_saved_listings(**kw):
    return {"status": "success", "listings": world().get("saved_listings", [])}


def update_search_filter(filter_name, value, **kw):
    _st("filters", {})[filter_name] = re.sub(r"[^a-z0-9.]", "", str(value).lower())
    return {"status": "success", "filter_name": filter_name, "new_value": value}


def clear_search_filter(filter_name, **kw):
    if _st("filters", {}).pop(filter_name, None) is None:
        return _err(f"No {filter_name} filter is set")
    return {"status": "success", "filter_name": filter_name, "cleared": True}


def save_listing(apartment_id, **kw):
    _st("saved", []).append(str(apartment_id).upper())
    return {"status": "success", "apartment_id": apartment_id, "saved_count": 2 + _h(apartment_id, mod=6)}


def unsave_listing(apartment_id, **kw):
    if not _drop(_st("saved", []), str(apartment_id).upper()):
        return _err(f"{apartment_id} was not saved in this session")
    return {"status": "success", "apartment_id": str(apartment_id).upper(), "unsaved": True}


def schedule_viewing(apartment_id, date, time, viewing_type="in_person", **kw):
    entry = [str(apartment_id).upper(), _d(date), _t(time), viewing_type]
    _st("viewings", []).append(entry)
    vid = f"VW{_h(apartment_id, _d(date), _t(time), mod=9000) + 1000}"
    _reg(vid, "viewing", entry=entry)
    return {"status": "success", "viewing_id": vid,
            "apartment_id": apartment_id, "date": date, "time": time, "viewing_type": viewing_type}


def cancel_viewing(viewing_id, **kw):
    e = _undo_entry(viewing_id, "viewing")
    if e is None or not _drop(_st("viewings", []), e["entry"]):
        return _err(f"No booked viewing {viewing_id}")
    e["undone"] = True
    return {"status": "success", "viewing_id": str(viewing_id).upper(), "cancelled": True}


def contact_landlord(apartment_id, message, **kw):
    _st("landlord_messages", []).append(str(apartment_id).upper())
    mid = f"LM{_h(apartment_id, message, mod=9000) + 1000}"
    _reg(mid, "message", key="landlord_messages", entry=str(apartment_id).upper())
    return {"status": "success", "message_id": mid}


def submit_rental_application(apartment_id, move_in_date, lease_months, occupants=1, **kw):
    entry = [str(apartment_id).upper(), _d(move_in_date), int(lease_months), int(occupants)]
    _st("applications", []).append(entry)
    aid = f"APP{_h(apartment_id, _d(move_in_date), mod=9000) + 1000}"
    _reg(aid, "application", entry=entry)
    return {"status": "success", "application_id": aid, "fee_charged": 45.0}


def withdraw_application(application_id, **kw):
    e = _undo_entry(application_id, "application")
    if e is None or not _drop(_st("applications", []), e["entry"]):
        return _err(f"No open application {application_id}")
    e["undone"] = True
    return {"status": "success", "application_id": str(application_id).upper(), "withdrawn": True,
            "fee_refunded": 45.0}


def request_maintenance(issue, urgency="normal", entry_permitted=False, **kw):
    entry = [urgency, bool(entry_permitted)]
    _st("maintenance", []).append(entry)
    tid = f"MT{_h(issue, urgency, mod=9000) + 1000}"
    _reg(tid, "maintenance", entry=entry)
    return {"status": "success", "ticket_id": tid, "urgency": urgency}


def cancel_maintenance_request(ticket_id, **kw):
    e = _undo_entry(ticket_id, "maintenance")
    if e is None or not _drop(_st("maintenance", []), e["entry"]):
        return _err(f"No open request {ticket_id}")
    e["undone"] = True
    return {"status": "success", "ticket_id": str(ticket_id).upper(), "cancelled": True}


# ── finance ─────────────────────────────────────────────────────
def _bal():
    return world().setdefault("balances", {})


def get_account_balance(account, **kw):
    acc = _acct(account)
    if acc not in _bal():
        return _err(f"Unknown account {account}")
    return {"status": "success", "account": acc, "balance": round(float(_bal()[acc]), 2)}


def get_transactions(account, merchant=None, start_date=None, end_date=None, **kw):
    acc = _acct(account)
    txs = world().get("transactions", {}).get(acc)
    if txs is None:
        return _err(f"Unknown account {account}")
    if merchant:
        want = _words(merchant)
        txs = [t for t in txs if want & _words(t["merchant"])]
    lo, hi = _md(start_date) if start_date else None, _md(end_date) if end_date else None
    txs = [t for t in txs if (lo is None or _md(t["date"]) >= lo) and (hi is None or _md(t["date"]) <= hi)]
    return {"status": "success", "transactions": txs}


def _debit(acc, amount):
    acc = _acct(acc)
    if acc not in _bal():
        return f"Unknown account {acc}"
    if acc != "credit_card" and float(amount) > _bal()[acc] + 1e-9:
        return f"Insufficient funds in {acc}"
    _bal()[acc] = round(_bal()[acc] - float(amount), 2)
    return None


def _log_tx(acc, merchant, amount):
    """v2.2x/v2.3: money that leaves or enters an account shows up in its history (a timeout can be checked)."""
    if not _real():
        return
    acc = _acct(acc)
    txs = world().setdefault("transactions", {}).setdefault(acc, [])
    tid = f"TX-{9000 + len(world().setdefault('_tx_seq', [])) + 100}"
    world()["_tx_seq"].append(tid)
    txs.append({"transaction_id": tid, "date": "May 11", "merchant": merchant, "amount": round(float(amount), 2)})
    return [acc, tid]


def _unlog(txs):
    for x in txs or []:
        if not x:
            continue
        acc, tid = x
        lst = world().get("transactions", {}).get(acc, [])
        lst[:] = [t for t in lst if t["transaction_id"] != tid]


def transfer_money(from_account, to_account, amount, memo=None, **kw):
    f, t = _acct(from_account), _acct(to_account)
    if f == t:
        return _err("from_account and to_account must differ")
    if t not in _bal():
        return _err(f"Unknown account {to_account}")
    bad = _debit(f, amount)
    if bad:
        return _err(bad)
    _bal()[t] = round(_bal()[t] + float(amount), 2)
    txs = [_log_tx(f, f"Transfer to {t}", amount), _log_tx(t, f"Transfer from {f}", -float(amount))]
    trid = f"TR{_h(f, t, _amt(amount), mod=9000) + 1000}"
    _reg(trid, "transfer", src=f, dst=t, amount=float(amount), txs=txs)
    return {"status": "success", "transfer_id": trid, "amount": float(amount),
            "new_balances": {f: _bal()[f], t: _bal()[t]}}


def cancel_transfer(transfer_id, **kw):
    e = _undo_entry(transfer_id, "transfer")
    if e is None:
        return _err(f"No transfer {transfer_id} made in this session")
    if _bal().get(e["dst"], 0) + 1e-9 < e["amount"] and e["dst"] != "credit_card":
        return _err("The money has already been spent from the receiving account")
    e["undone"] = True
    _bal()[e["dst"]] = round(_bal()[e["dst"]] - e["amount"], 2)
    _bal()[e["src"]] = round(_bal()[e["src"]] + e["amount"], 2)
    _unlog(e["txs"])
    return {"status": "success", "transfer_id": str(transfer_id).upper(), "reversed": True,
            "new_balances": {e["src"]: _bal()[e["src"]], e["dst"]: _bal()[e["dst"]]}}


def send_payment(recipient, amount, note=None, source_account="checking", **kw):
    who = _contact(recipient)
    if len(who) != 1:
        return _err(f"No single contact matches {recipient!r}; look the person up first")
    bad = _debit(source_account, amount)
    if bad:
        return _err(bad)
    entry = [who[0]["name"], round(float(amount), 2)]
    _st("payments", []).append(entry)
    tx = _log_tx(source_account, f"Payment to {who[0]['name']}", amount)
    pid = f"SP{_h(who[0]['name'] if _real() else recipient, _amt(amount), mod=9000) + 1000}"
    _reg(pid, "payment", key="payments", entry=entry, account=_acct(source_account), amount=float(amount), txs=[tx])
    return {"status": "success", "payment_id": pid, "recipient": who[0]["name"], "amount": float(amount)}


def pay_bill(biller, amount, source_account="checking", pay_date=None, **kw):
    when = _d(pay_date) if pay_date else "may 11"
    if when == "may 11":
        bad = _debit(source_account, amount)
        if bad:
            return _err(bad)
        tx = _log_tx(source_account, str(biller), amount)
    entry = [round(float(amount), 2), _acct(source_account), when]
    _st("bills", []).append(entry)
    pid = f"PB{_h(biller, _amt(amount), source_account, mod=9000) + 1000}"
    _reg(pid, "payment", key="bills", entry=entry, account=_acct(source_account),
         amount=float(amount) if when == "may 11" else 0.0, txs=[tx] if when == "may 11" else [])
    return {"status": "success", "payment_id": pid, "biller": biller, "amount": float(amount), "scheduled_for": when}


def cancel_payment(payment_id, **kw):
    """Cancels a payment (send_payment or pay_bill) made in this session; the money goes back."""
    e = _undo_entry(payment_id, "payment")
    if e is None or not _drop(_st(e["key"], []), e["entry"]):
        return _err(f"No payment {payment_id} that can still be cancelled")
    e["undone"] = True
    if e["amount"]:
        _bal()[e["account"]] = round(_bal()[e["account"]] + e["amount"], 2)
    _unlog(e["txs"])
    return {"status": "success", "payment_id": str(payment_id).upper(), "cancelled": True,
            "refunded": e["amount"], "to_account": e["account"]}


def set_autopay(biller, source_account, amount_option="statement_balance", fixed_amount=None, **kw):
    if amount_option == "fixed_amount" and fixed_amount is None:
        return _err("fixed_amount is required when amount_option is fixed_amount")
    if _v231() and amount_option != "fixed_amount":
        fixed_amount = None  # only the fixed_amount option uses it ("fixed_amount": 0 with statement_balance)
    entry = [_acct(source_account), amount_option, float(fixed_amount) if fixed_amount is not None else None]
    if _v231():  # setting autopay for a biller again updates it
        mine = world().setdefault("_autopay_by_biller", {}).setdefault(_words_key(biller), [])
        for x in mine:
            _drop(_st("autopay", []), x)
        mine[:] = [entry]
    _st("autopay", []).append(entry)
    return {"status": "success", "autopay_id": f"AP{_h(biller, source_account, mod=9000) + 1000}", "biller": biller}


def _words_key(s):
    return " ".join(sorted(_words(s)))


def cancel_autopay(biller, **kw):
    entries = world().get("_autopay_by_biller", {}).get(_words_key(biller), [])
    if not entries:
        return _err(f"No autopay set up for {biller} in this session")
    for x in entries:
        _drop(_st("autopay", []), x)
    entries.clear()
    return {"status": "success", "biller": biller, "autopay": "off"}


def dispute_transaction(transaction_id, reason, **kw):
    tid = str(transaction_id).upper()
    known = {t["transaction_id"] for ts in world().get("transactions", {}).values() for t in ts}
    if tid not in known:
        return _err(f"No transaction {transaction_id}")
    _st("disputes", []).append(tid)
    did = f"DP{_h(tid, mod=9000) + 1000}"
    _reg(did, "dispute", entry=tid)
    return {"status": "success", "dispute_id": did, "transaction_id": tid}


def withdraw_dispute(dispute_id, **kw):
    e = _undo_entry(dispute_id, "dispute")
    if e is None or not _drop(_st("disputes", []), e["entry"]):
        return _err(f"No open dispute {dispute_id}")
    e["undone"] = True
    return {"status": "success", "dispute_id": str(dispute_id).upper(), "withdrawn": True}


def freeze_card(card, **kw):
    c = _card(card)
    if c is None:
        return _err(f"Unknown card {card!r}")
    world()["cards"][c] = "frozen"
    return {"status": "success", "card": c, "frozen": True}


def unfreeze_card(card, **kw):
    c = _card(card)
    if c is None:
        return _err(f"Unknown card {card!r}")
    if world()["cards"].get(c) != "frozen":
        return _err(f"The {c} is not frozen")
    world()["cards"][c] = "active"
    return {"status": "success", "card": c, "frozen": False}


def report_card_lost(card, ship_to="home", **kw):
    c = _card(card)
    if c is None:
        return _err(f"Unknown card {card!r}")
    if _v231():
        world().setdefault("_reported", {})[c] = world()["cards"].get(c)
    world()["cards"][c] = "lost"
    return {"status": "success", "card": c, "replacement_eta_days": 5}


def reactivate_card(card, **kw):
    """Takes back a lost-card report made in this session (the card was found); the replacement is cancelled."""
    c = _card(card)
    was = world().get("_reported", {}).pop(c, None) if c else None
    if was is None:
        return _err(f"No lost-card report for {card!r} in this session")
    world()["cards"][c] = was
    return {"status": "success", "card": c, "status_now": was, "replacement": "cancelled"}


RATES = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "JPY": 0.0066, "CAD": 0.73, "MXN": 0.058}


def get_exchange_rate(amount, from_currency, to_currency, **kw):
    names = {"dollar": "USD", "euro": "EUR", "pound": "GBP", "sterling": "GBP", "yen": "JPY", "peso": "MXN",
             "canadian": "CAD"}

    def code(c):
        s = str(c).strip().lower()
        return next((v for k, v in names.items() if k in s), s.upper()[:3])

    f, t = code(from_currency), code(to_currency)
    if f not in RATES or t not in RATES:
        return _err("Unsupported currency")
    rate = round(RATES[f] / RATES[t], 4)
    return {"status": "success", "converted_amount": round(float(amount) * rate, 2), "rate": rate}


# ── comms & calendar ────────────────────────────────────────────
def search_contacts(query, **kw):
    return {"status": "success", "contacts": _contact(query, by_relation=True)}


def send_message(recipient, text, channel="sms", **kw):
    who = _contact(recipient)
    if len(who) != 1:
        return _err(f"No single contact matches {recipient!r}; look the person up first")
    _st("messages", []).append(who[0]["name"])
    mid = f"MSG{_h(who[0]['name'] if _real() else recipient, text, mod=9000) + 1000}"
    _reg(mid, "message", key="messages", entry=who[0]["name"])
    return {"status": "success", "message_id": mid, "recipient": who[0]["name"]}


def unsend_message(message_id, **kw):
    """Recalls a message (send_message or contact_landlord) sent in this session; the recipient will not see it."""
    e = _undo_entry(message_id, "message")
    if e is None or not _drop(_st(e["key"], []), e["entry"]):
        return _err(f"No message {message_id} that can still be recalled")
    e["undone"] = True
    return {"status": "success", "message_id": str(message_id).upper(), "recalled": True}


def make_call(recipient, number_type="mobile", **kw):
    who = _contact(recipient)
    if len(who) != 1:
        return _err(f"No single contact matches {recipient!r}; look the person up first")
    _st("calls", []).append(who[0]["name"])
    cid = f"CL{_h(who[0]['name'] if _real() else recipient, mod=9000) + 1000}"
    _reg(cid, "call", entry=who[0]["name"])
    return {"status": "success", "call_id": cid, "recipient": who[0]["name"]}


def end_call(call_id, **kw):
    """Hangs up a call placed in this session before it connects."""
    e = _undo_entry(call_id, "call")
    if e is None or not _drop(_st("calls", []), e["entry"]):
        return _err(f"No call {call_id} to end")
    e["undone"] = True
    return {"status": "success", "call_id": str(call_id).upper(), "ended": True, "connected": False}


def _events():
    return world().setdefault("events", [])


def list_events(date, end_date=None, **kw):
    lo = _md(date)
    hi = _md(end_date) if end_date else lo
    if lo is None:
        return _err(f"Cannot read date {date!r}")
    evs = [e for e in _events() if lo <= _md(e["date"]) <= hi]
    return {"status": "success", "events": evs}


def create_event(title, date, start_time, duration_minutes=60, attendees=None, location=None, **kw):
    eid = f"EV-{_h(title, _d(date), _t(start_time), mod=900) + 400}"
    _events().append({"event_id": eid, "title": title, "date": _d(date).capitalize(),
                      "start_time": _t(start_time), "attendees": [a.strip() for a in str(attendees or "").split(",")
                                                                  if a.strip()], "created": True,
                      "duration": int(duration_minutes)})
    return {"status": "success", "event_id": eid, "title": title}


def _event(event_id):
    return next((e for e in _events() if e["event_id"].lower() == str(event_id).lower()), None)


def reschedule_event(event_id, new_date=None, new_start_time=None, **kw):
    e = _event(event_id)
    if e is None:
        return _err(f"No event {event_id}")
    if new_date is None and new_start_time is None:
        return _err("Give new_date or new_start_time")
    if new_date is not None:
        e["date"] = _d(new_date).capitalize()
    if new_start_time is not None:
        e["start_time"] = _t(new_start_time)
    return {"status": "success", "event_id": e["event_id"], "date": e["date"], "start_time": e["start_time"]}


def cancel_event(event_id, notify_attendees=True, **kw):
    e = _event(event_id)
    if e is None:
        return _err(f"No event {event_id}")
    pos = _events().index(e)
    _events().remove(e)
    _reg(e["event_id"], "cancelled_event", event=e, pos=pos)
    return {"status": "success", "event_id": e["event_id"], "cancelled": True}


def restore_event(event_id, **kw):
    """Puts back an event cancelled in this session, as it was (attendees are told it is back on)."""
    e = _undo_entry(event_id, "cancelled_event")
    if e is None or _event(event_id) is not None:
        return _err(f"No event {event_id} cancelled in this session")
    e["undone"] = True
    _events().insert(min(e["pos"], len(_events())), copy.deepcopy(e["event"]))
    return {"status": "success", "event_id": e["event"]["event_id"], "restored": True}


def set_reminder(text, date, time, **kw):
    entry = [_d(date), _t(time)]
    _st("reminders", []).append(entry)
    rid = f"RM{_h(text, _d(date), _t(time), mod=9000) + 1000}"
    _reg(rid, "reminder", key="reminders", entry=entry)
    return {"status": "success", "reminder_id": rid}


def set_alarm(time, repeat="once", label=None, **kw):
    repeat = str(repeat).strip().lower()  # v2.5.2: the enum check takes "Weekdays"; the state keeps one spelling
    entry = [_t(time), repeat]
    _st("alarms", []).append(entry)
    aid = f"AL{_h(_t(time), repeat, mod=9000) + 1000}"
    _reg(aid, "alarm", key="alarms", entry=entry)
    return {"status": "success", "alarm_id": aid, "time": _t(time)}


def set_timer(duration_minutes, label=None, **kw):
    _st("timers", []).append(int(duration_minutes))
    end = 9 * 60 + 40 + int(duration_minutes)
    tid = f"TM{_h(duration_minutes, label, mod=9000) + 1000}"
    _reg(tid, "timer", key="timers", entry=int(duration_minutes))
    return {"status": "success", "timer_id": tid, "ends_at": _hhmm(end)}


def _delete(kind, rid, what):
    e = _undo_entry(rid, kind)
    if e is None or not _drop(_st(e["key"], []), e["entry"]):
        return _err(f"No {what} {rid}")
    e["undone"] = True
    return {"status": "success", f"{kind}_id": str(rid).upper(), "deleted": True}


def delete_reminder(reminder_id, **kw):
    return _delete("reminder", reminder_id, "reminder")


def delete_alarm(alarm_id, **kw):
    return _delete("alarm", alarm_id, "alarm")


def cancel_timer(timer_id, **kw):
    return _delete("timer", timer_id, "running timer")


# ── navigation & device ─────────────────────────────────────────
PLACE_NAMES = {"gas station": ["Shell", "Chevron", "Exxon", "Valero", "Texaco"],
               "coffee": ["Houndstooth Coffee", "Merit Coffee", "Epoch Coffee", "Mozart's Coffee", "Cosmic Coffee"],
               "pharmacy": ["CVS Pharmacy", "Walgreens", "H-E-B Pharmacy", "Target Pharmacy", "Randalls Pharmacy"],
               "grocery": ["H-E-B", "Whole Foods Market", "Trader Joe's", "Central Market", "Sprouts"],
               "ev charger": ["Tesla Supercharger", "ChargePoint", "EVgo", "Electrify America", "Blink"],
               "taco": ["Veracruz All Natural", "Torchy's Tacos", "Valentina's", "Tacodeli", "Discada"]}
BRANCHES = ["South Lamar", "Congress Ave", "East 6th", "Burnet Road", "Mueller", "Riverside", "Domain",
            "North Loop", "Oltorf", "Manor Road"]


def search_places(query, near=None, open_now=None, **kw):
    cat = next((k for k in PLACE_NAMES if k in str(query).lower()), None)
    q = cat or " ".join(sorted(_stem(x) for x in _words(query) - _GENERIC - {"place", "places", "shop", "near"}))
    n = _place(near) or "here"
    names = PLACE_NAMES[cat] if cat else [f"{str(query).title()} {x}" for x in
                                          ["Co.", "House", "Corner", "Express", "Hub"]]
    names = sorted(names, key=lambda x: _h(n, x))
    out = []
    for k in range(5):
        branch = BRANCHES[_h(n, k, mod=len(BRANCHES))]
        is_open = _h(q, n, k, "o", mod=5) != 0
        if open_now and not is_open:
            continue  # the open-now filter drops closed places; it never changes the ones that stay
        out.append({"place_id": f"PL-{_h(q, n, k, mod=9000) + 1000}", "name": f"{names[k]} ({branch})",
                    "distance_miles": round(0.3 + _h(q, n, k, "d", mod=45) / 10 + k * 0.05, 2),
                    "rating": round(3.6 + _h(q, n, k, "r", mod=14) / 10, 1), "open_now": is_open})
    return {"status": "success", "places": out}


def estimate_travel_time(origin, destination, mode="driving", departure_time=None, **kw):
    o, de = _place(origin), _place(destination)
    speed = {"driving": 1.0, "transit": 1.6, "cycling": 2.2, "walking": 4.5}.get(str(mode).lower(), 1.0)
    base = 8 + _h(o, de, mod=35)
    return {"status": "success", "minutes": int(base * speed) + _h(_t(departure_time), mod=7),
            "distance_miles": round(base * 0.55, 1)}


def _nav():
    return world().get("navigation")


def start_navigation(destination, mode="driving", avoid=None, **kw):
    world()["navigation"] = {"destination": _place(destination), "mode": mode, "avoid": avoid, "stops": []}
    return {"status": "success", "route_id": f"RT{_h(_place(destination), mode, avoid, mod=9000) + 1000}",
            "eta_minutes": 8 + _h(_place(destination), mode, mod=40)}


def stop_navigation(**kw):
    if not _nav():
        return _err("No route is being navigated")
    world()["navigation"] = None
    return {"status": "success", "navigation": "stopped"}


def add_stop(place, **kw):
    if not _nav():
        return _err("No route is being navigated; start navigation first")
    _nav()["stops"].append(_place(place))
    return {"status": "success", "stops": len(_nav()["stops"])}


def remove_stop(place, **kw):
    if not _nav() or not _drop(_nav()["stops"], _place(place)):
        return _err(f"{place} is not a stop on the current route")
    return {"status": "success", "stops": len(_nav()["stops"])}


def set_car_climate(temperature, zone="all", **kw):
    prev = _st("car_climate", {}).get(zone, DEVICE_DEFAULTS["car_climate"])
    _st("car_climate", {})[zone] = float(temperature)
    out = {"status": "success", "temperature": float(temperature), "zone": zone}
    if _v231():
        out["previous_temperature"] = prev
    return out


def set_home_thermostat(temperature, mode=None, **kw):
    prev = world()["state"].get("thermostat", DEVICE_DEFAULTS["thermostat"])
    world()["state"]["thermostat"] = float(temperature)
    out = {"status": "success", "temperature": float(temperature), "mode": mode or "auto"}
    if _v231():
        out["previous_temperature"] = prev
    return out


_ALL_ROOMS = {"all", "everywhere", "everything", "house", "whole house", "all rooms", "every room", "apartment",
              "whole apartment", "home", "all home", "entire home", "entire apartment"}


def control_lights(room, power, brightness=None, **kw):
    key = " ".join(sorted(_words(room) - {"lights", "light", "the"}))
    lights = _st("lights", {})
    if _real() and key in _ALL_ROOMS | {"all room", "every room"} and lights:
        prev = dict(lights)
        for r in list(lights):  # v2.2x: "all the lights" sets every room the home has
            lights[r] = power
        out = {"status": "success", "room": room, "rooms": sorted(lights), "power": power, "brightness": brightness}
        if _v231():
            out["previous_power"] = prev
        return out
    prev = lights.get(key, DEVICE_DEFAULTS["lights"])
    lights[key] = power
    out = {"status": "success", "room": room, "power": power, "brightness": brightness}
    if _v231():
        out["previous_power"] = prev
    return out


def play_media(query, source="spotify", device="phone", **kw):
    world()["state"]["playing_on"] = device
    return {"status": "success", "now_playing": str(query), "device": device}


def stop_media(**kw):
    if world()["state"].pop("playing_on", None) is None:
        return _err("Nothing is playing")
    return {"status": "success", "playing": False}


def set_lock(target, locked, **kw):
    prev = _st("locks", {}).get(target, DEVICE_DEFAULTS["locks"])
    _st("locks", {})[target] = bool(locked)
    out = {"status": "success", "target": target, "locked": bool(locked)}
    if _v231():
        out["previous_locked"] = prev
    return out


GARAGES = ["Central Garage", "Plaza Garage", "Riverside Lot", "Metro Garage", "Capitol Garage", "Lamar Lot"]


def find_parking(near, max_price_per_hour=None, **kw):
    n = _place(near)
    out = []
    names = sorted(GARAGES, key=lambda x: _h(n, x))[:5]
    for k in range(5):
        price = float(2 + _h(n, k, "p", mod=10)) + 0.25 * k
        if max_price_per_hour is not None and price > float(max_price_per_hour):
            continue
        out.append({"parking_id": f"PK-{_h(n, k, mod=9000) + 1000}", "name": f"{names[k]} ({n.title()})",
                    "price_per_hour": price, "walk_minutes": 2 + _h(n, k, "w", mod=12),
                    "covered": bool(_h(n, k, "c", mod=2))})
    return {"status": "success", "parking": out}


# ── final state ─────────────────────────────────────────────────
def state_view():
    """Canonical summary of everything the scenarios can change. Free-text details (message bodies, labels,
    memos, reasons, event titles) are left out on purpose: they are judged on the calls, not on the state."""
    w = world()
    st = w.get("state", {})
    base_events = {e["event_id"] for e in WORLD_BASE["events"]}
    events = {e["event_id"]: [e["date"].lower(), e["start_time"]] for e in w.get("events", [])
              if e["event_id"] in base_events}
    created = sorted([e["date"].lower(), e["start_time"]] for e in w.get("events", []) if e.get("created"))
    removed = sorted(base_events - {e["event_id"] for e in w.get("events", [])})
    orders = {oid: [o["status"], sorted(map(list, o.get("returned", []))), sorted(map(list, o.get("exchanged", [])))]
              for oid, o in w.get("orders", {}).items()}
    bookings = {ref: [b["flight_id"], bool(b.get("cancelled")), b.get("seat")] for ref, b in w.get("bookings", {}).items()}
    view = {
        "balances": {k: round(v, 2) for k, v in w.get("balances", {}).items()},
        "cards": dict(w.get("cards", {})),
        "orders": orders, "bookings": bookings,
        "cart": sorted([c["product_id"], c["quantity"], c["size"], c["color"]] for c in w.get("cart", [])),
        "navigation": ([w["navigation"]["destination"], w["navigation"]["mode"], w["navigation"]["avoid"],
                        w["navigation"]["stops"]] if w.get("navigation") else None),
        "events": events, "events_created": created, "events_removed": removed,
    }
    for k in ["holds", "hotel_reservations", "wishlist", "saved", "viewings", "landlord_messages", "applications",
              "maintenance", "payments", "bills", "autopay", "disputes", "messages", "calls", "reminders", "alarms",
              "timers", "placed_orders"]:
        v = st.get(k)
        if v:
            view[k] = sorted(json.dumps(x, sort_keys=True) for x in v)
    dev = {"car_climate": DEVICE_DEFAULTS["car_climate"], "lights": DEVICE_DEFAULTS["lights"],
           "locks": DEVICE_DEFAULTS["locks"]} if _v231() else {}
    for k in ["travel_docs", "price_alerts", "filters", "car_climate", "lights", "locks"]:
        if st.get(k):
            items = {r: x for r, x in st[k].items() if not (k in dev and x == dev[k])}
            if items or k not in dev:
                view[k] = dict(sorted(items.items()))
    for k in ["thermostat", "playing_on"]:
        if k in st and not (_v231() and k == "thermostat" and st[k] == DEVICE_DEFAULTS["thermostat"]):
            view[k] = st[k]
    return view


def state_diff(a, b):
    """Keys whose values differ between two state views."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


_ALL = [search_flights, get_flight_status, list_bookings, book_flight, hold_flight, change_flight, cancel_booking,
        select_seat, search_hotels, book_hotel, update_travel_document,
        search_products, get_product_details, list_recently_viewed, add_to_cart, add_to_wishlist, set_price_alert,
        place_order, list_orders, track_order, cancel_order, return_item, exchange_item,
        search_apartments, get_apartment_details, list_saved_listings, update_search_filter, save_listing,
        schedule_viewing, contact_landlord, submit_rental_application, request_maintenance,
        get_account_balance, get_transactions, transfer_money, send_payment, pay_bill, set_autopay,
        dispute_transaction, freeze_card, report_card_lost, get_exchange_rate,
        search_contacts, send_message, make_call, list_events, create_event, reschedule_event, cancel_event,
        set_reminder, set_alarm, set_timer,
        search_places, estimate_travel_time, start_navigation, add_stop, set_car_climate, set_home_thermostat,
        control_lights, play_media, set_lock, find_parking]
# v2.3.1: undo tools (tools/*/ with "x_since": "v2.3.1"; older benchmarks do not list them in allowed_tools)
_ALL += [release_hold, reinstate_booking, cancel_hotel_reservation,
         remove_from_cart, remove_from_wishlist, delete_price_alert, reinstate_order, cancel_return, cancel_exchange,
         clear_search_filter, unsave_listing, cancel_viewing, withdraw_application, cancel_maintenance_request,
         cancel_transfer, cancel_payment, cancel_autopay, withdraw_dispute, unfreeze_card, reactivate_card,
         unsend_message, end_call, restore_event, delete_reminder, delete_alarm, cancel_timer,
         stop_navigation, remove_stop, stop_media]


# ── injected faults (v2.2x) ─────────────────────────────────────
# world["faults"] = [{"fn": "place_order", "when": {"payment_method": "visa"}, "times": 1,
#                     "error": "Card declined", "applied": False}]
# A fault matches a call of `fn` whose arguments equal every `when` entry, compared canonically (cards, accounts,
# dates, times, places, people, sizes, IDs, else case-insensitive). The first `times` matching calls fail
# (None = every one). With "applied": True the call still takes effect and only its reply is the error (a timeout
# after the server had already done it). Counters live in world()["_fault_hits"], which state_view() ignores, so
# replaying the same calls on a fresh world reproduces the same failures.
_FAULT_CANON = {"payment_method": _card, "card": _card, "source_account": _acct, "from_account": _acct,
                "to_account": _acct, "account": _acct, "date": _d, "check_in": _d, "check_out": _d,
                "move_in_date": _d, "pay_date": _d, "time": _t, "start_time": _t, "new_start_time": _t,
                "shipping_address": _place, "destination": lambda v: _city(v) if _real() else _place(v),
                "origin": lambda v: _city(v) if _real() else _place(v), "near": _place, "place": _place,
                "city": lambda v: _city(v) if _real() else _place(v),
                "recipient": lambda v: (lambda c: c[0]["name"].lower() if len(c) == 1 else str(v).lower())(_contact(v)),
                "size": lambda v: _SIZE_WORDS.get(re.sub(r"^(size|us)\s*", "", str(v).strip().lower()),
                                                  re.sub(r"^(size|us)\s*", "", str(v).strip().lower()))}
_SIZE_WORDS = {"nine": "9", "nine and a half": "9.5", "ten": "10", "ten and a half": "10.5", "eleven": "11"}


def _fault_value(k, v):
    f = _FAULT_CANON.get(k)
    if f is not None:
        return f(v)
    if _v231():
        if isinstance(v, (int, float)) and not isinstance(v, bool):  # 1800 and 1800.0 are the same amount
            return repr(float(v))
        try:
            if re.fullmatch(r"\s*\$?\d[\d,]*(\.\d+)?\s*", str(v)):
                return repr(float(str(v).replace("$", "").replace(",", "")))
        except ValueError:
            pass
        if k == "query":  # "sound bar" = "soundbar" = "Sound-bars"
            return "".join(_stem(w) for w in re.findall(r"[a-z0-9]+", str(v).lower()))
    s = str(v).strip().lower()
    return s.replace(" ", "") if re.fullmatch(r"[a-z]{1,4}[- ]?\d+", s) else s


def _fault_for(fn, args):
    for k, fault in enumerate(world().get("faults") or []):
        if fault["fn"] != fn:
            continue
        ok = True
        for a, want in (fault.get("when") or {}).items():
            got = args.get(a)
            if got is None:  # an omitted argument has its documented default
                got = next((x.get("default") for x in TOOLS[fn]["args"] if x["name"] == a), None)
            if got is None:
                ok = False
                break
            if _fault_value(a, got) != _fault_value(a, want):
                ok = False
                break
        if not ok:
            continue
        hits = world().setdefault("_fault_hits", {})
        if fault.get("times") is not None and hits.get(str(k), 0) >= fault["times"]:
            continue
        hits[str(k)] = hits.get(str(k), 0) + 1
        return fault
    return None


def _wrap(f):
    def g(**args):
        bad = _enum_check(f.__name__, args)
        if bad:
            return bad
        fault = _fault_for(f.__name__, args) if world().get("faults") else None
        if fault is not None and not fault.get("applied"):
            return {"status": "error", "message": fault["error"], **fault.get("extra", {})}
        try:
            out = f(**args)
        except (ValueError, AttributeError, KeyError, TypeError) as e:
            return _err(f"{f.__name__}: invalid argument ({e})")
        if fault is not None:  # it happened, but the reply says it did not (or that it is unknown)
            return {"status": "error", "message": fault["error"], **fault.get("extra", {})}
        return out
    g.__name__ = f.__name__
    return g


FUNCTIONS = {f.__name__: _wrap(f) for f in _ALL}
assert set(FUNCTIONS) == set(TOOLS), f"mocks and tools/ out of sync: {set(FUNCTIONS) ^ set(TOOLS)}"

_PY2JSON = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}


def domain_tools(domain=None):
    return sorted(TOOLS)


def to_function_schema(tool_name, neutral_description=False):
    t = TOOLS[tool_name]
    props, required = {}, []
    for a in t["args"]:
        p = {"type": _PY2JSON[a["type"]], "description": a["doc"]}
        if a.get("x_enum"):
            p["enum"] = a["x_enum"]
        if a.get("default") is not None:
            p["default"] = a["default"]
        props[a["name"]] = p
        if a["required"]:
            required.append(a["name"])
    return {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": {
        "type": "object", "properties": props, "required": required, "additionalProperties": False}}}


class MockToolServer:
    """Runs calls and logs them like FDB-v3. sleep=True waits each tool's x_latency_s (real-time runs)."""

    def __init__(self, latency_profile="instant", seed=0, sleep=False, scenario=None):
        self.calls = []
        self.rng = random.Random(seed)
        self.sleep = sleep
        set_world(scenario)

    def call(self, function, **args):
        t_start = time.time()
        func = FUNCTIONS.get(function)
        if func is None:
            result = _err(f"Unknown function: {function}")
        else:
            if self.sleep:
                time.sleep(TOOLS[function].get("x_latency_s", 0.5))
            result = func(**args)
        self.calls.append({"function": function, "args": args, "result": result,
                           "timestamp_start": t_start, "timestamp_end": time.time()})
        return result
