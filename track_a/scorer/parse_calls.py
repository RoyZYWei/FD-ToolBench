"""Parser: turn a model run into a clean, normalized call list per scenario.

Inputs it understands
  1. FDB-v3 run folders: any result_<provider>.json under --results (fields example_id, actual_tool_calls,
     status). Each call is {function, args, timestamp_start, timestamp_end}; FDB-v3 does not log results.
  2. A JSONL file, one scenario per line: {"id": ..., "calls": [{function, args, result?, timestamp_start?,
     timestamp_end?}, ...]}. Our own harness (MockToolServer) writes this.

What it does to every call
  - checks the call against the tool definitions (unknown tool, unknown argument, wrong type, missing
    required argument) and records problems as `issues` (it never drops a call);
  - fills in a missing optional argument with its default (None counts as missing, as FDB-v3 logs it);
  - adds the tool result when the log has none, by replaying the call on our deterministic mocks;
  - orders calls by timestamp_start when every call has one, otherwise keeps log order;
  - keeps commit_at_char (how much of the final user turn had been heard when the call was made) if the
    log has it (run_agent.py writes it; FDB-v3 logs do not);
  - adds `norm`: each argument value in the canonical form the strict scorer compares
    (rules in constraints.json: argument_normalization, aliases, argument_classes).

Usage: python parse_calls.py --results <dir|file.jsonl> [--provider gpt_realtime] [--out parsed.jsonl]
"""
import argparse
import json
import re
from pathlib import Path

from mock_tools import FUNCTIONS, POOL, TOOLS, user_context

HERE = Path(__file__).parent
CONSTRAINTS = json.loads((HERE / "constraints.json").read_text())
ALIASES = CONSTRAINTS["aliases"]
if POOL in ("v1", "v2"):  # pools v1/v2 have their own enum aliases (e.g. mode 'bike' -> 'cycling', not v0's 'biking')
    ALIASES = {k: v for k, v in json.loads((HERE / f"pool_{POOL}" / "aliases.json").read_text()).items()
               if not k.startswith("_")}

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
MONTH_OF = {m: m for m in MONTHS} | {m[:3]: m for m in MONTHS} | {"sept": "september"}
CURRENCIES = {"USD": ["usd", "us dollar", "us dollars", "u.s. dollars", "dollar", "dollars", "$", "american dollars"],
              "EUR": ["eur", "euro", "euros", "€"],
              "GBP": ["gbp", "british pound", "british pounds", "pound", "pounds", "pounds sterling", "sterling", "£"],
              "JPY": ["jpy", "japanese yen", "yen", "¥"],
              "CAD": ["cad", "canadian dollar", "canadian dollars"],
              "MXN": ["mxn", "mexican peso", "mexican pesos", "peso", "pesos"]}
CURRENCY_OF = {alias: code for code, names in CURRENCIES.items() for alias in names}
NUM_WORDS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                                         "nine", "ten"])}
STOPWORDS = {"a", "an", "the", "my", "to", "for", "of", "please", "me"}
ABBREV = {"st": "street", "ave": "avenue", "rd": "road"}
FREE_TEXT = {"set_reminder.title", "search_products.query", "calculate_commute.origin_address",
             "calculate_commute.destination_address", "send_message.message"}
ID_LIKE = {"order_id", "product_id", "flight_id", "doc_number", "booking_ref", "apartment_id"}
NUMBER_FILTERS = {"max price", "min bedrooms"}


def arg_def(fn, name):
    return next((a for a in TOOLS[fn]["args"] if a["name"] == name), None) if fn in TOOLS else None


# ── value normalizers ───────────────────────────────────────────
def norm_str(v):
    return re.sub(r"\s+", " ", str(v).lower().strip().replace("_", " ")).strip(" .")


def first_number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).lower().replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if m:
        return float(m.group())
    for w, n in NUM_WORDS.items():
        if re.search(rf"\b{w}\b", s):
            return float(n)
    return None


def norm_date(v):
    s = str(v).strip().lower().replace(",", " ")
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m and 1 <= int(m.group(2)) <= 12:
        return f"{MONTHS[int(m.group(2)) - 1]} {int(m.group(3))}"
    m = re.search(r"\b([a-z]+)\.?\s+(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)?\b", s)
    if m and m.group(1) in MONTH_OF:
        return f"{MONTH_OF[m.group(1)]} {int(m.group(2))}"
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([a-z]+)", s)
    if m and m.group(2) in MONTH_OF:
        return f"{MONTH_OF[m.group(2)]} {int(m.group(1))}"
    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/\d{2,4})?\b", s)
    if m and 1 <= int(m.group(1)) <= 12:
        return f"{MONTHS[int(m.group(1)) - 1]} {int(m.group(2))}"
    return norm_str(v)


DATE_PREFIX = re.compile(r"^\s*(?:\d{4}-\d{1,2}-\d{1,2}(?:[ t]|$)|(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day,?\s*)?"
                         r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s*"
                         r"(?:\d{4},?\s*)?(?:at\s+)?|(?:today|tomorrow|tonight)\s*(?:at\s+)?)", re.I)


def norm_time(v):
    # "2026-05-12 06:15", "May 12, 6:15 AM", "tomorrow at 6" -> the time (the date is a separate argument)
    s = DATE_PREFIX.sub("", str(v)).strip().lower().replace(".", "")
    if s in ("noon", "midday"):
        return "12:00"
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", s)
    if not m:
        return norm_str(v)
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mi:02d}"


def norm_currency(v):
    s = norm_str(v)
    return CURRENCY_OF.get(s, s.upper())


def norm_id(v):
    return re.sub(r"[\s\-]", "", str(v)).lower()


SMALL_NUMS = {w: str(i) for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                                               "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
                                               "sixteen", "seventeen", "eighteen", "nineteen", "twenty"])}


def content_words(v):
    s = re.sub(r"(?<=\d),(?=\d{3})", "", str(v).lower())  # 2,100 -> 2100
    s = re.sub(r"(?<=\d)\.0+\b", "", s)  # 2100.0 -> 2100
    words = re.sub(r"[^a-z0-9. ]", " ", s.replace("-", " ")).replace(". ", " ").strip(".").split()
    words = [w.strip(".") for w in words]
    return frozenset(stem(SMALL_NUMS.get(ABBREV.get(w, w), ABBREV.get(w, w))) for w in words if w and w not in STOPWORDS)


def stem(w):
    """Light folding so 'Taxes' matches 'tax', 'yoga mats' 'yoga mat', 'leaking' 'leak' and 'cancelled' 'cancel'
    (pools v1/v2). Applied to expected and actual words alike, so a coarse stem only makes matching more lenient."""
    if POOL not in ("v1", "v2") or len(w) <= 3 or w[0].isdigit():
        return w
    if w[-1] == "s" and not w.endswith("ss"):
        if w.endswith("ies") and len(w) > 4:
            w = w[:-3] + "y"
        elif w.endswith(("xes", "ches", "shes", "sses")):
            w = w[:-2]
        else:
            w = w[:-1]
    if POOL == "v2":
        if w.endswith("ing") and len(w) > 5:
            w = w[:-3]
        elif w.endswith("ed") and len(w) > 4:
            w = w[:-2]
        if len(w) > 3 and w[-1] == "e":
            w = w[:-1]
        if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "aeiou":
            w = w[:-1]
    return w


def apply_alias(key, s):
    for k, table in ALIASES.items():
        if key not in k.split("|"):
            continue
        for suffix in table.get("_strip_suffix", []):
            if s.endswith(suffix):
                s = s[: -len(suffix)]
        for canon, forms in table.items():
            if canon != "_strip_suffix" and s in forms:
                return canon
    return s


TITLES = {"dr", "mr", "mrs", "ms", "my"}


def person_tokens(v):
    return frozenset(w for w in re.sub(r"[^a-z ]", " ", str(v).lower()).split() if w not in TITLES)


def norm_place(v):
    """Saved-place label if the value is a label or the saved address (per the scenario's context card),
    otherwise the content words of the value."""
    s = norm_str(v)
    places = (user_context() or {}).get("saved_places", {})
    synonyms = {"work": ["office", "the office", "my office", "workplace"],
                "home": ["my place", "house", "my house", "the house", "my apartment"]}
    for label, addr in places.items():
        lab = norm_str(label)
        if s in (lab, f"my {lab}", f"{lab} address", f"my {lab} address") or s in synonyms.get(lab, []):
            return ("str", lab)
        street = content_words(str(addr).split(",")[0])
        if street and street <= content_words(s):
            return ("str", lab)
    return ("words", content_words(v))


IATA = {"aus": "austin", "den": "denver", "ord": "chicago", "mdw": "chicago", "bna": "nashville", "phx": "phoenix",
        "sfo": "san francisco", "lax": "los angeles", "jfk": "new york", "lga": "new york", "ewr": "new york",
        "nyc": "new york", "sea": "seattle", "bos": "boston", "atl": "atlanta", "dfw": "dallas", "iah": "houston",
        "mia": "miami"}
CITY_ARGS = {"search_flights.origin", "search_flights.destination", "search_hotels.city", "search_apartments.city"}


def norm_city(v):
    """'Austin', 'Austin, TX', 'AUS', 'Austin-Bergstrom International Airport' are one city."""
    s = re.sub(r"(?:,\s*|\s+)(tx|texas|usa|us)$", "", norm_str(v))
    s = re.sub(r"\b(international|intl|airport|bergstrom)\b", " ", s.replace("-", " "))
    s = re.sub(r"\s+", " ", s).strip()
    return ("str", IATA.get(s, s))


def norm_by_class(cls, fn, name, value):
    """Pool v1: tool args name their normalization in x_norm."""
    if cls == "date":
        return ("str", norm_date(value))
    if cls == "time":
        return ("str", norm_time(value))
    if cls == "currency":
        return ("str", norm_currency(value))
    if cls == "id":
        return ("str", norm_id(value))
    if cls == "person":
        return ("person", person_tokens(value))
    if cls == "people":
        return ("people", frozenset(person_tokens(p) for p in re.split(r",|\band\b|&", str(value)) if person_tokens(p)))
    if cls == "place":
        return norm_place(value)
    if cls == "words":
        if name in ("payment_method", "card") and isinstance(value, str):  # "American Express" is the Amex
            value = re.sub(r"american\s+express", "amex", value, flags=re.I)
        if isinstance(value, str) and "|" in value:  # expected free text with alternatives: any one must appear
            return ("anyof", tuple(content_words(alt) for alt in value.split("|")))
        return ("words", content_words(value))
    return ("str", apply_alias(name, norm_str(value)))


TIME_TEXT = {"send_message.text", "set_reminder.text", "contact_landlord.message", "create_event.title"}
_AMPM = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s?m\b\.?", re.I)


def _v231_world():
    if POOL != "v2":
        return False
    from pool_v2.mocks import world
    return bool(world().get("x_v231"))


def time_words(text):
    """v2.3.1 free text: "3 p.m.", "3 PM", "3pm" and "3:00 PM" also read as 15:00 (the 24-hour form is appended,
    so "3 pm" and "15:00" in an expected text both match a reply that says either)."""
    def one(t):
        t = re.sub(r"\b([ap])\.\s?m\b\.?", lambda m: m.group(1).lower() + "m", t, flags=re.I)
        extra = []
        for m in _AMPM.finditer(t):
            h, mi = int(m.group(1)), int(m.group(2) or 0)
            if 1 <= h <= 12:
                h = (h % 12) + (12 if m.group(3).lower() == "p" else 0)
                extra.append(f"{h:02d}:{mi:02d}")
        for m in re.finditer(r"\b(\d{1,2}):(\d{2})\b", t):  # 15:00 and 09:30 as written
            if int(m.group(1)) >= 13 or m.group(1).startswith("0"):
                extra.append(f"{int(m.group(1)):02d}:{m.group(2)}")
        return t + (" " + " ".join(extra) if extra else "")
    return "|".join(one(x) for x in str(text).split("|"))


def norm_value(fn, name, value, call_args=None):
    """Canonical form of one argument value; the same function is applied to expected and actual values."""
    if value is None:
        return None
    if isinstance(value, str) and f"{fn}.{name}" in TIME_TEXT and _v231_world():
        value = time_words(value)
    if isinstance(value, str) and name == "query" and _v231_world():  # "sound bar" = "soundbar" (as the mocks read it)
        value = re.sub(r"\b([a-z]+)[\s-]+(bar|board|ball)s?\b", r"\1\2", value.lower())
    if isinstance(value, str) and value.startswith("$RESULT"):
        return value
    a = arg_def(fn, name)
    typ = a["type"] if a else "str"
    key = f"{fn}.{name}"
    if key in CITY_ARGS:
        return norm_city(value)
    if key == "search_products.query" and (call_args or {}).get("brand"):
        value = f"{value} {call_args['brand']}"  # query="standing desk", brand="Fully" = query="Fully standing desk"
    if a and typ == "str" and (a.get("x_norm") or a.get("x_enum")):
        return norm_by_class(a.get("x_norm"), fn, name, value)
    if typ in ("int", "float"):
        n = first_number(value)
        return ("num", n) if n is not None else ("str", norm_str(value))
    if typ == "bool":
        s = norm_str(value)
        return ("bool", s in ("true", "yes", "1")) if s in ("true", "false", "yes", "no", "1", "0") else ("str", s)
    if name == "date":
        return ("str", norm_date(value))
    if name == "time":
        return ("str", norm_time(value))
    if name in ("from_currency", "to_currency"):
        return ("str", norm_currency(value))
    if name in ID_LIKE:
        return ("str", norm_id(value))
    if key in FREE_TEXT:
        return ("words", content_words(value))
    if key == "update_search_filter.value":
        fname = apply_alias("filter_name", norm_str((call_args or {}).get("filter_name", "")))
        if fname in NUMBER_FILTERS:
            n = first_number(value)
            return ("num", n) if n is not None else ("str", norm_str(value))
        return ("str", apply_alias(key, norm_str(value)))
    return ("str", apply_alias(name, norm_str(value)))


def values_match(exp, act):
    """Compare two outputs of norm_value. Returns (ok, lenient)."""
    if exp is None or act is None:
        return exp is act, False
    if exp[0] == "num" and act[0] == "num":
        return abs(exp[1] - act[1]) <= 0.01, False
    if exp[0] == "words" and act[0] == "words":
        return exp[1] <= act[1], exp[1] != act[1]
    if exp[0] == "anyof" and act[0] == "words":
        return any(alt <= act[1] for alt in exp[1]), True
    if exp[0] == "person" and act[0] == "person":
        return person_match(exp[1], act[1]), exp[1] != act[1]
    if exp[0] == "people" and act[0] == "people":
        ok = len(exp[1]) == len(act[1]) and all(any(person_match(e, x) for x in act[1]) for e in exp[1])
        return ok, exp[1] != act[1]
    return exp == act, False


def person_match(exp, act):
    """'Emma Morgan' matches 'Emma Morgan', 'Emma' and 'Emma J. Morgan'; 'Erin' never matches 'Aaron Lee'.
    A bare relation word ('wife') does not match: actions need the contact's name."""
    if not exp or not act:
        return False
    return exp <= act or act <= exp


# ── calls ───────────────────────────────────────────────────────
def check_call(c):
    issues = []
    fn, args = c["function"], c.get("args") or {}
    if fn not in TOOLS:
        return [f"unknown_tool:{fn}"]
    names = {a["name"] for a in TOOLS[fn]["args"]}
    for k in args:
        if k not in names:
            issues.append(f"unknown_arg:{k}")
    for a in TOOLS[fn]["args"]:
        v = args.get(a["name"])
        if v is None:
            if a["required"]:
                issues.append(f"missing_required:{a['name']}")
            continue
        ok = {"str": isinstance(v, str), "int": isinstance(v, int) and not isinstance(v, bool),
              "float": isinstance(v, (int, float)) and not isinstance(v, bool), "bool": isinstance(v, bool)}[a["type"]]
        if not ok:
            issues.append(f"type:{a['name']}={type(v).__name__}")
    return issues


def with_defaults(fn, args):
    out = {k: v for k, v in (args or {}).items() if v is not None}
    for a in TOOLS.get(fn, {}).get("args", []):
        if a["name"] not in out and a.get("default") is not None:
            out[a["name"]] = a["default"]
    return out


def replay(fn, args):
    if fn not in FUNCTIONS:
        return {"status": "error", "message": f"Unknown function: {fn}"}
    try:
        return FUNCTIONS[fn](**{k: v for k, v in args.items() if arg_def(fn, k)})
    except (TypeError, ValueError, AttributeError) as e:
        return {"status": "error", "message": str(e)}


def parse_calls(raw_calls):
    calls = []
    for i, c in enumerate(raw_calls or []):
        fn = c.get("function") or c.get("name") or ""
        args = c.get("args", c.get("arguments", {}))
        if isinstance(args, str):  # some providers log arguments as a JSON string
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_unparsed": args}
        full = with_defaults(fn, args)
        result = c.get("result")
        replayed = result is None
        if replayed:
            result = replay(fn, full)
        elif isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                result = {"status": "unknown", "raw": result}
        calls.append({"log_index": i, "function": fn, "args": args, "args_full": full, "result": result,
                      "result_replayed": replayed, "t_start": c.get("timestamp_start"),
                      "t_end": c.get("timestamp_end"), "commit_at_char": c.get("commit_at_char"),
                      "execution_index": c.get("execution_index"),
                      "issues": check_call({"function": fn, "args": args})})
    if calls and all(isinstance(c["t_start"], (int, float)) for c in calls):
        calls.sort(key=lambda c: (c["t_start"], c["log_index"]))
    for k, c in enumerate(calls):
        c["order"] = k
        c["norm"] = {n: norm_value(c["function"], n, v, c["args_full"]) for n, v in c["args_full"].items()}
    return calls


def load_run(path, provider=None):
    """Return {scenario_id: {"calls": raw_calls, "status": ...}} from an FDB-v3 results dir or a JSONL file."""
    p = Path(path)
    runs = {}
    if p.is_dir():
        pattern = f"result_{provider}.json" if provider else "result_*.json"
        for f in sorted(p.rglob(pattern)):
            d = json.loads(f.read_text())
            if d.get("example_id"):
                runs[d["example_id"]] = {"calls": d.get("actual_tool_calls", []), "status": d.get("status", "completed"),
                                         "source": str(f)}
    else:
        for line in p.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                t = d.get("timing") or {}  # the Qwen realtime runner logs scenario_id and timing.input_*_s
                sid = d.get("id") or d.get("scenario_id")
                runs[sid] = {"calls": d.get("calls", []), "status": d.get("status", "completed"), "source": str(p),
                             "error": d.get("error"),
                             "final_state": d.get("final_state"),
                             "followups": d.get("followups"),  # v2.2x: when each followup was played, and why
                             "input_transcripts": d.get("input_transcripts"),  # v2.3: the 'hear' dimension
                             "audio_start": d.get("audio_start", t.get("input_start_s")),
                             "audio_end": d.get("audio_end", t.get("input_end_s")),
                             # v2.4.1: tell a model that stayed silent from a broken run (score.silent_run)
                             "responses_n": len(d.get("responses") or []),
                             "output_audio_duration_s": d.get("output_audio_duration_s"),
                             "no_response": d.get("no_response"),
                             "timing": t,  # v2.5: first_audio_s (did the model start speaking in an A8 pause)
                             "assistant_response": d.get("assistant_response")}  # v2.5: a GPT-Live run with no words
    return runs


def _jsonable(c):
    return {k: ({n: (list(v) if not isinstance(v, (str, type(None))) else v) for n, v in c["norm"].items()}
                if k == "norm" else v) for k, v in c.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--provider")
    ap.add_argument("--out", default="parsed_calls.jsonl")
    a = ap.parse_args()
    runs = load_run(a.results, a.provider)
    with open(a.out, "w") as f:
        for sid, r in runs.items():
            calls = parse_calls(r["calls"])
            f.write(json.dumps({"id": sid, "status": r["status"], "calls": [_jsonable(c) for c in calls]},
                               ensure_ascii=False, default=sorted) + "\n")
    print(f"parsed {len(runs)} scenarios -> {a.out}")
