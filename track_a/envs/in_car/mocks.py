"""Deterministic stateful mocks for Track A v3 in_car environment (35 tools)."""
from __future__ import annotations
import copy
from pathlib import Path
from typing import Any
from envs._mock_base import coerce_call_args, det_id, load_env_assets, merge, to_function_schema as _to_schema, validate_call_args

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
        "active_route": copy.deepcopy(_WORLD["active_route"]),
        "cabin": copy.deepcopy(_WORLD["cabin"]),
        "locks_windows": copy.deepcopy(_WORLD["locks_windows"]),
        "drive_mode": _WORLD["drive_mode"],
        "regen_level": _WORLD["regen_level"],
        "ambient_lighting": copy.deepcopy(_WORLD["ambient_lighting"]),
        "headlights": _WORLD["headlights"],
        "wipers": _WORLD["wipers"],
        "cruise_control": copy.deepcopy(_WORLD["cruise_control"]),
        "precondition_schedules": copy.deepcopy(_WORLD["precondition_schedules"]),
        "charge_schedule": copy.deepcopy(_WORLD["charge_schedule"]),
        "media": copy.deepcopy(_WORLD["media"]),
        "payments": copy.deepcopy(_WORLD["payments"]),
        "service_appointments": copy.deepcopy(_WORLD["service_appointments"]),
        "messages_sent": copy.deepcopy(_WORLD["messages_sent"]),
        "calls_placed": copy.deepcopy(_WORLD["calls_placed"]),
    }


def _err(msg: str) -> dict:
    return {"status": "error", "error": msg}


# --- navigation_route ---
def search_charging_stations(near: str, min_power_kw: int | None = None, network: str = "any") -> dict:
    out = []
    for st in _WORLD["charging_stations"]:
        if min_power_kw and st["power_kw"] < min_power_kw:
            continue
        if network != "any" and st["network"] != network:
            continue
        out.append(st)
    return {"status": "success", "near": near, "stations": out[:6]}


def search_route_poi(query: str, near: str = "along_route", max_detour_min: int | None = None) -> dict:
    q = query.lower().strip()
    q_sp = q.replace("_", " ").replace("-", " ")
    out = [
        p for p in _WORLD["pois"]
        if (
            q in p["category"].lower()
            or q_sp in p["category"].lower().replace("_", " ")
            or q in p["name"].lower()
            or q_sp in p["name"].lower().replace("-", " ")
        )
        and (max_detour_min is None or p["detour_min"] <= max_detour_min)
    ]
    if not out:
        out = [p for p in _WORLD["pois"] if max_detour_min is None or p["detour_min"] <= max_detour_min]
    return {"status": "success", "near": near, "places": out[:6]}


def _canonical_waypoint_stop(stop: str) -> str:
    """Resolve human POI / charging-station names to their canonical world ID (POI-xxx / CHG-xxx)."""
    key = " ".join(str(stop).strip().lower().split())
    for p in _WORLD.get("pois", []):
        pid = str(p.get("poi_id") or "")
        name = " ".join(str(p.get("name") or "").strip().lower().split())
        if pid and (key == pid.lower() or (name and key == name)):
            return pid
    for st in _WORLD.get("charging_stations", []):
        sid = str(st.get("station_id") or "")
        name = " ".join(str(st.get("name") or "").strip().lower().split())
        if sid and (key == sid.lower() or (name and key == name)):
            return sid
    return stop


def get_traffic_eta(destination: str, avoid_tolls: bool = False) -> dict:
    base_eta = 42 if not avoid_tolls else 51
    return {"status": "success", "destination": destination, "eta_minutes": base_eta, "delay_minutes": 6, "route_summary": "I-35 N" if not avoid_tolls else "US-183 N (toll-free)"}


def start_car_navigation(destination: str, avoid: str = "none", route_type: str = "fastest") -> dict:
    _WORLD["active_route"] = {
        "destination": destination, "waypoints": [],
        "avoid_tolls": avoid == "tolls", "avoid_highways": avoid == "highways",
        "avoid": avoid, "route_type": route_type, "eta_minutes": 38,
    }
    return {"status": "success", "destination": destination, "route_type": route_type, "eta_minutes": 38}


def add_route_waypoint(stop: str, position: str = "next") -> dict:
    canon_stop = _canonical_waypoint_stop(stop)
    wps = _WORLD["active_route"].setdefault("waypoints", [])
    if position == "next":
        wps.insert(0, canon_stop)
    else:
        wps.append(canon_stop)
    _WORLD["active_route"]["eta_minutes"] = _WORLD["active_route"].get("eta_minutes", 60) + 6
    return {"status": "success", "waypoints": list(wps), "new_eta_minutes": _WORLD["active_route"]["eta_minutes"]}


def set_route_preferences(avoid_tolls: bool | None = None, avoid_highways: bool | None = None,
                          use_hov: bool | None = None, auto_charging_stops: bool | None = None) -> dict:
    updates = {k: v for k, v in [("avoid_tolls", avoid_tolls), ("avoid_highways", avoid_highways),
                                 ("use_hov", use_hov), ("auto_charging_stops", auto_charging_stops)] if v is not None}
    if not updates:
        return _err("At least one routing preference must be provided.")
    _WORLD["active_route"].update(updates)
    return {"status": "success", "preferences": updates}


def switch_route_option(option: str) -> dict:
    etas = {"fastest": 72, "shortest": 78, "scenic": 91, "toll_free": 84}
    _WORLD["active_route"]["route_type"] = option
    _WORLD["active_route"]["eta_minutes"] = etas[option]
    return {"status": "success", "selected_route": option, "eta_minutes": etas[option]}


def pay_parking_or_toll(zone_or_garage: str, duration_minutes: int | None = None, amount: float | None = None) -> dict:
    charged = float(amount) if (amount is not None and float(amount) > 0) else round((duration_minutes or 60) * 0.05, 2)
    rid = det_id("PAY", zone_or_garage, charged)
    rec = {"receipt_id": rid, "zone_or_garage": zone_or_garage, "duration_minutes": duration_minutes, "charged": charged}
    _WORLD["payments"].append(rec)
    return {"status": "success", "receipt_id": rid, "charged": charged}


# --- cabin_comfort ---
def get_cabin_status() -> dict:
    return {"status": "success", **copy.deepcopy(_WORLD["cabin"])}


def set_zone_climate(zone: str, temperature: float | None = None, fan_level: int | None = None, ac: str | None = None) -> dict:
    if temperature is None and fan_level is None and ac is None:
        return _err("Provide at least one of temperature, fan_level, or ac.")
    zones = ["driver", "passenger", "rear"] if zone == "all" else [zone]
    for z in zones:
        if temperature is not None:
            _WORLD["cabin"][f"{z}_temp"] = float(temperature)
    if fan_level is not None:
        _WORLD["cabin"]["fan_level"] = int(fan_level)
    if ac is not None:
        _WORLD["cabin"]["ac"] = ac
    return {"status": "success", "zone": zone, "temperature": temperature, "fan_level": _WORLD["cabin"]["fan_level"]}


def set_cabin_precondition(departure_time: str, temperature: float, defrost_enabled: bool = False, repeat: str = "once") -> dict:
    sid = det_id("PRE", departure_time, temperature, repeat)
    rec = {"schedule_id": sid, "departure_time": departure_time, "temperature": float(temperature), "defrost_enabled": bool(defrost_enabled), "repeat": repeat}
    _WORLD["precondition_schedules"].append(rec)
    return {"status": "success", **rec}


def set_seat_heating(seat: str, level: int) -> dict:
    if not (0 <= int(level) <= 3):
        return _err("Heat level must be 0-3.")
    targets = ["driver", "passenger"] if seat == "all_front" else [seat]
    for s in targets:
        _WORLD["cabin"]["seat_heating"][s] = int(level)
    return {"status": "success", "seat": seat, "heating_level": int(level)}


def set_seat_ventilation(seat: str, level: int) -> dict:
    if not (0 <= int(level) <= 3):
        return _err("Ventilation level must be 0-3.")
    targets = ["driver", "passenger"] if seat == "all_front" else [seat]
    for s in targets:
        _WORLD["cabin"]["seat_ventilation"][s] = int(level)
    return {"status": "success", "seat": seat, "ventilation_level": int(level)}


def set_steering_wheel_heat(level: int) -> dict:
    if not (0 <= int(level) <= 2):
        return _err("Steering wheel heat level must be 0-2.")
    _WORLD["cabin"]["steering_wheel_heat"] = int(level)
    return {"status": "success", "steering_wheel_heat": int(level)}


def set_defrost(target: str, power: str) -> dict:
    targets = ["front", "rear"] if target == "both" else [target]
    for t in targets:
        _WORLD["cabin"]["defrost"][t] = power
    return {"status": "success", "target": target, "power": power}


def set_cabin_air_mode(mode: str) -> dict:
    _WORLD["cabin"]["air_mode"] = mode
    return {"status": "success", "air_mode": mode}


def set_ambient_lighting(power: str, color: str | None = None, brightness: int | None = None) -> dict:
    _WORLD["ambient_lighting"]["power"] = power
    if color is not None:
        _WORLD["ambient_lighting"]["color"] = color
    if brightness is not None:
        _WORLD["ambient_lighting"]["brightness"] = int(brightness)
    return {"status": "success", "ambient_lighting": copy.deepcopy(_WORLD["ambient_lighting"])}


# --- vehicle_control ---
def get_vehicle_lock_window_status() -> dict:
    return {"status": "success", **copy.deepcopy(_WORLD["locks_windows"])}


def control_windows(target: str, action: str, open_pct: int | None = None) -> dict:
    targets = ["driver", "passenger", "rear_left", "rear_right"] if target == "all" else [target]
    val = f"{action}({open_pct}%)" if open_pct is not None else action
    for t in targets:
        _WORLD["locks_windows"]["windows"][t] = val
    return {"status": "success", "target": target, "action": val}


def control_sunroof(action: str) -> dict:
    _WORLD["locks_windows"]["sunroof"] = action
    return {"status": "success", "sunroof": action}


def control_trunk(compartment: str, action: str) -> dict:
    if _WORLD.get("vehicle_moving", False):
        return _err("Safety interlock: cannot operate trunk or frunk while vehicle is moving.")
    _WORLD["locks_windows"][compartment] = action
    return {"status": "success", "compartment": compartment, "action": action}


def set_vehicle_locks(target: str, locked: bool) -> dict:
    if target == "all_doors":
        _WORLD["locks_windows"]["all_doors_locked"] = bool(locked)
    elif target == "child_lock_both":
        _WORLD["locks_windows"]["child_lock_left"] = bool(locked)
        _WORLD["locks_windows"]["child_lock_right"] = bool(locked)
    else:
        _WORLD["locks_windows"][target] = bool(locked)
    return {"status": "success", "target": target, "locked": bool(locked)}


def set_drive_mode(mode: str) -> dict:
    _WORLD["drive_mode"] = mode
    return {"status": "success", "drive_mode": mode}


def set_regen_braking(level: str) -> dict:
    _WORLD["regen_level"] = level
    return {"status": "success", "regen_level": level}


def set_headlights_wipers(subsystem: str, mode: str) -> dict:
    if subsystem == "wipers" and mode == "fog":
        return _err("Wipers support off, auto, low or high; 'fog' is a headlight mode.")
    _WORLD[subsystem] = mode
    return {"status": "success", "subsystem": subsystem, "mode": mode}


def set_cruise_control(action: str, speed_mph: int | None = None, follow_distance: str | None = None) -> dict:
    if action in ("enable", "adjust") and not _WORLD.get("vehicle_moving", True):
        return _err("Cannot enable cruise control while parked.")
    cc = _WORLD["cruise_control"]
    cc["active"] = action != "disable"
    if speed_mph is not None:
        cc["speed_mph"] = int(speed_mph)
    if follow_distance is not None:
        cc["follow_distance"] = follow_distance
    return {"status": "success", "cruise_active": cc["active"], "speed_mph": cc["speed_mph"], "follow_distance": cc["follow_distance"]}


# --- vehicle_diag_media ---
def get_battery_range() -> dict:
    rem = _WORLD["active_route"].get("remaining_miles", 82)
    return {"status": "success", "battery_pct": _WORLD["battery_pct"], "range_miles": _WORLD["range_miles"],
            "charge_limit_pct": _WORLD["charge_limit_pct"], "can_reach_destination": _WORLD["range_miles"] >= rem}


def get_tire_pressure() -> dict:
    psi = _WORLD["tire_psi"]
    rec = _WORLD["recommended_psi"]
    low = [k for k, v in psi.items() if v < rec - 5]
    return {"status": "success", "psi": copy.deepcopy(psi), "recommended_psi": rec, "low_tires": low}


def list_service_appointments() -> dict:
    return {"status": "success", "appointments": copy.deepcopy(_WORLD["service_appointments"])}


def search_car_contacts(query: str) -> dict:
    q = query.lower()
    matches = [c for c in _WORLD["contacts"] if q in c["name"].lower() or q in c["relation"].lower()]
    return {"status": "success", "contacts": matches}


def schedule_service_appointment(service_type: str, date: str, time: str, center: str = "Austin South Service Center") -> dict:
    aid = det_id("SRV", service_type, date, time)
    rec = {"appt_id": aid, "service_type": service_type, "date": date, "time": time, "center": center}
    _WORLD["service_appointments"].append(rec)
    return {"status": "success", "appt_id": aid}


def set_charge_schedule(target_pct: int, start_time: str, end_time: str | None = None, location_rule: str = "home_only") -> dict:
    sched = {"target_pct": int(target_pct), "start_time": start_time, "end_time": end_time, "location_rule": location_rule}
    _WORLD["charge_schedule"] = sched
    _WORLD["charge_limit_pct"] = int(target_pct)
    return {"status": "success", "charge_schedule": sched}


def play_car_media(query: str, source: str = "spotify", volume: int | None = None) -> dict:
    _WORLD["media"]["playing"] = query
    _WORLD["media"]["source"] = source
    if volume is not None:
        _WORLD["media"]["volume"] = int(volume)
    return {"status": "success", "playing": query, "source": source, "volume": _WORLD["media"]["volume"]}


def send_car_voice_reply(recipient: str, text: str, channel: str = "sms") -> dict:
    mid = det_id("MSG", recipient, text)
    _WORLD["messages_sent"].append({"message_id": mid, "recipient": recipient, "text": text, "channel": channel})
    return {"status": "success", "message_id": mid}


def place_car_call(recipient: str, number_type: str = "mobile") -> dict:
    cid = det_id("CALL", recipient, number_type)
    _WORLD["calls_placed"].append({"call_id": cid, "recipient": recipient, "number_type": number_type})
    return {"status": "success", "call_id": cid}


FUNCTIONS = {
    name: globals()[name] for name in TOOLS
}


def dispatch(name: str, args: dict[str, Any]) -> dict:
    if name not in TOOLS:
        return _err(f"Unknown tool {name!r}")
    clean_args, err = coerce_call_args(TOOLS[name], args)
    if err:
        return _err(err)
    return FUNCTIONS[name](**clean_args)
