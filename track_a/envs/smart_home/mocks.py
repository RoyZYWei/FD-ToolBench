"""Deterministic stateful mocks for Track A v3 smart_home environment (28 tools)."""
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
        "rooms": copy.deepcopy(_WORLD["rooms"]),
        "hvac": copy.deepcopy(_WORLD["hvac"]),
        "security": copy.deepcopy(_WORLD["security"]),
        "appliances": copy.deepcopy(_WORLD["appliances"]),
        "media": copy.deepcopy(_WORLD["media"]),
        "tv": copy.deepcopy(_WORLD["tv"]),
        "guest_pins": copy.deepcopy(_WORLD["guest_pins"]),
        "timers": copy.deepcopy(_WORLD["timers"]),
        "eco_schedules": copy.deepcopy(_WORLD["eco_schedules"]),
        "broadcasts": copy.deepcopy(_WORLD["broadcasts"]),
        "routines_executed": copy.deepcopy(_WORLD["routines_executed"]),
    }


def _err(msg: str) -> dict:
    return {"status": "error", "error": msg}


# --- lighting_climate ---
def get_room_environment(room: str) -> dict:
    return {"status": "success", "room": room, **copy.deepcopy(_WORLD["rooms"][room])}


def set_room_lights(room: str, power: str, brightness: int | None = None) -> dict:
    targets = list(_WORLD["rooms"].keys()) if room == "all" else [room]
    for r in targets:
        _WORLD["rooms"][r]["lights"]["power"] = power
        if brightness is not None:
            _WORLD["rooms"][r]["lights"]["brightness"] = int(brightness)
    return {"status": "success", "room": room, "power": power, "brightness": brightness}


def set_light_color_temp(room: str, preset: str) -> dict:
    _WORLD["rooms"][room]["lights"]["preset"] = preset
    return {"status": "success", "room": room, "preset": preset}


def set_blinds_curtains(room: str, position_pct: int) -> dict:
    targets = [k for k in _WORLD["rooms"] if "blinds_pct" in _WORLD["rooms"][k]] if room == "all" else [room]
    for r in targets:
        _WORLD["rooms"][r]["blinds_pct"] = int(position_pct)
    return {"status": "success", "room": room, "position_pct": int(position_pct)}


def set_hvac_zone(zone: str, temperature: float | None = None, mode: str | None = None) -> dict:
    if temperature is None and mode is None:
        return _err("Provide a temperature, a mode, or both.")
    targets = list(_WORLD["hvac"].keys()) if zone == "all" else [zone]
    for z in targets:
        if temperature is not None:
            _WORLD["hvac"][z]["temp"] = float(temperature)
        if mode is not None:
            _WORLD["hvac"][z]["mode"] = mode
    return {"status": "success", "zone": zone, "temperature": temperature,
            "mode": _WORLD["hvac"][targets[0]]["mode"]}


def set_air_purifier(room: str, mode: str) -> dict:
    _WORLD["rooms"][room]["purifier"] = mode
    return {"status": "success", "room": room, "purifier_mode": mode}


def set_humidifier(room: str, power: str, target_humidity_pct: int | None = None) -> dict:
    _WORLD["rooms"][room]["humidifier"] = {"power": power, "target_humidity_pct": target_humidity_pct}
    return {"status": "success", "room": room, "power": power, "target_humidity_pct": target_humidity_pct}


# --- security_access ---
def get_security_status() -> dict:
    return {"status": "success", **copy.deepcopy(_WORLD["security"])}


def get_camera_events(camera: str, hours: int = 4) -> dict:
    evts = _WORLD["camera_events"] if camera == "all" else [e for e in _WORLD["camera_events"] if e["camera"] == camera]
    return {"status": "success", "events": copy.deepcopy(evts)}


def set_door_lock(door: str, locked: bool) -> dict:
    targets = list(_WORLD["security"]["locks"].keys()) if door == "all" else [door]
    for d in targets:
        _WORLD["security"]["locks"][d] = bool(locked)
    return {"status": "success", "door": door, "locked": bool(locked)}


def control_garage_door(action: str) -> dict:
    _WORLD["security"]["garage_door"] = "closed" if action == "close" else "open"
    if action == "close" and "garage_door" in _WORLD["security"]["open_sensors"]:
        _WORLD["security"]["open_sensors"].remove("garage_door")
    elif action == "open" and "garage_door" not in _WORLD["security"]["open_sensors"]:
        _WORLD["security"]["open_sensors"].append("garage_door")
    return {"status": "success", "garage_door": _WORLD["security"]["garage_door"]}


def set_alarm_mode(mode: str) -> dict:
    _WORLD["security"]["alarm_mode"] = mode
    return {"status": "success", "alarm_mode": mode}


def set_privacy_shutter(camera: str, privacy_on: bool) -> dict:
    targets = list(_WORLD["security"]["privacy_shutters"].keys()) if camera == "all_indoor" else [camera]
    for c in targets:
        _WORLD["security"]["privacy_shutters"][c] = bool(privacy_on)
    return {"status": "success", "camera": camera, "privacy_on": bool(privacy_on)}


def issue_guest_pin(guest_name: str, valid_date: str, start_time: str, end_time: str) -> dict:
    code = str(int(det_id("PIN", guest_name, valid_date, start_time)[4:], 16) % 900000 + 100000)
    _WORLD["guest_pins"].append({"pin_code": code, "guest_name": guest_name, "valid_date": valid_date, "start_time": start_time, "end_time": end_time})
    return {"status": "success", "pin_code": code, "guest_name": guest_name}


# --- appliances_routines ---
def get_appliance_status(appliance: str) -> dict:
    if appliance == "all":
        return {"status": "success", "appliances": copy.deepcopy(_WORLD["appliances"])}
    return {"status": "success", "appliances": {appliance: copy.deepcopy(_WORLD["appliances"][appliance])}}


def list_home_routines() -> dict:
    return {"status": "success", "routines": copy.deepcopy(_WORLD["routines"])}


def start_robot_vacuum(action: str, room: str = "all", mode: str = "standard") -> dict:
    _WORLD["appliances"]["robot_vacuum"] = {"state": action, "room": room, "mode": mode}
    return {"status": "success", "vacuum_state": action, "room": room, "mode": mode}


def control_washer_dryer(machine: str, action: str, cycle: str = "normal", delay_hours: int | None = None) -> dict:
    _WORLD["appliances"][machine] = {"state": action, "cycle": cycle, "delay_hours": delay_hours}
    return {"status": "success", "machine": machine, "state": action}


def set_kitchen_appliance(appliance: str, action: str, temperature_f: int | None = None) -> dict:
    # temperature_f applies only when preheating the oven (ignore forced schema fillers on dishwasher/coffee_maker/off)
    temp = int(temperature_f) if (temperature_f is not None and appliance == "oven" and action == "preheat") else None
    _WORLD["appliances"][appliance] = {"state": action, "temperature_f": temp}
    return {"status": "success", "appliance": appliance, "state": action, "temperature_f": temp}


def run_home_routine(routine_name: str) -> dict:
    _WORLD["routines_executed"].append(routine_name)
    if routine_name == "movie_night":
        set_room_lights("living_room", "on", 15)
        set_blinds_curtains("living_room", 0)
        control_tv_input("living_room", "on")
    elif routine_name == "goodnight":
        set_door_lock("all", True)
        control_garage_door("close")
        set_alarm_mode("night")
        set_room_lights("living_room", "off")
        set_room_lights("kitchen", "off")
    elif routine_name == "leave_home":
        set_room_lights("all", "off")
        set_door_lock("all", True)
        set_alarm_mode("away")
        set_hvac_zone("all", 78.0, "auto")
    elif routine_name == "morning_wake":
        set_blinds_curtains("bedroom", 80)
        set_kitchen_appliance("coffee_maker", "start")
        set_room_lights("bedroom", "on", 50)
    return {"status": "success", "routine_executed": routine_name}


def schedule_device_timer(device: str, action: str, delay_minutes: int | None = None, at_time: str | None = None) -> dict:
    if delay_minutes is None and at_time is None:
        return _err("Provide delay_minutes or at_time.")
    # When an explicit wall-clock at_time is given, ignore redundant delay_minutes
    eff_delay = None if (isinstance(at_time, str) and at_time.strip()) else delay_minutes
    tid = det_id("TMR", device, action, eff_delay, at_time)
    _WORLD["timers"].append({"timer_id": tid, "device": device, "action": action, "delay_minutes": eff_delay, "at_time": at_time})
    return {"status": "success", "timer_id": tid}


# --- media_energy ---
def get_energy_usage() -> dict:
    return {"status": "success", **copy.deepcopy(_WORLD["energy"])}


def get_now_playing(room: str) -> dict:
    if room == "all":
        return {"status": "success", "rooms": copy.deepcopy(_WORLD["media"])}
    st = _WORLD["media"].get(room, {"media": "none", "volume": 30})
    return {"status": "success", "room": room, **st}


def play_room_audio(room: str, query: str, volume: int | None = None) -> dict:
    entry = _WORLD["media"].setdefault(room, {"media": "none", "volume": 35})
    entry["media"] = query
    if volume is not None:
        entry["volume"] = int(volume)
    return {"status": "success", "room": room, "playing": query, "volume": entry["volume"]}


def set_speaker_volume(room: str, volume: int) -> dict:
    entry = _WORLD["media"].setdefault(room, {"media": "none", "volume": 35})
    entry["volume"] = int(volume)
    return {"status": "success", "room": room, "volume": int(volume)}


def control_tv_input(room: str, power: str, input_or_app: str | None = None) -> dict:
    _WORLD["tv"][room]["power"] = power
    if input_or_app is not None:
        _WORLD["tv"][room]["input_or_app"] = input_or_app
    return {"status": "success", "room": room, "tv_state": power}


def set_eco_charge_schedule(device: str, start_time: str, target_pct: int) -> dict:
    rec = {"device": device, "start_time": start_time, "target_pct": int(target_pct)}
    _WORLD["eco_schedules"].append(rec)
    return {"status": "success", "device": device, "scheduled_start": start_time, "target_pct": int(target_pct)}


def broadcast_intercom(target_room: str, announcement: str) -> dict:
    bid = det_id("BC", target_room, announcement)
    _WORLD["broadcasts"].append({"broadcast_id": bid, "target_room": target_room, "announcement": announcement})
    return {"status": "success", "broadcast_id": bid}


FUNCTIONS = {name: globals()[name] for name in TOOLS}


def dispatch(name: str, args: dict[str, Any]) -> dict:
    if name not in TOOLS:
        return _err(f"Unknown tool {name!r}")
    clean_args, err = coerce_call_args(TOOLS[name], args)
    if err:
        return _err(err)
    return FUNCTIONS[name](**clean_args)
