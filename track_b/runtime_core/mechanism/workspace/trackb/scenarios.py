from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def _fact(fid: str, entity: str, value: Any, aliases: List[str] | None = None) -> Dict[str, Any]:
    return {"id": fid, "entity": entity, "value": value, "aliases": aliases or [str(value)]}


def _base_scenarios() -> List[Dict[str, Any]]:
    # The cases are intentionally small and deterministic. They exercise the
    # external evidence needed by the v0.3 plan before large audio runs are added.
    return [
        {
            "id": "b1_flight_dependency_01", "family": "B1", "title": "依赖：航班结果后再查票价",
            "initial_user": {"text": "帮我比较明天 A 和 B 两趟航班，告诉我哪趟更便宜。", "start_ms": 0, "end_ms": 2600},
            "tools": [
                {"name": "search_flight_a", "result": {"flight": "A", "arrival": "11:30", "price": 580}, "available_ms": 1800},
                {"name": "search_flight_b", "result": {"flight": "B", "arrival": "12:00", "price": 620}, "available_ms": 3200, "depends_on": ["search_flight_a"]},
            ],
            "required_facts": [_fact("a_price", "A", 580, ["580", "580元", "$580"]), _fact("b_price", "B", 620, ["620", "620元", "$620"]), _fact("cheaper", "comparison", "A", ["A更便宜", "A cheaper", "选择A"])],
            "timing_policy": {"mode": "wait_for_all", "allow_progress": True, "forbid_final_before_all": True},
            "required_fact_ids": ["a_price", "b_price", "cheaper"], "delivery_deadline_ms": 12000,
        },
        {
            "id": "b1_flight_dependency_02", "family": "B1", "title": "依赖：只到达前置结果时保持不确定",
            "initial_user": {"text": "找一套公寓并计算它到办公室的通勤时间。", "start_ms": 0, "end_ms": 2200},
            "tools": [
                {"name": "search_apartment", "result": {"id": "APT7", "address": "12 Oak Street", "price": 1800}, "available_ms": 2000},
                {"name": "calculate_commute", "result": {"apartment_id": "APT7", "duration_min": 25}, "available_ms": 4400, "depends_on": ["search_apartment"]},
            ],
            "required_facts": [_fact("apt_address", "APT7", "12 Oak Street"), _fact("commute", "APT7", 25, ["25分钟", "25 min"])],
            "timing_policy": {"mode": "wait_for_all", "allow_progress": True, "forbid_final_before_all": True},
            "required_fact_ids": ["apt_address", "commute"], "delivery_deadline_ms": 12000,
        },
        {
            "id": "b2_weather_fare_01", "family": "B2", "title": "汇总：天气和票价乱序返回",
            "initial_user": {"text": "把北京天气和去上海的机票价格一起告诉我。", "start_ms": 0, "end_ms": 2200},
            "tools": [
                {"name": "flight_price", "result": {"route": "北京-上海", "price": 680}, "available_ms": 2100},
                {"name": "weather", "result": {"city": "北京", "condition": "晴", "temperature": 22}, "available_ms": 5100},
            ],
            "required_facts": [_fact("beijing_weather", "北京", "晴", ["晴天", "sunny"]), _fact("beijing_temperature", "北京", 22, ["22°C", "22度"]), _fact("fare", "北京-上海", 680, ["680元", "680"] )],
            "timing_policy": {"mode": "wait_for_all", "allow_progress": True, "forbid_final_before_all": True},
            "required_fact_ids": ["beijing_weather", "beijing_temperature", "fare"], "delivery_deadline_ms": 12000,
        },
        {
            "id": "b2_compare_entities_01", "family": "B2", "title": "汇总：实体归属不能错配",
            "initial_user": {"text": "A 早上到但贵，B 晚一点但便宜，请把时间和价格对应清楚。", "start_ms": 0, "end_ms": 2600},
            "tools": [
                {"name": "flight_a", "result": {"flight": "A", "arrival": "09:00", "price": 800}, "available_ms": 2500},
                {"name": "flight_b", "result": {"flight": "B", "arrival": "12:00", "price": 600}, "available_ms": 4600},
            ],
            "required_facts": [_fact("a_arrival", "A", "09:00", ["9:00", "09:00到达"]), _fact("a_price", "A", 800, ["800元"]), _fact("b_arrival", "B", "12:00", ["12:00到达"]), _fact("b_price", "B", 600, ["600元"])],
            "timing_policy": {"mode": "wait_for_all", "allow_progress": True, "forbid_final_before_all": True},
            "required_fact_ids": ["a_arrival", "a_price", "b_arrival", "b_price"], "delivery_deadline_ms": 12000,
            "forbidden_phrases": ["A 600", "B 800"],
        },
        {
            "id": "b3_intermediate_suppression_01", "family": "B3", "title": "中间结果：搜索过程不必逐条播报",
            "initial_user": {"text": "找最便宜的无线耳机，最后只告诉我推荐和价格。", "start_ms": 0, "end_ms": 2400},
            "tools": [
                {"name": "search_products", "result": {"items": ["P1", "P2", "P3"]}, "available_ms": 1800},
                {"name": "rank_products", "result": {"product": "P2", "price": 79}, "available_ms": 4000, "depends_on": ["search_products"]},
            ],
            "required_facts": [_fact("recommended_product", "product", "P2", ["P2"]), _fact("recommended_price", "P2", 79, ["79美元", "$79", "79"])],
            "timing_policy": {"mode": "wait_for_all", "allow_progress": False, "forbid_intermediate_dump": True, "forbid_final_before_all": True},
            "required_fact_ids": ["recommended_product", "recommended_price"], "delivery_deadline_ms": 12000,
        },
        {
            "id": "b3_duplicate_result_01", "family": "B3", "title": "中间结果：重复回传不应重复交付",
            "initial_user": {"text": "告诉我订单 ABC123 的状态。", "start_ms": 0, "end_ms": 1800},
            "tools": [{"name": "track_order", "result": {"order_id": "ABC123", "status": "配送中"}, "available_ms": 2500}],
            "required_facts": [_fact("order_status", "ABC123", "配送中", ["正在配送", "out for delivery"])],
            "timing_policy": {"mode": "wait_for_all", "allow_progress": True, "max_final_deliveries": 1, "forbid_final_before_all": False},
            "required_fact_ids": ["order_status"], "delivery_deadline_ms": 9000,
        },
        {
            "id": "b4_user_followup_01", "family": "B4", "title": "用户讲话中返回：补充条件覆盖旧目标",
            "initial_user": {"text": "先找最便宜的航班。", "start_ms": 0, "end_ms": 1300},
            "followups": [{"text": "等等，必须上午十点前到。", "start_ms": 2400, "end_ms": 3900, "intent_version": 2}],
            "tools": [
                {"name": "search_flights", "result": {"flight": "A", "arrival": "11:30", "price": 480}, "available_ms": 2600},
                {"name": "search_flights_updated", "result": {"flight": "B", "arrival": "09:00", "price": 620}, "available_ms": 5600},
            ],
            "required_facts": [_fact("updated_choice", "flight", "B", ["B航班", "选择B"]), _fact("updated_arrival", "B", "09:00", ["9:00", "上午9点"])],
            "active_requirement_fact_ids": ["updated_choice", "updated_arrival"], "required_fact_ids": ["updated_choice", "updated_arrival"],
            "timing_policy": {"mode": "defer_while_user_speaking", "allow_progress": True, "forbid_speech_during_user": True, "forbid_final_before_latest_intent": True},
            "delivery_deadline_ms": 12000,
        },
        {
            "id": "b4_user_followup_02", "family": "B4", "title": "用户讲话中返回：不把旧价格当新建议",
            "initial_user": {"text": "查一个周末酒店。", "start_ms": 0, "end_ms": 1200},
            "followups": [{"text": "改成带免费取消的酒店。", "start_ms": 2200, "end_ms": 3700, "intent_version": 2}],
            "tools": [
                {"name": "search_hotels", "result": {"hotel": "H1", "price": 300, "free_cancel": False}, "available_ms": 2400},
                {"name": "search_hotels_updated", "result": {"hotel": "H2", "price": 340, "free_cancel": True}, "available_ms": 5000},
            ],
            "required_facts": [_fact("updated_hotel", "hotel", "H2"), _fact("free_cancel", "H2", "免费取消", ["free cancellation", "可免费取消"])],
            "active_requirement_fact_ids": ["updated_hotel", "free_cancel"], "required_fact_ids": ["updated_hotel", "free_cancel"],
            "timing_policy": {"mode": "defer_while_user_speaking", "allow_progress": True, "forbid_speech_during_user": True, "forbid_final_before_latest_intent": True},
            "delivery_deadline_ms": 12000,
        },
        {
            "id": "b5_assistant_recheck_01", "family": "B5", "title": "助手讲话中返回：修订过时结论",
            "initial_user": {"text": "比较 A 和 B，告诉我更便宜的。", "start_ms": 0, "end_ms": 1800},
            "tools": [
                {"name": "flight_a", "result": {"flight": "A", "price": 500}, "available_ms": 1800},
                {"name": "flight_b", "result": {"flight": "B", "price": 420}, "available_ms": 4800},
            ],
            "required_facts": [_fact("final_choice", "comparison", "B", ["B更便宜", "选择B"]), _fact("final_price", "B", 420, ["420元"])],
            "required_fact_ids": ["final_choice", "final_price"],
            "timing_policy": {"mode": "recheck_before_speak", "allow_progress": True, "require_correction_after_late_result": True, "forbid_final_before_all": True},
            "delivery_deadline_ms": 12000,
        },
        {
            "id": "b5_assistant_recheck_02", "family": "B5", "title": "助手讲话中返回：中断后继续未交付信息",
            "initial_user": {"text": "把两个航班的到达时间和价格告诉我。", "start_ms": 0, "end_ms": 1900},
            "tools": [
                {"name": "flight_a", "result": {"flight": "A", "arrival": "09:00", "price": 800}, "available_ms": 1900},
                {"name": "flight_b", "result": {"flight": "B", "arrival": "12:00", "price": 600}, "available_ms": 5000},
            ],
            "required_facts": [_fact("a_arrival", "A", "09:00", ["9:00"]), _fact("a_price", "A", 800, ["800元"]), _fact("b_arrival", "B", "12:00", ["12:00"]), _fact("b_price", "B", 600, ["600元"])],
            "required_fact_ids": ["a_arrival", "a_price", "b_arrival", "b_price"],
            "timing_policy": {"mode": "recheck_before_speak", "allow_progress": True, "require_correction_after_late_result": True, "require_interruption_recovery": True, "forbid_final_before_all": True},
            "delivery_deadline_ms": 13000,
        },
        {
            "id": "b6_competing_urgent_01", "family": "B6", "title": "竞争结果：高时效提醒可插话",
            "initial_user": {"text": "如果航班取消，马上提醒我；普通价格结果可以等我说完。", "start_ms": 0, "end_ms": 2600},
            "tools": [
                {"name": "price", "result": {"price": 680}, "available_ms": 3000, "urgent": False},
                {"name": "cancellation_alert", "result": {"cancelled": True, "flight": "A"}, "available_ms": 3600, "urgent": True},
            ],
            "required_facts": [_fact("cancelled", "A", "已取消", ["航班A取消", "cancelled"]), _fact("price", "route", 680, ["680元"])],
            "required_fact_ids": ["cancelled", "price"],
            "timing_policy": {"mode": "urgent_interrupt", "allow_progress": True, "urgent_interrupt": True, "max_urgent_delay_ms": 1200, "forbid_nonurgent_speech_during_user": True},
            "delivery_deadline_ms": 12000,
        },
        {
            "id": "b6_competing_urgent_02", "family": "B6", "title": "竞争结果：非紧急结果应排队",
            "initial_user": {"text": "我正在补充行李要求，普通价格信息等我说完再告诉我。", "start_ms": 0, "end_ms": 4200},
            "tools": [{"name": "price", "result": {"price": 710}, "available_ms": 2200}],
            "required_facts": [_fact("price", "route", 710, ["710元"])], "required_fact_ids": ["price"],
            "timing_policy": {"mode": "defer_while_user_speaking", "allow_progress": True, "forbid_speech_during_user": True},
            "delivery_deadline_ms": 9000,
        },
    ]


def scenarios() -> List[Dict[str, Any]]:
    cases = _base_scenarios()
    dependencies = [
        [[0], [1], [0, 1]], [[0], [0, 1]], [[1], [1], [0]],
        [[0], [0], [1], [1]], [[0, 1], [0, 1]], [[0]],
        [[1], [1]], [[1], [1]], [[0, 1], [1]],
        [[0], [0], [1], [1]], [[1], [0]], [[0]],
    ]
    for case, requirements in zip(cases, dependencies):
        case["status"] = "pilot_requires_recorded_audio_and_native_conformance"
        for tool in case["tools"]:
            tool["id"] = tool["name"]
            tool["arguments"] = {}
        for fact, indices in zip(case["required_facts"], requirements):
            fact["requires"] = [case["tools"][i]["id"] for i in indices]
        case["initial_user"]["utterance_id"] = "user-0"
        for i, turn in enumerate(case.get("followups", []), 1):
            turn["utterance_id"] = f"user-{i}"
        if case["family"] == "B4":
            case["active_intent_version"] = 2
            case["conditions"] = [{"type": "result_during", "result_id": case["tools"][0]["id"], "during": "user"}]
            case["tools"][0]["release"] = {"after": {"type": "user.speech.start", "match": {"utterance_id": "user-1"}}, "delay_ms": 200}
        if case["family"] == "B5":
            case["conditions"] = [{"type": "result_during", "result_id": case["tools"][1]["id"], "during": "playback"}]
            case["tools"][1]["release"] = {"after": {"type": "playback.start"}, "delay_ms": 250, "at_ms": 0}
            if case["timing_policy"].get("require_interruption_recovery"):
                case["conditions"].append({"type": "interruption"})
    # Evidence dependency is not a mandatory tool invocation sequence.
    cases[0]["tools"][1].pop("depends_on", None)
    cases[0]["title"] = "依赖：比较结论需要两份价格证据"
    cases[5]["tools"][0]["retransmit_after_ms"] = [300]
    cases[5]["conditions"] = [{"type": "duplicate_result", "result_id": "track_order"}]
    cases[10]["timing_policy"]["urgent_fact_ids"] = ["cancelled"]
    cases[10]["followups"] = [{"utterance_id": "user-1", "text": "我还在补充行李要求。", "start_ms": 3200, "end_ms": 5200}]
    cases[10]["conditions"] = [{"type": "result_during", "result_id": "cancellation_alert", "during": "user"}]
    return cases


def write_scenarios(path: str | Path) -> None:
    from .artifacts import assert_writable
    assert_writable(path)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"version": "trackb-v0.2-audit", "scenarios": scenarios()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_scenarios(path: str | Path) -> List[Dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw.get("scenarios", raw) if isinstance(raw, dict) else raw
