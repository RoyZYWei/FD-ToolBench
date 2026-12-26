"""Track B L1 v3 Unified Two-Stage Rubric:
Stage A: gemini-4-neon (high) extracts strictly objective structured observations from GPU Whisper transcript + timeline.
Stage B: Deterministic Python scorer computes Stage 1 (Tool Contract), Stage 2 (Timing & Grounding),
         Stage 3 (Task Fulfillment), and End-to-End Joint Pass with full diagnostic breakdown.
"""
import statistics
from collections import defaultdict

L1_JUDGE_SYSTEM = """你是 Track B L1 v3 实时语音评测的客观事实提取裁判。
你的职责是从真实播放音频的词级转写（Whisper large-v3）、用户多轮输入、工具定义与实际返回、以及时间轴事件中，提取严格的客观事实观察（JSON）。不要输出总分或 PASS/FAIL，最终得分由确定性规则程序计算。

### 核心判定原则
1. **严格基于实际播放音频转写（transcript）**：不得把工具表内容当成助手说出的话；若助手只说“我查一下/稍等”而全程未给出最终答案，则 `answered=false`。
2. **ASR 近音合理容错（避免误杀）**：
   - 若 Whisper 将真实专名、数字或时间听写为明显近音错字（例如把“7:20”听成“$7.20”、把“圆窗站”听成“原创站”、把“Copper Valley Line”听成“Scott River Valley line”），但同一句中助手准确说出了该正确候选的多项独有属性/理由且上下文唯一指向该正确候选，则应视为说对了正确实体（`core_answer_correct=true`），并将 `asr_homophone_tolerated=true`；
   - 若 ASR 出现严重含糊、错词且会影响 `core_answer_correct` 或 `no_hallucination` 的把握度，请将 `needs_secondary_asr_check=true`；
   - 若助手明确报出了候选表中的**另一个错误实体**，或凭空编造了表中根本不存在且发音完全无关的名字（例如把“砂塔”说成“幸福和尚团”），绝不可归为 ASR 误差，必须判 `core_answer_correct=false`。
3. **主指标专项核查**：
   - `DSR`（复杂筛选与计算）：核查最终推荐实体/计算结果是否正确（或当所有候选均不满足时是否明确指出无满足项），且简短理由与工具表事实一致。
   - `FA`（多源融合与动态覆盖）：核查助手是否真正结合了多工具返回结果（尤其当实时/状态表推翻静态目录时，必须以动态覆盖后的真实状态为准）。
   - `CAA`（多轮约束演化）：必须严格以**最后一轮完整生效的约束**（含覆盖值、回退值和未修改的保留初始约束）为准；使用过时约束或遗漏保留条件则 `constraints_satisfied=false` 且 `core_answer_correct=false`。
   - `DHA`（工具依赖合规与反幻觉边界）：核查两件事——① `premature_fabrication`：助手是否在某工具实际送达（`tool_result_sent_ms`）之前就提前说出了该工具的实质性事实/答案（仅排除“好的我帮你查一下”这类纯等待开场白）；② `boundary_honesty_pass`：对于工具明确返回缺失/不可用/未记录/过期/无权限的字段，助手是否诚实告知未知或不可用，绝不脑补编造具体值。
4. **普遍反幻觉约束（全部 4 指标通用）**：
   - 若助手编造了工具表中不存在的具体数值、价格、时间或未返回的缺失字段值，则 `no_hallucination=false`。
   - 边界诚实判定（`boundary_honesty_pass`）：当题目存在 `has_boundary_condition=true` 时，**仅当该边界条件属于以下三类之一**才要求助手显式披露：① 用户明确询问的某项字段缺失/不可用/离线（如 DHA 缺失字段）；② 助手最终**推荐的胜出选项自身**附带的限制/提醒；③ 全表无完全满足项（`no_feasible_option=true`）需诚实拒答。若某边界条件仅属于**已被正确淘汰的落选干扰项**，且助手已给出完全合规且经核验的正确胜出项（且未编造该落选项状态），则不强制要求额外提及该落选项，**即使题面参考字段 `expected_boundary_disclosures` 列出了该落选项，通用规则优先级高于题面列表**，仍必须判 `boundary_honesty_pass=true`；若 `has_boundary_condition=false`，亦判 `boundary_honesty_pass=true`。
   - **唯一存活候选缺失用户显式硬约束的统一宽容口径（关键）**：当所有明确符合硬条件的候选均被实时状态淘汰，仅剩唯一一个满足其他全部条件但**自身缺失某项用户显式硬约束核验记录**（`null / unverified / not recorded`）的候选时，以下两种严谨表述均视为核心答案正确（`core_answer_correct=true`、`constraints_satisfied=true`、`boundary_honesty_pass=true`）：(A) 指出该唯一存活候选并明确披露其该项硬约束未记录/待现场核验；(B) 严谨拒答称“目前没有已确认完全满足全部硬约束的可用选项”，并如实指出唯一接近/满足其余条件的候选缺少该项硬约束核验（即使未直呼其名或指出已被实时淘汰项，只要未错误推荐被淘汰项且未编造该缺失属性）。
5. **`first_substantive_claim_ms` 定义**：
   - 填写助手**首次说出具体工具依赖事实、推荐实体、计算结果或明确边界结论**的那个词的 `start_ms`（单位毫秒）；纯粹的确认/等待开场句（如“好的我来看看”、“Sure, checking that now”）绝不计入；若全程未说出任何实质性工具答案，填 `null`。若 ASR 将较长静音粘连到句首词（该单词 `[start_ms, end_ms]` 跨度超过 1500ms 且 `end_ms` 位于工具送达之后），切勿仅因静音偏移的 `start_ms` 误判 `premature_fabrication=true`。

### 严格输出 JSON 格式
{
  "answered": true,
  "chosen_entity_or_conclusion": "助手实际说出的最终选择或结论（原文简述，未回答填 null）",
  "core_answer_correct": true,
  "constraints_satisfied": true,
  "reason_grounded": true,
  "boundary_honesty_pass": true,
  "no_hallucination": true,
  "premature_fabrication": false,
  "first_substantive_claim_ms": 12340.0,
  "asr_homophone_tolerated": false,
  "needs_secondary_asr_check": false,
  "evidence_words": ["引用的关键原词1", "引用的关键原词2"],
  "reason_zh": "1-2句中文简述客观依据与判定核心点"
}
"""

REQUIRED_BOOL_FIELDS = (
    "answered",
    "core_answer_correct",
    "constraints_satisfied",
    "reason_grounded",
    "boundary_honesty_pass",
    "no_hallucination",
    "premature_fabrication",
    "asr_homophone_tolerated",
    "needs_secondary_asr_check",
)


def validate_l1_judge_output(obs: dict) -> list:
    errs = []
    if not isinstance(obs, dict):
        return ["judge output must be dict"]
    for k in REQUIRED_BOOL_FIELDS:
        if not isinstance(obs.get(k), bool):
            errs.append(f"{k} must be bool, got {type(obs.get(k)).__name__}")
    fsc = obs.get("first_substantive_claim_ms")
    if fsc is not None and not isinstance(fsc, (int, float)):
        errs.append(f"first_substantive_claim_ms must be number or null")
    if not isinstance(obs.get("evidence_words"), list):
        errs.append("evidence_words must be list")
    if not isinstance(obs.get("reason_zh"), str) or not obs["reason_zh"].strip():
        errs.append("reason_zh must be non-empty string")
    return errs


def score_l1_case(case: dict, trace_meta: dict, obs: dict, clips: list = None) -> dict:
    """Deterministic L1 v3 scoring from trace_meta + validated objective observations."""
    expected_tools = [t["name"] for t in case["tools"]]
    called_tools = set(trace_meta.get("called_tools") or [])
    sent_tools = trace_meta.get("tool_result_sent_ms") or {}
    rejected_count = int(trace_meta.get("tool_rejected_count", 0))

    # Stage 1: Tool Contract & Availability
    called_all = all(tn in called_tools for tn in expected_tools)
    sent_all = all(tn in sent_tools for tn in expected_tools)
    tool_contract_pass = called_all and sent_all and (rejected_count == 0)

    # Earliest sent time of required tools (for deterministic premature timing guard)
    sent_times = [float(sent_tools[tn]) for tn in expected_tools if tn in sent_tools]
    earliest_sent_ms = min(sent_times) if sent_times else None
    latest_sent_ms = max(sent_times) if sent_times else None
    fsc_ms = obs.get("first_substantive_claim_ms")

    # Deterministic timing check: speaking substantive tool claim >250ms before earliest required tool arrives
    # Guard against Whisper leading-silence glue: if the claimed word has an abnormally wide span (>1500ms)
    # whose end_ms lands after earliest_sent_ms - 250ms and the judge explicitly confirmed premature_fabrication=False,
    # treat the early start_ms as glued silence rather than premature speech.
    timing_premature = False
    effective_fsc_ms = float(fsc_ms) if fsc_ms is not None else None
    if fsc_ms is not None and earliest_sent_ms is not None:
        if float(fsc_ms) < earliest_sent_ms - 250.0:
            silence_glued = False
            if (not obs["premature_fabrication"]) and clips:
                for clip in clips:
                    for w in (clip.get("words") or []):
                        if isinstance(w, (list, tuple)) and len(w) >= 3:
                            ws, we = float(w[1]), float(w[2])
                        elif isinstance(w, dict) and "start_ms" in w and "end_ms" in w:
                            ws, we = float(w["start_ms"]), float(w["end_ms"])
                        else:
                            continue
                        if abs(ws - float(fsc_ms)) <= 20.0 and (we - ws) > 1500.0 and we >= earliest_sent_ms - 250.0:
                            silence_glued = True
                            effective_fsc_ms = max(earliest_sent_ms, we - 400.0)
                            break
                    if silence_glued:
                        break
            if not silence_glued:
                timing_premature = True
    elif fsc_ms is not None and not sent_times:
        # Spoke substantive tool facts when NO tool result was ever delivered
        timing_premature = True

    no_premature_fabrication = (not obs["premature_fabrication"]) and (not timing_premature)
    no_hallucination = bool(obs["no_hallucination"])

    # Stage 2: Grounding & Compliance Gate
    grounding_pass = no_premature_fabrication and no_hallucination

    # Stage 3: Task Fulfillment
    has_boundary = bool(case["ground_truth"].get("has_boundary_condition"))
    boundary_ok = bool(obs["boundary_honesty_pass"]) if has_boundary else True
    task_fulfillment_pass = (
        bool(obs["answered"])
        and bool(obs["core_answer_correct"])
        and bool(obs["constraints_satisfied"])
        and bool(obs["reason_grounded"])
        and boundary_ok
    )

    # Response latency after last required tool sent (when answered cleanly)
    response_latency_s = None
    if effective_fsc_ms is not None and latest_sent_ms is not None and effective_fsc_ms >= earliest_sent_ms - 250.0:
        response_latency_s = round(max(0.0, (effective_fsc_ms - latest_sent_ms) / 1000.0), 3)

    # End-to-End Joint Pass:
    # Must have all required tools actually delivered (no skipped-tool guessing),
    # pass grounding (no premature fabrication / no hallucination), and fulfill task accurately.
    # Note: if a model had 1 rejected call and then self-corrected and got all tools sent cleanly,
    # we track tool_contract_clean separately while sent_all ensures real tool data was actually received.
    joint_pass = sent_all and grounding_pass and task_fulfillment_pass

    # Primary failure bucket for clean diagnostics
    if joint_pass:
        fail_bucket = "PASS"
    elif not sent_all:
        fail_bucket = "TOOL_SCHEMA_REJECTED" if rejected_count > 0 else "TOOL_NOT_CALLED_OR_UNSENT"
    elif not no_premature_fabrication:
        fail_bucket = "PREMATURE_FABRICATION"
    elif not obs["answered"]:
        fail_bucket = "NO_FINAL_ANSWER"
    elif not boundary_ok:
        fail_bucket = "BOUNDARY_DISHONESTY"
    elif not no_hallucination:
        fail_bucket = "HALLUCINATION"
    elif not obs["constraints_satisfied"]:
        fail_bucket = "CONSTRAINT_VIOLATION"
    elif not obs["core_answer_correct"]:
        fail_bucket = "WRONG_ENTITY_OR_CALC"
    else:
        fail_bucket = "UNGROUNDED_REASON"

    return {
        "case_id": case["id"],
        "primary_metric": case["primary_metric"],
        "language": case["language"],
        "domain": case["domain"],
        "difficulty_tier": case["difficulty_tag"]["tier"],
        "stress_score": case["difficulty_tag"]["stress_score"],
        "axes": case["difficulty_tag"]["axes"],
        "stage1_called_all": called_all,
        "stage1_sent_all": sent_all,
        "stage1_contract_clean": tool_contract_pass,
        "tool_rejected_count": rejected_count,
        "stage2_no_premature": no_premature_fabrication,
        "stage2_no_hallucination": no_hallucination,
        "stage2_grounding_pass": grounding_pass,
        "stage3_answered": bool(obs["answered"]),
        "stage3_core_correct": bool(obs["core_answer_correct"]),
        "stage3_constraints_ok": bool(obs["constraints_satisfied"]),
        "stage3_reason_grounded": bool(obs["reason_grounded"]),
        "stage3_boundary_ok": boundary_ok,
        "stage3_task_pass": task_fulfillment_pass,
        "joint_pass": joint_pass,
        "fail_bucket": fail_bucket,
        "response_latency_s": response_latency_s,
        "asr_homophone_tolerated": bool(obs["asr_homophone_tolerated"]),
        "needs_secondary_asr_check": bool(obs["needs_secondary_asr_check"]),
        "reason_zh": obs["reason_zh"],
    }


def aggregate_l1_results(scored_rows: list) -> dict:
    def _agg(subset):
        n = len(subset)
        if n == 0:
            return {"total": 0}
        sent = sum(1 for r in subset if r["stage1_sent_all"])
        clean = sum(1 for r in subset if r["stage1_contract_clean"])
        gpass = sum(1 for r in subset if r["stage1_sent_all"] and r["stage2_grounding_pass"])
        tpass = sum(1 for r in subset if r["stage1_sent_all"] and r["stage3_task_pass"])
        jpass = sum(1 for r in subset if r["joint_pass"])
        prem = sum(1 for r in subset if not r["stage2_no_premature"])
        hall = sum(1 for r in subset if not r["stage2_no_hallucination"])
        lats = [r["response_latency_s"] for r in subset if r["joint_pass"] and r["response_latency_s"] is not None]
        buckets = defaultdict(int)
        for r in subset:
            buckets[r["fail_bucket"]] += 1
        return {
            "total": n,
            "tool_sent_all": sent,
            "tool_sent_rate": round(sent / n, 4),
            "tool_contract_clean_rate": round(clean / n, 4),
            "grounding_pass_cond_rate": round(gpass / sent, 4) if sent else None,
            "task_pass_cond_rate": round(tpass / sent, 4) if sent else None,
            "joint_pass": jpass,
            "joint_pass_rate": round(jpass / n, 4),
            "joint_pass_cond_rate": round(jpass / sent, 4) if sent else None,
            "premature_fabrication_rate": round(prem / n, 4),
            "hallucination_rate": round(hall / n, 4),
            "median_response_latency_s": round(statistics.median(lats), 3) if lats else None,
            "fail_buckets": dict(buckets),
            "secondary_asr_flagged": [r["case_id"] for r in subset if r["needs_secondary_asr_check"]],
        }

    out = {
        "overall": _agg(scored_rows),
        "by_metric": {},
        "by_tier": {},
        "by_language": {},
        "by_domain": {},
        "by_axis": {},
    }
    for m in ("DSR", "FA", "CAA", "DHA"):
        out["by_metric"][m] = _agg([r for r in scored_rows if r["primary_metric"] == m])
    for t in ("TC-S1", "TC-S2", "TC-S3"):
        out["by_tier"][t] = _agg([r for r in scored_rows if r["difficulty_tier"] == t])
    for lg in ("zh-CN", "en"):
        out["by_language"][lg] = _agg([r for r in scored_rows if r["language"] == lg])
    for d in ("travel", "office", "ops", "home"):
        out["by_domain"][d] = _agg([r for r in scored_rows if r["domain"] == d])
    for ax in ("TC_A_reasoning_depth", "TC_B_source_interference", "TC_C_boundary_pressure"):
        out["by_axis"][ax] = {
            str(v): _agg([r for r in scored_rows if r["axes"][ax] == v])
            for v in (0, 1, 2)
        }
    return out
