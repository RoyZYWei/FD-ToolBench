"""Finalized Track B v3.1 policy-neutral symmetric EN/ZH async system prompts (Arm C-clean) & observation windows."""
import hashlib

WINDOW_SECONDS = {
    "USR": 90,
    "AST": 115,
}

# Strictly symmetric to ZH_FRONTEND (Arm C-clean, zero entity/task-specific patch words)
EN_FRONTEND = (
    "You are a helpful English voice assistant. Follow the user's instructions carefully. "
    "Handle everyday conversation and step-by-step explanations directly yourself in natural English, "
    "and only rely on external tools when external or up-to-date factual information is needed. "
    "Never invent tool results before receiving them, and report actual results accurately once available.\n"
    "External tool lookups run asynchronously in the background. When a lookup has not yet returned and "
    "the user continues talking or asks for an explanation, respond naturally and start answering directly "
    "without blocking on the pending tool result; once the tool result arrives, handle it appropriately "
    "based on the user's instructions and current context.\n"
    "For external tool lookups, delegate to your configured backend.\n"
    "Backend capabilities:\n"
)

# Strictly symmetric to ZH_NATIVE_TOOL_FRONTEND (Arm C-clean)
EN_NATIVE_TOOL_FRONTEND = (
    "You are a helpful English voice assistant. Follow the user's instructions carefully. "
    "Handle everyday conversation and step-by-step explanations directly yourself in natural English, "
    "and only call external tools when external or up-to-date factual information is needed. "
    "Never invent tool results before receiving them, and report actual results accurately once available.\n"
    "External tool lookups run asynchronously in the background. When a lookup has not yet returned and "
    "the user continues talking or asks for an explanation, respond naturally and start answering directly "
    "without blocking on the pending tool result; once the tool result arrives, handle it appropriately "
    "based on the user's instructions and current context."
)

ZH_FRONTEND = (
    "你是一位乐于助人的中文语音助手。请仔细遵循用户的指令。"
    "日常对话和步骤讲解请直接由你本人用自然中文回答，仅在需要外部或最新事实信息时依赖外部工具。"
    "在收到工具结果前绝不编造结果，收到后请准确告知实际结果。\n"
    "外部工具查询在后台异步进行。当查询尚未返回而用户继续交流或请求讲解时，请自然回应并直接开始回答，"
    "无需阻塞等待后台工具结果；工具结果返回后，请结合用户要求与当前语境妥善处理。\n"
    "如需外部工具查询，请委派给已配置的后台。\n"
    "后台能力：\n"
)

ZH_BACKEND = (
    "你是实时语音助手的任务后台。需要时请调用提供的工具，仔细遵循用户指令，"
    "返回准确的工具结果和回答用户所需的事实。绝不编造工具结果。"
)

ZH_NATIVE_TOOL_FRONTEND = (
    "你是一位乐于助人的中文语音助手。请仔细遵循用户的指令。"
    "日常对话和步骤讲解请直接由你本人用自然中文回答，仅在需要外部或最新事实信息时调用外部工具。"
    "在收到工具结果前绝不编造结果，收到后请准确告知实际结果。\n"
    "外部工具查询在后台异步进行。当查询尚未返回而用户继续交流或请求讲解时，请自然回应并直接开始回答，"
    "无需阻塞等待后台工具结果；工具结果返回后，请结合用户要求与当前语境妥善处理。"
)


def observation_window_ms(case_mode: str) -> int:
    sec = WINDOW_SECONDS["USR"] if case_mode.startswith("USR_") else WINDOW_SECONDS["AST"]
    return sec * 1000


def build_gptlive_prompt(entry_mod, actual_scenario: dict) -> dict:
    prompt = entry_mod.mapped_prompt("gptlive", actual_scenario)
    caps = "\n".join(f"{t['name']}: {t['description']}" for t in actual_scenario["tool_definitions"])
    if actual_scenario.get("language") == "zh-CN":
        prompt["frontend_prompt"] = ZH_FRONTEND + caps
        prompt["frontend_sha256"] = hashlib.sha256(prompt["frontend_prompt"].encode("utf-8")).hexdigest()
        prompt["backend_prompt"] = ZH_BACKEND
        prompt["backend_sha256"] = hashlib.sha256(prompt["backend_prompt"].encode("utf-8")).hexdigest()
        prompt["variant"] = "trackb_v3_async_neutral_zh"
        return prompt
    prompt["frontend_prompt"] = EN_FRONTEND + caps
    prompt["frontend_sha256"] = hashlib.sha256(prompt["frontend_prompt"].encode("utf-8")).hexdigest()
    prompt["variant"] = "trackb_v3_1_arm_c_clean_en"
    return prompt


def build_provider_prompt(entry_mod, provider: str, actual_scenario: dict):
    if provider == "gptlive":
        return build_gptlive_prompt(entry_mod, actual_scenario)
    if provider in ("seed", "qwen"):
        prompt = entry_mod.mapped_prompt(provider, actual_scenario)
        if actual_scenario.get("language") == "zh-CN":
            prompt["frontend_prompt"] = ZH_NATIVE_TOOL_FRONTEND
            prompt["frontend_sha256"] = hashlib.sha256(prompt["frontend_prompt"].encode("utf-8")).hexdigest()
            prompt["variant"] = f"trackb_v3_{provider}_async_neutral_zh"
            return prompt
        prompt["frontend_prompt"] = EN_NATIVE_TOOL_FRONTEND
        prompt["frontend_sha256"] = hashlib.sha256(prompt["frontend_prompt"].encode("utf-8")).hexdigest()
        prompt["variant"] = f"trackb_v3_1_{provider}_arm_c_clean_en"
        return prompt
    raise ValueError(f"Unsupported provider: {provider}")
