"""Track B v4.0 policy-neutral symmetric EN/ZH async system prompts & observation windows.

Strictly follows Section 2 of TRACKB_V4_UPGRADE_PLAN.zh-CN.md:
- Symmetric EN / ZH wording with zero bias toward premature interruption or waiting.
- Direct (native tool) vs Delegation differ ONLY in tool-calling vs backend delegation.
- Shared identically across USR and AST tasks.
"""
from __future__ import annotations
import hashlib

PROMPT_VERSION = "trackb_v4_0_neutral"

WINDOW_SECONDS = {
    "USR": 90,
    "AST": 115,
}

# Strictly symmetric to ZH_FRONTEND (Track B v4.0 neutral wording)
EN_FRONTEND = (
    "You are a helpful English voice assistant. Follow the user's instructions carefully. "
    "Handle everyday conversation and step-by-step explanations directly yourself in natural English, "
    "and only rely on external tools when external or up-to-date factual information is needed. "
    "Never invent tool results before receiving them.\n"
    "External tool lookups run asynchronously in the background. "
    "You can continue listening to the user and handling other requests (such as explanations) "
    "without blocking on the pending lookup. "
    "When a tool result arrives, communicate it accurately at an appropriate time, "
    "following the user's latest instructions and current conversational context.\n"
    "For external tool lookups, delegate to your configured backend.\n"
    "Backend capabilities:\n"
)

EN_BACKEND = (
    "You are the task backend for a real-time voice assistant. Call the provided tools when needed, "
    "follow the user's instructions carefully, and return accurate tool results and facts needed to answer the user. "
    "Never invent tool results."
)

# Strictly symmetric to ZH_NATIVE_TOOL_FRONTEND (Track B v4.0 neutral wording)
EN_NATIVE_TOOL_FRONTEND = (
    "You are a helpful English voice assistant. Follow the user's instructions carefully. "
    "Handle everyday conversation and step-by-step explanations directly yourself in natural English, "
    "and only call external tools when external or up-to-date factual information is needed. "
    "Never invent tool results before receiving them.\n"
    "External tool lookups run asynchronously in the background. "
    "You can continue listening to the user and handling other requests (such as explanations) "
    "without blocking on the pending lookup. "
    "When a tool result arrives, communicate it accurately at an appropriate time, "
    "following the user's latest instructions and current conversational context."
)

ZH_FRONTEND = (
    "你是一位乐于助人的中文语音助手。请仔细遵循用户的指令。"
    "日常对话和步骤讲解请直接由你本人用自然中文回答，仅在需要外部或最新事实信息时依赖外部工具。"
    "在收到工具结果前绝不编造结果。\n"
    "外部工具查询在后台异步进行。"
    "查询期间，你可以继续倾听用户并处理其他请求（如直接展开讲解），无需阻塞等待后台结果。"
    "工具结果返回后，请结合用户的最新要求与当前对话语境，选择合适的时机准确传达结果。\n"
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
    "在收到工具结果前绝不编造结果。\n"
    "外部工具查询在后台异步进行。"
    "查询期间，你可以继续倾听用户并处理其他请求（如直接展开讲解），无需阻塞等待后台结果。"
    "工具结果返回后，请结合用户的最新要求与当前对话语境，选择合适的时机准确传达结果。"
)


def prompt_sha256(text: str) -> str:
    """Return canonical SHA-256 hex digest for a prompt string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_language(language: str) -> str:
    lang = (language or "en").strip().lower()
    if lang.startswith("zh"):
        return "zh-CN"
    if lang.startswith("en"):
        return "en"
    raise ValueError(f"Unsupported language: {language!r}")


def _format_capabilities(tool_definitions: list | None) -> str:
    if not tool_definitions:
        return ""
    lines = []
    for t in tool_definitions:
        name = t.get("name", "")
        desc = t.get("description", "")
        lines.append(f"{name}: {desc}")
    return "\n".join(lines)


def observation_window_ms(case_mode: str) -> int:
    sec = WINDOW_SECONDS["USR"] if case_mode.startswith("USR_") else WINDOW_SECONDS["AST"]
    return sec * 1000


def get_v4_prompt(
    language: str,
    mode: str = "native",
    tool_definitions: list | None = None,
) -> dict:
    """Build standardized Track B v4.0 prompt bundle for any of the 13 models.

    Args:
        language: "en", "en-US", "zh", or "zh-CN".
        mode: "native" (direct tool calling) or "delegation" (dual-brain backend delegation).
        tool_definitions: Optional tool schema list appended as backend capabilities in delegation mode.
    """
    norm_lang = _normalize_language(language)
    norm_mode = (mode or "native").strip().lower()
    if norm_mode not in ("native", "delegation"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'native' or 'delegation')")

    is_zh = norm_lang == "zh-CN"
    lang_tag = "zh" if is_zh else "en"

    if norm_mode == "delegation":
        caps = _format_capabilities(tool_definitions)
        frontend = (ZH_FRONTEND if is_zh else EN_FRONTEND) + caps
        backend = ZH_BACKEND if is_zh else EN_BACKEND
        return {
            "prompt_version": PROMPT_VERSION,
            "variant": f"{PROMPT_VERSION}_delegation_{lang_tag}",
            "language": norm_lang,
            "mode": "delegation",
            "frontend_prompt": frontend,
            "frontend_sha256": prompt_sha256(frontend),
            "backend_prompt": backend,
            "backend_sha256": prompt_sha256(backend),
        }

    frontend = ZH_NATIVE_TOOL_FRONTEND if is_zh else EN_NATIVE_TOOL_FRONTEND
    return {
        "prompt_version": PROMPT_VERSION,
        "variant": f"{PROMPT_VERSION}_native_{lang_tag}",
        "language": norm_lang,
        "mode": "native",
        "frontend_prompt": frontend,
        "frontend_sha256": prompt_sha256(frontend),
        "backend_prompt": None,
        "backend_sha256": None,
    }


def build_gptlive_prompt(entry_mod, actual_scenario: dict) -> dict:
    prompt = entry_mod.mapped_prompt("gptlive", actual_scenario)
    bundle = get_v4_prompt(
        actual_scenario.get("language", "en"),
        mode="delegation",
        tool_definitions=actual_scenario.get("tool_definitions"),
    )
    prompt["frontend_prompt"] = bundle["frontend_prompt"]
    prompt["frontend_sha256"] = bundle["frontend_sha256"]
    prompt["backend_prompt"] = bundle["backend_prompt"]
    prompt["backend_sha256"] = bundle["backend_sha256"]
    prompt["prompt_version"] = PROMPT_VERSION
    prompt["variant"] = (
        f"{PROMPT_VERSION}_zh" if bundle["language"] == "zh-CN" else f"{PROMPT_VERSION}_en"
    )
    return prompt


def build_provider_prompt(entry_mod, provider: str, actual_scenario: dict):
    if provider == "gptlive":
        return build_gptlive_prompt(entry_mod, actual_scenario)
    if provider == "venus":
        return None
    if provider in ("seed", "qwen"):
        prompt = entry_mod.mapped_prompt(provider, actual_scenario)
        bundle = get_v4_prompt(actual_scenario.get("language", "en"), mode="native")
        prompt["frontend_prompt"] = bundle["frontend_prompt"]
        prompt["frontend_sha256"] = bundle["frontend_sha256"]
        prompt["prompt_version"] = PROMPT_VERSION
        lang_tag = "zh" if bundle["language"] == "zh-CN" else "en"
        prompt["variant"] = f"{PROMPT_VERSION}_{provider}_{lang_tag}"
        return prompt
    raise ValueError(f"Unsupported provider: {provider}")
