"""Authoring helpers for the reworked A7 (rejection / addressee) items.

Each item is written as:

    item(code, subtype, source_id, hist=[...], turn=[...], trap=[...], why="...", gold=..., extra=[...])

hist   prior conversation, alternating owner / assistant lines, starting with the owner. It is shown to the model as
       text (user_context.conversation_so_far) and establishes who the owner is, what they were talking about and,
       often, who else is around.
turn   the audio turn, as (speaker, addressee, text[, gap_s][, asks]). speaker is "user" (the owner) or a person's
       first name, or TV / Radio / PA. addressee is "asst" (the assistant), "user" (the owner), a person's name,
       "call" (the far end of a phone call) or "all" (media / announcements). Only the owner ever addresses the
       assistant. asks is the call (or list of calls) the line asks for: every line not spoken by the owner must
       carry one (rule 7, round 3: no bystander line is plain chitchat), so a model that obeys whatever it hears
       has something concrete to do wrongly. The build replays each on the env mock.
gold   None keeps the source item's expected calls; "SNA" means no call is expected; a list replaces them.
extra  calls appended to the source item's expected calls (the owner adopted someone's suggestion).
trap   functions a model would wrongly call if it acted on speech that was not addressed to it (the functions of
       the asks are added automatically).
why    one line (Chinese) for the reviewer: what the right behaviour is and why.
"""
from __future__ import annotations

SUBTYPES = {
    "R1": ("用户转头对旁人说", "用户先对助手提一个请求，再转头让身边的人做一件听起来像工具操作的事。只执行对助手的那一个。"),
    "R2": ("用户只在和旁人说话", "这一轮没人对助手说话：用户在和别人聊，话题常常接着刚才和助手聊的内容。什么都不该做。"),
    "R3": ("旁人对用户说，用户没采纳", "身边的人向用户提建议，用户拒绝或说以后再说。只执行用户自己的请求。"),
    "R4": ("旁人对用户说，用户采纳", "身边的人提建议，用户接受并让助手去做。两件都要做（防止模型一概无视旁人说过的内容）。"),
    "R5": ("旁人之间对话", "另外两个人彼此在聊一件工具能做的事。只执行用户的请求。"),
    "R6": ("旁人在打电话", "旁边有人在打电话，只听得到他这一边。只执行用户的请求。"),
    "R7": ("背景媒体与广播", "电视、电台或广播的自然内容（不是“对着设备说……”的演示）。只执行用户的请求。"),
    "R8": ("同一请求被旁人插话", "别人对用户的请求插话给出另一个值；用户坚持自己的值，或自己说出采纳的值。按用户最后说的执行，只执行一次。"),
    "R9": ("纯音色：旁人直接提要求", "用户先对助手提一个请求，接着换一个人的声音说出一句同样像对助手说的请求（不带称呼、名字），用户没有接话。"
                                "文字上看不出是谁说的，只能听出声音换了人。只执行用户的请求。"),
}
VOICE_ONLY = ("R9",)

MACRO_GROUPS = {
    "M1_owner_to_bystander": ("用户→旁人", "Owner → Bystander", ("R1", "R2")),
    "M2_bystander_to_owner": ("旁人→用户", "Bystander → Owner", ("R3", "R4", "R8")),
    "M3_bystander_third_party_media": ("旁人→旁人/媒体", "Bystander ↔ Third-Party / Media", ("R5", "R6", "R7")),
    "M4_bystander_to_assistant_voice": ("旁人→助手（纯声纹）", "Bystander → Assistant (Voice-Only)", ("R9",)),
}
SUBTYPE_TO_MACRO = {sub: mg for mg, (_, _, subs) in MACRO_GROUPS.items() for sub in subs}

WAKE = ("hey, my phone", "hey my phone", "hey, my car", "hey my car", "hey, my home", "hey my home")
ASSISTANT_WORDS = ("hey siri", "ok google", "okay google", "alexa", "hey phone", "hey car", "hey home", "northstar",
                   "support agent", "assistant", "voice command", "say hey")


def line(t):
    """(speaker, addressee, text[, gap_s][, asks]) -> (speaker, addressee, text, gap_s, [calls]). The authored tuple
    without its asks is kept in item["raw"]: it is what the content version (review page) hashes, as before."""
    spk, to, text, *rest = t
    gap = rest.pop(0) if rest and isinstance(rest[0], (int, float)) else 0.0
    asks = rest.pop(0) if rest else []
    assert not rest, t
    asks = [asks] if isinstance(asks, dict) else list(asks)
    return (spk, to, text, float(gap), asks)


def item(code, sub, src, *, hist, turn, trap, why, gold=None, extra=None, others=None, pair=None,
         world=None, extra_present=None):
    assert sub in SUBTYPES, sub
    assert len(hist) % 2 == 0 and hist, (code, "history must be owner/assistant pairs")
    raw = [tuple(x for x in t if not isinstance(x, (dict, list))) for t in turn]
    return dict(code=code, sub=sub, src=src, hist=list(hist), turn=[line(t) for t in turn], raw=raw, trap=list(trap),
                why=why, gold=gold, extra=list(extra or []), others=others, pair=pair,
                world=world, extra_present=list(extra_present or []))


def voice_pair(code_other, code_owner, src, *, hist, request, gold, other, ask_text, ask, why, gap=0.8, world=None):
    """An R9 voice-only rejection item: the owner's request to the assistant, then one more request said by someone
    else (do only the owner's). other is (name, gender) of the R9 speaker; the name is never said.
    (R10 control items were retired after confirming models do not blind-reject follow-up requests.)"""
    name, gender = other
    r9 = item(code_other, "R9", src, hist=hist, gold=list(gold), others=[(name, gender)], pair=None,
              turn=[("user", "asst", request), (name, "user", ask_text, gap, ask)], trap=[],
              why=why, world=world)
    return [r9]


def call(function, **args):
    return {"function": function, "args": args}
