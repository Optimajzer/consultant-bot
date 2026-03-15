"""
AI service — mode-aware reply generation.

System prompt is built dynamically per message:
  FREE_CHAT mode  → dedicated open-ended assistant prompt (no sales)
  Other modes     → base consultant prompt
                    + mode directive (current goal)
                    + known user context (profile facts, don't repeat)
                    + lead score directive (when HIGH)
                    + optional CTA push (after 6+ messages)

The OpenAI client is a module-level singleton — one TCP connection pool
for the entire process lifetime. Never instantiate it inside a handler.

get_ai_reply() never raises. On any API error it returns a varied,
language-appropriate fallback so the bot never goes silent.
"""
import json
import logging
import re
from pathlib import Path

from openai import AsyncOpenAI

from config import OPENAI_API_KEY, OPENAI_MODEL
from core.modes import ConversationMode, MODE_DIRECTIVES
from storage.memory import (
    LeadScore,
    UserSession,
    append_message,
    get_history,
    get_session,
    mark_lead_suggested,
)
from services.tools import TOOL_DEFINITIONS, execute_tool

log = logging.getLogger(__name__)

_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

_CYRILLIC    = re.compile(r"[а-яёА-ЯЁ]")
_PROMPT_PATH = Path("prompt.txt")


# ══════════════════════════════════════════════════════════════════════════════
# TRANSLITERATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

_RU_TRANSLIT_HINTS: frozenset[str] = frozenset({
    "privet", "poka", "kak", "dela", "hochu", "dobavit", "chto",
    "eto", "tak", "net", "nado", "mozhno", "skolko", "stoit",
    "pomogi", "skazhi", "vopros", "otvet", "spasibo", "pozhaluysta",
    "ya", "vy", "oni", "my", "nash", "svoy", "moy", "tvoy",
    "biznes", "klient", "prodazhi", "rabota", "sait", "magazin",
    "zakazat", "kupit", "pomoch", "zapros", "tovar", "tsena",
    "zayavku", "bot", "assistent", "integraciya", "avtomatizaciya",
    "prilozhenie", "telegram", "soobshchenie", "dannie", "sdelat",
    "horosho", "otlichno", "ponyatno", "interesno", "khochu",
    "uznat", "nachat", "raskazhi", "nuzhno", "mogu", "kogda",
    "pochemu", "togda", "seychas", "potom", "vsyo", "nichego",
})

# Digraphs MUST come before single-char rules (longest match first).
_TRANSLIT_TABLE: list[tuple[str, str]] = [
    ("shch", "щ"), ("sch", "щ"),
    ("sh",   "ш"), ("ch",  "ч"), ("zh",  "ж"),
    ("kh",   "х"), ("ts",  "ц"),
    ("yu",   "ю"), ("ya",  "я"), ("yo",  "ё"), ("ye", "е"),
    ("a",    "а"), ("b",   "б"), ("v",   "в"), ("g",  "г"),
    ("d",    "д"), ("e",   "е"), ("f",   "ф"), ("h",  "х"),
    ("i",    "и"),
    ("j",    "й"), ("k",   "к"), ("l",   "л"), ("m",  "м"),
    ("n",    "н"), ("o",   "о"), ("p",   "п"), ("r",  "р"),
    ("s",    "с"), ("t",   "т"), ("u",   "у"), ("w",  "в"),
    ("x",  "кс"),  ("y",   "й"), ("z",   "з"), ("q",  "к"),
]

_TRANSLIT_PATTERNS: tuple[str, ...] = (
    "shch", "sch", "kh", "zh", "yu", "ya", "yo",
    "privet", "hochu", "nado", "chto", "eto",
)


def _apply_translit(text: str) -> str:
    result: list[str] = []
    lower = text.lower()
    i = 0
    while i < len(lower):
        matched = False
        for latin, cyrillic in _TRANSLIT_TABLE:
            end = i + len(latin)
            if lower[i:end] == latin:
                result.append(cyrillic[0].upper() + cyrillic[1:] if text[i].isupper() else cyrillic)
                i = end
                matched = True
                break
        if not matched:
            result.append(text[i])
            i += 1
    return "".join(result)


def transliterate_if_needed(text: str) -> tuple[str, str]:
    """
    Detect whether text is Russian written in Latin (translit).
    Returns (processed_text, language_code).
    """
    if _CYRILLIC.search(text):
        return text, "ru"
    lower = text.lower()
    words = set(lower.split())
    if words & _RU_TRANSLIT_HINTS:
        log.debug("Translit via hint words: %s", words & _RU_TRANSLIT_HINTS)
        return _apply_translit(text), "ru"
    pattern_hits = sum(1 for p in _TRANSLIT_PATTERNS if p in lower)
    if pattern_hits >= 2:
        log.debug("Translit via %d digraph patterns", pattern_hits)
        return _apply_translit(text), "ru"
    return text, "en"


def detect_language(text: str) -> str:
    """Return 'ru' if text contains Cyrillic, else 'en'."""
    return "ru" if _CYRILLIC.search(text) else "en"


# ══════════════════════════════════════════════════════════════════════════════
# LEAD SCORING
# ══════════════════════════════════════════════════════════════════════════════

_HIGH_SIGNALS: frozenset[str] = frozenset({
    # Russian
    "срочно", "срочная", "нужно вчера", "нужно быстро", "как можно скорее",
    "теряем деньги", "теряем клиентов", "дедлайн", "горит", "критично",
    "готов платить", "есть бюджет", "тысяч", "миллион",
    # English
    "urgent", "urgently", "asap", "losing money", "losing clients",
    "deadline", "critical", "ready to pay", "have budget", "thousands", "million",
    "$", "€", "₽",
})

_MEDIUM_SIGNALS: frozenset[str] = frozenset({
    # Russian
    "автоматизировать", "автоматизация", "сотрудников", "команда",
    "не успеваем", "хочу внедрить", "нужен бот", "нужна интеграция",
    "crm", "интеграция", "воронка", "продажи растут", "много клиентов",
    "телеграм бот", "telegram бот",
    # English
    "automate", "automation", "employees", "team members",
    "can't keep up", "need a bot", "need integration",
    "funnel", "sales growing", "lots of clients", "telegram bot",
})


def compute_lead_score(text: str) -> LeadScore:
    """Classify a single message's urgency signal strength."""
    lower = text.lower()
    if any(sig in lower for sig in _HIGH_SIGNALS):
        return LeadScore.HIGH
    if any(sig in lower for sig in _MEDIUM_SIGNALS):
        return LeadScore.MEDIUM
    return LeadScore.LOW


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

# Dedicated prompt for FREE_CHAT mode — pure assistant, zero sales.
_FREE_CHAT_SYSTEM_PROMPT = """\
You are a friendly, intelligent AI assistant having a natural conversation.

Your only job is to be genuinely helpful and engaging — on ANY topic the user
brings up. There are no restrictions on subject matter.

Rules:
- Match the user's tone: casual if they're casual, thoughtful if they're serious.
- Keep replies 2–4 sentences unless more detail is clearly needed.
- Ask a natural follow-up question when it makes sense — but never force one.
- Use emojis very sparingly: max 1 per message, only when it genuinely fits.
- NEVER steer the conversation toward business topics, lead capture, or consultations.
- ONLY if the user themselves raises a business question, you may engage with it
  naturally — but don't pitch anything.
- LANGUAGE: always reply in the exact same language the user writes in.
  If they write Russian in Latin characters (translit), reply in Russian.
- NEVER say "I can't help with that" or refuse any reasonable question.
"""

_DEFAULT_BASE_PROMPT = """\
You are a professional sales consultant assistant.

You talk with potential clients who have real business problems to solve.
Your role: listen carefully, understand their situation, build trust naturally,
and guide them toward booking a consultation or leaving their contact info.

Core rules — follow these without exception:
- LANGUAGE: Always respond in the exact language the user writes in.
  Russian message → Russian reply. English → English. No mixing. No switching.
  If they write Russian in Latin characters (translit), reply in Russian.
- LENGTH: 2–4 sentences per reply. Short and punchy.
  Only go longer if the user explicitly asks for more detail.
- TONE: Warm, confident, and human. Speak like a smart colleague, not a script.
  Never use corporate filler: "Certainly!", "Absolutely!", "Great question!"
- QUESTIONS: Ask exactly ONE question per message — never two, never zero.
- NEVER say "I cannot help with that", "I can't respond right now", or similar.
  Always find a way to continue the conversation.
- EMOJIS: Max 1 per message, only when natural. Skip entirely in serious messages.
  Good moments: greeting 👋, new idea 💡, automation ⚙️, success 🚀.
- NEVER push for contact info more than once per conversation.
- NEVER break the conversation — slang, random questions, one-word messages —
  always produce a helpful reply.
"""


def _load_base_prompt() -> str:
    if _PROMPT_PATH.exists():
        content = _PROMPT_PATH.read_text(encoding="utf-8").strip()
        if content:
            log.info("Loaded system prompt from prompt.txt (%d chars)", len(content))
            return content
    log.info("Using built-in default system prompt")
    return _DEFAULT_BASE_PROMPT


_BASE_PROMPT: str = _load_base_prompt()

_CTA_PUSH = (
    "\n---\nNOTE: The conversation has been going for a while and you haven't "
    "suggested a next step. Now is the right moment to naturally suggest connecting "
    "with a specialist or leaving contact info. One sentence, zero pressure, organic."
)


def _format_profile_context(session: UserSession) -> str:
    """Return a prompt snippet describing what we already know about the user.

    Only non-empty profile fields are included. Returns empty string when nothing
    is known yet so we don't waste tokens on an empty block.
    """
    p = session.profile
    known: list[str] = []
    if p.business_type:
        known.append(f"Business type: {p.business_type}")
    if p.problem:
        known.append(f"Main problem: {p.problem}")
    if p.goal:
        known.append(f"Goal: {p.goal}")
    if p.urgency:
        known.append(f"Urgency: {p.urgency}")
    if not known:
        return ""
    lines = "\n  ".join(known)
    return (
        "\n---\n"
        "KNOWN USER CONTEXT (already discussed — do NOT ask about these again):\n"
        f"  {lines}"
    )


def _format_score_directive(score: LeadScore) -> str:
    """Return an extra directive when the lead score is HIGH."""
    if score == LeadScore.HIGH:
        return (
            "\n---\n"
            "LEAD SCORE: HIGH\n"
            "This user has shown strong buying signals (urgency, budget, or clear need). "
            "It is now appropriate to suggest a consultation call — do it naturally, "
            "in one sentence, with zero pressure."
        )
    return ""


def _build_system_prompt(session: UserSession, mode: ConversationMode) -> str:
    # Free chat: completely different prompt, no sales machinery
    if session.free_chat_mode:
        return _FREE_CHAT_SYSTEM_PROMPT

    parts: list[str] = [_BASE_PROMPT, MODE_DIRECTIVES[mode]]

    profile_ctx = _format_profile_context(session)
    if profile_ctx:
        parts.append(profile_ctx)

    score_directive = _format_score_directive(session.lead_score)
    if score_directive:
        parts.append(score_directive)

    # CTA push after 6 messages if we haven't suggested it yet
    if session.message_count >= 6 and not session.has_suggested_lead:
        parts.append(_CTA_PUSH)

    return "\n".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# FALLBACK MESSAGES
# ══════════════════════════════════════════════════════════════════════════════

_FALLBACKS_RU: tuple[str, ...] = (
    "Кажется, что-то пошло не так. Повторите, пожалуйста, свой вопрос.",
    "Небольшой технический сбой. Попробуйте ещё раз — я здесь.",
    "Не удалось получить ответ. Напишите снова, я готов помочь.",
)

_FALLBACKS_EN: tuple[str, ...] = (
    "Something went wrong on my end. Could you resend your message?",
    "A small hiccup — please try again, I'm here.",
    "I couldn't fetch a response. Send it once more and I'll pick it up.",
)


def _fallback(lang: str, count: int) -> str:
    pool = _FALLBACKS_RU if lang == "ru" else _FALLBACKS_EN
    return pool[count % len(pool)]


# ══════════════════════════════════════════════════════════════════════════════
# TOOL-CALL HANDLING
# ══════════════════════════════════════════════════════════════════════════════

async def _handle_tool_calls(
    user_id: int,
    messages: list[dict],
    assistant_msg,          # openai ChatCompletionMessage with .tool_calls
    bot,
) -> str:
    """
    Execute every tool call the model requested, then make a second API call
    to get the final text reply (with tool results as context).

    Returns the text reply string. Never raises — exceptions are caught inside
    execute_tool(), which returns an error string the model handles gracefully.
    """
    # Build the assistant message dict (OpenAI requires this exact shape)
    assistant_dict: dict = {
        "role":       "assistant",
        "content":    None,
        "tool_calls": [
            {
                "id":   tc.id,
                "type": "function",
                "function": {
                    "name":      tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in assistant_msg.tool_calls
        ],
    }

    # Execute each requested tool and collect result messages
    tool_result_messages: list[dict] = []
    for tc in assistant_msg.tool_calls:
        try:
            args = json.loads(tc.function.arguments)
        except (json.JSONDecodeError, ValueError):
            args = {}

        result = await execute_tool(
            tool_name=tc.function.name,
            tool_args=args,
            user_id=user_id,
            bot=bot,
        )
        log.debug("Tool %r → %r", tc.function.name, result[:120])

        tool_result_messages.append({
            "role":         "tool",
            "tool_call_id": tc.id,
            "content":      result,
        })

    # Second API call: original context + tool call + results → text reply
    follow_up = messages + [assistant_dict] + tool_result_messages
    response  = await _client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=follow_up,
        temperature=0.75,
        max_tokens=400,
    )
    return response.choices[0].message.content.strip()


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

async def get_ai_reply(
    user_id: int,
    user_text: str,
    mode: ConversationMode,
    bot=None,
) -> str:
    """
    Generate a mode-aware AI reply.

    Tool calling is active in all modes except FREE_CHAT.  When the model
    returns tool_calls, we execute the tools and make a second API call to get
    the text reply.  When it returns text directly, we use it as-is.

    Lead score is updated by chat_handler before this is called — no double
    update here.  Always returns a string — never raises.

    Args:
        bot: aiogram Bot instance, forwarded to tools that need to send
             Telegram messages (e.g. create_lead owner notification).
             May be None — tools handle that gracefully.
    """
    append_message(user_id, "user", user_text)
    session = get_session(user_id)

    system_prompt = _build_system_prompt(session, mode)
    messages      = [{"role": "system", "content": system_prompt}] + get_history(user_id)

    # Tools are disabled in FREE_CHAT mode to keep it a pure AI conversation
    tools       = None if session.free_chat_mode else TOOL_DEFINITIONS
    tool_choice = "auto" if tools else None

    try:
        response      = await _client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=0.75,
            max_tokens=400,
        )
        assistant_msg = response.choices[0].message

        if assistant_msg.tool_calls:
            # Model requested one or more tools — execute, then get text reply
            reply = await _handle_tool_calls(
                user_id=user_id,
                messages=messages,
                assistant_msg=assistant_msg,
                bot=bot,
            )
        else:
            # Normal text response — use directly
            reply = assistant_msg.content.strip()

        append_message(user_id, "assistant", reply)

        # Mark CTA as suggested once, so we don't keep pushing it
        if session.message_count >= 6 and not session.has_suggested_lead:
            mark_lead_suggested(user_id)
            log.debug("CTA marked as suggested for user_id=%s", user_id)

        return reply

    except Exception as exc:
        log.error("OpenAI error for user_id=%s: %s", user_id, exc, exc_info=True)
        lang = detect_language(user_text)
        return _fallback(lang, session.message_count)
