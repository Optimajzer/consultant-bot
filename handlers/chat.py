"""
Main chat handler — catch-all router (must be registered last in bot.py).

Processing pipeline for every incoming message:

  1. Guard: skip if FSM is active (lead_form owns that message)
  2. Transliterate if user wrote Russian in Latin characters
  3. Auto-detect "just chatting" phrases → switch to free-chat mode
  4. FREE CHAT MODE: bypass routing, send straight to AI
  5. Update lead score (keyword signals → LOW / MEDIUM / HIGH)
  6. Extract lightweight profile hints (business type, urgency)
  7. Detect intent → compute next mode
  8. LEAD_CAPTURE → hand off to FSM lead form
  9. Generate AI reply with the current mode directive
"""
import logging

from aiogram import Router
from aiogram.fsm.context import FSMContext
from aiogram.types import Message

from core.intent import detect_intent
from core.modes import ConversationMode, next_mode
from handlers.lead_form import begin_lead_form
from services.ai import (
    compute_lead_score,
    get_ai_reply,
    transliterate_if_needed,
)
from storage.memory import (
    get_session,
    set_free_chat_mode,
    set_lead_score,
    set_mode,
    update_profile,
)

log = logging.getLogger(__name__)
router = Router()


# ── "Just chatting" auto-detection ──────────────────────────────────────────
# Substrings that signal the user wants casual conversation.
# Activates free-chat mode automatically, no button press required.

_JUST_CHATTING: tuple[str, ...] = (
    # Russian
    "просто поговорить", "просто поболтать", "давай поболтаем",
    "давай просто поговорим", "хочу просто поговорить",
    "просто общение", "не по делу", "не про работу",
    "просто так", "поболтаем",
    # English
    "just chatting", "just chat", "just talk", "casual chat",
    "let's just chat", "let's just talk", "want to chat",
    "not about work", "just for fun",
)

# ── Lightweight profile hint extraction ─────────────────────────────────────
# These keyword sets allow us to fill UserProfile fields without an extra
# API call. Accuracy is intentionally low — we only set a field when the
# signal is strong and unambiguous. The AI already has full history context.

_URGENCY_SIGNALS: tuple[str, ...] = (
    # Russian
    "срочно", "срочная", "нужно вчера", "нужно быстро", "как можно скорее",
    "дедлайн", "горит", "критично",
    # English
    "urgent", "urgently", "asap", "deadline", "critical", "right away",
)

_INDUSTRY_HINTS: dict[str, str] = {
    # Russian keyword → label
    "интернет-магазин": "интернет-магазин",
    "магазин":          "розничная торговля",
    "ресторан":         "ресторанный бизнес",
    "кафе":             "ресторанный бизнес",
    "онлайн-школа":     "онлайн-образование",
    "агентство":        "агентство",
    "маркетинг":        "маркетинг",
    "логистика":        "логистика",
    "доставка":         "доставка",
    "недвижимость":     "недвижимость",
    "клиника":          "медицина",
    # English keyword → label
    "online store":     "e-commerce",
    "e-commerce":       "e-commerce",
    "restaurant":       "food & beverage",
    "agency":           "agency",
    "marketing":        "marketing",
    "logistics":        "logistics",
    "real estate":      "real estate",
    "clinic":           "healthcare",
    "school":           "education",
    "saas":             "SaaS",
    "startup":          "startup",
}


def _extract_profile_hints(user_id: int, text: str) -> None:
    """
    Scan a user message for lightweight profile signals and persist them.
    Only fills empty fields — never overwrites what was already captured.
    """
    lower = text.lower()

    # Business type
    for keyword, label in _INDUSTRY_HINTS.items():
        if keyword in lower:
            update_profile(user_id, business_type=label)
            break

    # Urgency
    if any(sig in lower for sig in _URGENCY_SIGNALS):
        update_profile(user_id, urgency="high — mentioned by user")


def _is_just_chatting(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in _JUST_CHATTING)


# ── Handler ──────────────────────────────────────────────────────────────────

@router.message()
async def chat_handler(message: Message, state: FSMContext) -> None:
    # 1. Guard: FSM is active — lead_form owns this message
    if await state.get_state() is not None:
        return

    if not message.text:
        return

    user_id = message.from_user.id
    text    = message.text
    session = get_session(user_id)

    # 2. Transliterate Russian written in Latin characters
    processed_text, lang = transliterate_if_needed(text)
    if processed_text != text:
        log.debug("Translit detected for user_id=%s", user_id)

    # 3. Auto-detect "just chatting" → switch to free-chat mode
    if not session.free_chat_mode and _is_just_chatting(processed_text):
        log.debug("Auto-switching user_id=%s to free-chat mode", user_id)
        set_free_chat_mode(user_id, True)
        set_mode(user_id, ConversationMode.FREE_CHAT)
        # Re-fetch so the block below sees the updated flag
        session = get_session(user_id)

    # 4. FREE CHAT MODE — bypass all routing, go straight to AI
    if session.free_chat_mode:
        set_mode(user_id, ConversationMode.FREE_CHAT)
        reply = await get_ai_reply(
            user_id, processed_text, ConversationMode.FREE_CHAT, bot=message.bot
        )
        await message.answer(reply)
        return

    # 5. Update lead score (upgrade-only: LOW → MEDIUM → HIGH)
    set_lead_score(user_id, compute_lead_score(processed_text))

    # 6. Extract lightweight profile hints (business type, urgency)
    _extract_profile_hints(user_id, processed_text)

    # 7. Intent detection + mode routing
    session = get_session(user_id)   # re-fetch with updated score/profile
    intent  = detect_intent(processed_text)

    log.debug(
        "user_id=%s | mode=%s | intent=%s | score=%s | msg_count=%s",
        user_id, session.mode, intent, session.lead_score, session.message_count,
    )

    new_mode = next_mode(
        current=session.mode,
        intent=intent,
        message_count=session.message_count,
        has_suggested_lead=session.has_suggested_lead,
    )

    # 8. LEAD_CAPTURE → hand off to FSM lead form
    if new_mode == ConversationMode.LEAD_CAPTURE:
        set_mode(user_id, ConversationMode.LEAD_CAPTURE)
        await begin_lead_form(message, state, lang)
        return

    # 9. Generate AI reply (bot forwarded for tools that need it, e.g. create_lead)
    set_mode(user_id, new_mode)
    reply = await get_ai_reply(user_id, processed_text, new_mode, bot=message.bot)
    await message.answer(reply)
