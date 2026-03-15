"""
Entry-point handlers: /start, /reset, /lead, /help
and inline keyboard callbacks from the welcome message.

On /start the session is fully wiped — history, mode, flags, everything.
The welcome message is static and language-aware.
After the user clicks a button or sends their first message,
the AI takes over in the appropriate mode.
"""
import logging

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from config import OWNER_ID
from core.modes import ConversationMode
from handlers.lead_form import begin_lead_form
from services.leads import count_leads, read_recent_leads
from storage.memory import get_stats, reset_session, set_free_chat_mode, set_mode

log = logging.getLogger(__name__)
router = Router()


# ── Static strings ─────────────────────────────────────────────────────────────

_START_TEXT: dict[str, str] = {
    "en": (
        "Hi! 👋 I'm a business consultant assistant.\n\n"
        "I help companies figure out what to automate, improve, or build — "
        "and connect them with the right specialist.\n\n"
        "What's your business about?"
    ),
    "ru": (
        "Привет! 👋 Я консультант-ассистент.\n\n"
        "Помогаю бизнесам разобраться, что стоит автоматизировать, улучшить "
        "или построить — и связываю с нужным специалистом.\n\n"
        "Расскажите, чем занимается ваш бизнес?"
    ),
}

_RESET_TEXT: dict[str, str] = {
    "en": "Conversation cleared. Let's start fresh — what's on your mind?",
    "ru": "История сброшена. Начнём сначала — что вас интересует?",
}

_HELP_TEXT: dict[str, str] = {
    "en": (
        "Here's what you can do:\n\n"
        "/start — restart the conversation\n"
        "/reset — clear conversation history\n"
        "/lead  — submit a consultation request directly\n\n"
        "Or just tell me about your business and I'll take it from there."
    ),
    "ru": (
        "Доступные команды:\n\n"
        "/start — начать сначала\n"
        "/reset — сбросить историю\n"
        "/lead  — оставить заявку напрямую\n\n"
        "Или просто расскажите о своём бизнесе — я разберусь."
    ),
}

_CHAT_OPENER: dict[str, str] = {
    "en": "Of course! Tell me a bit about your business and what you're trying to solve.",
    "ru": "Конечно! Расскажите о своём бизнесе — что хотите решить или улучшить?",
}

_FREE_CHAT_OPENER: dict[str, str] = {
    "en": "Free chat mode on 💬 Ask me anything — about business, automation, or whatever's on your mind.",
    "ru": "Свободный режим включён 💬 Спрашивайте всё что угодно — про бизнес, автоматизацию или любой другой вопрос.",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _detect_lang(language_code: str | None) -> str:
    return "ru" if (language_code or "").startswith("ru") else "en"


def _keyboard(lang: str) -> InlineKeyboardMarkup:
    if lang == "ru":
        rows = [
            [InlineKeyboardButton(text="📋 Оставить заявку", callback_data="lead:ru")],
            [InlineKeyboardButton(text="💬 Сначала поговорить", callback_data="chat:ru")],
            [InlineKeyboardButton(text="🗣 Свободный режим", callback_data="free:ru")],
        ]
    else:
        rows = [
            [InlineKeyboardButton(text="📋 Book a consultation", callback_data="lead:en")],
            [InlineKeyboardButton(text="💬 Chat first", callback_data="chat:en")],
            [InlineKeyboardButton(text="🗣 Free chat", callback_data="free:en")],
        ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


# ── Commands ───────────────────────────────────────────────────────────────────

@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    reset_session(message.from_user.id)
    lang = _detect_lang(message.from_user.language_code)
    await message.answer(_START_TEXT[lang], reply_markup=_keyboard(lang))


@router.message(Command("reset"))
async def cmd_reset(message: Message, state: FSMContext) -> None:
    await state.clear()
    reset_session(message.from_user.id)
    lang = _detect_lang(message.from_user.language_code)
    await message.answer(_RESET_TEXT[lang])


@router.message(Command("lead"))
async def cmd_lead(message: Message, state: FSMContext) -> None:
    lang = _detect_lang(message.from_user.language_code)
    await begin_lead_form(message, state, lang)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    lang = _detect_lang(message.from_user.language_code)
    await message.answer(_HELP_TEXT[lang])


# ── Owner-only commands ─────────────────────────────────────────────────────────
# These commands silently do nothing for non-owners — no error, no reply.

@router.message(Command("stats"))
async def cmd_stats(message: Message) -> None:
    """Show runtime statistics: active sessions + total leads on disk."""
    if message.from_user.id != OWNER_ID:
        return

    stats       = get_stats()
    total_leads = count_leads()

    text = (
        "📊 *Bot Statistics*\n\n"
        f"👥 Active sessions: `{stats['active_sessions']}`\n"
        f"📋 Total leads collected: `{total_leads}`"
    )
    await message.answer(text, parse_mode="Markdown")


@router.message(Command("leads"))
async def cmd_leads(message: Message) -> None:
    """Show the last 5 leads collected."""
    if message.from_user.id != OWNER_ID:
        return

    leads = read_recent_leads(5)
    if not leads:
        await message.answer("No leads collected yet.")
        return

    lines: list[str] = ["📋 *Last 5 Leads* (newest first)\n"]
    for i, lead in enumerate(leads, 1):
        name  = lead.get("name", "—")
        phone = lead.get("phone", "—")
        desc  = lead.get("description", "—")
        ts    = lead.get("ts", "—")
        lang  = lead.get("lang", "?").upper()
        lines.append(
            f"*{i}. {name}* ({lang})\n"
            f"📞 `{phone}`\n"
            f"📝 {desc}\n"
            f"🕐 `{ts}`\n"
        )
    await message.answer("\n".join(lines), parse_mode="Markdown")


@router.message(Command("reset_user"))
async def cmd_reset_user(message: Message) -> None:
    """Clear conversation history for a specific user.

    Usage: /reset_user <user_id>
    """
    if message.from_user.id != OWNER_ID:
        return

    parts = message.text.split()
    if len(parts) < 2 or not parts[1].lstrip("-").isdigit():
        await message.answer(
            "Usage: `/reset_user <user_id>`\n\nExample: `/reset_user 123456789`",
            parse_mode="Markdown",
        )
        return

    target_id = int(parts[1])
    reset_session(target_id)
    await message.answer(
        f"✅ Session cleared for user `{target_id}`.",
        parse_mode="Markdown",
    )


# ── Inline keyboard callbacks ──────────────────────────────────────────────────

@router.callback_query(F.data.startswith("lead:"))
async def cb_lead(callback: CallbackQuery, state: FSMContext) -> None:
    lang = callback.data.split(":")[1]
    await callback.answer()
    await begin_lead_form(callback.message, state, lang)


@router.callback_query(F.data.startswith("chat:"))
async def cb_chat(callback: CallbackQuery) -> None:
    lang = callback.data.split(":")[1]
    await callback.answer()
    # Set mode to DISCOVERY so the AI knows to start exploring their situation
    set_mode(callback.from_user.id, ConversationMode.CONSULTATION_DISCOVERY)
    await callback.message.answer(_CHAT_OPENER[lang])


@router.callback_query(F.data.startswith("free:"))
async def cb_free_chat(callback: CallbackQuery, state: FSMContext) -> None:
    """Switch to permanent free-chat mode — all messages go directly to AI."""
    lang = callback.data.split(":")[1]
    user_id = callback.from_user.id
    await callback.answer()
    # Clear any active FSM so the lead form doesn't block incoming messages
    await state.clear()
    set_mode(user_id, ConversationMode.FREE_CHAT)
    set_free_chat_mode(user_id, True)
    await callback.message.answer(_FREE_CHAT_OPENER[lang])
