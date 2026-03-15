"""
Lead collection FSM — the only place where FSM states are used.

States: name → phone → description → save + notify owner

The form is fully bilingual. Language is stored in FSM data when
begin_lead_form() is called and propagated through all steps.

After completion, the session mode is reset to CONSULTATION_DISCOVERY
so the user can continue chatting if they want to.

begin_lead_form() is the single entry point — called from:
  - handlers/start.py  (/lead command, "Book" button callback)
  - handlers/chat.py   (LEAD_CAPTURE intent detected)
"""
import logging
import re

from aiogram import Router
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message

from core.modes import ConversationMode
from services.leads import save_and_notify
from storage.memory import set_mode

log = logging.getLogger(__name__)
router = Router()

_PHONE_RE = re.compile(r"^\+?[\d\s\-\(\)]{7,15}$")

_S: dict[str, dict[str, str]] = {
    "en": {
        "ask_name":  "What's your name? (First and last)",
        "bad_name":  "Please enter your full name (at least 2 characters).",
        "ask_phone": "Thanks, {}! What's the best phone number to reach you?",
        "bad_phone": "Please enter a valid phone number — e.g. +1 555 123 4567.",
        "ask_desc":  "Got it. In a few words, what do you need help with?",
        "bad_desc":  "Please write a few words about your request.",
        "done": (
            "Thank you, {}! 🙌\n"
            "A specialist will review your request and reach out shortly.\n\n"
            "Feel free to keep chatting if you have more questions!"
        ),
    },
    "ru": {
        "ask_name":  "Как вас зовут? (Имя и фамилия)",
        "bad_name":  "Пожалуйста, введите ваше полное имя (не менее 2 символов).",
        "ask_phone": "Отлично, {}! Какой номер телефона для связи?",
        "bad_phone": "Пожалуйста, введите корректный номер — например +7 999 123-45-67.",
        "ask_desc":  "Понял. Пару слов о вашей задаче?",
        "bad_desc":  "Напишите хотя бы пару слов о вашем запросе.",
        "done": (
            "Спасибо, {}! 🙌\n"
            "Специалист рассмотрит заявку и свяжется с вами в ближайшее время.\n\n"
            "Если есть ещё вопросы — продолжайте, я здесь."
        ),
    },
}


class LeadForm(StatesGroup):
    name        = State()
    phone       = State()
    description = State()


async def begin_lead_form(
    message: Message,
    state: FSMContext,
    lang: str = "en",
) -> None:
    """
    Entry point for lead collection. Call this from any handler.
    Sets the FSM state and asks for the user's name.
    """
    if lang not in _S:
        lang = "en"
    await state.set_state(LeadForm.name)
    await state.update_data(lang=lang)
    await message.answer(_S[lang]["ask_name"])


@router.message(LeadForm.name)
async def get_name(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    lang = data.get("lang", "en")
    s = _S[lang]

    name = (message.text or "").strip()
    if len(name) < 2:
        await message.answer(s["bad_name"])
        return

    first = name.split()[0]
    await state.update_data(name=name)
    await state.set_state(LeadForm.phone)
    await message.answer(s["ask_phone"].format(first))


@router.message(LeadForm.phone)
async def get_phone(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    lang = data.get("lang", "en")
    s = _S[lang]

    phone = (message.text or "").strip()
    if not _PHONE_RE.match(phone):
        await message.answer(s["bad_phone"])
        return

    await state.update_data(phone=phone)
    await state.set_state(LeadForm.description)
    await message.answer(s["ask_desc"])


@router.message(LeadForm.description)
async def get_description(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    lang = data.get("lang", "en")
    s = _S[lang]

    description = (message.text or "").strip()
    if len(description) < 3:
        await message.answer(s["bad_desc"])
        return

    await state.update_data(description=description)
    data = await state.get_data()
    first = data["name"].split()[0]

    # Clear FSM before I/O so a crash in save_and_notify doesn't trap the user
    await state.clear()

    await save_and_notify(
        bot=message.bot,
        user_id=message.from_user.id,
        name=data["name"],
        phone=data["phone"],
        description=data["description"],
        lang=lang,
    )

    # Return to discovery so the user can keep chatting
    set_mode(message.from_user.id, ConversationMode.CONSULTATION_DISCOVERY)

    await message.answer(s["done"].format(first))
