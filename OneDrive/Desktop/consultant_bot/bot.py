"""
Entry point — wires all components and starts the bot.

Router registration order is critical in aiogram 3.x:
  start_router  — /start, /reset, /lead, /help, callback queries
  lead_router   — FSM state handlers (name / phone / description)
  chat_router   — catch-all AI handler  ← MUST be last

TypingMiddleware fires before every message handler, sending
a "typing..." action so users see immediate feedback.

To switch from polling to webhook (recommended for high-traffic):
  See aiogram docs: https://docs.aiogram.dev/en/latest/dispatcher/webhook.html
  Set WEBHOOK_URL env var and replace start_polling with start_webhook.
"""
import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.fsm.storage.memory import MemoryStorage

from config import BOT_TOKEN
from handlers.chat import router as chat_router
from handlers.lead_form import router as lead_router
from handlers.start import router as start_router
from middleware.typing import TypingMiddleware

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger(__name__)


async def main() -> None:
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher(storage=MemoryStorage())

    dp.message.middleware(TypingMiddleware())

    # Order matters — chat_router must be last (catch-all)
    dp.include_router(start_router)
    dp.include_router(lead_router)
    dp.include_router(chat_router)

    log.info("Bot starting...")

    try:
        await dp.start_polling(
            bot,
            allowed_updates=["message", "callback_query"],
        )
    finally:
        await bot.session.close()
        log.info("Bot stopped.")


if __name__ == "__main__":
    asyncio.run(main())
