"""
Typing indicator middleware.

Sends a "typing..." chat action before every message handler executes.
This gives users immediate feedback that the bot received their message
and is working on a reply — critical for AI responses that can take 1–4 seconds.
"""
import logging
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import Message, TelegramObject

log = logging.getLogger(__name__)


class TypingMiddleware(BaseMiddleware):
    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if isinstance(event, Message) and event.text:
            try:
                await event.bot.send_chat_action(event.chat.id, "typing")
            except Exception as e:
                log.warning("Could not send typing action: %s", e)
        return await handler(event, data)
