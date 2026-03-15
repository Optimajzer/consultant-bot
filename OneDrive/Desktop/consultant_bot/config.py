import os
import sys
import logging
from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    val = os.getenv(name)
    if not val:
        logging.critical("Missing required environment variable: %s", name)
        sys.exit(1)
    return val


BOT_TOKEN: str = _require("BOT_TOKEN")
OPENAI_API_KEY: str = _require("OPENAI_API_KEY")
OWNER_ID: int = int(_require("OWNER_ID"))

OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_HISTORY: int = int(os.getenv("MAX_HISTORY", "12"))
MEMORY_TTL_SEC: int = int(os.getenv("MEMORY_TTL_SEC", "86400"))  # 24 hours
