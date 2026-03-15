"""
Lead persistence and owner notification.

Leads are stored in leads.jsonl — one JSON object per line.
This format is easy to parse, append-safe, and survives file corruption
(one bad line doesn't break the rest).

IMPORTANT for Railway: leads.jsonl is written to the local filesystem,
which is ephemeral on Railway. For production persistence, replace
the file write with a database call (Postgres, Supabase, etc.) or
forward leads exclusively via Telegram notification to the owner.

Public API:
  save_and_notify()     — write lead + notify owner (called from lead_form)
  read_recent_leads(n)  — return last n leads as dicts (called from /leads)
  count_leads()         — total number of leads on disk (called from /stats)
"""
import json
import logging
from datetime import datetime

from aiogram import Bot

from config import OWNER_ID

log = logging.getLogger(__name__)

LEADS_FILE = "leads.jsonl"


# ── Write ────────────────────────────────────────────────────────────────────

async def save_and_notify(
    bot: Bot,
    user_id: int,
    name: str,
    phone: str,
    description: str,
    lang: str,
) -> None:
    """Save lead to file and send Telegram notification to owner."""
    record = {
        "ts":          datetime.now().isoformat(timespec="seconds"),
        "user_id":     user_id,
        "name":        name,
        "phone":       phone,
        "description": description,
        "lang":        lang,
    }

    try:
        with open(LEADS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        log.info("Lead saved: name=%r phone=%r user_id=%s", name, phone, user_id)
    except OSError as e:
        log.error("Failed to write lead to %s: %s", LEADS_FILE, e)

    owner_text = (
        "🔥 *New Lead*\n\n"
        f"👤 *Name:* {name}\n"
        f"📞 *Phone:* `{phone}`\n"
        f"📝 *Request:* {description}\n"
        f"🌐 *Language:* {lang.upper()}\n"
        f"🆔 *User ID:* `{user_id}`\n"
        f"🕐 *Time:* {record['ts']}"
    )

    try:
        await bot.send_message(OWNER_ID, owner_text, parse_mode="Markdown")
    except Exception as e:
        log.error("Failed to notify owner (OWNER_ID=%s): %s", OWNER_ID, e)


# ── Read ─────────────────────────────────────────────────────────────────────

def read_recent_leads(n: int = 5) -> list[dict]:
    """Return the last n leads from disk, newest first. Empty list on error."""
    try:
        with open(LEADS_FILE, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except FileNotFoundError:
        return []
    except OSError as e:
        log.error("Failed to read %s: %s", LEADS_FILE, e)
        return []

    recent: list[dict] = []
    for line in lines[-n:]:
        try:
            recent.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("Skipping malformed lead line: %r", line[:80])

    recent.reverse()   # newest first
    return recent


def count_leads() -> int:
    """Return total number of leads stored on disk."""
    try:
        with open(LEADS_FILE, "r", encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except FileNotFoundError:
        return 0
    except OSError as e:
        log.error("Failed to count leads in %s: %s", LEADS_FILE, e)
        return 0
