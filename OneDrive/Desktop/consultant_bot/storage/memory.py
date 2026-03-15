"""
Per-user session storage with TTL.

Each UserSession holds:
  - messages          — conversation history sent to OpenAI
  - mode              — current ConversationMode (drives AI directive)
  - message_count     — total user messages (used for timing decisions)
  - has_suggested_lead — True once the bot has pushed the CTA (prevents spam)
  - free_chat_mode    — True when user explicitly chose Free Chat (bypasses routing)
  - profile           — structured facts extracted during discovery
  - lead_score        — qualification level (LOW / MEDIUM / HIGH)
  - last_seen         — unix timestamp for TTL expiry

Sessions expire after MEMORY_TTL_SEC seconds of inactivity and are
recreated fresh on the next message. This prevents stale state from
accumulating in long-running processes.

Upgrade path: replace _sessions dict with a Redis-backed store
using the same interface (get_session, set_mode, etc.) for
multi-instance Railway deployments.
"""
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from config import MAX_HISTORY, MEMORY_TTL_SEC
from core.modes import ConversationMode


# ── Lead qualification score ────────────────────────────────────────────────

class LeadScore(str, Enum):
    LOW    = "low"     # General interest, no urgency signals
    MEDIUM = "medium"  # Clear need, mentions automation / team / growth
    HIGH   = "high"    # Urgency, budget, or explicit readiness to buy


# ── Structured user profile ─────────────────────────────────────────────────

@dataclass
class UserProfile:
    """Facts we've learned about the user during the conversation.

    Fields are filled incrementally via update_profile().
    Only non-empty strings overwrite existing values.
    The AI uses this to avoid repeating questions already answered.
    """
    business_type: str = ""   # e.g. "online store", "marketing agency"
    problem:       str = ""   # e.g. "manual order processing"
    goal:          str = ""   # e.g. "automate customer support"
    urgency:       str = ""   # e.g. "wants to launch next month"


# ── Session ─────────────────────────────────────────────────────────────────

@dataclass
class UserSession:
    messages:           list[dict[str, Any]] = field(default_factory=list)
    mode:               ConversationMode     = ConversationMode.GREETING
    message_count:      int                 = 0
    has_suggested_lead: bool                = False
    free_chat_mode:     bool                = False
    profile:            UserProfile         = field(default_factory=UserProfile)
    lead_score:         LeadScore           = LeadScore.LOW
    lead_score_points:  int                 = 0   # numeric score used by AI tools
    last_seen:          float               = field(default_factory=time.time)


_sessions: dict[int, UserSession] = {}

_SCORE_ORDER = [LeadScore.LOW, LeadScore.MEDIUM, LeadScore.HIGH]


# ── Internal helpers ─────────────────────────────────────────────────────────

def _get_or_create(user_id: int) -> UserSession:
    session = _sessions.get(user_id)
    if session is None or (time.time() - session.last_seen) > MEMORY_TTL_SEC:
        _sessions[user_id] = UserSession()
    _sessions[user_id].last_seen = time.time()
    return _sessions[user_id]


# ── Public API ───────────────────────────────────────────────────────────────

def get_session(user_id: int) -> UserSession:
    return _get_or_create(user_id)


def get_history(user_id: int) -> list[dict[str, Any]]:
    return _get_or_create(user_id).messages


def append_message(user_id: int, role: str, content: str) -> None:
    session = _get_or_create(user_id)
    session.messages.append({"role": role, "content": content})
    if role == "user":
        session.message_count += 1
    if len(session.messages) > MAX_HISTORY:
        session.messages = session.messages[-MAX_HISTORY:]


def set_mode(user_id: int, mode: ConversationMode) -> None:
    _get_or_create(user_id).mode = mode


def mark_lead_suggested(user_id: int) -> None:
    _get_or_create(user_id).has_suggested_lead = True


def set_free_chat_mode(user_id: int, enabled: bool) -> None:
    """Enable or disable permanent free-chat mode for a user."""
    _get_or_create(user_id).free_chat_mode = enabled


def set_lead_score(user_id: int, score: LeadScore) -> None:
    """Upgrade the lead score enum — never downgrades an existing higher score."""
    session = _get_or_create(user_id)
    if _SCORE_ORDER.index(score) > _SCORE_ORDER.index(session.lead_score):
        session.lead_score = score


def add_lead_score_points(user_id: int, points: int) -> str:
    """Add points to the numeric lead score (used by AI tools).

    Thresholds:  0-2 → LOW  |  3-5 → MEDIUM  |  6+ → HIGH
    The enum is upgraded automatically; it is never downgraded.
    Returns a human-readable label like "MEDIUM (4 pts)".
    """
    session = _get_or_create(user_id)
    session.lead_score_points = max(0, session.lead_score_points + points)
    pts = session.lead_score_points

    if pts >= 6:
        new_score = LeadScore.HIGH
    elif pts >= 3:
        new_score = LeadScore.MEDIUM
    else:
        new_score = LeadScore.LOW

    # Upgrade-only: never lower the enum
    if _SCORE_ORDER.index(new_score) > _SCORE_ORDER.index(session.lead_score):
        session.lead_score = new_score

    return f"{session.lead_score.value.upper()} ({pts} pts)"


def update_profile(user_id: int, **fields: str) -> None:
    """Merge new facts into the user profile.

    Only non-empty values overwrite existing ones, so partial updates are safe.
    Usage: update_profile(user_id, business_type="e-commerce", problem="manual orders")
    """
    session = _get_or_create(user_id)
    for key, value in fields.items():
        if value and hasattr(session.profile, key):
            setattr(session.profile, key, value)


def reset_session(user_id: int) -> None:
    """Full reset — clears history, mode, profile, score, and all flags."""
    _sessions.pop(user_id, None)


def get_stats() -> dict:
    """Return a snapshot of runtime statistics for the owner dashboard."""
    return {"active_sessions": len(_sessions)}


# Backwards-compatible alias used by start.py
reset_history = reset_session
