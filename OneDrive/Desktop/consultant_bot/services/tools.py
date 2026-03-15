"""
AI tool system — lets the model trigger real actions during conversation.

Tools are plain async Python functions that map to OpenAI function-calling
schemas. When the model decides a tool is appropriate, it returns a
structured tool_call response instead of text. We execute the function,
send the result back, and the model then writes its text reply.

Available tools:
  update_user_profile   — persist profile facts extracted from conversation
  increase_lead_score   — add points to the numeric lead score
  create_lead           — save a lead record when user provides contact info

Score thresholds (points → label):
  0-2  → LOW
  3-5  → MEDIUM
  6+   → HIGH

Safety contract:
  execute_tool() NEVER raises. Any exception is caught, logged, and returned
  as an error string so the model can acknowledge it gracefully and the
  conversation always continues.
"""
import json
import logging

from aiogram import Bot

from storage.memory import add_lead_score_points, get_session, update_profile

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL SCHEMAS  (OpenAI function-calling format)
# ══════════════════════════════════════════════════════════════════════════════

TOOL_DEFINITIONS: list[dict] = [

    {
        "type": "function",
        "function": {
            "name": "update_user_profile",
            "description": (
                "Persist facts you have learned about the user's business. "
                "Call this as soon as the user clearly states their business type, "
                "main problem, goal, or urgency. "
                "Only include fields you are confident about — omit the rest."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "business_type": {
                        "type": "string",
                        "description": "Industry or type of business — e.g. 'online store', 'marketing agency'.",
                    },
                    "problem": {
                        "type": "string",
                        "description": "Main problem or pain point the user described.",
                    },
                    "goal": {
                        "type": "string",
                        "description": "Desired outcome or improvement the user wants.",
                    },
                    "urgency": {
                        "type": "string",
                        "description": "Timeline or urgency — e.g. 'wants to launch next month', 'urgent deadline'.",
                    },
                },
                "required": [],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "increase_lead_score",
            "description": (
                "Increase the lead qualification score when the user signals buying intent. "
                "Trigger when they mention: budget, automation need, scaling problems, "
                "team growth, lost revenue, or urgency. "
                "Use 1 pt for mild signals, 2 pt for clear signals, "
                "3 pt for strong signals (e.g. budget + urgency together)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "points": {
                        "type": "integer",
                        "description": "Points to add: 1 (mild signal), 2 (clear signal), 3 (strong signal).",
                        "minimum": 1,
                        "maximum": 3,
                    },
                    "reason": {
                        "type": "string",
                        "description": "One-sentence reason for the score increase.",
                    },
                },
                "required": ["points", "reason"],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "create_lead",
            "description": (
                "Save a lead record when the user has provided their name, phone number, "
                "and described their need — all within the conversation. "
                "Only call this if you have all three values with high confidence. "
                "Do NOT guess or infer missing fields."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "User's full name as they stated it.",
                    },
                    "phone": {
                        "type": "string",
                        "description": "Phone number exactly as the user provided it.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Brief summary of what the user needs help with.",
                    },
                },
                "required": ["name", "phone", "description"],
            },
        },
    },
]


# ══════════════════════════════════════════════════════════════════════════════
# TOOL IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════════════════════════

async def _tool_update_profile(user_id: int, args: dict) -> str:
    allowed = {"business_type", "problem", "goal", "urgency"}
    kwargs = {
        k: str(v).strip()
        for k, v in args.items()
        if k in allowed and isinstance(v, str) and str(v).strip()
    }
    if not kwargs:
        return "No valid profile fields provided — nothing updated."

    update_profile(user_id, **kwargs)
    updated = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    log.info("Tool update_user_profile for user_id=%s: %s", user_id, updated)
    return f"Profile updated: {updated}"


async def _tool_increase_lead_score(user_id: int, args: dict) -> str:
    try:
        points = int(args.get("points", 1))
    except (TypeError, ValueError):
        points = 1
    points = max(1, min(3, points))   # clamp to [1, 3]

    reason    = str(args.get("reason", "")).strip()
    new_label = add_lead_score_points(user_id, points)

    log.info(
        "Tool increase_lead_score for user_id=%s: +%d pt | reason=%r | score=%s",
        user_id, points, reason, new_label,
    )
    return f"Lead score +{points} pt. Reason: {reason}. New level: {new_label}."


async def _tool_create_lead(user_id: int, args: dict, bot: Bot | None) -> str:
    name        = str(args.get("name", "")).strip()
    phone       = str(args.get("phone", "")).strip()
    description = str(args.get("description", "")).strip()

    if not (name and phone and description):
        return (
            "create_lead skipped — one or more required fields are missing "
            f"(name={name!r}, phone={phone!r}, description={description!r})."
        )

    # Detect language from the content (Cyrillic → Russian)
    combined = name + description
    lang = "ru" if any("\u0400" <= c <= "\u04ff" for c in combined) else "en"

    # Import here to avoid any potential circular-import risk at module load
    from services.leads import save_and_notify

    try:
        await save_and_notify(
            bot=bot,
            user_id=user_id,
            name=name,
            phone=phone,
            description=description,
            lang=lang,
        )
        log.info(
            "Tool create_lead for user_id=%s: name=%r phone=%r lang=%s",
            user_id, name, phone, lang,
        )
        return f"Lead created for {name} ({phone}). Owner notified."
    except Exception as exc:
        log.error("Tool create_lead failed for user_id=%s: %s", user_id, exc)
        return f"Lead could not be saved ({exc}). Please try again."


# ══════════════════════════════════════════════════════════════════════════════
# DISPATCHER
# ══════════════════════════════════════════════════════════════════════════════

async def execute_tool(
    tool_name: str,
    tool_args: dict,
    user_id: int,
    bot: Bot | None = None,
) -> str:
    """
    Execute a single tool call and return a plain-text result string.

    Contract: NEVER raises. Any exception is caught, logged, and returned as
    a descriptive error string so the model can handle it in its text reply.
    """
    try:
        if tool_name == "update_user_profile":
            return await _tool_update_profile(user_id, tool_args)

        if tool_name == "increase_lead_score":
            return await _tool_increase_lead_score(user_id, tool_args)

        if tool_name == "create_lead":
            return await _tool_create_lead(user_id, tool_args, bot)

        log.warning("execute_tool: unknown tool %r requested", tool_name)
        return f"Unknown tool: {tool_name!r}"

    except Exception as exc:
        log.error(
            "execute_tool: tool %r failed for user_id=%s: %s",
            tool_name, user_id, exc, exc_info=True,
        )
        return f"Tool execution error in {tool_name!r}: {exc}"
