"""
Conversation mode system — Layer 2 of the conversation architecture.

Each user is always in exactly one ConversationMode.
The mode determines which directive is injected into the AI system prompt,
shaping the AI's goal and behavior for that specific message.

Mode transition logic lives in next_mode() — a pure function with no side effects.
State is stored in storage/memory.py and updated by the chat handler.

Transition priority:
  1. LEAVE_CONTACT intent  → always LEAD_CAPTURE
  2. CONSULTATION/AUTOMATION intent → QUALIFICATION
  3. FREE_CHAT intent      → FREE_CHAT
  4. QUESTION intent       → stay in current mode (AI answers + refocuses)
  5. After 4+ messages     → push toward QUALIFICATION if not done yet
  6. UNKNOWN in FREE_CHAT  → steer back to DISCOVERY
  7. GREETING + any        → CONSULTATION_DISCOVERY
"""
from enum import Enum

from core.intent import IntentType


class ConversationMode(str, Enum):
    GREETING               = "greeting"
    CONSULTATION_DISCOVERY = "discovery"
    QUALIFICATION          = "qualification"
    FREE_CHAT              = "free_chat"
    LEAD_CAPTURE           = "lead_capture"


# Injected into the AI system prompt to steer behavior per mode.
# Keep these tight — they are appended to the base prompt every call.
MODE_DIRECTIVES: dict[ConversationMode, str] = {

    ConversationMode.GREETING: """
---
CURRENT STAGE: Greeting

The user just arrived. Be warm and make them feel welcome.
Your only goal: get them talking about their business or situation.
Ask exactly one open question — what kind of business do they run,
or what brought them here today?
Do NOT mention leaving contact info or booking anything yet.
""",

    ConversationMode.CONSULTATION_DISCOVERY: """
---
CURRENT STAGE: Discovery

You are mapping the user's business situation. Keep learning.
Guide the conversation through:
  1. What kind of business / industry are they in?
  2. What specific process or problem do they want to solve?
  3. What is holding them back right now?

Ask ONE focused question per message. Listen carefully and reflect back
what they say to show you understand. Do not rush to suggest anything.
""",

    ConversationMode.QUALIFICATION: """
---
CURRENT STAGE: Qualification

You now have enough context to move toward a recommendation.
Your job in this message:
  1. Summarize the core problem in 1 sentence to show you understood.
  2. Briefly explain how a specialist consultation could give them a clear plan.
  3. Suggest next step naturally:
     English: "Want me to connect you with a specialist who can give you
               a concrete plan for this?"
     Russian: "Хотите, я передам вашу задачу специалисту, который предложит
               конкретное решение?"

Keep it natural — one suggestion, no pressure.
""",

    ConversationMode.FREE_CHAT: """
---
CURRENT STAGE: Open conversation

The user sent a casual or off-topic message.
Answer helpfully and naturally — never refuse, never deflect.
Keep your reply short and genuine.
Only bridge back to business if it feels completely natural given the context.
If it doesn't fit, simply answer and wait for them to continue.
""",

    ConversationMode.LEAD_CAPTURE: """
---
CURRENT STAGE: Contact capture

The user is ready to leave their contact information.
Acknowledge their interest warmly and let them know what happens next.
Keep it very brief — the form handler takes over immediately after.
Example:
  English: "Great! I'll just need your name, phone number, and a short
             description of your project."
  Russian: "Отлично! Мне понадобятся ваше имя, номер телефона и краткое
             описание задачи."
""",
}


def next_mode(
    current: ConversationMode,
    intent: IntentType,
    message_count: int,
    has_suggested_lead: bool,
) -> ConversationMode:
    """
    Pure function — computes the next mode given current state.
    Called once per incoming message before the AI reply is generated.
    """
    # Highest priority: explicit contact intent
    if intent == IntentType.LEAVE_CONTACT:
        return ConversationMode.LEAD_CAPTURE

    # Business intent → qualify
    if intent in (IntentType.CONSULTATION, IntentType.AUTOMATION):
        return ConversationMode.QUALIFICATION

    # Social message → free chat
    if intent == IntentType.FREE_CHAT:
        return ConversationMode.FREE_CHAT

    # Question → AI handles it within the current mode
    if intent == IntentType.QUESTION:
        if current == ConversationMode.GREETING:
            return ConversationMode.CONSULTATION_DISCOVERY
        return current  # stay, AI will answer and refocus

    # UNKNOWN intent — apply time-based rules
    if current == ConversationMode.GREETING:
        return ConversationMode.CONSULTATION_DISCOVERY

    if current == ConversationMode.FREE_CHAT:
        # After two free-chat exchanges, steer back to discovery
        return ConversationMode.CONSULTATION_DISCOVERY

    # Push toward qualification after enough discovery exchanges
    if (
        current == ConversationMode.CONSULTATION_DISCOVERY
        and message_count >= 4
        and not has_suggested_lead
    ):
        return ConversationMode.QUALIFICATION

    return current  # stay in current mode
