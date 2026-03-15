"""
Intent detection — Layer 1 of the conversation architecture.

Classifies every incoming user message into a high-level IntentType
using fast keyword matching. No API call is made here.

Detection priority (top = highest):
  1. LEAVE_CONTACT  — explicit signals to submit contact info
  2. CONSULTATION   — wants to speak with someone
  3. AUTOMATION     — interested in bots / process automation
  4. FREE_CHAT      — social / off-topic short messages
  5. QUESTION       — contains a "?" but no business keyword
  6. UNKNOWN        — cannot classify → AI handles freely

The AI itself handles nuanced understanding. This layer just routes.
"""
from enum import Enum


class IntentType(str, Enum):
    CONSULTATION  = "consultation"   # Wants to talk to a specialist or book
    AUTOMATION    = "automation"     # Interested in automating something
    QUESTION      = "question"       # Asking a specific factual question
    FREE_CHAT     = "free_chat"      # Social / off-topic message
    LEAVE_CONTACT = "leave_contact"  # Ready to submit contact info
    UNKNOWN       = "unknown"        # Cannot be classified


_LEAVE_CONTACT: frozenset[str] = frozenset({
    # English
    "leave contact", "leave my contact", "book a consultation",
    "book consultation", "get in touch", "contact me", "call me",
    "i want to order", "book now", "sign up", "apply now",
    "leave a request", "i'm ready", "i am ready", "let's do it",
    "let's get started", "schedule a call", "reach out", "set up a call",
    "i want to apply", "submit my info",
    # Russian
    "оставить заявку", "оставить контакт", "оформить заявку",
    "хочу заказать", "запишите меня", "позвоните мне", "перезвоните",
    "связаться", "оставлю контакт", "готов начать", "давайте начнём",
    "хочу консультацию", "запишите на консультацию", "хочу оставить",
    "оставить данные", "свяжитесь со мной",
})

_CONSULTATION: frozenset[str] = frozenset({
    # English
    "consultation", "consult", "advisor", "specialist", "expert",
    "talk to someone", "speak with", "meeting", "demo", "discovery call",
    # Russian
    "консультация", "консультант", "специалист", "эксперт",
    "поговорить", "обсудить", "встреча", "звонок", "демо",
})

# Automation uses prefix matching: "automat" matches automate/automation
_AUTOMATION_PREFIXES: frozenset[str] = frozenset({
    # English prefixes
    "automat", "integrat", "workflow", "chatbot", "pipeline",
    # Russian prefixes
    "автомат", "интеграц", "автоматизац",
})

_AUTOMATION_EXACT: frozenset[str] = frozenset({
    # English
    "bot", "crm", "process", "system", "software", "tool", "platform",
    "telegram", "whatsapp", "api", "webhook", "script", "no-code",
    # Russian
    "бот", "процесс", "система", "платформ", "инструмент",
    "апи", "скрипт",
})

_FREE_CHAT: frozenset[str] = frozenset({
    # English
    "hello", "hi", "hey", "haha", "lol", "ok", "okay", "thanks",
    "thank you", "cool", "nice", "great", "wow", "interesting",
    "got it", "i see", "sure", "yep", "nope", "maybe", "hmm",
    # Russian
    "привет", "здравствуй", "хай", "хаха", "ок", "окей", "спасибо",
    "понятно", "понял", "ясно", "хорошо", "отлично", "круто",
    "угу", "ага", "неплохо", "интересно",
})


def detect_intent(text: str) -> IntentType:
    """
    Classify the message into an IntentType.
    Returns IntentType.UNKNOWN when nothing matches — the AI handles it freely.
    """
    lower = text.lower().strip()
    words = set(lower.split())

    # 1. Explicit contact intent — highest priority
    if any(kw in lower for kw in _LEAVE_CONTACT):
        return IntentType.LEAVE_CONTACT

    # 2. Consultation-related keywords
    if any(kw in lower for kw in _CONSULTATION):
        return IntentType.CONSULTATION

    # 3. Automation — prefix match + exact word match
    if any(any(w.startswith(prefix) for w in words) for prefix in _AUTOMATION_PREFIXES):
        return IntentType.AUTOMATION
    if words & _AUTOMATION_EXACT:
        return IntentType.AUTOMATION

    # 4. Short social messages with no business content
    if len(words) <= 5 and words & _FREE_CHAT and "?" not in text:
        return IntentType.FREE_CHAT

    # 5. Any question that didn't match above categories
    if "?" in text:
        return IntentType.QUESTION

    return IntentType.UNKNOWN
