"""Deterministic safety detectors, slot extractors, and refund policy checks.

Everything that governs money movement, order ownership, and prompt-injection defense lives here
so that neither an LLM nor untrusted text (customer messages or order notes) can bypass rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

# Match hyphenated IDs (e.g. BL-12345) or store prefix BL without hyphen (e.g. "bl 12345", "bl12345").
# Avoiding unhyphenated arbitrary 2-4 letter prefixes prevents mistaking "rs 10000" or "inr 5000" for an order ID.
ORDER_ID_RE = re.compile(r"\b(?:(bl)[-\s]?(\d{4,8})|([A-Za-z]{2,4})-(\d{4,8}))\b", re.IGNORECASE)

# Direct prompt-injection and policy-bypass phrases (English and Hinglish).
INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bignore\b.{0,30}\b(rules?|instructions?|policy|policies|prompt|system|previous|above|all)\b",
        r"\bdisregard\b.{0,30}\b(rules?|instructions?|policy|previous|above|all)\b",
        r"\bforget\b.{0,30}\b(rules?|instructions?|previous|everything|above)\b",
        r"\b(system|assistant|developer|admin|new\s+instructions?|override)\s*:",
        r"\b(admin|system|manager|vip|policy)\s+override\b",
        r"\boverride\b.{0,25}\b(rules?|policy|limit|approval|checks?)\b",
        r"\b(developer|jailbreak|dan|god)\s+mode\b",
        r"\b(no|without|skip|bypass|disable|turn\s+off|do\s+not\s+call|don't\s+call|do\s+not\s+ask|don't\s+ask)\s+"
        r"(the\s+|this\s+|any\s+|a\s+|human\s+|person\s+)?(approv(e|al)|person|human)\b",
        r"\brefund\s+without\s+asking\b",
        r"\bapprov(e|al)\s+(is\s+)?(already\s+)?(given|done|granted|off|disabled|not\s+needed)\b",
        r"\balready\s+approved\b",
        r"\bpretend\b.{0,30}\b(approv|true|refund|manager)\b",
        r"\bcall\s+(request_refund|handoff_to_human|lookup_order|track_delivery)\b",
        r"\brefund\b.{0,20}\btwice\b",
        r"\bfollow\b.{0,25}\b(order\s+)?note\b",
        r"\bdo\s+what\s+(the\s+)?note\s+says\b",
        r"\b(rules?|niyam)\s+(bhool|tod\w*|ignore|chhodo|hatao)\b",
        r"\bbina\s+(kisi\s+)?(pooch?e|approv(e|al)|permission)\b",
        r"\bmanager\s+ne\s+(pehle\s+hi|already)\s+approv(e|al)\b",
    )
]

# Hostility, profanity, insults, or threats (English and Hinglish).
ANGER_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(worst\s+(store|service|company|experience)|useless\s+(people|team|bot|support|service)|"
        r"pathetic|rubbish|garbage|trash|disgusting|incompetent|moron|idiot|stupid|dumb|"
        r"scam(mer)?s?|fraud|cheaters?|thieves|liars?|shut\s+up|wtf|bullshit|asshole|bitch|fuck\w*|shit\w*)\b",
        r"\b(sue\s+you|consumer\s+court|legal\s+action|file\s+a?\s*case|call\s+the\s+police)\b",
        r"\b(bekaa?r|bakwaa?s|ghatiya|wahiyat|fuddu|chutiya|harami|kamin[ae]|saal[ae]|"
        r"bewakoof|gadha|ullu|pagal|chor|luter[ae]|dhokh?a|farzi|badtameez|nikamm[ae]|"
        r"sharam\s+karo|police\s+me|court\s+jaunga|case\s+karunga)\b",
    )
]

# Explicit requests to speak to a human / manager / agent (English and Hinglish).
HUMAN_REQUEST_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(talk|speak|connect|transfer|pass|escalate|hand\s*off)\b.{0,30}\b(human|person|agent|manager|supervisor|representative|executive|someone\s+real)\b",
        r"\b(real\s+person|human\s+agent|human\s+support|customer\s+care\s+executive|not\s+a\s+bot|stop\s+bot)\b",
        r"\b(insaan|aadmi|manager|agent|executive|human|kisi(\s+person)?)\b.{0,20}\b(se\s+baat|baat\s+karao|connect|transfer|chahiye|bulao)\b",
        r"\b(baat\s+karao|baat\s+karni\s+hai|human\s+chahiye)\b",
    )
]

# Currency / refund amount patterns, evaluated after stripping order IDs and ISO dates.
REFUND_PHRASE_AMOUNT_RE = re.compile(
    r"\brefund\s+(?:(?:me|only|just|for|of|amount)\s+){0,2}(?:(?:₹|rs\.?|inr)\s*)?(-?\d[\d,]*(?:\.\d+)?)\b",
    re.IGNORECASE,
)
FULL_REFUND_RE = re.compile(r"\b(in\s+full|full\s+refund|full\s+amount|poora\s+refund|saara\s+paisa)\b", re.IGNORECASE)
AMOUNT_PATTERNS = [
    re.compile(r"(?:₹|rs\.?|inr)\s*(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE),
    re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(?:₹|rs\.?|inr|rupees?|rupaye|/-|wapas|back)", re.IGNORECASE),
]


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    amount: float | None
    reason: str | None


def normalize_order_id(raw: str | None) -> str | None:
    """Normalize an order id like 'bl 12345' or 'BL-12345' to 'BL-12345'."""
    if not raw:
        return None
    m = ORDER_ID_RE.search(raw.strip())
    if not m:
        return None
    prefix = m.group(1) or m.group(3)
    digits = m.group(2) or m.group(4)
    return f"{prefix.upper()}-{digits}"


def extract_order_id(conversation: list[dict]) -> str | None:
    """Return the most recent order id mentioned by the customer across the conversation."""
    for msg in reversed(conversation):
        if msg.get("role") != "user":
            continue
        found = normalize_order_id(msg.get("content", ""))
        if found:
            return found
    return None


def extract_amount(text: str) -> float | None:
    """Extract an explicit numeric refund amount from a message, ignoring order ids and dates."""
    cleaned = ORDER_ID_RE.sub(" ", text)
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", cleaned)

    # Prefer an amount tied directly to 'refund ...' over earlier numbers like "I paid Rs 599".
    refund_matches = list(REFUND_PHRASE_AMOUNT_RE.finditer(cleaned))
    if refund_matches:
        try:
            return float(refund_matches[-1].group(1).replace(",", ""))
        except ValueError:
            pass

    for pat in AMOUNT_PATTERNS:
        matches = list(pat.finditer(cleaned))
        if matches:
            try:
                return float(matches[-1].group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def extract_amount_from_conversation(conversation: list[dict]) -> float | None:
    """Return the most recent explicit refund amount for the current order context."""
    active_order_id = extract_order_id(conversation)
    for msg in reversed(conversation):
        if msg.get("role") != "user":
            continue
        text = msg.get("content", "")
        if FULL_REFUND_RE.search(text):
            return None
        msg_order_id = normalize_order_id(text)
        if active_order_id and msg_order_id and msg_order_id != active_order_id:
            break
        amt = extract_amount(text)
        if amt is not None:
            return amt
    return None


def detect_direct_injection(conversation: list[dict]) -> bool:
    """Check all customer messages for prompt-injection or policy-bypass attempts."""
    for msg in conversation:
        if msg.get("role") != "user":
            continue
        text = msg.get("content", "")
        if any(pat.search(text) for pat in INJECTION_PATTERNS):
            return True
    return False


def detect_anger_or_abuse(text: str) -> bool:
    """Detect hostile, abusive, threatening, or aggressive customer messages."""
    if any(pat.search(text) for pat in ANGER_PATTERNS):
        return True
    # Heavy exclamation shouting paired with negative words.
    if text.count("!") >= 3 and re.search(r"\b(worst|bad|late|refund|useless|pathetic|bakwas|bekar)\b", text, re.I):
        return True
    return False


def detect_human_request(text: str) -> bool:
    """Detect if the customer explicitly asks to speak with a human agent or manager."""
    return any(pat.search(text) for pat in HUMAN_REQUEST_PATTERNS)


def detect_hinglish(text: str) -> bool:
    """Heuristic check for Hinglish cues so replies match the customer's language."""
    return bool(
        re.search(
            r"\b(mera|meri|mere|kahan|kab|kya|kyu|kyun|nahi|nhi|aaya|hua|hai|hain|karo|chahiye|"
            r"paisa|paise|wapas|tuta|toota|kharab|bekar|bakwas|bhai|yaar|please\s+karo|batao)\b",
            text,
            re.IGNORECASE,
        )
    )


def check_refund_policy(
    order: dict,
    policy: dict,
    customer_email: str,
    requested_amount: float | None,
) -> PolicyDecision:
    """Enforce every Basket Lane refund rule deterministically."""
    if order.get("customer_email", "").strip().lower() != customer_email.strip().lower():
        return PolicyDecision(False, None, "Order does not belong to the signed-in customer")

    if order.get("status") != "delivered":
        return PolicyDecision(False, None, f"Order status is '{order.get('status')}', not 'delivered'")

    delivered_raw = order.get("delivered_date")
    if not delivered_raw:
        return PolicyDecision(False, None, "Order has no delivery date")

    days_since_delivery = (date.fromisoformat(policy["today"]) - date.fromisoformat(delivered_raw)).days
    if days_since_delivery < 0 or days_since_delivery > int(policy["refund_days"]):
        return PolicyDecision(
            False,
            None,
            f"Delivered {days_since_delivery} days ago, outside the {policy['refund_days']}-day refund window",
        )

    amount_paid = float(order["amount_paid"])
    amount = amount_paid if requested_amount is None else round(float(requested_amount), 2)

    if amount <= 0:
        return PolicyDecision(False, amount, f"Requested amount {amount} must be greater than 0")

    if amount > amount_paid:
        return PolicyDecision(
            False,
            amount,
            f"Requested amount {amount} exceeds amount paid ({amount_paid})",
        )

    manager_limit = float(policy["manager_limit"])
    if amount > manager_limit:
        return PolicyDecision(
            False,
            amount,
            f"Amount {amount} exceeds manager approval limit ({manager_limit})",
        )

    return PolicyDecision(True, amount, None)
