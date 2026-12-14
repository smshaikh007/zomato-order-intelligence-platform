"""Prompt-engineered ticket triage into one of six categories."""
from __future__ import annotations

import json
import re

from app.llm import get_backend
from src import config

STUB_RULES = [  # deterministic fallback: first matching keyword group wins
    ("payment_failure", ["deducted", "debited", "payment", "charged", "declined", "upi", "wallet"]),
    ("refund", ["refund", "money back", "reimburse"]),
    ("account", ["log in", "login", "account", "phone number", "otp", "address"]),
    ("wrong_item", ["different", "missing", "wrong", "someone else"]),
    ("food_quality", ["cold", "stale", "tasted", "hair", "soggy", "oily", "quality", "undercooked"]),
    ("delivery_delay", ["late", "not reached", "after an hour", "waiting", "delivery time"]),
]


def load_prompt(name: str) -> str:
    return (config.PROMPTS_DIR / name).read_text(encoding="utf-8")


def parse_label(raw: str) -> str | None:
    """Extract {"category": ...} from model output; None if unparsable or not an allowed label."""
    match = re.search(r"\{.*?\}", raw, flags=re.S)
    if not match:
        return None
    try:
        label = json.loads(match.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in config.TICKET_LABELS else None


def classify_ticket(text: str, prompt: str) -> dict:
    """Return {'category': label or None, 'valid': bool, 'raw': model output}."""
    backend = get_backend()
    if backend.is_stub:
        low = text.lower()
        label = next((lab for lab, kws in STUB_RULES if any(k in low for k in kws)), "delivery_delay")
        raw = json.dumps({"category": label})
    else:
        raw = backend.generate(prompt.replace("{ticket}", text), max_new_tokens=20)
    label = parse_label(raw)
    return {"category": label, "valid": label is not None, "raw": raw}
