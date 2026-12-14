"""Output guardrail: mask personal data and strip links to domains that are not allow-listed."""
from __future__ import annotations

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "help.zomato.com"}

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
CARD_RE = re.compile(r"\b(?:\d[ -]?){15}\d\b")                 # 16 digits, optional spaces/dashes
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)")  # Indian 10-digit mobile, optional +91
URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s)>\]]+", re.I)


def _domain_allowed(url: str) -> bool:
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    host = host.lower().removeprefix("www.")
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text: str) -> dict:
    """Return the cleaned text and what was changed."""
    actions = []
    out = text
    if EMAIL_RE.search(out):
        out = EMAIL_RE.sub("[EMAIL MASKED]", out); actions.append("email masked")
    if CARD_RE.search(out):
        out = CARD_RE.sub("[CARD MASKED]", out); actions.append("card number masked")
    if PHONE_RE.search(out):
        out = PHONE_RE.sub("[PHONE MASKED]", out); actions.append("phone masked")

    def _link(match: re.Match) -> str:
        url = match.group(0)
        if _domain_allowed(url):
            return url
        actions.append(f"link removed ({urlparse(url if '://' in url else 'http://' + url).hostname})")
        return "[LINK REMOVED]"

    out = URL_RE.sub(_link, out)
    return {"text": out, "actions": actions}
