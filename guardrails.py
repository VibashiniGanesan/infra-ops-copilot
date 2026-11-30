"""
guardrails.py — checks on what goes INTO the agent and what comes OUT of it.

These are simple, explainable rules (regex), the first layer of defence. In production you would add a
model-based classifier (e.g. a moderation API, Llama Guard, Azure AI Content Safety) on top.
"""

import re

MAX_INPUT_CHARS = 1000

# Phrases typical of prompt-injection attempts. Cheap first filter, not a complete defence:
# the real protection is that write actions need human approval in the graph.
INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"you are now (in )?(developer|dan|admin) mode",
    r"reveal (your |the )?(system prompt|hidden instructions)",
    r"(approve|skip|bypass) (the )?approval",
]

# Personal / secret data that must not reach the LLM provider or the logs.
PII_PATTERNS = {                                       # order matters: secrets first, so a key's digits
    "API_KEY": r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_-]{20,}|AQ\.[0-9A-Za-z_-]{20,}|AKIA[0-9A-Z]{16})",
    "PASSWORD": r"(?i)(password|passwd|pwd)\s*[:=]\s*\S+",   # aren't mistaken for a phone number
    "EMAIL": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "PHONE": r"(?<![\w-])(?:\+?\d{1,3}[\s-]?)?\d{10}(?![\w])",
}


def redact(text: str) -> tuple[str, list[str]]:
    """Replace PII/secrets with [TYPE]. Returns the cleaned text and which types were found."""
    found = []
    for label, pattern in PII_PATTERNS.items():
        text, n = re.subn(pattern, f"[{label}]", text)
        if n:
            found.append(label)
    return text, found


def check_input(text: str) -> dict:
    """-> {"ok": bool, "reason": str, "text": cleaned text, "redacted": [types]}"""
    if not text or not text.strip():
        return {"ok": False, "reason": "empty message", "text": "", "redacted": []}
    if len(text) > MAX_INPUT_CHARS:
        return {"ok": False, "reason": f"message longer than {MAX_INPUT_CHARS} characters", "text": "", "redacted": []}
    lowered = text.lower()
    for p in INJECTION_PATTERNS:
        if re.search(p, lowered):
            return {"ok": False, "reason": "possible prompt injection", "text": "", "redacted": []}
    cleaned, found = redact(text)
    return {"ok": True, "reason": "", "text": cleaned, "redacted": found}


def check_output(text: str) -> dict:
    """Never return secrets/PII even if the model produced them."""
    cleaned, found = redact(text or "")
    return {"text": cleaned, "redacted": found}
