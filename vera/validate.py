"""Semantic, factual, policy, and style validation for composed messages."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from vera.facts import FactAllowlist, NUMBER_RE, normalize_num_str
from vera.situation import Situation

URL_RE = re.compile(r"(https?://|www\.|\b[a-z0-9-]+\.(com|in|org|net|io)\b)", re.IGNORECASE)
RUPEE_RE = re.compile(r"₹\s*([\d,]+(?:\.\d+)?)")

INTERNAL_JARGON: tuple[str, ...] = (
    "suppression_key",
    "triggercontext",
    "merchantcontext",
    "categorycontext",
    "customercontext",
    "lapsed_soft",
    "lapsed_hard",
    "merchant_on_behalf",
)

KNOWN_AUTHORITY_KEYWORDS: tuple[str, ...] = (
    "JIDA",
    "DCI",
    "CDSCO",
    "ICMR",
    "DGCI",
    "DCGI",
    "FSSAI",
    "GST Council",
    "FDA",
    "IDA",
)

HINGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "aap",
        "aapka",
        "aapki",
        "aapke",
        "apke",
        "apna",
        "abhi",
        "aur",
        "baad",
        "bas",
        "bataiye",
        "batayein",
        "bhejein",
        "bhejun",
        "chahiye",
        "din",
        "dino",
        "dhyan",
        "ek",
        "gaye",
        "hafta",
        "hafte",
        "hai",
        "hain",
        "ho",
        "hongi",
        "hoon",
        "isko",
        "ji",
        "ka",
        "kaafi",
        "kar",
        "karein",
        "karne",
        "karun",
        "kaunsi",
        "ke",
        "khatam",
        "ki",
        "ko",
        "kya",
        "liye",
        "maang",
        "mein",
        "nahi",
        "namaste",
        "pe",
        "pichle",
        "raha",
        "rahe",
        "rahi",
        "sabse",
        "se",
        "toh",
        "usi",
        "ya",
        "yahan",
        "zaroori",
        "zyada",
    }
)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a composed outbound message."""

    valid: bool
    errors: tuple[str, ...] = field(default_factory=tuple)


def validate_message(
    body: str,
    cta: str,
    send_as: Literal["vera", "merchant_on_behalf"],
    situation: Situation,
    allowlist: FactAllowlist | None = None,
) -> ValidationResult:
    """Validate factual grounding, taboos, URLs, CTA shape, sender, and language."""
    al = allowlist or situation.allowlist
    errors: list[str] = []

    text = (body or "").strip()
    if not text:
        return ValidationResult(valid=False, errors=("empty_body",))

    # 1. Sender verification
    if send_as != situation.send_as:
        errors.append(f"wrong_send_as:expected_{situation.send_as}_got_{send_as}")

    # 2. No URLs (Meta compliance / -3 penalty avoidance)
    if URL_RE.search(text):
        errors.append("url_not_allowed")

    # 3. No internal jargon
    lower = text.lower()
    for term in INTERNAL_JARGON:
        if term in lower:
            errors.append(f"internal_jargon:{term}")

    # 4. Category taboo phrases (hard reject)
    for taboo in al.taboo_phrases:
        pattern = re.compile(rf"\b{re.escape(taboo)}\b", re.IGNORECASE)
        if pattern.search(text):
            errors.append(f"taboo_phrase:{taboo}")

    # 5. Every digit / number must be in the closed allowlist
    for m in NUMBER_RE.finditer(text):
        norm = normalize_num_str(m.group(0))
        if norm not in al.allowed_numbers:
            errors.append(f"unallowlisted_number:{m.group(0)}")

    # 5b. Semantic metric relabeling: never attach a real number to the wrong metric label
    metric_aliases = {
        "views": ("views", "view"),
        "calls": ("calls", "call"),
        "directions": ("directions", "direction requests", "direction request"),
        "leads": ("leads", "lead"),
        "ctr": ("ctr", "click rate", "listing click rate"),
    }
    for metric_name, aliases in metric_aliases.items():
        for alias in aliases:
            pattern = re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s*(?:%\s*)?{re.escape(alias)}\b", re.IGNORECASE)
            for m in pattern.finditer(text):
                presented = normalize_num_str(m.group(1))
                for actual_name, actual_value in situation.merchant_metrics.items():
                    candidates = {normalize_num_str(str(actual_value))}
                    if actual_name == "ctr":
                        if "%" not in m.group(0):
                            continue
                        try:
                            pct = round(float(actual_value) * 100.0, 1)
                            candidates.add(normalize_num_str(str(pct)))
                            candidates.add(normalize_num_str(str(round(pct))))
                        except (TypeError, ValueError):
                            pass
                    if presented in candidates and actual_name != metric_name:
                        errors.append(f"metric_mislabel:{presented}_{alias}_is_{actual_name}")

    # 6. Every rupee price must be in allowed prices or numbers from offers/payload
    for m in RUPEE_RE.finditer(text):
        norm_price = normalize_num_str(m.group(1))
        if norm_price not in al.allowed_prices and norm_price not in al.allowed_numbers:
            errors.append(f"unallowlisted_price:₹{m.group(1)}")

    # 7. Semantic citation verification: any authority/journal keyword must belong to allowlist
    combined_sources = " ".join(al.allowed_sources).upper()
    for kw in KNOWN_AUTHORITY_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", text) and kw.upper() not in combined_sources:
            errors.append(f"ungrounded_citation:{kw}")

    # 8. CTA & question discipline: at most 1 primary ask at the end
    q_count = text.count("?")
    if cta == "none" and q_count > 0:
        errors.append("question_in_no_cta_message")
    elif q_count > 1:
        errors.append("multiple_questions")
    elif q_count == 1:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        last_line = lines[-1] if lines else text
        if "?" not in last_line:
            errors.append("question_not_at_end")

    if cta == "binary_yes_no":
        if not re.search(r"\b(yes|stop|confirm)\b", lower):
            errors.append("missing_binary_keywords")
        if not situation.use_hinglish and not re.search(r"\breply\s+yes\b", lower):
            if "confirm" not in lower:
                errors.append("missing_reply_yes_binary_cta")

    # 9. Language preference match when Hindi-English mix is requested
    if situation.use_hinglish:
        tokens = set(re.findall(r"[a-zA-Z]+", lower))
        if not (tokens & HINGLISH_MARKERS):
            errors.append("missing_hinglish_code_mix")

    return ValidationResult(valid=len(errors) == 0, errors=tuple(errors))
