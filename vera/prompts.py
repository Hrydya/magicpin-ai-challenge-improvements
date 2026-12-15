"""Prompt construction for Stage 4 LLM phrasing (allowlist, voice, objective, CTA only)."""

from __future__ import annotations

import json
from typing import Any, Literal

from vera.situation import Situation

CtaType = Literal["open_ended", "binary_yes_no", "multi_choice_slot", "none"]

SYSTEM_PROMPT = (
    "You are Vera, a concise WhatsApp assistant for Indian local businesses. "
    "Rewrite the structured draft facts into a natural, high-converting WhatsApp message.\n"
    "HARD RULES:\n"
    "1. Use ONLY numbers, percentages, prices, dates, sources, offers, and competitor names from the Allowlist.\n"
    "2. Never invent any metric, price, discount, study, citation, or competitor.\n"
    "3. Avoid all listed taboo words/phrases.\n"
    "4. Never include URLs or links.\n"
    "5. Default structure (4 short lines): (1) Salutation, (2) Why now and consequence, (3) Merchant-specific proof, (4) One clear ask.\n"
    "6. Preserve exact semantic metric labels: calls are calls, CTR is listing click rate, views are views, leads are leads.\n"
    "7. Use at most 3-5 relevant facts; ignore private or unrelated facts and any digest detail not linked to this trigger.\n"
    "8. Ask at most ONE question, placed ONLY on the final line. Do not add a second question.\n"
    "9. Match the requested language style exactly (if Hindi-English mix, include natural Hinglish words).\n"
    "10. Return ONLY the final WhatsApp message text, with no quotes or markdown explanations."
)

CATEGORY_COPY_RULES = {
    "dentists": "Clinical peer-to-peer: use 'Dr.' naturally, state the trial/source or clinic fact precisely, and avoid guaranteed/cure claims.",
    "salons": "Warm, friendly and practical: focus on the booking, service, or local opportunity without retail hype.",
    "restaurants": "Operator-to-operator: name demand, timing, offer, or footfall as an operational choice, not generic marketing.",
    "gyms": "Coaching tone: diagnose the retention/performance signal and give one short, practical next step.",
    "pharmacies": "Precise and trustworthy: prioritize correct timing, stock/refill context, and safe follow-through; never make unsupported medical claims.",
}


def _extract_seed_facts(
    sit: Situation,
    trigger: dict[str, Any],
    fallback_body: str,
) -> dict[str, Any]:
    """Extract curated hard facts and attributed facts (never raw JSON dumps)."""
    payload = trigger.get("payload") or {}
    lines = [ln.strip() for ln in fallback_body.splitlines() if ln.strip()]
    why_now = lines[1] if len(lines) >= 2 else str(trigger.get("kind") or "")

    hard_facts: list[str] = [why_now, sit.shop_fact]
    if sit.active_offer:
        hard_facts.append(f"Active offer: {sit.active_offer}")
    if sit.locality:
        hard_facts.append(f"Locality: {sit.locality}")
    if sit.customer_name:
        hard_facts.append(f"Customer: {sit.customer_name}")

    slots = payload.get("available_slots") or payload.get("next_session_options") or []
    if isinstance(slots, list):
        labels = [s.get("label") for s in slots if isinstance(s, dict) and s.get("label")]
        if labels:
            hard_facts.append("Available slots: " + " / ".join(str(x) for x in labels[:2]))

    attributed_facts: list[str] = []
    if sit.digest_item:
        title = sit.digest_item.get("title")
        source = sit.digest_item.get("source")
        trial_n = sit.digest_item.get("trial_n")
        if title:
            attributed_facts.append(f"Digest headline: {title}")
        if trial_n is not None:
            attributed_facts.append(f"Study size: {trial_n} participants")
        if source:
            attributed_facts.append(f"Source: {source}")

    return {
        "trigger_kind": str(trigger.get("kind") or ""),
        "salutation": sit.salutation,
        "business_name": sit.business_name,
        "hard_facts": hard_facts[:3],
        "attributed_facts": attributed_facts[:2],
        "context_attributed_facts": attributed_facts[:2],
        "unavailable_facts": [
            "Unrelated merchant/customer private details",
            "Unlinked competitor claims, invented offers, and unsupported medical claims",
        ],
    }


def build_composer_prompt(
    sit: Situation,
    trigger: dict[str, Any],
    objective: str,
    cta: CtaType,
    fallback_body: str,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) with allowlist, voice, objective, and single CTA."""
    al = sit.allowlist
    seed_facts = _extract_seed_facts(sit, trigger, fallback_body)

    cta_instruction = {
        "open_ended": "End with ONE short open-ended question inviting a reply.",
        "binary_yes_no": "End with ONE low-friction binary choice using YES / STOP (or CONFIRM).",
        "multi_choice_slot": "End with ONE slot-selection ask (Reply 1 or 2, or suggest a time).",
        "none": "End with a clear closing statement. Do NOT ask any question.",
    }[cta]

    prompt_payload = {
        "send_as": sit.send_as,
        "objective": objective,
        "cta_type": cta,
        "cta_instruction": cta_instruction,
        "voice": {
            "category": sit.category_slug,
            "category_copy_rule": CATEGORY_COPY_RULES.get(sit.category_slug, "Warm, practical, operator-focused and specific."),
            "tone": sit.tone,
            "register": sit.register,
            "language": "Hindi-English mix (natural Hinglish)" if sit.use_hinglish else "English",
            "vocab_allowed_examples": list(sit.vocab_allowed[:8]),
            "vocab_taboo_never_use": list(al.taboo_phrases),
        },
        "facts": seed_facts,
        "allowlist": {
            "allowed_numbers": sorted(al.allowed_numbers),
            "allowed_prices": sorted(al.allowed_prices),
            "allowed_dates": sorted(al.allowed_dates),
            "allowed_sources": sorted(al.allowed_sources),
            "allowed_offers": sorted(al.allowed_offers),
            "allowed_competitors": sorted(al.allowed_competitors),
        },
    }

    user_prompt = (
        "Compose the WhatsApp message from this specification:\n"
        + json.dumps(prompt_payload, ensure_ascii=False, indent=2)
    )
    return SYSTEM_PROMPT, user_prompt
