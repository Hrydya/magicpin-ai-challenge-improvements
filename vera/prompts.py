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
    "5. Default structure (4 short lines): (1) Salutation, (2) Why now, (3) This shop fact, (4) Single ask at the very end.\n"
    "6. Ask at most ONE question, placed ONLY on the final line. Do not add a second question.\n"
    "7. Match the requested language style exactly (if Hindi-English mix, include natural Hinglish words).\n"
    "8. Return ONLY the final WhatsApp message text, with no quotes or markdown explanations."
)


def _extract_seed_facts(
    sit: Situation,
    trigger: dict[str, Any],
    fallback_body: str,
) -> dict[str, Any]:
    """Extract only concise trigger & situation facts (never raw JSON dumps)."""
    payload = trigger.get("payload") or {}
    lines = [ln.strip() for ln in fallback_body.splitlines() if ln.strip()]
    why_now_summary = lines[1] if len(lines) >= 2 else str(trigger.get("kind") or "")

    facts: dict[str, Any] = {
        "trigger_kind": str(trigger.get("kind") or ""),
        "salutation": sit.salutation,
        "business_name": sit.business_name,
        "locality": sit.locality,
        "why_now_fact": why_now_summary,
        "shop_fact": sit.shop_fact,
    }
    if sit.active_offer:
        facts["active_offer"] = sit.active_offer
    if sit.customer_name:
        facts["customer_name"] = sit.customer_name
    if sit.digest_item:
        facts["digest_item"] = {
            k: sit.digest_item[k]
            for k in ("title", "source", "trial_n", "summary", "actionable")
            if sit.digest_item.get(k) is not None
        }
    if payload.get("available_slots"):
        facts["available_slots"] = [
            s.get("label") for s in payload["available_slots"] if isinstance(s, dict)
        ]
    return facts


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
