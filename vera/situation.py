"""Structured situation extraction from the 4 contexts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from vera.facts import FactAllowlist, build_fact_allowlist


@dataclass(frozen=True)
class Situation:
    """Grounded summary of the 4 contexts ready for composition and validation."""

    category_slug: str
    send_as: Literal["vera", "merchant_on_behalf"]
    salutation: str
    owner_name: str
    business_name: str
    locality: str
    city: str
    tone: str
    register: str
    use_hinglish: bool
    language_label: str
    vocab_allowed: tuple[str, ...]
    shop_fact: str
    active_offer: str | None
    merchant_metrics: dict[str, Any]
    customer_name: str | None
    digest_item: dict[str, Any] | None
    allowlist: FactAllowlist


def _detect_language_preference(
    category: dict[str, Any],
    merchant: dict[str, Any],
    customer: dict[str, Any] | None,
    send_as: Literal["vera", "merchant_on_behalf"],
) -> tuple[bool, str]:
    """Determine whether Hindi-English code-mix should be used."""
    voice = category.get("voice") or {}
    code_mix = str(voice.get("code_mix") or "")

    if send_as == "merchant_on_behalf" and customer is not None:
        lang_pref = str((customer.get("identity") or {}).get("language_pref") or "english")
        lower = lang_pref.lower()
        if "hi" in lower:
            return True, lang_pref
        return False, lang_pref

    languages = [str(x).lower() for x in (merchant.get("identity") or {}).get("languages") or []]
    if "hi" in languages and code_mix != "english_primary_some_hindi":
        return True, "hi-en mix"
    return False, "en"


def _build_salutation(
    category: dict[str, Any],
    merchant: dict[str, Any],
    customer: dict[str, Any] | None,
    send_as: Literal["vera", "merchant_on_behalf"],
) -> str:
    """Choose the appropriate category- and recipient-specific salutation."""
    m_id = merchant.get("identity") or {}
    owner = str(m_id.get("owner_first_name") or m_id.get("name") or "there")
    biz_name = str(m_id.get("name") or "our team")
    slug = str(category.get("slug") or "")

    if send_as == "merchant_on_behalf" and customer is not None:
        c_id = customer.get("identity") or {}
        cust_name = str(c_id.get("name") or "there")
        if c_id.get("senior_citizen") and slug == "pharmacies":
            return f"Namaste — {biz_name} yahan"
        if cust_name.startswith("("):
            return f"Namaste, {biz_name} here"
        return f"Hi {cust_name}, {biz_name} here"

    if slug == "dentists":
        return owner if owner.startswith("Dr.") else f"Dr. {owner}"
    return f"Hi {owner}"


def _pick_active_offer(merchant: dict[str, Any]) -> str | None:
    """Return the first active offer title for the merchant, if any."""
    for offer in merchant.get("offers", []):
        if isinstance(offer, dict) and offer.get("status") == "active" and offer.get("title"):
            return str(offer["title"])
    return None


def _pick_shop_fact(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    digest_item: dict[str, Any] | None,
) -> str:
    """Select the single most relevant grounded fact about this specific shop."""
    kind = str(trigger.get("kind") or "")
    payload = trigger.get("payload") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    agg = merchant.get("customer_aggregate") or {}
    m_id = merchant.get("identity") or {}
    locality = str(m_id.get("locality") or "")
    active_offer = _pick_active_offer(merchant)

    # 1. Digest targeting high-risk adults -> surface merchant's cohort count
    if digest_item and digest_item.get("patient_segment") == "high_risk_adults":
        if agg.get("high_risk_adult_count") is not None:
            return f"You have {agg['high_risk_adult_count']} high-risk adult patients in your roster."

    # 2. Supply alert / chronic refill -> chronic Rx count
    if kind in {"supply_alert", "chronic_refill_due"} and agg.get("chronic_rx_count") is not None:
        return f"Your store has {agg['chronic_rx_count']} chronic-Rx customers on record."

    # 3. IPL match or festival -> leverage active offer
    if kind in {"ipl_match_today", "festival_upcoming"} and active_offer:
        return f"Your active offer '{active_offer}' is already live to anchor this."

    # 4. Competitor opened -> contrast active offer or CTR vs peer
    if kind == "competitor_opened":
        if active_offer:
            return f"Your current active offer is '{active_offer}' in {locality}."
        if perf.get("ctr") is not None and peer.get("avg_ctr") is not None:
            return (
                f"Your 30d CTR is {perf['ctr'] * 100:.1f}% "
                f"(peer avg {peer['avg_ctr'] * 100:.1f}%)."
            )

    # 5. Seasonal dip / perf dip -> active members or peer comparison
    if kind in {"perf_dip", "seasonal_perf_dip"}:
        if agg.get("total_active_members") is not None:
            return f"You currently have {agg['total_active_members']} active members to focus retention on."
        if perf.get("views") is not None and perf.get("calls") is not None:
            return f"Over the last {perf.get('window_days', 30)} days you had {perf['views']} views and {perf['calls']} calls."

    # 6. Review theme emerged -> contrast with positive theme or review stats
    if kind == "review_theme_emerged":
        for rt in merchant.get("review_themes", []):
            if rt.get("sentiment") == "pos" and rt.get("occurrences_30d") is not None:
                return f"Meanwhile, '{rt['theme'].replace('_', ' ')}' has {rt['occurrences_30d']} positive mentions in 30 days."

    # 7. Winback eligible -> lapsed count
    if kind == "winback_eligible" and agg.get("lapsed_90d_plus") is not None:
        return f"You have {agg['lapsed_90d_plus']} lapsed customers ready to re-engage."

    # 8. CTR vs peer benchmark if below peer
    if (
        perf.get("ctr") is not None
        and peer.get("avg_ctr") is not None
        and perf["ctr"] < peer["avg_ctr"]
    ):
        return (
            f"Your 30-day CTR is {perf['ctr'] * 100:.1f}% vs {peer['avg_ctr'] * 100:.1f}% "
            f"peer median in {locality}."
        )

    # 9. Active offer fallback
    if active_offer:
        return f"Your '{active_offer}' offer is currently active in {locality}."

    # 10. Verified performance numbers fallback
    if perf.get("views") is not None and perf.get("calls") is not None:
        return f"In the last {perf.get('window_days', 30)} days you logged {perf['views']} views and {perf['calls']} calls."

    return f"Based on your profile in {locality}."


def build_situation(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    digest_item: dict[str, Any] | None = None,
) -> Situation:
    """Assemble a grounded Situation object from the 4 contexts."""
    scope = trigger.get("scope", "merchant")
    send_as: Literal["vera", "merchant_on_behalf"] = (
        "merchant_on_behalf" if scope == "customer" and customer is not None else "vera"
    )
    m_id = merchant.get("identity") or {}
    voice = category.get("voice") or {}

    use_hinglish, language_label = _detect_language_preference(
        category=category,
        merchant=merchant,
        customer=customer,
        send_as=send_as,
    )
    salutation = _build_salutation(
        category=category,
        merchant=merchant,
        customer=customer,
        send_as=send_as,
    )
    allowlist = build_fact_allowlist(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        digest_item=digest_item,
    )
    shop_fact = _pick_shop_fact(
        category=category,
        merchant=merchant,
        trigger=trigger,
        digest_item=digest_item,
    )

    perf = merchant.get("performance") or {}
    merchant_metrics = {
        key: perf[key]
        for key in ("views", "calls", "directions", "leads", "ctr")
        if perf.get(key) is not None
    }

    return Situation(
        category_slug=str(category.get("slug") or ""),
        send_as=send_as,
        salutation=salutation,
        owner_name=str(m_id.get("owner_first_name") or m_id.get("name") or ""),
        business_name=str(m_id.get("name") or ""),
        locality=str(m_id.get("locality") or ""),
        city=str(m_id.get("city") or ""),
        tone=str(voice.get("tone") or "warm_practical"),
        register=str(voice.get("register") or "peer"),
        use_hinglish=use_hinglish,
        language_label=language_label,
        vocab_allowed=tuple(str(v) for v in (voice.get("vocab_allowed") or [])),
        shop_fact=shop_fact,
        active_offer=_pick_active_offer(merchant),
        merchant_metrics=merchant_metrics,
        customer_name=(
            str((customer.get("identity") or {}).get("name") or "")
            if customer is not None
            else None
        ),
        digest_item=digest_item,
        allowlist=allowlist,
    )
