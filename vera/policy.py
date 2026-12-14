"""Hard eligibility policy checks for proactive triggers.

Eligibility is strictly separated from ranking: a trigger that fails any
hard gate is never sent, regardless of urgency or rank.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from vera.store import ContextStore, parse_iso_datetime

# Consent scopes that authorize each customer-scoped trigger kind.
CUSTOMER_KIND_CONSENT_MAP: dict[str, set[str]] = {
    "recall_due": {"recall_reminders", "appointment_reminders"},
    "appointment_tomorrow": {"appointment_reminders"},
    "chronic_refill_due": {"refill_reminders", "recall_reminders"},
    "trial_followup": {
        "kids_program_updates",
        "program_updates",
        "trial_followup",
        "appointment_reminders",
        "promotional_offers",
    },
    "wedding_package_followup": {
        "bridal_package_followup",
        "appointment_reminders",
        "promotional_offers",
    },
    "customer_lapsed_soft": {
        "winback_offers",
        "recall_reminders",
        "promotional_offers",
        "renewal_reminders",
    },
    "customer_lapsed_hard": {
        "winback_offers",
        "renewal_reminders",
    },
}

# Trigger kinds that must resolve a linked digest/alert item in category.digest.
DIGEST_LINKED_KINDS: set[str] = {
    "research_digest",
    "research_digest_release",
    "regulation_change",
    "cde_opportunity",
    "supply_alert",
}

PERF_METRIC_KINDS: set[str] = {
    "perf_dip",
    "perf_spike",
    "seasonal_perf_dip",
}


@dataclass(frozen=True)
class EligibilityResult:
    """Result of evaluating hard eligibility rules for a single trigger."""

    eligible: bool
    trigger_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    send_as: Literal["vera", "merchant_on_behalf"] = "vera"
    reasons: tuple[str, ...] = field(default_factory=tuple)
    merchant: dict[str, Any] | None = None
    category: dict[str, Any] | None = None
    customer: dict[str, Any] | None = None
    digest_item: dict[str, Any] | None = None


def _extract_linked_digest_id(payload: dict[str, Any]) -> str | None:
    """Return the digest item identifier referenced by a trigger payload, if any."""
    for key in ("top_item_id", "digest_item_id", "alert_id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    top_item = payload.get("top_item")
    if isinstance(top_item, dict) and isinstance(top_item.get("id"), str):
        return top_item["id"].strip()
    return None


def _find_digest_item(category: dict[str, Any], item_id: str) -> dict[str, Any] | None:
    """Look up a digest entry by id inside CategoryContext.digest."""
    for item in category.get("digest", []):
        if isinstance(item, dict) and item.get("id") == item_id:
            return item
    return None


def _has_matching_consent(customer: dict[str, Any], trigger_kind: str) -> bool:
    """Verify customer opt-in status and consent scope for the trigger kind."""
    prefs = customer.get("preferences") or {}
    if prefs.get("reminder_opt_in") is False:
        return False
    if prefs.get("channel") == "none_recorded":
        return False

    consent = customer.get("consent") or {}
    if not consent.get("opted_in_at"):
        return False
    scopes = set(consent.get("scope") or [])
    if not scopes:
        return False

    allowed = CUSTOMER_KIND_CONSENT_MAP.get(trigger_kind)
    if allowed is None:
        return False
    return bool(scopes & allowed)


def evaluate_trigger_eligibility(
    store: ContextStore,
    trigger: dict[str, Any],
    now_iso: str,
) -> EligibilityResult:
    """Evaluate all hard eligibility gates for a trigger at tick time `now_iso`."""
    trigger_id = str(trigger.get("id") or "")
    payload = trigger.get("payload") or {}
    scope = trigger.get("scope", "merchant")
    kind = str(trigger.get("kind") or "")
    send_as: Literal["vera", "merchant_on_behalf"] = (
        "merchant_on_behalf" if scope == "customer" else "vera"
    )

    merchant_id = trigger.get("merchant_id") or payload.get("merchant_id")
    customer_id = trigger.get("customer_id") or payload.get("customer_id")

    # 1. Expiry check against tick's `now`
    now_dt = parse_iso_datetime(now_iso)
    exp_dt = parse_iso_datetime(trigger.get("expires_at"))
    if now_dt is None or exp_dt is None or exp_dt <= now_dt:
        return EligibilityResult(
            eligible=False,
            trigger_id=trigger_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            send_as=send_as,
            reasons=("trigger_expired",),
        )

    # 2. Suppression key dedup
    suppression_key = trigger.get("suppression_key")
    if store.is_suppression_sent(suppression_key):
        return EligibilityResult(
            eligible=False,
            trigger_id=trigger_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            send_as=send_as,
            reasons=("suppression_key_already_sent",),
        )

    # 3. Merchant and Category must already be stored
    if not merchant_id:
        return EligibilityResult(
            eligible=False,
            trigger_id=trigger_id,
            send_as=send_as,
            reasons=("missing_merchant_id",),
        )

    merchant = store.get("merchant", merchant_id)
    if merchant is None:
        return EligibilityResult(
            eligible=False,
            trigger_id=trigger_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            send_as=send_as,
            reasons=("merchant_not_found",),
        )

    category_slug = merchant.get("category_slug")
    category = store.get("category", category_slug) if category_slug else None
    if category is None:
        return EligibilityResult(
            eligible=False,
            trigger_id=trigger_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            send_as=send_as,
            reasons=("category_not_found",),
            merchant=merchant,
        )

    # 4. Merchant suppression / open conversation / unanswered turn cap
    if store.is_merchant_suppressed(merchant_id):
        return EligibilityResult(
            eligible=False,
            trigger_id=trigger_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            send_as=send_as,
            reasons=("merchant_suppressed",),
            merchant=merchant,
            category=category,
        )

    if store.has_open_conversation(merchant_id, now_iso=now_iso):
        return EligibilityResult(
            eligible=False,
            trigger_id=trigger_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            send_as=send_as,
            reasons=("merchant_has_open_conversation",),
            merchant=merchant,
            category=category,
        )

    if store.get_unanswered_outbound(merchant_id) >= 3:
        return EligibilityResult(
            eligible=False,
            trigger_id=trigger_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            send_as=send_as,
            reasons=("max_unanswered_outbound_reached",),
            merchant=merchant,
            category=category,
        )

    # 5. Linked digest/research item verification
    linked_digest_id = _extract_linked_digest_id(payload)
    digest_item: dict[str, Any] | None = None
    if kind in DIGEST_LINKED_KINDS or linked_digest_id is not None:
        if not linked_digest_id:
            return EligibilityResult(
                eligible=False,
                trigger_id=trigger_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as=send_as,
                reasons=("missing_digest_item_id",),
                merchant=merchant,
                category=category,
            )
        digest_item = _find_digest_item(category, linked_digest_id)
        if digest_item is None:
            return EligibilityResult(
                eligible=False,
                trigger_id=trigger_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as=send_as,
                reasons=("digest_item_not_in_category",),
                merchant=merchant,
                category=category,
            )

    # 6. Performance metric check for perf triggers
    if kind in PERF_METRIC_KINDS:
        metric = payload.get("metric")
        perf = merchant.get("performance") or {}
        if metric and metric not in perf:
            return EligibilityResult(
                eligible=False,
                trigger_id=trigger_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as=send_as,
                reasons=("missing_performance_metric",),
                merchant=merchant,
                category=category,
            )

    # 7. Customer-scope requirements: stored customer + matching consent scope
    customer: dict[str, Any] | None = None
    if scope == "customer":
        if not customer_id:
            return EligibilityResult(
                eligible=False,
                trigger_id=trigger_id,
                merchant_id=merchant_id,
                send_as="merchant_on_behalf",
                reasons=("missing_customer_id",),
                merchant=merchant,
                category=category,
            )
        customer = store.get("customer", customer_id)
        if customer is None:
            return EligibilityResult(
                eligible=False,
                trigger_id=trigger_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as="merchant_on_behalf",
                reasons=("customer_not_found",),
                merchant=merchant,
                category=category,
            )
        if customer.get("merchant_id") != merchant_id:
            return EligibilityResult(
                eligible=False,
                trigger_id=trigger_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as="merchant_on_behalf",
                reasons=("customer_merchant_mismatch",),
                merchant=merchant,
                category=category,
                customer=customer,
            )
        if not _has_matching_consent(customer, kind):
            return EligibilityResult(
                eligible=False,
                trigger_id=trigger_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                send_as="merchant_on_behalf",
                reasons=("customer_consent_missing_or_unmatched",),
                merchant=merchant,
                category=category,
                customer=customer,
            )

    return EligibilityResult(
        eligible=True,
        trigger_id=trigger_id,
        merchant_id=merchant_id,
        customer_id=customer_id if scope == "customer" else None,
        send_as=send_as,
        merchant=merchant,
        category=category,
        customer=customer,
        digest_item=digest_item,
    )
