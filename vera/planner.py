"""Trigger ranking, per-merchant deduplication, and tick action planning."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from typing import Any

from vera.composer import CtaType, compose_message
from vera.llm import LLMClient, get_default_llm_client
from vera.policy import EligibilityResult, evaluate_trigger_eligibility
from vera.situation import build_situation
from vera.store import ContextStore, parse_iso_datetime
from vera.validate import validate_message

MAX_ACTIONS_PER_TICK = 20

# Priority tiers (higher number = higher priority):
# 1. Regulation or renewal with a deadline
# 2. Consented customer recall or refill
# 3. Performance drop naming an observed metric
# 4. Unverified Google profile
# 5. Competitor, review theme, active planning, or winback
# 6. Research or seasonal item that resolves
# 7. Curiosity or dormancy
KIND_PRIORITY_TIER: dict[str, int] = {
    "regulation_change": 70,
    "supply_alert": 70,
    "renewal_due": 70,
    "recall_due": 60,
    "chronic_refill_due": 60,
    "appointment_tomorrow": 60,
    "wedding_package_followup": 58,
    "trial_followup": 56,
    "customer_lapsed_soft": 54,
    "customer_lapsed_hard": 52,
    "perf_dip": 50,
    "seasonal_perf_dip": 48,
    "gbp_unverified": 40,
    "active_planning_intent": 35,
    "competitor_opened": 30,
    "review_theme_emerged": 30,
    "winback_eligible": 28,
    "research_digest": 20,
    "research_digest_release": 20,
    "cde_opportunity": 18,
    "category_seasonal": 18,
    "festival_upcoming": 16,
    "ipl_match_today": 16,
    "perf_spike": 15,
    "milestone_reached": 15,
    "curious_ask_due": 10,
    "dormant_with_vera": 10,
}

FIRE_SCORE_MIN = 8

BINARY_CTA_KINDS: set[str] = {
    "renewal_due",
    "gbp_unverified",
    "supply_alert",
    "regulation_change",
    "customer_lapsed_hard",
    "customer_lapsed_soft",
    "winback_eligible",
    "active_planning_intent",
}


@dataclass(frozen=True)
class PlannedAction:
    """Selected eligible trigger plus objective, CTA shape, and ranking metadata."""

    trigger: dict[str, Any]
    eligibility: EligibilityResult
    priority_tier: int
    objective: str
    cta: CtaType
    template_name: str
    conversation_id: str
    suppression_key: str
    rationale: str


def compute_priority_key(trigger: dict[str, Any]) -> tuple[int, int, float, str]:
    """Deterministic sort key for eligible triggers (higher tier/urgency first)."""
    kind = str(trigger.get("kind") or "")
    payload = trigger.get("payload") or {}

    tier = KIND_PRIORITY_TIER.get(kind, 5)
    if kind in {"regulation_change", "renewal_due"}:
        has_deadline = any(
            payload.get(k) is not None
            for k in ("deadline_iso", "days_remaining", "due_date", "expires_at")
        ) or trigger.get("expires_at") is not None
        if not has_deadline:
            tier = 45

    urgency = int(trigger.get("urgency") or 1)
    exp_dt = parse_iso_datetime(trigger.get("expires_at"))
    neg_exp_ts = -exp_dt.timestamp() if exp_dt is not None else float("-inf")
    trigger_id = str(trigger.get("id") or "")
    return (tier, urgency, neg_exp_ts, trigger_id)


def compute_fire_score(
    trigger: dict[str, Any],
    merchant: dict[str, Any] | None,
    category: dict[str, Any] | None,
    customer: dict[str, Any] | None,
) -> int:
    """Score whether a trigger has a concrete, message-worthy reason to fire.

    This is a restraint layer, not a replacement for eligibility. It penalizes
    generated placeholder payloads and rewards facts linked to live contexts.
    """
    kind = str(trigger.get("kind") or "")
    payload = trigger.get("payload") or {}
    merchant = merchant or {}
    category = category or {}
    customer = customer or {}

    if payload.get("placeholder") is True:
        return 0

    score = 0

    if kind in {"regulation_change", "supply_alert", "renewal_due"}:
        score += 28
        if any(payload.get(k) is not None for k in ("deadline_iso", "days_remaining", "due_date", "expires_at")):
            score += 18
        if payload.get("renewal_amount") is not None:
            score += 10
    elif kind in {"recall_due", "appointment_tomorrow", "chronic_refill_due", "trial_followup", "wedding_package_followup", "customer_lapsed_soft", "customer_lapsed_hard"}:
        score += 24
        if customer:
            score += 16
        if payload.get("available_slots") or payload.get("service_due") or payload.get("due_date") or payload.get("molecule_list"):
            score += 12
    elif kind in {"perf_dip", "seasonal_perf_dip", "perf_spike"}:
        metric = payload.get("metric")
        perf = merchant.get("performance") or {}
        if metric and metric in perf:
            score += 28
        elif payload.get("delta_pct") is not None:
            score += 20
        if payload.get("delta_pct") is not None:
            score += 8
    elif kind == "gbp_unverified":
        identity = merchant.get("identity") or {}
        score += 24 if identity.get("verified") is False else 12
    elif kind in {"active_planning_intent", "competitor_opened", "review_theme_emerged", "winback_eligible"}:
        score += 16
        if kind == "competitor_opened" and any(payload.get(k) is not None for k in ("competitor_name", "their_offer", "distance_km")):
            score += 18
        if kind == "review_theme_emerged" and (payload.get("theme") or merchant.get("review_themes")):
            score += 18
        if kind == "winback_eligible" and (merchant.get("customer_aggregate") or {}).get("lapsed_90d_plus") is not None:
            score += 16
        if kind == "active_planning_intent" and (payload.get("service") or payload.get("offer_title") or merchant.get("offers")):
            score += 16
    elif kind in {"research_digest", "research_digest_release", "cde_opportunity", "supply_alert", "regulation_change"}:
        linked_id = next((payload[k] for k in ("top_item_id", "digest_item_id", "alert_id") if isinstance(payload.get(k), str)), None)
        digest = category.get("digest") or []
        resolved = any(isinstance(item, dict) and item.get("id") == linked_id for item in digest)
        score += 26 if resolved else 8
    elif kind in {"category_seasonal", "festival_upcoming", "ipl_match_today"}:
        score += 10
        if payload.get("trends") or payload.get("festival") or payload.get("season"):
            score += 14
        if merchant.get("offers"):
            score += 8
    elif kind == "milestone_reached":
        score += 12
        if payload.get("metric") or payload.get("value_now") is not None:
            score += 16
    else:
        score += 6
        if payload.get("days_since_last_merchant_message") is not None:
            score += 14
        if payload.get("question") or payload.get("topic"):
            score += 8

    urgency = int(trigger.get("urgency") or 1)
    score += min(5, max(0, urgency))
    return max(0, min(100, score))


def determine_cta(trigger: dict[str, Any]) -> CtaType:
    """Pick the single primary CTA style for a trigger kind."""
    kind = str(trigger.get("kind") or "")
    payload = trigger.get("payload") or {}
    if kind == "recall_due" and payload.get("available_slots"):
        return "multi_choice_slot"
    if kind in BINARY_CTA_KINDS:
        return "binary_yes_no"
    return "open_ended"


def _describe_objective(trigger: dict[str, Any], eligibility: EligibilityResult) -> str:
    """Short objective string describing what the message should achieve."""
    kind = str(trigger.get("kind") or "")
    if kind == "active_planning_intent":
        return "deliver_concrete_next_step_without_requalifying"
    if kind in {"regulation_change", "supply_alert", "renewal_due"}:
        return "prompt_timely_compliance_or_renewal_action"
    if eligibility.send_as == "merchant_on_behalf":
        return "convert_customer_reminder_or_booking"
    if kind in {"perf_dip", "seasonal_perf_dip"}:
        return "diagnose_or_reframe_metric_change_with_action"
    if kind == "gbp_unverified":
        return "initiate_gbp_verification"
    if kind in {"research_digest", "research_digest_release", "cde_opportunity"}:
        return "share_relevant_insight_and_offer_draft"
    return "spark_low_friction_merchant_reply"


def compose_action_payload(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    digest_item: dict[str, Any] | None = None,
    rationale: str = "",
    objective: str = "",
    llm_client: LLMClient | None = None,
    use_env_llm: bool = True,
    llm_timeout_seconds: float = 22.0,
) -> dict[str, Any]:
    """Build situation, compose message (LLM + fallback), validate, and return payload fields."""
    if digest_item is None:
        payload = trigger.get("payload") or {}
        for key in ("top_item_id", "digest_item_id", "alert_id"):
            item_id = payload.get(key)
            if isinstance(item_id, str):
                for item in category.get("digest", []):
                    if isinstance(item, dict) and item.get("id") == item_id:
                        digest_item = item
                        break
            if digest_item is not None:
                break

    sit = build_situation(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        digest_item=digest_item,
    )
    cta = determine_cta(trigger)
    resolved_objective = objective or f"compose_for_{trigger.get('kind', 'trigger')}"
    composed = compose_message(
        sit=sit,
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        cta=cta,
        objective=resolved_objective,
        rationale=rationale or f"Grounded composition for {trigger.get('kind', 'trigger')}.",
        llm_client=llm_client,
        use_env_llm=use_env_llm,
        llm_timeout_seconds=llm_timeout_seconds,
    )
    validation = validate_message(
        body=composed.body,
        cta=composed.cta,
        send_as=composed.send_as,
        situation=sit,
    )
    if not validation.valid:
        raise ValueError(f"Composed message failed validation: {validation.errors}")

    return {
        "body": composed.body,
        "template_params": composed.template_params,
        "cta": composed.cta,
        "send_as": composed.send_as,
        "suppression_key": composed.suppression_key,
        "rationale": composed.rationale,
    }


def plan_tick_actions(
    store: ContextStore,
    now_iso: str,
    available_triggers: list[str],
    max_actions: int = MAX_ACTIONS_PER_TICK,
    llm_client: LLMClient | None = None,
    use_env_llm: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate, rank, deduplicate per merchant, compose, and validate actions for /v1/tick."""
    tick_start = time.monotonic()
    eligible_candidates: list[tuple[tuple[int, int, float, str], dict[str, Any], EligibilityResult, int]] = []

    seen_trigger_ids: set[str] = set()
    for trig_id in available_triggers:
        if trig_id in seen_trigger_ids:
            continue
        seen_trigger_ids.add(trig_id)

        trigger = store.get("trigger", trig_id)
        if trigger is None:
            continue

        eligibility = evaluate_trigger_eligibility(store, trigger, now_iso=now_iso)
        if not eligibility.eligible:
            continue

        fire_score = compute_fire_score(trigger, eligibility.merchant, eligibility.category, eligibility.customer)
        if fire_score < FIRE_SCORE_MIN:
            continue

        rank_key = compute_priority_key(trigger)
        eligible_candidates.append((rank_key, trigger, eligibility, fire_score))

    eligible_candidates.sort(
        key=lambda item: (item[0][0], item[3], item[0][1], item[0][2], item[0][3]),
        reverse=True,
    )

    chosen_merchants: set[str] = set()
    chosen_suppression_keys: set[str] = set()
    selected: list[PlannedAction] = []

    for rank_key, trigger, eligibility, _fire_score in eligible_candidates:
        if len(selected) >= max_actions:
            break

        merchant_id = eligibility.merchant_id
        if not merchant_id or merchant_id in chosen_merchants:
            continue

        suppression_key = str(trigger.get("suppression_key") or "")
        if suppression_key and suppression_key in chosen_suppression_keys:
            continue

        chosen_merchants.add(merchant_id)
        if suppression_key:
            chosen_suppression_keys.add(suppression_key)

        tier = rank_key[0]
        kind = str(trigger.get("kind") or "generic")
        trigger_id = str(trigger.get("id") or "")
        cta = determine_cta(trigger)
        objective = _describe_objective(trigger, eligibility)
        conv_id = f"conv_{merchant_id}_{trigger_id}"
        if eligibility.customer_id:
            conv_id = f"conv_{eligibility.customer_id}_{trigger_id}"

        template_name = (
            f"merchant_{kind}_v1"
            if eligibility.send_as == "merchant_on_behalf"
            else f"vera_{kind}_v1"
        )
        rationale = (
            f"Eligible {kind} trigger (tier={tier}, urgency={trigger.get('urgency', 1)}); "
            f"objective={objective}; send_as={eligibility.send_as}."
        )
        selected.append(
            PlannedAction(
                trigger=trigger,
                eligibility=eligibility,
                priority_tier=tier,
                objective=objective,
                cta=cta,
                template_name=template_name,
                conversation_id=conv_id,
                suppression_key=suppression_key,
                rationale=rationale,
            )
        )

    if not selected:
        return []

    resolved_client = llm_client if llm_client is not None else (get_default_llm_client() if use_env_llm else None)
    remaining_budget = max(1.0, 25.0 - (time.monotonic() - tick_start))
    per_call_timeout = min(22.0, remaining_budget)

    def _compose_one(plan: PlannedAction) -> dict[str, Any]:
        return compose_action_payload(
            category=plan.eligibility.category or {},
            merchant=plan.eligibility.merchant or {},
            trigger=plan.trigger,
            customer=plan.eligibility.customer,
            digest_item=plan.eligibility.digest_item,
            rationale=plan.rationale,
            objective=plan.objective,
            llm_client=resolved_client,
            use_env_llm=False,
            llm_timeout_seconds=per_call_timeout,
        )

    if resolved_client is not None and len(selected) > 1:
        with ThreadPoolExecutor(max_workers=min(5, len(selected))) as pool:
            composed_list = list(pool.map(_compose_one, selected))
    else:
        composed_list = [_compose_one(plan) for plan in selected]

    actions: list[dict[str, Any]] = []
    for plan, composed in zip(selected, composed_list):
        merchant_id = plan.eligibility.merchant_id or ""
        trigger_id = str(plan.trigger.get("id") or "")
        store.open_conversation(
            conversation_id=plan.conversation_id,
            merchant_id=merchant_id,
            customer_id=plan.eligibility.customer_id,
            trigger_id=trigger_id,
            send_as=plan.eligibility.send_as,
            body=composed["body"],
            cta=composed["cta"],
            sent_at=now_iso,
            suppression_key=plan.suppression_key or None,
        )

        actions.append(
            {
                "conversation_id": plan.conversation_id,
                "merchant_id": merchant_id,
                "customer_id": plan.eligibility.customer_id,
                "send_as": composed["send_as"],
                "trigger_id": trigger_id,
                "template_name": plan.template_name,
                "template_params": composed["template_params"],
                "body": composed["body"],
                "cta": composed["cta"],
                "suppression_key": composed["suppression_key"],
                "rationale": composed["rationale"],
            }
        )

    return actions
