"""Deterministic public compose function for the challenge submission."""

from __future__ import annotations

from typing import Any

from vera.planner import compose_action_payload, _describe_objective


def compose(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return one fact-grounded outbound message for the supplied contexts."""
    eligibility = type("Eligibility", (), {
        "send_as": (
            "merchant_on_behalf"
            if trigger.get("scope") == "customer" and customer is not None
            else "vera"
        )
    })()
    objective = _describe_objective(trigger, eligibility)
    return compose_action_payload(
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        objective=objective,
        rationale=f"Grounded composition for {trigger.get('kind', 'trigger')}",
        use_env_llm=True,
    )
