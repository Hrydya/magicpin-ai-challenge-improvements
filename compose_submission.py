"""Compose the canonical 30-line Stage 6 submission from expanded seed contexts."""

from __future__ import annotations

import json
from pathlib import Path

from vera.planner import compose_action_payload, determine_cta, _describe_objective

ROOT = Path(__file__).resolve().parent
EXPANDED = ROOT / "dataset" / "expanded"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    pairs = load_json(EXPANDED / "test_pairs.json")["pairs"]
    lines: list[dict] = []

    for pair in pairs:
        merchant = load_json(EXPANDED / "merchants" / f"{pair['merchant_id']}.json")
        trigger = load_json(EXPANDED / "triggers" / f"{pair['trigger_id']}.json")
        category_slug = merchant["category_slug"]
        category = load_json(EXPANDED / "categories" / f"{category_slug}.json")

        customer = None
        if pair.get("customer_id"):
            customer = load_json(EXPANDED / "customers" / f"{pair['customer_id']}.json")

        cta = determine_cta(trigger)
        eligibility = type("Eligibility", (), {
            "send_as": "merchant_on_behalf" if trigger.get("scope") == "customer" and customer else "vera"
        })()
        objective = _describe_objective(trigger, eligibility)
        composed = compose_action_payload(
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            rationale=f"Canonical test pair {pair['test_id']}: grounded composition for {trigger.get('kind')}",
            objective=objective,
            use_env_llm=False,
        )

        lines.append({
            "test_id": pair["test_id"],
            "body": composed["body"],
            "cta": composed["cta"],
            "send_as": composed["send_as"],
            "suppression_key": composed["suppression_key"],
            "rationale": composed["rationale"],
        })

    output = ROOT / "submission.jsonl"
    with output.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")

    print(f"Wrote {len(lines)} lines to {output}")


if __name__ == "__main__":
    main()
