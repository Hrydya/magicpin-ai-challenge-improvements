"""Closed allowlist of verifiable facts extracted strictly from the 4 contexts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def normalize_num_str(token: str) -> str:
    """Normalize a numeric string for membership checks (strip commas & trailing .0)."""
    cleaned = token.replace(",", "").strip()
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return cleaned


def _add_number_variants(target: set[str], value: float | int) -> None:
    """Add raw and common derived representations (e.g. abs, percentage) to allowlist."""
    abs_val = abs(float(value))
    if abs_val.is_integer():
        target.add(str(int(abs_val)))
    else:
        target.add(f"{abs_val:g}")
        target.add(f"{abs_val:.1f}".rstrip("0").rstrip("."))
    # Ratios in (-1.0, 1.0) are frequently expressed as percentages (e.g. 0.021 -> 2.1%)
    if 0 < abs_val < 1.0:
        pct = abs_val * 100.0
        target.add(f"{pct:.1f}".rstrip("0").rstrip("."))
        target.add(f"{round(pct)}")


def _extract_date_variants(text: str, target_nums: set[str], target_dates: set[str]) -> None:
    """Extract ISO dates and readable day/month variants from context strings."""
    for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        iso_date = match.group(0)
        target_dates.add(iso_date)
        try:
            dt = datetime.strptime(iso_date, "%Y-%m-%d")
            target_dates.add(dt.strftime("%d %b"))
            target_dates.add(dt.strftime("%-d %b") if hasattr(dt, "strftime") else f"{dt.day} {dt.strftime('%b')}")
            target_dates.add(f"{dt.day} {dt.strftime('%b')}")
            target_dates.add(f"{dt.day} {dt.strftime('%B')}")
            target_dates.add(dt.strftime("%b %d"))
            target_nums.add(str(dt.day))
            target_nums.add(str(dt.year))
        except ValueError:
            pass


def _scan_value(
    val: Any,
    nums: set[str],
    dates: set[str],
) -> None:
    """Recursively harvest numeric tokens and dates from a context structure."""
    if isinstance(val, bool) or val is None:
        return
    if isinstance(val, (int, float)):
        _add_number_variants(nums, val)
        return
    if isinstance(val, str):
        _extract_date_variants(val, nums, dates)
        for m in NUMBER_RE.finditer(val):
            nums.add(normalize_num_str(m.group(0)))
        return
    if isinstance(val, list):
        for item in val:
            _scan_value(item, nums, dates)
        return
    if isinstance(val, dict):
        for k, v in val.items():
            # Skip internal metadata keys that aren't user-facing facts
            if k in {"place_id", "id", "suppression_key"}:
                continue
            _scan_value(v, nums, dates)


def _clean_taboo_phrase(raw: str) -> str:
    """Strip parenthetical qualifier notes from category taboo entries."""
    base = re.sub(r"\s*\([^)]*\)", "", raw).strip()
    return base or raw.strip()


@dataclass(frozen=True)
class FactAllowlist:
    """Closed set of numbers, prices, dates, sources, offers, and entities allowed in output."""

    allowed_numbers: frozenset[str] = field(default_factory=frozenset)
    allowed_prices: frozenset[str] = field(default_factory=frozenset)
    allowed_dates: frozenset[str] = field(default_factory=frozenset)
    allowed_sources: frozenset[str] = field(default_factory=frozenset)
    allowed_offers: frozenset[str] = field(default_factory=frozenset)
    allowed_competitors: frozenset[str] = field(default_factory=frozenset)
    allowed_entities: frozenset[str] = field(default_factory=frozenset)
    taboo_phrases: tuple[str, ...] = field(default_factory=tuple)


def build_fact_allowlist(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None = None,
    digest_item: dict[str, Any] | None = None,
) -> FactAllowlist:
    """Build a closed fact allowlist strictly from the active 4 contexts."""
    nums: set[str] = set()
    dates: set[str] = set()
    prices: set[str] = set()
    sources: set[str] = set()
    offers: set[str] = set()
    competitors: set[str] = set()
    entities: set[str] = set()

    # Scan merchant, trigger, and customer contexts completely
    _scan_value(merchant, nums, dates)
    _scan_value(trigger, nums, dates)
    if customer is not None:
        _scan_value(customer, nums, dates)

    # For category, always include peer_stats, offer_catalog, seasonal_beats, trend_signals
    # and scope digest scanning to the resolved digest_item when one is linked.
    _scan_value(category.get("peer_stats"), nums, dates)
    _scan_value(category.get("seasonal_beats"), nums, dates)
    _scan_value(category.get("trend_signals"), nums, dates)
    if digest_item is not None:
        _scan_value(digest_item, nums, dates)
        if digest_item.get("source"):
            sources.add(str(digest_item["source"]))
        if digest_item.get("title"):
            entities.add(str(digest_item["title"]))
    else:
        for item in category.get("digest", []):
            if isinstance(item, dict):
                _scan_value(item, nums, dates)
                if item.get("source"):
                    sources.add(str(item["source"]))

    # Regulatory authorities and journals are allowed citations for this category
    for auth in category.get("regulatory_authorities", []):
        sources.add(str(auth))
    for journal in category.get("professional_journals", []):
        sources.add(str(journal))

    # Extract prices & titles from merchant offers and category offer catalog
    for offer in merchant.get("offers", []):
        if isinstance(offer, dict) and offer.get("title"):
            title = str(offer["title"])
            offers.add(title)
            for m in re.finditer(r"₹\s*([\d,]+)|(\d+)%", title):
                if m.group(1):
                    prices.add(normalize_num_str(m.group(1)))
                if m.group(2):
                    prices.add(normalize_num_str(m.group(2)))

    for cat_offer in category.get("offer_catalog", []):
        if isinstance(cat_offer, dict) and cat_offer.get("title"):
            title = str(cat_offer["title"])
            offers.add(title)
            if cat_offer.get("value"):
                _scan_value(cat_offer["value"], nums, dates)
                prices.add(normalize_num_str(str(cat_offer["value"])))
            for m in re.finditer(r"₹\s*([\d,]+)|(\d+)%", title):
                if m.group(1):
                    prices.add(normalize_num_str(m.group(1)))
                if m.group(2):
                    prices.add(normalize_num_str(m.group(2)))

    # Trigger-specific prices, competitors, and slot numbers
    payload = trigger.get("payload") or {}
    if payload.get("renewal_amount") is not None:
        prices.add(normalize_num_str(str(payload["renewal_amount"])))
    if payload.get("their_offer"):
        offers.add(str(payload["their_offer"]))
        for m in re.finditer(r"₹\s*([\d,]+)|(\d+)%", str(payload["their_offer"])):
            if m.group(1):
                prices.add(normalize_num_str(m.group(1)))
    if payload.get("competitor_name"):
        competitors.add(str(payload["competitor_name"]))

    # Multi-choice slot indices (1, 2, ...) are allowed only when slots exist in trigger payload
    slots = payload.get("available_slots") or payload.get("next_session_options") or []
    if isinstance(slots, list) and len(slots) >= 2:
        for idx in range(1, len(slots) + 1):
            nums.add(str(idx))

    # 6-month recall phrasing from service_due="6_month_cleaning" or similar
    if payload.get("service_due"):
        _scan_value(payload["service_due"], nums, dates)

    # Allowed business/person/location names
    m_id = merchant.get("identity") or {}
    for key in ("name", "owner_first_name", "locality", "city"):
        if m_id.get(key):
            entities.add(str(m_id[key]))
    if customer is not None:
        c_id = customer.get("identity") or {}
        if c_id.get("name"):
            entities.add(str(c_id["name"]))

    # Collect taboos from category voice
    voice = category.get("voice") or {}
    raw_taboos = list(voice.get("vocab_taboo") or []) + list(voice.get("taboos") or [])
    cleaned_taboos: list[str] = []
    seen_taboos: set[str] = set()
    for t in raw_taboos:
        if not isinstance(t, str):
            continue
        cleaned = _clean_taboo_phrase(t).lower()
        if cleaned and cleaned not in seen_taboos:
            seen_taboos.add(cleaned)
            cleaned_taboos.append(cleaned)

    return FactAllowlist(
        allowed_numbers=frozenset(nums),
        allowed_prices=frozenset(prices),
        allowed_dates=frozenset(dates),
        allowed_sources=frozenset(sources),
        allowed_offers=frozenset(offers),
        allowed_competitors=frozenset(competitors),
        allowed_entities=frozenset(entities),
        taboo_phrases=tuple(cleaned_taboos),
    )
