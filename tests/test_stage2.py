"""Stage 2 verification tests for policy eligibility, ranking, and /v1/tick."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vera.app import app, store
from vera.planner import compute_fire_score, plan_tick_actions
from vera.policy import evaluate_trigger_eligibility

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"


@pytest.fixture(autouse=True)
def clean_store():
    store.clear()
    yield
    store.clear()


def _load_seed_dataset(client: TestClient) -> dict:
    categories = {}
    for path in (DATASET_DIR / "categories").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        slug = data["slug"]
        categories[slug] = data
        client.post(
            "/v1/context",
            json={
                "scope": "category",
                "context_id": slug,
                "version": 1,
                "payload": data,
                "delivered_at": "2026-04-26T09:00:00Z",
            },
        )

    merchants = {}
    for m in json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]:
        mid = m["merchant_id"]
        merchants[mid] = m
        client.post(
            "/v1/context",
            json={
                "scope": "merchant",
                "context_id": mid,
                "version": 1,
                "payload": m,
                "delivered_at": "2026-04-26T09:00:00Z",
            },
        )

    customers = {}
    for c in json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"]:
        cid = c["customer_id"]
        customers[cid] = c
        client.post(
            "/v1/context",
            json={
                "scope": "customer",
                "context_id": cid,
                "version": 1,
                "payload": c,
                "delivered_at": "2026-04-26T09:00:00Z",
            },
        )

    triggers = {}
    for t in json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]:
        tid = t["id"]
        triggers[tid] = t
        client.post(
            "/v1/context",
            json={
                "scope": "trigger",
                "context_id": tid,
                "version": 1,
                "payload": t,
                "delivered_at": "2026-04-26T09:00:00Z",
            },
        )

    return {
        "categories": categories,
        "merchants": merchants,
        "customers": customers,
        "triggers": triggers,
    }


def test_tick_empty_returns_empty_actions():
    client = TestClient(app)
    resp = client.post(
        "/v1/tick",
        json={"now": "2026-04-26T10:35:00Z", "available_triggers": []},
    )
    assert resp.status_code == 200
    assert resp.json() == {"actions": []}


def test_skip_expired_triggers():
    client = TestClient(app)
    _load_seed_dataset(client)
    # trg_010_ipl_match_delhi expires 2026-04-26T23:59:59+05:30 (18:29:59Z)
    resp = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-27T00:00:00Z",
            "available_triggers": ["trg_010_ipl_match_delhi"],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["actions"] == []


def test_skip_missing_merchant_or_category():
    client = TestClient(app)
    data = _load_seed_dataset(client)

    # Trigger pointing to nonexistent merchant
    client.post(
        "/v1/context",
        json={
            "scope": "trigger",
            "context_id": "trg_bad_merchant",
            "version": 1,
            "payload": {
                "id": "trg_bad_merchant",
                "scope": "merchant",
                "kind": "curious_ask_due",
                "source": "internal",
                "merchant_id": "m_nonexistent",
                "customer_id": None,
                "payload": {},
                "urgency": 5,
                "suppression_key": "k_bad_m",
                "expires_at": "2026-06-01T00:00:00Z",
            },
            "delivered_at": "2026-04-26T09:00:00Z",
        },
    )
    # Merchant with missing category
    bad_cat_merchant = dict(data["merchants"]["m_001_drmeera_dentist_delhi"])
    bad_cat_merchant["merchant_id"] = "m_unknown_cat"
    bad_cat_merchant["category_slug"] = "car_wash"
    client.post(
        "/v1/context",
        json={
            "scope": "merchant",
            "context_id": "m_unknown_cat",
            "version": 1,
            "payload": bad_cat_merchant,
            "delivered_at": "2026-04-26T09:00:00Z",
        },
    )
    client.post(
        "/v1/context",
        json={
            "scope": "trigger",
            "context_id": "trg_bad_cat",
            "version": 1,
            "payload": {
                "id": "trg_bad_cat",
                "scope": "merchant",
                "kind": "curious_ask_due",
                "source": "internal",
                "merchant_id": "m_unknown_cat",
                "customer_id": None,
                "payload": {},
                "urgency": 5,
                "suppression_key": "k_bad_c",
                "expires_at": "2026-06-01T00:00:00Z",
            },
            "delivered_at": "2026-04-26T09:00:00Z",
        },
    )

    resp = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:35:00Z",
            "available_triggers": ["trg_bad_merchant", "trg_bad_cat"],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["actions"] == []


def test_skip_suppression_key_already_sent():
    client = TestClient(app)
    _load_seed_dataset(client)

    r1 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:35:00Z",
            "available_triggers": ["trg_001_research_digest_dentists"],
        },
    )
    assert len(r1.json()["actions"]) == 1

    # Close the open conversation so only suppression_key blocks re-send
    conv_id = r1.json()["actions"][0]["conversation_id"]
    store.set_conversation_status(conv_id, "closed")

    r2 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:40:00Z",
            "available_triggers": ["trg_001_research_digest_dentists"],
        },
    )
    assert r2.json()["actions"] == []


def test_skip_when_merchant_has_open_conversation_and_state_transitions():
    client = TestClient(app)
    _load_seed_dataset(client)

    # First tick opens conversation for m_001
    r1 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:35:00Z",
            "available_triggers": ["trg_001_research_digest_dentists"],
        },
    )
    assert len(r1.json()["actions"]) == 1
    conv_id = r1.json()["actions"][0]["conversation_id"]

    # Second tick with a DIFFERENT trigger for m_001 must skip while open
    r2 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:40:00Z",
            "available_triggers": ["trg_023_competitor_opened_dentist"],
        },
    )
    assert r2.json()["actions"] == []

    # Waiting conversation also blocks before wait_until
    store.set_conversation_status(conv_id, "waiting", wait_until="2026-04-26T12:00:00Z")
    r_wait = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T11:00:00Z",
            "available_triggers": ["trg_023_competitor_opened_dentist"],
        },
    )
    assert r_wait.json()["actions"] == []

    # Once closed, merchant can receive the next eligible trigger
    store.set_conversation_status(conv_id, "closed")
    r3 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T12:05:00Z",
            "available_triggers": ["trg_023_competitor_opened_dentist"],
        },
    )
    assert len(r3.json()["actions"]) == 1
    assert r3.json()["actions"][0]["trigger_id"] == "trg_023_competitor_opened_dentist"


def test_customer_scope_requires_stored_customer_and_consent_and_sets_send_as():
    client = TestClient(app)
    _load_seed_dataset(client)

    # Missing customer
    client.post(
        "/v1/context",
        json={
            "scope": "trigger",
            "context_id": "trg_missing_cust",
            "version": 1,
            "payload": {
                "id": "trg_missing_cust",
                "scope": "customer",
                "kind": "recall_due",
                "source": "internal",
                "merchant_id": "m_001_drmeera_dentist_delhi",
                "customer_id": "c_does_not_exist",
                "payload": {},
                "urgency": 5,
                "suppression_key": "k_missing_cust",
                "expires_at": "2026-06-01T00:00:00Z",
            },
            "delivered_at": "2026-04-26T09:00:00Z",
        },
    )
    # Customer c_015_anonymous_for_m010 has reminder_opt_in=false and empty consent.scope
    client.post(
        "/v1/context",
        json={
            "scope": "trigger",
            "context_id": "trg_no_consent_cust",
            "version": 1,
            "payload": {
                "id": "trg_no_consent_cust",
                "scope": "customer",
                "kind": "recall_due",
                "source": "internal",
                "merchant_id": "m_010_sunrisepharm_pharmacy_lucknow",
                "customer_id": "c_015_anonymous_for_m010",
                "payload": {},
                "urgency": 5,
                "suppression_key": "k_no_consent",
                "expires_at": "2026-06-01T00:00:00Z",
            },
            "delivered_at": "2026-04-26T09:00:00Z",
        },
    )
    # Customer c_001_priya_for_m001 has recall_reminders consent -> passes with merchant_on_behalf
    resp = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:35:00Z",
            "available_triggers": [
                "trg_missing_cust",
                "trg_no_consent_cust",
                "trg_003_recall_due_priya",
                "trg_021_unverified_gbp_sunrise",
            ],
        },
    )
    actions = resp.json()["actions"]
    assert len(actions) == 2
    by_trig = {a["trigger_id"]: a for a in actions}
    assert "trg_missing_cust" not in by_trig
    assert "trg_no_consent_cust" not in by_trig
    assert by_trig["trg_003_recall_due_priya"]["send_as"] == "merchant_on_behalf"
    assert by_trig["trg_003_recall_due_priya"]["customer_id"] == "c_001_priya_for_m001"
    assert by_trig["trg_021_unverified_gbp_sunrise"]["send_as"] == "vera"
    assert by_trig["trg_021_unverified_gbp_sunrise"]["customer_id"] is None


def test_digest_trigger_skipped_if_top_item_id_not_in_category_digest():
    client = TestClient(app)
    _load_seed_dataset(client)

    client.post(
        "/v1/context",
        json={
            "scope": "trigger",
            "context_id": "trg_fake_digest",
            "version": 1,
            "payload": {
                "id": "trg_fake_digest",
                "scope": "merchant",
                "kind": "research_digest",
                "source": "external",
                "merchant_id": "m_001_drmeera_dentist_delhi",
                "customer_id": None,
                "payload": {"category": "dentists", "top_item_id": "d_nonexistent_paper"},
                "urgency": 5,
                "suppression_key": "k_fake_digest",
                "expires_at": "2026-06-01T00:00:00Z",
            },
            "delivered_at": "2026-04-26T09:00:00Z",
        },
    )
    client.post(
        "/v1/context",
        json={
            "scope": "trigger",
            "context_id": "trg_missing_top_id",
            "version": 1,
            "payload": {
                "id": "trg_missing_top_id",
                "scope": "merchant",
                "kind": "research_digest",
                "source": "external",
                "merchant_id": "m_001_drmeera_dentist_delhi",
                "customer_id": None,
                "payload": {"placeholder": True},
                "urgency": 5,
                "suppression_key": "k_missing_digest_id",
                "expires_at": "2026-06-01T00:00:00Z",
            },
            "delivered_at": "2026-04-26T09:00:00Z",
        },
    )

    resp = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:35:00Z",
            "available_triggers": ["trg_fake_digest", "trg_missing_top_id"],
        },
    )
    assert resp.json()["actions"] == []

    # Confirm hard eligibility check explicitly reports the reason
    res = evaluate_trigger_eligibility(
        store, store.get("trigger", "trg_fake_digest"), now_iso="2026-04-26T10:35:00Z"
    )
    assert res.eligible is False
    assert "digest_item_not_in_category" in res.reasons


def test_at_most_one_proactive_message_per_merchant_and_priority_ranking():
    client = TestClient(app)
    _load_seed_dataset(client)

    # m_001 has: regulation_change (trg_002), recall_due (trg_003), competitor_opened (trg_023),
    # research_digest (trg_001), cde_opportunity (trg_022)
    # Highest priority must be trg_002 (regulation_change with deadline)
    r1 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:35:00Z",
            "available_triggers": [
                "trg_001_research_digest_dentists",
                "trg_023_competitor_opened_dentist",
                "trg_003_recall_due_priya",
                "trg_002_compliance_dci_radiograph",
                "trg_022_cde_webinar_dentists",
            ],
        },
    )
    actions1 = r1.json()["actions"]
    assert len(actions1) == 1
    assert actions1[0]["trigger_id"] == "trg_002_compliance_dci_radiograph"

    # Next highest when regulation is closed & suppressed: consented recall_due (trg_003)
    store.set_conversation_status(actions1[0]["conversation_id"], "closed")
    r2 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:40:00Z",
            "available_triggers": [
                "trg_001_research_digest_dentists",
                "trg_023_competitor_opened_dentist",
                "trg_003_recall_due_priya",
            ],
        },
    )
    actions2 = r2.json()["actions"]
    assert len(actions2) == 1
    assert actions2[0]["trigger_id"] == "trg_003_recall_due_priya"

    # Verify perf_dip beats gbp_unverified, and gbp_unverified beats seasonal/research
    # Push synthetic triggers for m_010 (which is unverified) to test exact ordering
    for idx, (kind, payload, urgency) in enumerate(
        [
            ("category_seasonal", {"season": "summer"}, 5),
            ("gbp_unverified", {"verified": False}, 1),
            ("perf_dip", {"metric": "calls", "delta_pct": -0.2}, 1),
        ],
        start=1,
    ):
        client.post(
            "/v1/context",
            json={
                "scope": "trigger",
                "context_id": f"trg_rank_{idx}",
                "version": 1,
                "payload": {
                    "id": f"trg_rank_{idx}",
                    "scope": "merchant",
                    "kind": kind,
                    "source": "internal",
                    "merchant_id": "m_010_sunrisepharm_pharmacy_lucknow",
                    "customer_id": None,
                    "payload": payload,
                    "urgency": urgency,
                    "suppression_key": f"rank_{idx}",
                    "expires_at": "2026-06-01T00:00:00Z",
                },
                "delivered_at": "2026-04-26T09:00:00Z",
            },
        )

    r3 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:45:00Z",
            "available_triggers": ["trg_rank_1", "trg_rank_2", "trg_rank_3"],
        },
    )
    assert r3.json()["actions"][0]["trigger_id"] == "trg_rank_3"  # perf_dip

    store.set_conversation_status(r3.json()["actions"][0]["conversation_id"], "closed")
    r4 = client.post(
        "/v1/tick",
        json={
            "now": "2026-04-26T10:50:00Z",
            "available_triggers": ["trg_rank_1", "trg_rank_2"],
        },
    )
    assert r4.json()["actions"][0]["trigger_id"] == "trg_rank_2"  # gbp_unverified > seasonal


def test_tick_all_25_seed_triggers_completes_well_under_30_seconds():
    client = TestClient(app)
    data = _load_seed_dataset(client)
    all_tids = list(data["triggers"].keys())

    start = time.monotonic()
    resp = client.post(
        "/v1/tick",
        json={"now": "2026-04-26T10:35:00Z", "available_triggers": all_tids},
    )
    elapsed = time.monotonic() - start

    assert resp.status_code == 200
    assert elapsed < 30.0
    actions = resp.json()["actions"]
    # At most 1 action per merchant across the 10 seed merchants
    merchant_ids = [a["merchant_id"] for a in actions]
    assert len(merchant_ids) == len(set(merchant_ids))
    assert len(actions) == 10


def test_fire_score_rejects_placeholder_only_trigger_and_accepts_resolved_fact():
    weak = {
        "id": "trg_placeholder",
        "scope": "merchant",
        "kind": "perf_dip",
        "source": "internal",
        "merchant_id": "m_test",
        "payload": {"placeholder": True, "metric_or_topic": "perf_dip"},
        "urgency": 5,
        "suppression_key": "weak",
        "expires_at": "2026-06-01T00:00:00Z",
    }
    strong = {
        "id": "trg_strong",
        "scope": "merchant",
        "kind": "perf_dip",
        "source": "internal",
        "merchant_id": "m_test",
        "payload": {"metric": "calls", "delta_pct": -0.24, "window_days": 7},
        "urgency": 4,
        "suppression_key": "strong",
        "expires_at": "2026-06-01T00:00:00Z",
    }
    merchant = {
        "merchant_id": "m_test",
        "performance": {"calls": 12, "views": 800, "delta_7d": {"calls_pct": -0.24}},
    }
    category = {"slug": "dentists", "peer_stats": {"avg_calls_30d": 18}}

    weak_score = compute_fire_score(weak, merchant, category, None)
    strong_score = compute_fire_score(strong, merchant, category, None)

    assert weak_score < 8
    assert strong_score >= 8


def test_fire_score_prefers_resolved_deadline_over_generic_curiosity():
    merchant = {"merchant_id": "m_test", "performance": {"calls": 12}, "category_slug": "dentists"}
    category = {"slug": "dentists", "digest": [{"id": "d1", "title": "Verified item", "source": "JIDA"}]}
    deadline = {
        "id": "trg_deadline",
        "scope": "merchant",
        "kind": "renewal_due",
        "payload": {"deadline_iso": "2026-05-01T00:00:00Z", "renewal_amount": 499},
        "urgency": 5,
        "expires_at": "2026-06-01T00:00:00Z",
    }
    curiosity = {
        "id": "trg_curiosity",
        "scope": "merchant",
        "kind": "curious_ask_due",
        "payload": {},
        "urgency": 5,
        "expires_at": "2026-06-01T00:00:00Z",
    }

    assert compute_fire_score(deadline, merchant, category, None) > compute_fire_score(curiosity, merchant, category, None)
