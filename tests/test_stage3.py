"""Stage 3 verification tests for fact allowlist, situation, fallbacks, and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from vera.app import app, store
from vera.composer import compose_deterministic_fallback
from vera.facts import build_fact_allowlist
from vera.planner import compose_action_payload
from vera.situation import build_situation
from vera.validate import validate_message

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"


def _load_raw_seed_maps():
    categories = {}
    for p in (DATASET_DIR / "categories").glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        categories[data["slug"]] = data

    merchants = {
        m["merchant_id"]: m
        for m in json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    }
    customers = {
        c["customer_id"]: c
        for c in json.loads((DATASET_DIR / "customers_seed.json").read_text(encoding="utf-8"))["customers"]
    }
    triggers = json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    return categories, merchants, customers, triggers


@pytest.fixture(autouse=True)
def clean_store():
    store.clear()
    yield
    store.clear()


def test_all_25_seed_triggers_compose_and_pass_validation():
    categories, merchants, customers, triggers = _load_raw_seed_maps()

    for trg in triggers:
        m = merchants[trg["merchant_id"]]
        cat = categories[m["category_slug"]]
        cust = customers.get(trg["customer_id"]) if trg.get("customer_id") else None

        composed = compose_action_payload(category=cat, merchant=m, trigger=trg, customer=cust)
        assert composed["body"], f"Empty body for {trg['id']}"
        expected_sender = "merchant_on_behalf" if trg["scope"] == "customer" else "vera"
        assert composed["send_as"] == expected_sender
        assert composed["suppression_key"] == trg["suppression_key"]

        # Verify 4-line default structure (or structured bullets + ask for active_planning_intent)
        lines = [ln for ln in composed["body"].splitlines() if ln.strip()]
        if trg["kind"] == "active_planning_intent":
            assert len(lines) >= 4
        else:
            assert len(lines) == 4, f"Expected 4 lines for {trg['id']}, got {len(lines)}: {lines}"


def test_dentist_salutation_and_category_taboo_rejection():
    categories, merchants, _, triggers = _load_raw_seed_maps()
    cat_dent = categories["dentists"]
    m_meera = merchants["m_001_drmeera_dentist_delhi"]
    trg = triggers[0]  # trg_001_research_digest_dentists

    digest_item = next(d for d in cat_dent["digest"] if d["id"] == trg["payload"]["top_item_id"])
    sit = build_situation(cat_dent, m_meera, trg, digest_item=digest_item)
    assert sit.salutation == "Dr. Meera"

    composed = compose_deterministic_fallback(
        sit=sit,
        category=cat_dent,
        merchant=m_meera,
        trigger=trg,
        customer=None,
        cta="open_ended",
        rationale="test",
    )
    assert composed.body.startswith("Dr. Meera,")
    assert "JIDA Oct 2026, p.14" in composed.body
    assert "124 high-risk adult patients" in composed.body
    assert validate_message(composed.body, composed.cta, composed.send_as, sit).valid is True

    # Taboo rejection across categories
    for slug, bad_phrase in [
        ("dentists", "guaranteed"),
        ("salons", "miracle"),
        ("restaurants", "best food in city"),
        ("gyms", "guaranteed weight loss"),
        ("pharmacies", "100% safe"),
    ]:
        c_obj = categories[slug]
        m_obj = next(x for x in merchants.values() if x["category_slug"] == slug)
        fake_trg = {
            "id": "trg_taboo_test",
            "scope": "merchant",
            "kind": "curious_ask_due",
            "merchant_id": m_obj["merchant_id"],
            "payload": {},
            "suppression_key": "taboo_test",
            "expires_at": "2026-06-01T00:00:00Z",
        }
        s = build_situation(c_obj, m_obj, fake_trg)
        bad_body = f"{s.salutation},\nThis is {bad_phrase} for {s.business_name}.\n{s.shop_fact}\nKya main help karun?"
        res = validate_message(bad_body, "open_ended", "vera", s)
        assert res.valid is False
        assert any(err.startswith("taboo_phrase:") for err in res.errors)


def test_validator_rejects_fabricated_numbers_prices_citations_urls_and_multi_questions():
    categories, merchants, _, triggers = _load_raw_seed_maps()
    cat_dent = categories["dentists"]
    m_meera = merchants["m_001_drmeera_dentist_delhi"]
    trg = triggers[0]  # JIDA digest item

    digest_item = next(d for d in cat_dent["digest"] if d["id"] == trg["payload"]["top_item_id"])
    sit = build_situation(cat_dent, m_meera, trg, digest_item=digest_item)

    # 1. Unallowlisted number / price (e.g. 77% or ₹777 not in context)
    r_num = validate_message(
        "Dr. Meera,\n77% of clinics saw ₹777 boost.\nYou have 124 high-risk adult patients.\nKya main bhejun?",
        "open_ended",
        "vera",
        sit,
    )
    assert r_num.valid is False
    assert "unallowlisted_number:77" in r_num.errors
    assert "unallowlisted_price:₹777" in r_num.errors

    # 2. Scoped digest isolation: ₹3,200 from e_max_press digest item is NOT in allowlist for jida_fluoride
    r_leak = validate_message(
        "Dr. Meera,\nNew offer ₹3,200 from JIDA Oct 2026, p.14.\nYou have 124 high-risk adult patients.\nKya main bhejun?",
        "open_ended",
        "vera",
        sit,
    )
    assert r_leak.valid is False
    assert "unallowlisted_price:₹3,200" in r_leak.errors

    # 3. Ungrounded citation (ICMR belongs to gyms, not dentists)
    r_cite = validate_message(
        "Dr. Meera,\nICMR released a new bulletin.\nYou have 124 high-risk adult patients.\nKya main bhejun?",
        "open_ended",
        "vera",
        sit,
    )
    assert r_cite.valid is False
    assert "ungrounded_citation:ICMR" in r_cite.errors

    # 4. URL rejected
    r_url = validate_message(
        "Dr. Meera,\nSee https://magicpin.com for details.\nYou have 124 high-risk adult patients.\nKya main bhejun?",
        "open_ended",
        "vera",
        sit,
    )
    assert r_url.valid is False
    assert "url_not_allowed" in r_url.errors

    # 5. Multiple questions rejected
    r_multi_q = validate_message(
        "Dr. Meera,\nDid you see JIDA Oct 2026, p.14?\nYou have 124 high-risk adult patients.\nKya main bhejun?",
        "open_ended",
        "vera",
        sit,
    )
    assert r_multi_q.valid is False
    assert "multiple_questions" in r_multi_q.errors

    # 6. Wrong send_as rejected
    r_sender = validate_message(
        "Dr. Meera,\nJIDA Oct 2026, p.14 is out.\nYou have 124 high-risk adult patients.\nKya main bhejun?",
        "open_ended",
        "merchant_on_behalf",
        sit,
    )
    assert r_sender.valid is False
    assert any(e.startswith("wrong_send_as:") for e in r_sender.errors)


def test_hinglish_honored_for_hi_en_customers_and_english_for_english_customers():
    categories, merchants, customers, triggers = _load_raw_seed_maps()

    # Priya (c_001) has language_pref="hi-en mix" -> Hinglish required & present
    m_meera = merchants["m_001_drmeera_dentist_delhi"]
    cat_dent = categories["dentists"]
    priya = customers["c_001_priya_for_m001"]
    trg_priya = next(t for t in triggers if t["id"] == "trg_003_recall_due_priya")

    sit_priya = build_situation(cat_dent, m_meera, trg_priya, customer=priya)
    assert sit_priya.use_hinglish is True
    msg_priya = compose_action_payload(cat_dent, m_meera, trg_priya, customer=priya)
    assert "Aapke liye" in msg_priya["body"] or "Aapki" in msg_priya["body"]
    assert msg_priya["cta"] == "multi_choice_slot"

    # Validator rejects pure English when Hinglish is required
    res_eng_for_priya = validate_message(
        "Hi Priya, Dr. Meera's clinic here.\nYour 6 month recall is due.\nReply YES to book.",
        "binary_yes_no",
        "merchant_on_behalf",
        sit_priya,
    )
    assert res_eng_for_priya.valid is False
    assert "missing_hinglish_code_mix" in res_eng_for_priya.errors

    # Rashmi (c_010) has language_pref="english" -> English message
    m_gym = merchants["m_007_powerhouse_gym_bangalore"]
    cat_gym = categories["gyms"]
    rashmi = customers["c_010_rashmi_for_m007"]
    trg_rashmi = next(t for t in triggers if t["id"] == "trg_015_winback_rashmi")

    sit_rashmi = build_situation(cat_gym, m_gym, trg_rashmi, customer=rashmi)
    assert sit_rashmi.use_hinglish is False
    msg_rashmi = compose_action_payload(cat_gym, m_gym, trg_rashmi, customer=rashmi)
    assert "57 days" in msg_rashmi["body"]
    assert "Reply YES" in msg_rashmi["body"]


def test_tick_end_to_end_uses_stage3_composed_messages():
    categories, merchants, customers, triggers = _load_raw_seed_maps()
    client = TestClient(app)

    for slug, cat in categories.items():
        client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": cat, "delivered_at": "2026-04-26T09:00:00Z"})
    for mid, m in merchants.items():
        client.post("/v1/context", json={"scope": "merchant", "context_id": mid, "version": 1, "payload": m, "delivered_at": "2026-04-26T09:00:00Z"})
    for cid, c in customers.items():
        client.post("/v1/context", json={"scope": "customer", "context_id": cid, "version": 1, "payload": c, "delivered_at": "2026-04-26T09:00:00Z"})
    for t in triggers:
        client.post("/v1/context", json={"scope": "trigger", "context_id": t["id"], "version": 1, "payload": t, "delivered_at": "2026-04-26T09:00:00Z"})

    resp = client.post(
        "/v1/tick",
        json={"now": "2026-04-26T10:35:00Z", "available_triggers": [t["id"] for t in triggers]},
    )
    assert resp.status_code == 200
    actions = resp.json()["actions"]
    assert len(actions) == 10
    by_mid = {a["merchant_id"]: a for a in actions}
    # Check Apollo Pharmacy got urgent supply alert with batch numbers & chronic_rx_count
    apollo_body = by_mid["m_009_apollo_pharmacy_jaipur"]["body"]
    assert "AT2024-1102" in apollo_body
    assert "240 chronic-Rx" in apollo_body
    # Check Pizza Junction got review_theme_emerged first (higher priority than seasonal/IPL)
    pizza_action = by_mid["m_005_pizzajunction_restaurant_delhi"]
    assert "delivery late" in pizza_action["body"]
    assert "pizza quality" in pizza_action["body"]

    # After closing review_theme conversation, next tick delivers IPL match contrarian advice (-12% covers)
    store.set_conversation_status(pizza_action["conversation_id"], "closed")
    resp2 = client.post(
        "/v1/tick",
        json={"now": "2026-04-26T10:40:00Z", "available_triggers": ["trg_010_ipl_match_delhi"]},
    )
    pizza_ipl_body = resp2.json()["actions"][0]["body"]
    assert "DC vs MI" in pizza_ipl_body
    assert "-12% covers" in pizza_ipl_body


def test_validate_rejects_real_number_attached_to_wrong_metric_label():
    cat = json.loads((DATASET_DIR / "categories" / "dentists.json").read_text(encoding="utf-8"))
    merchants = json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    merchant = next(m for m in merchants if m["merchant_id"] == "m_001_drmeera_dentist_delhi")
    triggers = json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    trigger = next(t for t in triggers if t["id"] == "trg_001_research_digest_dentists")
    sit = build_situation(cat, merchant, trigger)

    bad = "Dr. Meera,\n2410 calls were logged.\nThis shop fact needs one clear metric.\nWant me to draft the next step?"
    result = validate_message(bad, "open_ended", "vera", sit)
    assert result.valid is False
    assert any(error.startswith("metric_mislabel:") for error in result.errors)
