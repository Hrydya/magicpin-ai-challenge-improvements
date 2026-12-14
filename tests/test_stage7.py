"""Stage 7 evidence tests for metadata and context/replay behavior."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from fastapi.testclient import TestClient

from vera.app import app, store

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"


def _seed_one_versioned_case(client: TestClient) -> dict:
    store.clear()
    category = json.loads((DATA / "categories" / "dentists.json").read_text(encoding="utf-8"))
    merchants = json.loads((DATA / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    merchant = deepcopy(next(m for m in merchants if m["merchant_id"] == "m_001_drmeera_dentist_delhi"))
    triggers = json.loads((DATA / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    trigger = deepcopy(next(t for t in triggers if t["id"] == "trg_001_research_digest_dentists"))

    for scope, context_id, payload in (
        ("category", "dentists", category),
        ("merchant", merchant["merchant_id"], merchant),
        ("trigger", trigger["id"], trigger),
    ):
        response = client.post("/v1/context", json={
            "scope": scope,
            "context_id": context_id,
            "version": 1,
            "payload": payload,
            "delivered_at": "2026-04-26T10:00:00Z",
        })
        assert response.status_code == 200

    return {"category": category, "merchant": merchant, "trigger": trigger}


def test_metadata_contains_supplied_team_identity():
    response = TestClient(app).get("/v1/metadata")
    assert response.status_code == 200
    data = response.json()
    assert data["team_name"] == "TeamA"
    assert data["contact_email"] == "hrydya.ug23@nsut.ac.in"
    assert data["model"]


def test_second_merchant_version_changes_next_message():
    client = TestClient(app)
    case = _seed_one_versioned_case(client)
    trigger_id = "trg_version_perf_dip"
    perf_trigger = {
        "id": trigger_id,
        "scope": "merchant",
        "kind": "perf_dip",
        "source": "internal",
        "merchant_id": case["merchant"]["merchant_id"],
        "customer_id": None,
        "payload": {"metric": "calls", "delta_pct": -0.33},
        "urgency": 3,
        "suppression_key": "version_perf_dip:v1",
        "expires_at": "2026-06-01T00:00:00Z",
    }
    pushed = client.post("/v1/context", json={
        "scope": "trigger",
        "context_id": trigger_id,
        "version": 1,
        "payload": perf_trigger,
        "delivered_at": "2026-04-26T10:00:00Z",
    })
    assert pushed.status_code == 200

    first = client.post("/v1/tick", json={
        "now": "2026-04-26T10:35:00Z",
        "available_triggers": [trigger_id],
    })
    assert first.status_code == 200
    actions1 = first.json()["actions"]
    assert len(actions1) == 1
    body1 = actions1[0]["body"]

    store.set_conversation_status(actions1[0]["conversation_id"], "closed")

    updated = deepcopy(case["merchant"])
    updated["performance"]["ctr"] = 0.015
    updated["performance"]["views"] = 1800
    updated["performance"]["calls"] = 12
    response = client.post("/v1/context", json={
        "scope": "merchant",
        "context_id": updated["merchant_id"],
        "version": 2,
        "payload": updated,
        "delivered_at": "2026-04-26T11:00:00Z",
    })
    assert response.status_code == 200

    perf_trigger["suppression_key"] = "version_perf_dip:v2"
    response2 = client.post("/v1/context", json={
        "scope": "trigger",
        "context_id": trigger_id,
        "version": 2,
        "payload": perf_trigger,
        "delivered_at": "2026-04-26T11:00:00Z",
    })
    assert response2.status_code == 200

    second = client.post("/v1/tick", json={
        "now": "2026-04-26T11:05:00Z",
        "available_triggers": [trigger_id],
    })
    assert second.status_code == 200
    actions2 = second.json()["actions"]
    assert len(actions2) == 1
    body2 = actions2[0]["body"]

    assert body1 != body2
    assert "1800" in body2
    assert "12" in body2


def test_duplicate_tick_does_not_resend_suppression_key():
    client = TestClient(app)
    case = _seed_one_versioned_case(client)

    first = client.post("/v1/tick", json={
        "now": "2026-04-26T10:35:00Z",
        "available_triggers": [case["trigger"]["id"]],
    })
    action = first.json()["actions"][0]
    store.set_conversation_status(action["conversation_id"], "closed")

    duplicate = client.post("/v1/tick", json={
        "now": "2026-04-26T10:40:00Z",
        "available_triggers": [case["trigger"]["id"]],
    })
    assert duplicate.json()["actions"] == []
    assert store.is_suppression_sent(action["suppression_key"])


def test_warmup_and_live_reply_paths_are_available():
    client = TestClient(app)
    assert client.get("/v1/healthz").status_code == 200

    hostile = client.post("/v1/reply", json={
        "conversation_id": "conv_stage7_hostile",
        "merchant_id": "m_stage7",
        "customer_id": None,
        "from_role": "merchant",
        "message": "Stop messaging me. This is useless spam.",
        "received_at": "2026-04-26T10:45:00Z",
        "turn_number": 2,
    })
    assert hostile.status_code == 200
    assert hostile.json()["action"] == "end"
