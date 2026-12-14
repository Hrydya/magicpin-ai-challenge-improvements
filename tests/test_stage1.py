"""Stage 1 verification tests for server, versioned context store, and warmup."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest

import pytest
from fastapi.testclient import TestClient

from vera.app import app, store

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"


@pytest.fixture(autouse=True)
def clean_store():
    store.clear()
    yield
    store.clear()


def test_healthz_initial():
    client = TestClient(app)
    resp = client.get("/v1/healthz")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert isinstance(data["uptime_seconds"], int)
    assert data["contexts_loaded"] == {
        "category": 0,
        "merchant": 0,
        "customer": 0,
        "trigger": 0,
    }


def test_metadata_contract():
    client = TestClient(app)
    resp = client.get("/v1/metadata")
    assert resp.status_code == 200
    data = resp.json()
    for key in (
        "team_name",
        "team_members",
        "model",
        "approach",
        "contact_email",
        "version",
        "submitted_at",
    ):
        assert key in data
    assert isinstance(data["team_members"], list)


def test_context_push_all_scopes_and_health_counts():
    client = TestClient(app)
    pushes = [
        ("category", "dentists", {"slug": "dentists"}),
        ("merchant", "m_001", {"merchant_id": "m_001"}),
        ("customer", "c_001", {"customer_id": "c_001"}),
        ("trigger", "trg_001", {"id": "trg_001"}),
    ]
    for scope, cid, payload in pushes:
        resp = client.post(
            "/v1/context",
            json={
                "scope": scope,
                "context_id": cid,
                "version": 1,
                "payload": payload,
                "delivered_at": "2026-04-26T10:00:00Z",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["accepted"] is True
        assert body["ack_id"] == f"ack_{cid}_v1"

    health = client.get("/v1/healthz").json()
    assert health["contexts_loaded"] == {
        "category": 1,
        "merchant": 1,
        "customer": 1,
        "trigger": 1,
    }


def test_context_version_idempotency_stale_and_upgrade():
    client = TestClient(app)
    base_req = {
        "scope": "merchant",
        "context_id": "m_001",
        "version": 2,
        "payload": {"views": 100},
        "delivered_at": "2026-04-26T10:00:00Z",
    }
    r1 = client.post("/v1/context", json=base_req)
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True
    first_stored_at = r1.json()["stored_at"]

    # Same (scope, context_id, version) posted again -> idempotent no-op
    r_dup = client.post(
        "/v1/context",
        json={**base_req, "payload": {"views": 999}},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["accepted"] is True
    assert r_dup.json()["stored_at"] == first_stored_at
    assert store.get("merchant", "m_001") == {"views": 100}

    # Older version -> 409 with current_version
    r_old = client.post(
        "/v1/context",
        json={**base_req, "version": 1, "payload": {"views": 50}},
    )
    assert r_old.status_code == 409
    old_body = r_old.json()
    assert old_body["accepted"] is False
    assert old_body["reason"] == "stale_version"
    assert old_body["current_version"] == 2
    assert store.get("merchant", "m_001") == {"views": 100}

    # Higher version -> replaces stored payload atomically
    r_new = client.post(
        "/v1/context",
        json={**base_req, "version": 3, "payload": {"views": 250}},
    )
    assert r_new.status_code == 200
    assert r_new.json()["accepted"] is True
    assert r_new.json()["ack_id"] == "ack_m_001_v3"
    assert store.get("merchant", "m_001") == {"views": 250}


def test_context_invalid_scope_returns_400():
    client = TestClient(app)
    resp = client.post(
        "/v1/context",
        json={
            "scope": "unknown_scope",
            "context_id": "x",
            "version": 1,
            "payload": {},
            "delivered_at": "2026-04-26T10:00:00Z",
        },
    )
    assert resp.status_code == 400
    assert resp.json()["accepted"] is False
    assert resp.json()["reason"] == "invalid_scope"


def test_simulator_warmup_against_live_server():
    """Run the exact warmup sequence from judge_simulator.py against a live uvicorn server."""
    port = 8080
    env = os.environ.copy()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "vera.app:app", "--host", "::", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base_url = f"http://localhost:{port}"
        ready = False
        for _ in range(40):
            try:
                with urlrequest.urlopen(f"{base_url}/v1/healthz", timeout=1) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.25)
        assert ready, "uvicorn server did not become ready in time"

        # Import and run JudgeSimulator._warmup() directly with a dummy LLM provider
        sys.path.insert(0, str(ROOT))
        import judge_simulator

        class DummyLLM(judge_simulator.LLMProvider):
            def complete(self, prompt: str, system: str = None) -> str:
                return "ready"

            def name(self) -> str:
                return "Dummy (warmup-only)"

        judge_simulator.BOT_URL = base_url
        sim = judge_simulator.JudgeSimulator(DummyLLM())
        assert sim.dataset.load() is True
        sim.scorer = judge_simulator.LLMScorer(DummyLLM(), sim.dataset)
        assert sim._warmup() is True

        # Verify healthz reports exact loaded counts (5 categories, 5 merchants pushed in warmup)
        with urlrequest.urlopen(f"{base_url}/v1/healthz", timeout=2) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["contexts_loaded"]["category"] == len(sim.dataset.categories)
        assert health["contexts_loaded"]["merchant"] == 5
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
