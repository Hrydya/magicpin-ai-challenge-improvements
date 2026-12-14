"""Stage 4 verification tests for LLM prompting, temperature=0, validation, and fallbacks."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import pytest

from vera.composer import compose_deterministic_fallback, compose_message
from vera.llm import StdlibLLMClient, load_llm_config_from_env
from vera.prompts import build_composer_prompt
from vera.situation import build_situation

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"


def _load_meera_digest_case():
    cat = json.loads((DATASET_DIR / "categories" / "dentists.json").read_text(encoding="utf-8"))
    merchants = json.loads((DATASET_DIR / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    m_meera = next(m for m in merchants if m["merchant_id"] == "m_001_drmeera_dentist_delhi")
    triggers = json.loads((DATASET_DIR / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    trg = next(t for t in triggers if t["id"] == "trg_001_research_digest_dentists")
    digest_item = next(d for d in cat["digest"] if d["id"] == trg["payload"]["top_item_id"])
    sit = build_situation(cat, m_meera, trg, digest_item=digest_item)
    return cat, m_meera, trg, sit


def test_prompt_contains_allowlist_voice_objective_cta_not_raw_dump():
    _, _, trg, sit = _load_meera_digest_case()
    fallback = compose_deterministic_fallback(
        sit=sit,
        category={},
        merchant={},
        trigger=trg,
        customer=None,
        cta="open_ended",
        rationale="test",
    )
    sys_p, user_p = build_composer_prompt(
        sit=sit,
        trigger=trg,
        objective="share_relevant_insight_and_offer_draft",
        cta="open_ended",
        fallback_body=fallback.body,
    )

    assert "Allowlist" in sys_p
    assert '"objective": "share_relevant_insight_and_offer_draft"' in user_p
    assert '"cta_type": "open_ended"' in user_p
    assert '"voice":' in user_p
    assert '"allowlist":' in user_p
    assert "JIDA Oct 2026, p.14" in user_p
    assert '"hard_facts":' in user_p
    assert '"attributed_facts":' in user_p
    assert '"category_copy_rule":' in user_p
    # Raw merchant/trigger internal fields must not be dumped
    for raw_key in ("conversation_history", "place_id", "suppression_key", "customer_aggregate", "days_remaining"):
        assert raw_key not in user_p


def test_env_api_key_loading_and_temperature_zero(monkeypatch):
    monkeypatch.delenv("VERA_LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("VERA_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("VERA_LLM_DISABLED", raising=False)
    assert load_llm_config_from_env() is None

    monkeypatch.setenv("VERA_LLM_PROVIDER", "openai")
    monkeypatch.setenv("VERA_LLM_API_KEY", "test-env-key-123")
    cfg = load_llm_config_from_env()
    assert cfg is not None
    assert cfg.api_key == "test-env-key-123"

    captured_requests = []

    class FakeResp:
        def __init__(self, body_bytes: bytes) -> None:
            self._buf = io.BytesIO(body_bytes)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        captured_requests.append(json.loads(req.data.decode("utf-8")))
        return FakeResp(
            json.dumps({"choices": [{"message": {"content": "test output"}}]}).encode("utf-8")
        )

    monkeypatch.setattr("vera.llm.urlrequest.urlopen", fake_urlopen)
    client = StdlibLLMClient(cfg)
    out = client.complete("sys", "usr")
    assert out == "test output"
    assert captured_requests[0]["temperature"] == 0


def test_valid_llm_output_accepted_and_invalid_outputs_fallback():
    cat, m_meera, trg, sit = _load_meera_digest_case()

    class GoodClient:
        def complete(self, system: str, prompt: str, timeout: float = 8.0) -> str:
            return (
                "Dr. Meera,\n"
                "JIDA Oct 2026, p.14 reports a 2,100-patient trial where 3-month fluoride recall cut caries recurrence 38% better than 6-month.\n"
                "Aapke roster mein 124 high-risk adult patients hain.\n"
                "Kya main abstract aur patient WhatsApp draft bhejun?"
            )

    res_good = compose_message(
        sit=sit,
        category=cat,
        merchant=m_meera,
        trigger=trg,
        customer=None,
        cta="open_ended",
        objective="share_relevant_insight_and_offer_draft",
        rationale="base",
        llm_client=GoodClient(),
        use_env_llm=False,
    )
    assert "[llm_phrased_validated]" in res_good.rationale
    assert "2,100-patient" in res_good.body

    # Invalid outputs: fabricated number, taboo word, extra question, URL
    bad_outputs = [
        "Dr. Meera,\nJIDA Oct 2026, p.14 showed 99% jump.\nAapke 124 patients hain.\nKya main bhejun?",
        "Dr. Meera,\nJIDA Oct 2026, p.14 is guaranteed best.\nAapke 124 patients hain.\nKya main bhejun?",
        "Dr. Meera,\nDid you read JIDA Oct 2026, p.14?\nAapke 124 patients hain.\nKya main bhejun?",
        "Dr. Meera,\nRead https://magicpin.com for JIDA Oct 2026, p.14.\nAapke 124 patients hain.\nKya main bhejun?",
    ]
    fallback = compose_deterministic_fallback(
        sit=sit, category=cat, merchant=m_meera, trigger=trg, customer=None, cta="open_ended", rationale="base"
    )
    for bad in bad_outputs:
        class BadClient:
            def complete(self, system: str, prompt: str, timeout: float = 8.0) -> str:
                return bad

        res_bad = compose_message(
            sit=sit,
            category=cat,
            merchant=m_meera,
            trigger=trg,
            customer=None,
            cta="open_ended",
            objective="share_relevant_insight_and_offer_draft",
            rationale="base",
            llm_client=BadClient(),
            use_env_llm=False,
        )
        assert res_bad.body == fallback.body
        assert "validation_rejected:" in res_bad.rationale


def test_failed_and_slow_llm_calls_fallback_cleanly_within_budget():
    cat, m_meera, trg, sit = _load_meera_digest_case()
    fallback = compose_deterministic_fallback(
        sit=sit, category=cat, merchant=m_meera, trigger=trg, customer=None, cta="open_ended", rationale="base"
    )

    class FailingClient:
        def complete(self, system: str, prompt: str, timeout: float = 8.0) -> str:
            raise RuntimeError("API 503 unavailable")

    res_err = compose_message(
        sit=sit,
        category=cat,
        merchant=m_meera,
        trigger=trg,
        customer=None,
        cta="open_ended",
        objective="share_relevant_insight_and_offer_draft",
        rationale="base",
        llm_client=FailingClient(),
        use_env_llm=False,
    )
    assert res_err.body == fallback.body
    assert "llm_error:RuntimeError" in res_err.rationale

    class SlowClient:
        def complete(self, system: str, prompt: str, timeout: float = 8.0) -> str:
            time.sleep(2.0)
            return "too late"

    start = time.monotonic()
    res_slow = compose_message(
        sit=sit,
        category=cat,
        merchant=m_meera,
        trigger=trg,
        customer=None,
        cta="open_ended",
        objective="share_relevant_insight_and_offer_draft",
        rationale="base",
        llm_client=SlowClient(),
        use_env_llm=False,
        llm_timeout_seconds=0.2,
    )
    elapsed = time.monotonic() - start
    assert elapsed < 1.0
    assert res_slow.body == fallback.body
    assert "llm_error:TimeoutError" in res_slow.rationale
