"""FastAPI application exposing the magicpin AI Challenge HTTP endpoints."""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from vera.dialogue import process_reply
from vera.planner import plan_tick_actions
from vera.store import ContextStore, VALID_SCOPES, utc_now_iso

START_TIME = time.monotonic()
store = ContextStore()

app = FastAPI(
    title="Vera Merchant AI Assistant",
    version=os.getenv("VERA_VERSION", "0.1.0"),
)


class ContextPushRequest(BaseModel):
    """Schema for POST /v1/context."""

    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickRequest(BaseModel):
    """Schema for POST /v1/tick."""

    now: str
    available_triggers: list[str] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    """Schema for POST /v1/reply."""

    conversation_id: str
    merchant_id: str
    customer_id: str | None = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return 400 JSON matching the challenge API error shape."""
    return JSONResponse(
        status_code=400,
        content={
            "accepted": False,
            "reason": "malformed_request",
            "details": str(exc.errors()),
        },
    )


@app.get("/v1/healthz")
async def healthz() -> dict[str, Any]:
    """Liveness probe reporting uptime and loaded context counts."""
    return {
        "status": "ok",
        "uptime_seconds": int(time.monotonic() - START_TIME),
        "contexts_loaded": store.counts_by_scope(),
    }


@app.get("/v1/metadata")
async def metadata() -> dict[str, Any]:
    """Bot identity and configuration metadata."""
    raw_members = os.getenv("VERA_TEAM_MEMBERS", "Challenge Candidate")
    members = [m.strip() for m in raw_members.split(",") if m.strip()]
    return {
        "team_name": os.getenv("VERA_TEAM_NAME", "TeamA"),
        "team_members": members,
        "model": os.getenv("VERA_MODEL", "deterministic-fallback"),
        "approach": os.getenv(
            "VERA_APPROACH",
            "fact-allowlisted 4-context decision engine with policy gating and LLM phrasing",
        ),
        "contact_email": os.getenv("VERA_CONTACT_EMAIL", "hrydya.ug23@nsut.ac.in"),
        "version": os.getenv("VERA_VERSION", "0.1.0"),
        "submitted_at": os.getenv("VERA_SUBMITTED_AT", utc_now_iso()),
    }


@app.post("/v1/context")
async def push_context(body: ContextPushRequest) -> JSONResponse:
    """Receive and store a versioned context payload."""
    result = store.push_context(
        scope=body.scope,
        context_id=body.context_id,
        version=body.version,
        payload=body.payload,
        delivered_at=body.delivered_at,
    )

    if result.status_code == 400:
        details = (
            f"scope must be one of {list(VALID_SCOPES)}"
            if result.reason == "invalid_scope"
            else f"validation failed: {result.reason}"
        )
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": result.reason,
                "details": details,
            },
        )

    if result.status_code == 409:
        return JSONResponse(
            status_code=409,
            content={
                "accepted": False,
                "reason": result.reason,
                "current_version": result.current_version,
            },
        )

    return JSONResponse(
        status_code=200,
        content={
            "accepted": True,
            "ack_id": result.ack_id,
            "stored_at": result.stored_at,
        },
    )


@app.post("/v1/tick")
async def tick(body: TickRequest) -> dict[str, Any]:
    """Evaluate available triggers and return zero or more proactive actions."""
    actions = plan_tick_actions(
        store=store,
        now_iso=body.now,
        available_triggers=body.available_triggers,
    )
    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyRequest) -> dict[str, Any]:
    """Process an inbound merchant/customer reply synchronously."""
    return process_reply(
        store=store,
        payload={
            "conversation_id": body.conversation_id,
            "merchant_id": body.merchant_id,
            "customer_id": body.customer_id,
            "from_role": body.from_role,
            "message": body.message,
            "received_at": body.received_at,
            "turn_number": body.turn_number,
        },
    )


@app.post("/v1/teardown")
async def teardown() -> dict[str, Any]:
    """Optional end-of-test cleanup endpoint specified in testing brief §11."""
    store.clear()
    return {"status": "ok", "cleared": True}
