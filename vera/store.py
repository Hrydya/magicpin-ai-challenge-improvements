"""In-memory versioned context, conversation, suppression, and opt-out store."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Literal
import json
import os

Scope = Literal["category", "merchant", "customer", "trigger"]
VALID_SCOPES: tuple[Scope, ...] = ("category", "merchant", "customer", "trigger")
ConversationStatus = Literal["open", "waiting", "paused_unanswered", "closed"]


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted with trailing Z."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso_datetime(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC datetime."""
    if not value or not isinstance(value, str):
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class StoredContext:
    """Single stored context entry with version metadata."""

    scope: Scope
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str
    stored_at: str
    ack_id: str


@dataclass(frozen=True)
class ContextPushResult:
    """Outcome of pushing a versioned context."""

    status_code: int
    accepted: bool
    reason: str | None = None
    ack_id: str | None = None
    stored_at: str | None = None
    current_version: int | None = None


@dataclass
class ConversationTurn:
    """Single turn recorded in a conversation."""

    role: Literal["vera", "merchant_on_behalf", "merchant", "customer"]
    body: str
    timestamp: str
    cta: str | None = None


@dataclass
class ConversationState:
    """Live state of an active or historical conversation."""

    conversation_id: str
    merchant_id: str
    customer_id: str | None
    trigger_id: str | None
    send_as: Literal["vera", "merchant_on_behalf"]
    status: ConversationStatus = "open"
    unanswered_outbound: int = 0
    canned_auto_reply_count: int = 0
    last_outbound_body: str | None = None
    last_outbound_cta: str | None = None
    last_outbound_at: str | None = None
    wait_until: str | None = None
    turns: list[ConversationTurn] = field(default_factory=list)


class ContextStore:
    """Thread-safe in-memory store for contexts, conversations, suppressions, and opt-outs."""

    def __init__(self, state_path: str | None = None) -> None:
        self._lock = RLock()
        self._state_path = state_path
        self._contexts: dict[tuple[Scope, str], StoredContext] = {}
        self._sent_suppression_keys: set[str] = set()
        self._suppressed_merchants: set[str] = set()
        self._conversations: dict[str, ConversationState] = {}
        self._merchant_unanswered: dict[str, int] = {}
        self._merchant_canned_replies: dict[str, int] = {}

    def push_context(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict[str, Any],
        delivered_at: str,
    ) -> ContextPushResult:
        """Store or update a versioned context following the API version contract."""
        if scope not in VALID_SCOPES:
            return ContextPushResult(
                status_code=400,
                accepted=False,
                reason="invalid_scope",
            )
        if not context_id or not isinstance(context_id, str):
            return ContextPushResult(
                status_code=400,
                accepted=False,
                reason="invalid_context_id",
            )
        if version < 1:
            return ContextPushResult(
                status_code=400,
                accepted=False,
                reason="invalid_version",
            )

        typed_scope: Scope = scope
        key = (typed_scope, context_id)

        with self._lock:
            existing = self._contexts.get(key)
            if existing is not None:
                if version == existing.version:
                    return ContextPushResult(
                        status_code=200,
                        accepted=True,
                        ack_id=existing.ack_id,
                        stored_at=existing.stored_at,
                    )
                if version < existing.version:
                    return ContextPushResult(
                        status_code=409,
                        accepted=False,
                        reason="stale_version",
                        current_version=existing.version,
                    )

            stored_at = utc_now_iso()
            ack_id = f"ack_{context_id}_v{version}"
            self._contexts[key] = StoredContext(
                scope=typed_scope,
                context_id=context_id,
                version=version,
                payload=dict(payload),
                delivered_at=delivered_at,
                stored_at=stored_at,
                ack_id=ack_id,
            )
            return ContextPushResult(
                status_code=200,
                accepted=True,
                ack_id=ack_id,
                stored_at=stored_at,
            )

    def get(self, scope: Scope, context_id: str) -> dict[str, Any] | None:
        """Return the payload dict for (scope, context_id), or None."""
        with self._lock:
            entry = self._contexts.get((scope, context_id))
            return entry.payload if entry is not None else None

    def get_entry(self, scope: Scope, context_id: str) -> StoredContext | None:
        """Return the full StoredContext entry, or None."""
        with self._lock:
            return self._contexts.get((scope, context_id))

    def list_scope(self, scope: Scope) -> dict[str, dict[str, Any]]:
        """Return all payloads for a given scope keyed by context_id."""
        with self._lock:
            return {
                cid: entry.payload
                for (entry_scope, cid), entry in self._contexts.items()
                if entry_scope == scope
            }

    def counts_by_scope(self) -> dict[str, int]:
        """Return counts for all four context scopes."""
        counts: dict[str, int] = {scope: 0 for scope in VALID_SCOPES}
        with self._lock:
            for scope, _ in self._contexts:
                counts[scope] += 1
        return counts

    def is_suppression_sent(self, suppression_key: str | None) -> bool:
        """Return True if a non-empty suppression_key has already been sent."""
        if not suppression_key:
            return False
        with self._lock:
            return suppression_key in self._sent_suppression_keys

    def mark_suppression_sent(self, suppression_key: str | None) -> None:
        """Record a suppression_key as sent."""
        if not suppression_key:
            return
        with self._lock:
            self._sent_suppression_keys.add(suppression_key)

    def is_merchant_suppressed(self, merchant_id: str) -> bool:
        """Return True if the merchant opted out or was suppressed."""
        with self._lock:
            return merchant_id in self._suppressed_merchants

    def suppress_merchant(self, merchant_id: str) -> None:
        """Suppress all future outbound messages to this merchant."""
        with self._lock:
            self._suppressed_merchants.add(merchant_id)

    def has_open_conversation(self, merchant_id: str, now_iso: str | None = None) -> bool:
        """Return True if the merchant currently has an active/open conversation.

        Conversations in 'closed' or 'paused_unanswered' state are not open, though
        'paused_unanswered' separately enforces the 3-unanswered-turns stop rule.
        A 'waiting' conversation remains open while its wait window has not elapsed
        (or if no wait_until was set).
        """
        now_dt = parse_iso_datetime(now_iso) if now_iso else None
        with self._lock:
            for conv in self._conversations.values():
                if conv.merchant_id != merchant_id:
                    continue
                if conv.status == "open":
                    return True
                if conv.status == "waiting":
                    if now_dt is None or conv.wait_until is None:
                        return True
                    wait_dt = parse_iso_datetime(conv.wait_until)
                    if wait_dt is None or now_dt < wait_dt:
                        return True
        return False

    def get_unanswered_outbound(self, merchant_id: str) -> int:
        """Return consecutive unanswered outbound turns recorded for this merchant."""
        with self._lock:
            return self._merchant_unanswered.get(merchant_id, 0)

    def open_conversation(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: str | None,
        trigger_id: str | None,
        send_as: Literal["vera", "merchant_on_behalf"],
        body: str,
        cta: str,
        sent_at: str,
        suppression_key: str | None = None,
    ) -> ConversationState:
        """Record a newly initiated proactive conversation and update suppression/counters."""
        with self._lock:
            state = ConversationState(
                conversation_id=conversation_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                trigger_id=trigger_id,
                send_as=send_as,
                status="open",
                unanswered_outbound=1,
                canned_auto_reply_count=0,
                last_outbound_body=body,
                last_outbound_cta=cta,
                last_outbound_at=sent_at,
                turns=[
                    ConversationTurn(
                        role=send_as,
                        body=body,
                        timestamp=sent_at,
                        cta=cta,
                    )
                ],
            )
            self._conversations[conversation_id] = state
            self._merchant_unanswered[merchant_id] = self._merchant_unanswered.get(merchant_id, 0) + 1
            if suppression_key:
                self._sent_suppression_keys.add(suppression_key)
            return state

    def get_conversation(self, conversation_id: str) -> ConversationState | None:
        """Return live ConversationState by id, or None."""
        with self._lock:
            return self._conversations.get(conversation_id)

    def set_conversation_status(
        self,
        conversation_id: str,
        status: ConversationStatus,
        wait_until: str | None = None,
    ) -> None:
        """Update conversation lifecycle status."""
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                return
            conv.status = status
            conv.wait_until = wait_until

    def ensure_conversation(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: str | None = None,
        trigger_id: str | None = None,
        send_as: Literal["vera", "merchant_on_behalf"] = "vera",
    ) -> ConversationState:
        """Create a tracking conversation for simulator replies that have no prior tick state."""
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is not None:
                return conv
            conv = ConversationState(
                conversation_id=conversation_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                trigger_id=trigger_id,
                send_as=send_as,
            )
            self._conversations[conversation_id] = conv
            return conv

    def record_inbound(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: str | None,
        message: str,
        received_at: str,
        role: Literal["merchant", "customer"],
    ) -> ConversationState:
        """Record an inbound turn and reset consecutive unanswered outbound sends."""
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                conv = ConversationState(
                    conversation_id=conversation_id,
                    merchant_id=merchant_id,
                    customer_id=customer_id,
                    trigger_id=None,
                    send_as="merchant_on_behalf" if customer_id else "vera",
                )
                self._conversations[conversation_id] = conv
            conv.status = "open"
            conv.turns.append(
                ConversationTurn(role=role, body=message, timestamp=received_at)
            )
            conv.unanswered_outbound = 0
            self._merchant_unanswered[merchant_id] = 0
            return conv

    def record_outbound(
        self,
        conversation_id: str,
        merchant_id: str,
        body: str,
        cta: str,
        sent_at: str,
    ) -> ConversationState:
        """Record a reply send and advance the unanswered outbound counter."""
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                conv = ConversationState(
                    conversation_id=conversation_id,
                    merchant_id=merchant_id,
                    customer_id=None,
                    trigger_id=None,
                    send_as="vera",
                )
                self._conversations[conversation_id] = conv
            conv.turns.append(
                ConversationTurn(
                    role=conv.send_as,
                    body=body,
                    timestamp=sent_at,
                    cta=cta,
                )
            )
            conv.last_outbound_body = body
            conv.last_outbound_cta = cta
            conv.last_outbound_at = sent_at
            conv.unanswered_outbound += 1
            conv.status = "paused_unanswered" if conv.unanswered_outbound >= 3 else "open"
            self._merchant_unanswered[merchant_id] = (
                self._merchant_unanswered.get(merchant_id, 0) + 1
            )
            return conv

    def record_canned_reply(
        self,
        conversation_id: str,
        merchant_id: str,
        message: str,
    ) -> int:
        """Count repeated canned replies both in one conversation and across merchant conversations."""
        del message  # Exact-line variants are intentionally normalized by dialogue.py.
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is not None:
                conv.canned_auto_reply_count += 1
            self._merchant_canned_replies[merchant_id] = (
                self._merchant_canned_replies.get(merchant_id, 0) + 1
            )
            conv_count = conv.canned_auto_reply_count if conv is not None else 0
            merchant_count = self._merchant_canned_replies[merchant_id]
            return max(conv_count, merchant_count)

    def get_canned_reply_count(self, merchant_id: str) -> int:
        """Return merchant-wide canned auto-reply count."""
        with self._lock:
            return self._merchant_canned_replies.get(merchant_id, 0)

    def reset_merchant_unanswered(self, merchant_id: str) -> None:
        """Reset unanswered outbound counter when a real inbound reply arrives."""
        with self._lock:
            self._merchant_unanswered[merchant_id] = 0

    def clear(self) -> None:
        """Wipe all stored contexts and tracking state (for teardown/tests)."""
        with self._lock:
            self._contexts.clear()
            self._sent_suppression_keys.clear()
            self._suppressed_merchants.clear()
            self._conversations.clear()
            self._merchant_unanswered.clear()
            self._merchant_canned_replies.clear()

    def is_last_outbound_body(self, conversation_id: str, body: str) -> bool:
        """Return True if body exactly repeats the conversation's last outbound text."""
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv is None:
                return False
            return bool(body and conv.last_outbound_body == body)
