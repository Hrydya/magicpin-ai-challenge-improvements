"""Stateful reply handling for the Vera conversation loop."""

from __future__ import annotations

import re
from typing import Any

from vera.store import ContextStore

AUTO_REPLY_PATTERNS = (
    "thank you for contacting us",
    "our team will respond shortly",
    "automated assistant",
    "team tak pahuncha",
)

STOP_PATTERNS = (
    "stop messaging",
    "stop",
    "spam",
    "unsubscribe",
    "abuse",
    "bakwass",
    "bekar",
    "nonsense",
)

COMMITMENT_PATTERNS = (
    "let's do it",
    "lets do it",
    "ok lets do it",
    "ok let's do it",
    "ha kar do",
    "kar do",
    "go ahead",
    "judna hai",
    "yes send",
    "send it",
)

BARE_OK_PATTERNS = {"ok", "okay", "hmm", "haan", "ha", "yes", "yep"}
NOT_NOW_PATTERNS = ("not now", "no thanks", "no thank", "later", "not interested", "no")
OFF_TOPIC_PATTERNS = ("gst", "tax", "invoice", "payroll", "legal", "file my")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _is_auto_reply(text: str) -> bool:
    low = _normalize(text)
    return any(pattern in low for pattern in AUTO_REPLY_PATTERNS)


def _is_stop(text: str) -> bool:
    low = _normalize(text)
    return any(re.search(rf"(^|[^a-z]){re.escape(pattern)}([^a-z]|$)", low) for pattern in STOP_PATTERNS)


def _is_commitment(text: str) -> bool:
    low = _normalize(text)
    return any(pattern in low for pattern in COMMITMENT_PATTERNS)


def _is_bare_ok(text: str) -> bool:
    low = _normalize(text).strip(" !?.")
    return low in BARE_OK_PATTERNS


def _is_not_now(text: str) -> bool:
    low = _normalize(text)
    return any(re.search(rf"(^|[^a-z]){re.escape(p)}([^a-z]|$)", low) for p in NOT_NOW_PATTERNS)


def _is_off_topic(text: str) -> bool:
    low = _normalize(text)
    return any(pattern in low for pattern in OFF_TOPIC_PATTERNS)


def _original_ask(store: ContextStore, conversation_id: str) -> str:
    conv = store.get_conversation(conversation_id)
    if conv and conv.last_outbound_cta:
        body = conv.last_outbound_body or ""
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        if lines:
            for line in reversed(lines):
                if "?" in line:
                    return line
    return "Confirm if you want me to proceed?"


def _concrete_action(store: ContextStore, conversation_id: str) -> str:
    conv = store.get_conversation(conversation_id)
    trigger_id = conv.trigger_id if conv else None
    if trigger_id:
        trigger = store.get("trigger", trigger_id)
        if trigger:
            kind = str(trigger.get("kind") or "")
            if kind in {"research_digest", "research_digest_release", "cde_opportunity"}:
                return "I’ll draft the relevant research summary and a patient WhatsApp post, then share it here"
            if kind in {"gbp_unverified", "competitor_opened", "review_theme_emerged"}:
                return "I’ll prepare the profile or review draft as the next concrete step"
            if kind in {"renewal_due", "supply_alert", "regulation_change"}:
                return "I’ll prepare the renewal or compliance checklist and send the next steps"
            if kind in {"recall_due", "appointment_tomorrow", "chronic_refill_due", "trial_followup", "wedding_package_followup"}:
                return "I’ll prepare the customer reminder and confirm the next scheduling step"
            if kind in {"perf_dip", "seasonal_perf_dip", "perf_spike"}:
                return "I’ll prepare a focused action plan from the shop’s observed numbers"
            if kind == "active_planning_intent":
                return "I’ll draft the post and prepare the confirmed offer copy"
    return "I’ll draft the requested next step and share it here"


def _fact_answer(store: ContextStore, conversation_id: str, message: str) -> str | None:
    conv = store.get_conversation(conversation_id)
    if conv is None or not conv.last_outbound_body:
        return None

    body_lines = [line.strip() for line in conv.last_outbound_body.splitlines() if line.strip()]
    low = _normalize(message)

    number_words = {"number", "percentage", "percent", "figure", "count", "price", "rate", "trial", "source", "when", "date", "offer"}
    asks_fact = any(w in low for w in number_words) or "?" in message or re.search(r"\b(what|which|how much|when|where|why)\b", low)
    if not asks_fact:
        return None

    candidates: list[str] = []
    for line in body_lines:
        if re.search(r"\d|₹|%|JIDA|FSSAI|DCI|CDSCO|IDA", line, re.IGNORECASE):
            candidates.append(line)

    if candidates:
        return f"The fact from my message: {candidates[0]}"
    return None


def _dedupe_send_body(store: ContextStore, conversation_id: str, body: str) -> str:
    """Rephrase a reply if it exactly repeats the conversation's prior outbound text."""
    if not store.is_last_outbound_body(conversation_id, body):
        return body
    if body.startswith("I only handle"):
        return "Still focused only on the shop task. " + body.split(". ", 1)[-1]
    if body.startswith("I can continue only"):
        return "Returning to the shop task: " + body.split(": ", 1)[-1]
    if body.startswith("The fact from my message:"):
        return "A direct repeat of the sent fact: " + body.split(": ", 1)[-1]
    return "Please confirm this concrete next step: " + body


def process_reply(store: ContextStore, payload: dict[str, Any]) -> dict[str, Any]:
    """Apply the fixed reply state machine and return a /v1/reply action."""
    conversation_id = str(payload.get("conversation_id") or "")
    merchant_id = str(payload.get("merchant_id") or "")
    customer_id = payload.get("customer_id")
    message = str(payload.get("message") or "")
    received_at = str(payload.get("received_at") or "")

    if not conversation_id:
        return {"action": "end", "rationale": "No conversation ID was supplied."}

    conv = store.get_conversation(conversation_id)
    if conv is None:
        conv = store.ensure_conversation(
            conversation_id=conversation_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            trigger_id=None,
            send_as="merchant_on_behalf" if customer_id else "vera",
        )

    store.record_inbound(
        conversation_id=conversation_id,
        merchant_id=merchant_id,
        customer_id=customer_id,
        message=message,
        received_at=received_at,
        role="merchant" if customer_id is None else "customer",
    )

    low = _normalize(message)

    if _is_stop(low):
        if merchant_id:
            store.suppress_merchant(merchant_id)
        store.set_conversation_status(conversation_id, "closed")
        return {"action": "end", "rationale": "The recipient asked to stop; opting out and suppressing the merchant."}

    if _is_auto_reply(low):
        count = store.record_canned_reply(conversation_id, merchant_id, message)
        if count >= 2:
            store.set_conversation_status(conversation_id, "closed")
            return {
                "action": "end",
                "rationale": "Repeated canned or automated response; exiting after the short human check.",
            }
        store.record_outbound(conversation_id, merchant_id, "Main human check kar raha hoon.", "none", received_at)
        return {
            "action": "send",
            "body": "Main human check kar raha hoon — kya koi real person is task ke liye respond kar sakta hai?",
            "cta": "open_ended",
            "rationale": "Canned reply detected once; send one short human check.",
        }

    if _is_commitment(low):
        action = _concrete_action(store, conversation_id)
        store.record_outbound(conversation_id, merchant_id, f"Proceeding: {action}.", "none", received_at)
        return {
            "action": "send",
            "body": f"Proceeding: {action}.",
            "cta": "none",
            "rationale": "The recipient committed; move directly to the concrete action without requalifying.",
        }

    if _is_bare_ok(low):
        action = _concrete_action(store, conversation_id)
        store.record_outbound(conversation_id, merchant_id, f"The next step remains: {action}. Please confirm YES to proceed.", "binary_yes_no", received_at)
        return {
            "action": "send",
            "body": f"The next step remains: {action}. Please confirm YES to proceed.",
            "cta": "binary_yes_no",
            "rationale": "A bare acknowledgement repeats the exact next action and asks for confirmation.",
        }

    if _is_not_now(low):
        store.set_conversation_status(conversation_id, "closed")
        return {"action": "end", "rationale": "The recipient said no or not now; closing politely."}

    if _is_off_topic(low):
        ask = _original_ask(store, conversation_id)
        body = _dedupe_send_body(
            store,
            conversation_id,
            f"I only handle the shop task, not GST or other admin work. {ask}",
        )
        store.record_outbound(conversation_id, merchant_id, body, "open_ended", received_at)
        return {
            "action": "send",
            "body": body,
            "cta": "open_ended",
            "rationale": "Set the task boundary and repeat the original shop ask once.",
        }

    fact_answer = _fact_answer(store, conversation_id, message)
    if fact_answer:
        body = _dedupe_send_body(store, conversation_id, fact_answer)
        store.record_outbound(conversation_id, merchant_id, body, "open_ended", received_at)
        return {
            "action": "send",
            "body": body,
            "cta": "open_ended",
            "rationale": "Answer the fact question using only the last grounded outbound sentence.",
        }

    ask = _original_ask(store, conversation_id)
    body = _dedupe_send_body(
        store,
        conversation_id,
        f"I can continue only with the shop task. {ask}",
    )
    store.record_outbound(conversation_id, merchant_id, body, "open_ended", received_at)
    return {
        "action": "send",
        "body": body,
        "cta": "open_ended",
        "rationale": "Unknown or off-task reply; hold the scope and repeat the original ask.",
    }


class ReplyStateMachine:
    """Small object wrapper for tests and integrations."""

    def __init__(self, store: ContextStore) -> None:
        self.store = store

    def handle(self, payload: dict[str, Any]) -> dict[str, Any]:
        return process_reply(self.store, payload)


handle_reply = process_reply
