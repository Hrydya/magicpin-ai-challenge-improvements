"""Stage 5 verification tests for reply handling and conversation state."""

from vera.dialogue import process_reply
from vera.store import ContextStore


def _payload(conversation_id="conv_test", merchant_id="m_test", message="", turn=2):
    return {
        "conversation_id": conversation_id,
        "merchant_id": merchant_id,
        "customer_id": None,
        "from_role": "merchant",
        "message": message,
        "received_at": "2026-12-14T10:00:00Z",
        "turn_number": turn,
    }


def test_same_canned_reply_twice_ends_after_one_human_check():
    store = ContextStore()
    canned = "Thank you for contacting us! Our team will respond shortly."

    first = process_reply(store, _payload("conv_auto_1", "m_test", canned, 2))
    assert first["action"] == "send"
    assert "human" in first["body"].lower()

    second = process_reply(store, _payload("conv_auto_2", "m_test", canned, 3))
    assert second["action"] == "end"


def test_stop_abuse_ends_and_suppresses_merchant():
    store = ContextStore()
    result = process_reply(store, _payload(message="Stop messaging me. This is useless spam."))
    assert result["action"] == "end"
    assert store.is_merchant_suppressed("m_test")


def test_commitment_moves_to_concrete_action_without_qualifying_question():
    store = ContextStore()
    store.ensure_conversation("conv_intent_1", "m_test", trigger_id="trg_research")
    store.push_context("trigger", "trg_research", 1, {"kind": "research_digest"}, "2026-12-14T10:00:00Z")

    result = process_reply(store, _payload("conv_intent_1", "m_test", "Ok lets do it. Whats next?"))
    assert result["action"] == "send"
    low = result["body"].lower()
    assert any(word in low for word in ("draft", "prepare", "sending", "proceeding"))
    assert not any(word in low for word in ("would you", "do you", "can you", "what if"))


def test_bare_ok_repeats_action_and_asks_confirm():
    store = ContextStore()
    store.ensure_conversation("conv_ok", "m_test", trigger_id="trg_active")
    store.push_context("trigger", "trg_active", 1, {"kind": "active_planning_intent"}, "2026-12-14T10:00:00Z")

    result = process_reply(store, _payload("conv_ok", "m_test", "ok"))
    assert result["action"] == "send"
    assert "next step" in result["body"].lower()
    assert "confirm" in result["body"].lower()
    assert "done" not in result["body"].lower()


def test_not_now_ends_politely():
    store = ContextStore()
    result = process_reply(store, _payload(message="not now"))
    assert result["action"] == "end"


def test_off_topic_gives_boundary_and_repeats_original_ask():
    store = ContextStore()
    store.open_conversation(
        "conv_gst", "m_test", None, "trg_test", "vera",
        "Share the next shop step?", "open_ended", "2026-12-14T10:00:00Z",
    )

    result = process_reply(store, _payload("conv_gst", "m_test", "Please file my GST"))
    assert result["action"] == "send"
    assert "shop task" in result["body"]
    assert "?" in result["body"]


def test_real_question_answers_from_last_grounded_outbound():
    store = ContextStore()
    store.ensure_conversation("conv_fact", "m_test", trigger_id="trg_fact")
    store.record_outbound(
        "conv_fact", "m_test",
        "JIDA Oct 2026, p.14 reports 38% better recall.",
        "open_ended", "2026-12-14T10:00:00Z",
    )

    result = process_reply(store, _payload("conv_fact", "m_test", "What percentage was that?"))
    assert result["action"] == "send"
    assert "38%" in result["body"]


def test_three_outbound_turns_set_paused_state():
    store = ContextStore()
    store.open_conversation(
        "conv_three", "m_test", None, "trg_test", "vera",
        "First send", "open_ended", "2026-12-14T10:00:00Z",
    )
    store.record_outbound("conv_three", "m_test", "Second send", "open_ended", "2026-12-14T10:01:00Z")
    store.record_outbound("conv_three", "m_test", "Third send", "open_ended", "2026-12-14T10:02:00Z")

    conv = store.get_conversation("conv_three")
    assert conv is not None
    assert conv.unanswered_outbound >= 3
    assert conv.status == "paused_unanswered"


def test_reply_resets_unanswered_counter():
    store = ContextStore()
    store.open_conversation(
        "conv_reset", "m_test", None, "trg_test", "vera",
        "First send", "open_ended", "2026-12-14T10:00:00Z",
    )
    store.record_outbound("conv_reset", "m_test", "Second send", "open_ended", "2026-12-14T10:01:00Z")
    process_reply(store, _payload("conv_reset", "m_test", "I have a question"))

    assert store.get_unanswered_outbound("m_test") == 1


def test_repeated_off_topic_reply_is_rephrased_not_verbatim():
    store = ContextStore()
    store.open_conversation(
        "conv_repeat", "m_test", None, "trg_test", "vera",
        "I only handle the shop task, not GST or other admin work. What next?",
        "open_ended", "2026-12-14T10:00:00Z",
    )

    first = process_reply(store, _payload("conv_repeat", "m_test", "Please file my GST"))
    second = process_reply(store, _payload("conv_repeat", "m_test", "Please file my GST again"))

    assert first["action"] == "send"
    assert second["action"] == "send"
    assert second["body"] != first["body"]
