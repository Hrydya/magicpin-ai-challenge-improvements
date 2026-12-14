# Vera — Merchant Engagement Decision Engine

## Approach

Vera is a stateful, fact-grounded WhatsApp engagement engine. It stores versioned category, merchant, customer, and trigger contexts in memory; applies hard expiry, consent, digest-link, suppression, open-conversation, unanswered-turn, and per-merchant caps before ranking candidates; and composes at most one grounded action per eligible merchant per tick.

Messages use a fixed default structure: recipient name, trigger relevance, one merchant-specific fact, and one final low-friction ask. Category tone and Hinglish preferences are resolved from context. The composer builds a closed fact allowlist from the active four contexts and uses it for deterministic fallbacks and post-model validation.

## Reliability and Tradeoffs

- **Hard gates over scores:** policy eligibility is never overridden by ranking or LLM quality.
- **No invented claims:** numbers, prices, dates, sources, offers, and entities are checked against the allowlist. URL and category-taboo output is rejected.
- **Model optional:** LLM output is temperature-zero and time-bounded; failures and invalid phrasing use deterministic templates. API credentials come only from environment variables.
- **Reply safety:** canned auto-replies receive one human check and then end; stop/abuse suppresses the merchant; commitments move to the next concrete step; bare acknowledgement repeats and confirms action; off-topic messages are bounded and return to the shop task.
- **Memory only:** contexts and conversations persist until `/v1/teardown` or process restart.

## Submission Artifacts

- `bot.py`: public `compose(category, merchant, trigger, customer)` entry point.
- `submission.jsonl`: 30 canonical test-pair compositions.
- `vera/`: HTTP API, policy, planning, facts, composer, validator, store, and reply dialogue state machine.
- `dataset/expanded/`: deterministic 50 merchants, 200 customers, 100 triggers, and 30 test pairs.

## Extra Context That Would Help

A real customer opt-in event, historical conversion by CTA, merchant channel preference, content-approval status, slot inventory, and a measure of repeated-message fatigue would improve timing and reduce unnecessary sends. Current context does not include a production WhatsApp delivery outcome, which is the strongest missing signal for engagement optimization.
