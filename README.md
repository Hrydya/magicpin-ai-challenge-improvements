# Vera Merchant Engagement Engine

Vera is a FastAPI service built for the Magicpin AI Challenge. It decides when a merchant or customer should receive a proactive WhatsApp message, then produces a concise, grounded message using the supplied category, merchant, customer, and trigger contexts.

Live deployment: https://magicpin-ai-challenge-improvements.onrender.com  
Improvement repository: https://github.com/Hrydya/magicpin-ai-challenge-improvements  
Original repository: https://github.com/Hrydya/magicpin-ai-challenge

## What Vera Does

The service checks the context before sending anything:

- trigger expiry and merchant/category existence
- customer consent and matching reminder scope
- opt-out and suppression keys
- open conversations and unanswered-turn limits
- per-merchant and per-suppression deduplication
- digest links and trigger relevance

Eligible candidates are ranked using urgency and fire score. The stronger deadline, renewal, recall, performance, verification, planning, review, and resolved research signals are considered before weaker or generic triggers. Vera sends at most one decisive action per merchant per tick.

## Message Composition

A message is built from a closed fact allowlist extracted only from the active contexts. The default format is:

1. owner or customer-facing salutation
2. why the action matters now
3. one merchant-specific fact
4. one clear ask

The composer supports deterministic templates and optional Gemini phrasing. Gemini receives curated facts, category voice, the objective, and a single CTA. Temperature is set to zero, calls are time-bounded, and invalid or unsupported output falls back to the deterministic composer.

Validation rejects:

- fabricated numbers, prices, offers, dates, or citations
- unsupported competitor details
- category taboo phrases and URLs
- wrong metric labels
- incorrect sender type
- multiple or misplaced questions

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/v1/healthz` | liveness and context counts |
| `GET` | `/v1/metadata` | team, model, contact, and version |
| `POST` | `/v1/context` | versioned context push |
| `POST` | `/v1/tick` | evaluate triggers and create actions |
| `POST` | `/v1/reply` | process a merchant or customer reply |
| `POST` | `/v1/teardown` | clear test state |

Example health check:

```text
https://magicpin-ai-challenge-improvements.onrender.com/v1/healthz
```

Example tick request:

```json
{
  "now": "2026-12-15T10:00:00Z",
  "available_triggers": []
}
```

## Reply Handling

Replies are handled as explicit states rather than free-form conversation:

- repeated canned replies: short human check, then end
- stop or abuse: suppress the merchant and end
- commitment: perform the concrete next step without requalifying
- bare "OK": repeat the exact action and ask for confirmation
- not now: close politely
- off-topic: set a boundary and return to the original shop task
- repeated outbound messages: rephrase rather than repeat the same body

## Repository Layout

```text
bot.py                 Public compose entry point
vera/app.py            FastAPI routes and exception handling
vera/planner.py        eligibility ranking and tick planning
vera/policy.py         hard eligibility rules
vera/facts.py          context allowlist and fact extraction
vera/situation.py      merchant/category/customer situation
vera/composer.py       deterministic fallback and Gemini integration
vera/prompts.py        curated model prompts
vera/validate.py       factual and style validation
vera/dialogue.py       reply state handling
vera/store.py          versioned context and conversation state
submission.jsonl       30 challenge submission pairs
dataset/               seed and expanded contexts
tests/                 stage 1–7 test suites
judge_simulator.py     challenge replay and Gemini scorer
```

## Running Locally

Python 3.11 or newer is recommended.

```bash
python -m pip install -r requirements.txt
python -m uvicorn vera.app:app --host 127.0.0.1 --port 8080
```

The service works with deterministic composition without an API key. To enable Gemini, set these environment variables:

```text
VERA_LLM_PROVIDER=gemini
VERA_LLM_API_KEY=<your-key>
VERA_LLM_MODEL=gemini-2.5-flash
VERA_MODEL=gemini-2.5-flash
```

Do not commit API keys or `.env` files. Use the hosting provider's secret environment settings instead.

## Tests

Run the complete suite:

```bash
python -m pytest tests -q
```

The repository's automated Stage 1–7 suite currently passes **45/45 tests**.

## Submission Artifacts

- `submission.jsonl` contains 30 test-pair results.
- `dataset/expanded/` contains 50 merchants, 200 customers, 100 triggers, and 30 test pairs.
- `STAGE7_EVIDENCE.md` records local and replay verification.
- `judge_simulator.py` provides warmup, replay, and full Gemini evaluation scenarios.

## Deployment

The public deployment uses a Docker Web Service on Render. The Docker image and health check are configured in `Dockerfile` and `render.yaml`. Environment variables are added through Render, while the Gemini key remains a server-side secret.

## Tradeoffs

The challenge environment uses in-memory state, so contexts and conversation state are retained until process restart or teardown. This is sufficient for the test contract, but production deployment would benefit from durable storage for suppression keys and open conversations.

A real deployment would also benefit from delivery outcomes, CTA conversion history, customer channel preferences, approved copy, live slot inventory, and repeated-message fatigue measurements. Those signals were not available in the supplied challenge contexts.
