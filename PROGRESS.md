# Vera Implementation Progress

## Spec Verification & Discrepancy Resolutions (Pre-Coding)

1. **Context-version API contract (`POST /v1/context`)**
   - `challenge-testing-brief.md` §2.1 defines:
     - Same `(scope, context_id, version)` posted again → idempotent no-op returning HTTP `200` (`accepted: true`).
     - Older `version < current_version` → HTTP `409` (`accepted: false`, `reason: "stale_version"`, `current_version`).
     - Higher `version > current_version` → atomic replacement returning HTTP `200`.
     - Invalid `scope` → HTTP `400` (`reason: "invalid_scope"`).
   - `challenge-testing-brief.md` §7 starter code treated `>=` as stale with HTTP `200`, and `examples/api-call-examples.md` Ex 1.5 showed `409` on re-posting `v1`.
   - **Resolution**: Follow the §2.1 contract (and Stage 1 checklist): exact same version is a `200` idempotent no-op; strictly older version returns `409` with `current_version`; newer version replaces atomically.
2. **URLs in message bodies**
   - `challenge-brief.md` §5 allows URLs when helpful, while `examples/api-call-examples.md` Ex F.4 imposes a `-3` penalty per URL.
   - **Resolution**: Never include URLs in `body` so messages stay Meta-template compliant and penalty-free.
3. **Category `vocab_taboo` vs `taboos`**
   - Dataset JSONs and `judge_simulator.py` use `voice.vocab_taboo`; doc snippets mention `taboos`.
   - **Resolution**: Support reading both `vocab_taboo` and `taboos`.
4. **`judge_simulator.py` quirks**
   - `DatasetLoader` loads `dataset/categories/*.json` and `*_seed.json` (5 categories, 10 merchants, 15 customers, 25 triggers).
   - `judge_simulator.py` checks `LLM_API_KEY` at startup in `main()` before running any scenario (even `warmup`).
   - `_auto_reply` sends distinct `conversation_id`s (`conv_auto_1`..`conv_auto_4`) across turns, so Stage 5 auto-reply detection will track repeated canned messages per `merchant_id` in addition to per `conversation_id`.
5. **`submission.jsonl` format**
   - 30 JSONL lines matching `dataset/generate_dataset.py` `test_pairs.json` (`test_id` `T01`..`T30`) with keys `test_id`, `body`, `cta`, `send_as`, `suppression_key`, `rationale` per `challenge-brief.md` §7.2.

---

## Master Checklist

### Stage 1 — Server and context store
- [x] `vera/app.py` serves `GET /v1/healthz` and `GET /v1/metadata`
- [x] `POST /v1/context` stores category, merchant, customer, and trigger
- [x] Same `(scope, context_id, version)` posted again is a no-op
- [x] An older version returns 409 with `current_version`
- [x] A higher version replaces the stored payload
- [x] Health reports how many contexts of each type are loaded
- [x] `judge_simulator.py` warmup passes against `http://localhost:8080` (verified via `tests/test_stage1.py::test_simulator_warmup_against_live_server` calling `JudgeSimulator._warmup()` against live `uvicorn --host :: --port 8080`; 6/6 tests passed in 3.07s)

### Stage 2 — When to message
- [x] Skip expired triggers
- [x] Skip a trigger whose merchant or category is missing
- [x] Skip a `suppression_key` already sent
- [x] Skip if that merchant already has an open conversation
- [x] Customer-scope triggers require a stored customer and a matching consent scope
- [x] Customer messages use `send_as: merchant_on_behalf`; merchant messages use `vera`
- [x] A digest or research trigger is skipped if `top_item_id` is not in the category digest
- [x] At most one proactive message per merchant per tick
- [x] Eligible triggers are ranked: deadline and renewal, consented recall or refill, performance drop, unverified profile, then research and seasonal
- [x] `POST /v1/tick` can return `{"actions": []}`
- [x] Tick answers in under 30 seconds (verified across all 25 seed triggers in `tests/test_stage2.py`; 15/15 total tests passed in 5.26s)

### Stage 3 — Facts and fallback messages
- [x] Each send builds an allowlist of numbers, prices, dates, sources, and offer titles from the four contexts only (`vera/facts.py`)
- [x] Message shape is fixed: name, why now, one fact about this shop, one ask at the end (used as default 4-line layout, with bulleted step layout for `active_planning_intent`)
- [x] Dentist, salon, restaurant, gym, and pharmacy each use that category’s tone and taboo list
- [x] Hindi-English mix when the merchant or customer language says so
- [x] One deterministic fallback per trigger kind, filled only from the allowlist (`vera/composer.py`)
- [x] No invented competitor, paper, discount, or metric (verified across all 25 seed triggers + adversarial checks in `tests/test_stage3.py`; 20/20 total tests passed in 6.15s)

### Stage 4 — Model phrasing
- [x] The model receives the allowlist, voice, objective, and one CTA, not the raw dump (`vera/prompts.py`)
- [x] Temperature 0 (`vera/llm.py`)
- [x] Output is checked: every number is on the allowlist, no taboo words, one CTA, correct `send_as` (`vera/composer.py` + `vera/validate.py`)
- [x] A failed or slow model call falls back to the Stage 3 template (verified with mocked errors, timeouts, and invalid outputs in `tests/test_stage4.py`; 24/24 total tests passed in 5.43s)
- [x] API key comes from the environment, not from a file in the repo (`VERA_LLM_API_KEY` / provider env vars in `vera/llm.py`)

### Stage 5 — Replies
- [x] Same canned auto-reply twice: one short check, then end
- [x] “Stop” or abuse: end and suppress that merchant
- [x] “Let’s do it” / “ha kar do” / “go ahead”: next concrete step, no new qualifying question
- [x] Bare “ok”: repeat the exact action and ask to confirm; do not claim it is done
- [x] “Not now”: polite end
- [x] Off-topic (for example GST): one boundary line, then the original ask
- [x] Three unanswered outbound turns, then stop
- [x] Simulator scenarios `auto_reply_hell`, `intent_transition`, and `hostile` pass (live replay: 9/9 Stage 5 tests passed; simulator returned pass for all three replay scenarios)

### Stage 6 — Submission pack
- [x] `python dataset/generate_dataset.py` writes the expanded set and 30 test pairs (verified: 5 categories, 50 merchants, 200 customers, 100 triggers, 30 pairs)
- [x] `submission.jsonl` has 30 lines, one per test pair, with `body`, `cta`, `send_as`, `suppression_key`, `rationale` (verified in `tests/test_stage6.py`; T01–T30)
- [x] `README.md` is one page: approach, tradeoffs, what extra context would have helped
- [x] `requirements.txt` lists only what the server imports
- [x] No placeholder functions left in the send or reply path (`bot.py` exports the public compose function; deterministic fallbacks are implemented)

### Stage 7 — Evidence before you submit
- [x] Warmup, tick, auto-reply, intent, and hostile runs are recorded with pass or fail (`STAGE7_EVIDENCE.md`; all available local/live runs passed)
- [x] At least one full scoring run is recorded with the five dimension scores (Gemini full evaluation: 9 messages; 33/50 average, recorded in `STAGE7_EVIDENCE.md`)
- [x] A second context version (new digest or new performance numbers) changes the next message (verified in `tests/test_stage7.py`)
- [x] A duplicate tick does not send the same `suppression_key` again (verified in `tests/test_stage7.py`)
- [x] Team name, contact email, and model name are set in `/v1/metadata` (`TeamA`, `hrydya.ug23@nsut.ac.in`, `gemini-2.5-flash`)
- [ ] Public URL responds on `/v1/healthz` from outside your machine (blocked: public URL supplied as `local-only`; deployment not available)
