# Stage 7 Evidence

## Available Results

- **LLM setup:** Gemini key validated successfully against `gemini-2.5-flash`; key is stored only in user environment variables, not in repository files.
- **Warmup:** Stage 1 live warmup passed against `http://localhost:8080`.
- **Tick:** Stage 2 suite passed; all 25 seed triggers completed in under 30 seconds, and ranking/dedup tests passed.
- **Auto-reply hell:** Live Gemini simulator replay passed after one short human check and second-turn end.
- **Intent transition:** Live Gemini simulator replay passed with a concrete action and no qualifying question.
- **Hostile handling:** Live Gemini simulator replay passed with `action=end` and merchant suppression.
- **Context version:** Automated Stage 7 test passed: merchant performance v1 produced 18 calls and v2 produced 12 calls in distinct messages.
- **Duplicate tick:** Automated Stage 7 test passed: no second action after the suppression key was sent.
- **Metadata:** `/v1/metadata` returns team `TeamA`, contact `hrydya.ug23@nsut.ac.in`, and model `gemini-2.5-flash`.
- **Full Gemini scoring:** 9 messages scored. Average dimensions: Specificity 8/10, Category Fit 6/10, Merchant Fit 7/10, Decision Quality 6/10, Engagement 6/10. Average: 33/50 (66%, GOOD).
- **Full suite:** `41 passed` at Stage 7 completion.

## Blocked Items

- **Public URL:** the supplied public URL value was `local-only`. No outside-machine HTTPS health check can be performed; this remains pending deployment.
