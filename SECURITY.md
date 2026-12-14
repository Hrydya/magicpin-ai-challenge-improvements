# Security Notes

- Never commit API keys, `.env` files, credentials, certificates, or private deployment tokens.
- Set `VERA_LLM_API_KEY` only in the hosting provider's secret/environment settings.
- The key previously provided in chat or shell history must be revoked and replaced before public deployment.
- The challenge accepts synthetic payloads. Do not add real PII or logs containing merchant/customer context.
- `/v1/teardown` clears all in-memory context and conversation state.
- No external API except the configured LLM provider receives composition payloads.
- Rotate the key if repository, chat, terminal history, screenshots, or build logs may expose it.
