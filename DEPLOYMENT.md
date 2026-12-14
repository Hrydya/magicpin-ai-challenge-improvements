# Deployment

## 1. Rotate the exposed key

The Gemini key shared in chat or shell history must be revoked and replaced. Create a new key in Google AI Studio, then set it as `VERA_LLM_API_KEY` in the deployment provider's secret environment settings.

## 2. Configure environment variables

Required:

- `VERA_LLM_PROVIDER=gemini`
- `VERA_LLM_API_KEY=<new secret>`
- `VERA_LLM_MODEL=gemini-2.5-flash`
- `VERA_MODEL=gemini-2.5-flash`
- `VERA_TEAM_NAME=TeamA`
- `VERA_TEAM_MEMBERS=TeamA`
- `VERA_CONTACT_EMAIL=hrydya.ug23@nsut.ac.in`

Do not put the secret in `render.yaml`, `Dockerfile`, source code, or repository variables.

## 3. Deploy

### Docker-compatible host

Build and run:

```text
docker build -t vera-bot .
docker run --rm -p 8080:8080 -e VERA_LLM_PROVIDER=gemini -e VERA_LLM_API_KEY=<new-secret> -e VERA_LLM_MODEL=gemini-2.5-flash -e VERA_MODEL=gemini-2.5-flash vera-bot
```

### Render

Use the repository with `render.yaml`, enable Docker runtime, add the secret value for `VERA_LLM_API_KEY`, and set the health check to `/v1/healthz`.

### Railway / generic PaaS

Deploy the Dockerfile or use the `Procfile`. Set `PORT` automatically by the platform and add the environment variables above.

## 4. Verify

Check:

- `GET /v1/healthz` returns `200`.
- `GET /v1/metadata` reports TeamA and `gemini-2.5-flash`.
- `POST /v1/teardown` clears test state.
- The public URL is HTTPS and reachable outside the machine.
