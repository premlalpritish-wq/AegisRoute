# AegisRoute

Bare-minimum **LiteLLM** proxy starter with:
- **OpenAI format translation** via `litellm.acompletion` for Google Gemini, Groq, Cloudflare Workers AI, and OpenAI-compatible upstreams
- **Multi-provider routing & fallback** (`default`, `<provider>/<model>`, or bare model names)
- **Basic retries** with exponential backoff on transient errors (`408`, `429`, `5xx`, timeouts)

## Run locally

```powershell
uv sync
uv run uvicorn aegisroute.app:app --host 127.0.0.1 --port 8000 --reload
```

## Endpoints

- `GET /health` — engine (`litellm`) and active provider list
- `GET /v1/models` — configured `<provider>/<model>` entries
- `POST /v1/chat/completions` — OpenAI-compatible chat completions

Example request:

```powershell
curl -X POST http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"google/gemini-2.5-flash","messages":[{"role":"user","content":"Hello!"}]}'
```

## Test

```powershell
uv run pytest
```
