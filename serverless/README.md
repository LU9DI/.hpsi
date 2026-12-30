# HPSI GPU serverless template (scale-to-zero) — example only

Branch-only template. **Nothing here creates a paid resource, uses a card, or
calls an external service.** You plug in your own provider account/key when
(and only when) you decide to deploy.

## What it is
A minimal adapter (`hpsi_serverless.py`, stdlib only) that forwards a
**redacted** OpenAI-compatible chat payload to *your* serverless GPU worker
(RunPod Serverless, Modal, …) running an **open-weight** runtime/model
(Ollama, llama.cpp, vLLM, SGLang, DeepSeek, Qwen, Llama, Mistral). Known
closed endpoints/models are refused with a clear message.

Invariants: secrets only via environment variables, never logged; redaction
before forwarding; `metrics.dense_bytes_materialized == 0`.

## Plug in your own account
1. Deploy your worker on your provider (examples: `examples/modal_app.py`,
   `examples/runpod_handler.py`) serving `/v1/chat/completions`.
2. Set env vars (never commit them):
   - `HPSI_SERVERLESS_ENDPOINT` — your worker base URL
   - `HPSI_SERVERLESS_API_KEY` — your provider key
   - `HPSI_MODEL` — open-weight model name (default `qwen`)
   - `HPSI_IDLE_TIMEOUT_S` — scale-to-zero idle window (default `60`)
   - `HPSI_COLD_START_TIMEOUT_S`, `HPSI_MAX_RETRIES`, `HPSI_RETRY_BACKOFF_S`
3. `from hpsi_serverless import Config, chat; chat(Config.from_env(), messages)`

## Limitations (honest)
- **Cold start:** first request after idle waits for the worker to scale up
  (seconds to minutes); the adapter retries with backoff, it cannot remove it.
- **Cost:** you pay per active second on your provider; idle = scale-to-zero
  only if your provider config honors `idle_timeout`. Verify on your account.
- Template, not a hosted service; no SLA, no benchmark claim.

## Local tests (no GPU, no external calls, no charge)
`python3 -m unittest discover -s serverless/tests -v` — config/env parsing,
allowlist refusal, redaction, cold-start retry/exhaustion via mock transport.
