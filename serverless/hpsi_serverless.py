"""Minimal HPSI GPU-serverless adapter template (scale-to-zero).

No secrets in code/logs: keys come only from environment variables and are
never logged. Payloads are redacted before forwarding. Only open-weight
runtimes/models on the allowlist are accepted; known closed endpoints are
refused with a clear message. metrics.dense_bytes_materialized stays 0:
this adapter streams/forwards JSON, it never materializes dense weights.
"""
from __future__ import annotations
import json, os, re, time, urllib.request, urllib.error

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "redirect refused", headers, fp)

def _urlopen_no_redirect(req, timeout=None):
    return urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout)
from dataclasses import dataclass, field

OPEN_WEIGHT = ("ollama", "llama.cpp", "llamacpp", "vllm", "sglang",
               "deepseek", "qwen", "llama", "mistral")
CLOSED = ("api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com",
          "gpt-", "claude", "gemini")

_SECRET = re.compile(
    r"(?i)(bearer\s+)[A-Za-z0-9._\-]+|"
    r"\b(sk-[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{12,})\b|"
    r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----|"
    r"((?<![A-Za-z0-9_])(?:password|api[_-]?key|secret|token)\s*[:=]\s*)\S+",
    re.DOTALL)

def redact(text: str) -> str:
    def sub(m):
        if m.group(1): return m.group(1) + "[REDACTED]"
        if m.group(3): return m.group(3) + "[REDACTED]"
        return "[REDACTED]"
    return _SECRET.sub(sub, text)

def redact_payload(obj):
    if isinstance(obj, str): return redact(obj)
    if isinstance(obj, dict):
        return {k: ("[REDACTED]" if k.lower() in
                     ("authorization", "x-api-key", "api_key", "password")
                     else redact_payload(v)) for k, v in obj.items()}
    if isinstance(obj, list): return [redact_payload(v) for v in obj]
    return obj

@dataclass
class Config:
    endpoint: str = ""                 # OpenAI-compatible base URL of YOUR worker
    api_key: str = field(default="", repr=False)  # env only, never logged
    model: str = "qwen"
    idle_timeout_s: int = 60           # scale-to-zero after this idle window
    cold_start_timeout_s: float = 120.0
    max_retries: int = 5
    retry_backoff_s: float = 2.0

    @classmethod
    def from_env(cls, env=None):
        e = os.environ if env is None else env
        c = cls(
            endpoint=e.get("HPSI_SERVERLESS_ENDPOINT", ""),
            api_key=e.get("HPSI_SERVERLESS_API_KEY", ""),
            model=e.get("HPSI_MODEL", "qwen"),
            idle_timeout_s=int(e.get("HPSI_IDLE_TIMEOUT_S", "60")),
            cold_start_timeout_s=float(e.get("HPSI_COLD_START_TIMEOUT_S", "120")),
            max_retries=int(e.get("HPSI_MAX_RETRIES", "5")),
            retry_backoff_s=float(e.get("HPSI_RETRY_BACKOFF_S", "2")),
        )
        c.validate()
        return c

    def validate(self):
        blob = (self.endpoint + " " + self.model).lower()
        if any(x in blob for x in CLOSED):
            raise ValueError(
                "closed endpoint/model refused: HPSI serverless template is "
                "for open-weight runtimes/models only (Ollama, llama.cpp, "
                "vLLM, SGLang, DeepSeek, Qwen, Llama, Mistral)")
        if not any(x in blob for x in OPEN_WEIGHT) and self.endpoint:
            # Endpoint host may be neutral (runpod/modal); model must be open.
            if not any(x in self.model.lower() for x in OPEN_WEIGHT):
                raise ValueError(f"model not on open-weight allowlist: {self.model}")
        if self.idle_timeout_s < 0 or self.max_retries < 0:
            raise ValueError("timeouts/retries must be >= 0")
        return self

def _http_post(url, payload, api_key, timeout):
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": "Bearer " + api_key} if api_key else {})})
    with _urlopen_no_redirect(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def chat(cfg: Config, messages, transport=None, sleep=time.sleep):
    """Forward a redacted chat payload, retrying through cold start.

    transport(url, payload, api_key, timeout) is injectable for local mock
    tests: no external call happens when a mock is supplied.
    """
    cfg.validate()
    if not cfg.endpoint:
        raise ValueError("HPSI_SERVERLESS_ENDPOINT not set (plug your own worker)")
    payload = redact_payload({"model": cfg.model, "messages": messages})
    send = transport or _http_post
    last = None
    for attempt in range(cfg.max_retries + 1):
        try:
            out = send(cfg.endpoint, payload, cfg.api_key,
                       cfg.cold_start_timeout_s)
            return {"response": out, "attempts": attempt + 1,
                    "metrics": {"dense_bytes_materialized": 0}}
        except Exception as exc:  # cold start: 502/503/timeout while scaling up
            last = exc
            if attempt < cfg.max_retries:
                sleep(cfg.retry_backoff_s * (attempt + 1))
    raise RuntimeError(f"serverless worker unreachable after cold-start "
                       f"retries: {type(last).__name__}") from None
