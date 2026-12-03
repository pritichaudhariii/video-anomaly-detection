"""Minimal OpenAI-compatible chat client (OpenAI, Azure OpenAI, Ollama, vLLM...)."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import requests


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int


class ChatLLM:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")

    def complete(self, system: str, user: str, max_tokens: int = 700) -> LLMResult:
        payload = {"model": self.model, "temperature": 0, "max_tokens": max_tokens,
                   "response_format": {"type": "json_object"},
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        r = self._post_with_retry(payload)
        body = r.json()
        u = body.get("usage", {})
        return LLMResult(body["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0))


RETRYABLE = {408, 409, 429, 500, 502, 503, 504}


def _retry_delay(response, attempt: int) -> float:
    """Honour Retry-After when the provider sends one; otherwise back off exponentially."""
    header = response.headers.get("Retry-After") if response is not None else None
    try:
        if header:
            return max(0.0, float(header))
    except ValueError:
        pass
    return min(30.0, 2.0 * (2**attempt))


def _post_with_retry(self: ChatLLM, payload: dict, attempts: int = 4):
    """Rate limits and transient 5xx are retried; anything else raises at once."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            r = requests.post(f"{self.base_url}/chat/completions", headers={"Authorization": f"Bearer {self.api_key}"},
                              timeout=60, json=payload)
        except requests.ConnectionError as err:
            last_error = err
            time.sleep(_retry_delay(None, attempt))
            continue
        if r.status_code in RETRYABLE and attempt < attempts - 1:
            time.sleep(_retry_delay(r, attempt))
            continue
        r.raise_for_status()
        return r
    raise last_error or RuntimeError("LLM request failed after retries")


ChatLLM._post_with_retry = _post_with_retry


def llm_from_env() -> ChatLLM | None:
    return ChatLLM() if os.environ.get("LLM_API_KEY") or os.environ.get("LLM_BASE_URL") else None
