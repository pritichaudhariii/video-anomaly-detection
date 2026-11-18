"""Minimal OpenAI-compatible chat client (OpenAI, Azure OpenAI, Ollama, vLLM...)."""
from __future__ import annotations

import os
from dataclasses import dataclass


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
        import requests

        r = requests.post(f"{self.base_url}/chat/completions", headers={"Authorization": f"Bearer {self.api_key}"}, timeout=60,
                          json={"model": self.model, "temperature": 0, "max_tokens": max_tokens,
                                "response_format": {"type": "json_object"},
                                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        body = r.json()
        u = body.get("usage", {})
        return LLMResult(body["choices"][0]["message"]["content"], u.get("prompt_tokens", 0), u.get("completion_tokens", 0))


def llm_from_env() -> ChatLLM | None:
    return ChatLLM() if os.environ.get("LLM_API_KEY") or os.environ.get("LLM_BASE_URL") else None
