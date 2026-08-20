from __future__ import annotations

import os
import time
from typing import Any

import requests


class LLMClient:
    """OpenAI-compatible client for Ollama locally or Groq remotely.

    Availability is cached briefly because probing `/models` for every query adds
    latency and can amplify an outage. A failed generation invalidates the cache
    so the next request can recover when the provider returns.
    """

    def __init__(
        self,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        timeout: int | None = None,
    ):
        self.provider = (provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
        default_url = "https://api.groq.com/openai/v1" if self.provider == "groq" else "http://localhost:11434/v1"
        self.base_url = (base_url or os.getenv("LLM_API_URL", default_url)).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY") or ("ollama" if self.provider == "ollama" else "")
        default_model = "openai/gpt-oss-120b" if self.provider == "groq" else "qwen2.5:7b-instruct"
        self.model = model or os.getenv("LLM_MODEL", default_model)
        self.max_tokens = max_tokens if max_tokens is not None else int(os.getenv("LLM_MAX_TOKENS", "2048"))
        self.temperature = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.1"))
        self.timeout = timeout if timeout is not None else int(os.getenv("LLM_TIMEOUT_SECONDS", "90"))
        self.availability_ttl = max(0.0, float(os.getenv("LLM_AVAILABILITY_TTL_SECONDS", "30")))
        self._availability: tuple[float, bool] | None = None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def _invalidate_availability(self) -> None:
        self._availability = None

    def available(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and self._availability is not None:
            checked_at, cached = self._availability
            if now - checked_at < self.availability_ttl:
                return cached
        try:
            response = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=5)
            if not response.ok:
                result = False
            else:
                payload = response.json()
                models = payload.get("data", payload.get("models", []))
                result = any(
                    self.model == str(item.get("id", ""))
                    or self.model in str(item.get("id", ""))
                    or self.model in str(item.get("name", ""))
                    for item in models
                    if isinstance(item, dict)
                )
        except (requests.RequestException, ValueError, TypeError):
            result = False
        self._availability = (now, result)
        return result

    def generate(self, system_prompt: str, user_prompt: str) -> str | None:
        if not self.available():
            return None
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        try:
            response = requests.post(f"{self.base_url}/chat/completions", headers=self._headers(), json=payload, timeout=self.timeout)
            response.raise_for_status()
            content = response.json().get("choices", [{}])[0].get("message", {}).get("content")
            return content.strip() if isinstance(content, str) and content.strip() else None
        except (requests.RequestException, ValueError, TypeError, IndexError, KeyError):
            self._invalidate_availability()
            return None


LocalLLMClient = LLMClient
