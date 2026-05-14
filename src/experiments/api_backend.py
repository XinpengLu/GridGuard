"""OpenAI-compatible API backend for GridGuard experiments."""

from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from gridguard.experiments.prompts import JSON_ONLY_SYSTEM_PROMPT


class OpenAICompatibleBackend:
    """Chat Completions backend for OpenAI-compatible API providers."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 128,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        self.model_name = model_name
        self.base_url = (
            base_url
            or os.getenv("GRIDGUARD_API_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.getenv("GRIDGUARD_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

        if not self.api_key:
            raise RuntimeError(
                "API backend requires an API key. Set OPENAI_API_KEY or GRIDGUARD_API_KEY."
            )

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def generate(self, prompts: list[str]) -> list[str]:
        return [self._generate_one(prompt) for prompt in prompts]

    def _generate_one(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": JSON_ONLY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_error = None
        for attempt in range(self.max_retries + 1):
            request = Request(self.endpoint, data=data, headers=headers, method="POST")
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8")
                return self._parse_response(body)
            except HTTPError as exc:
                last_error = exc
                if exc.code not in {429, 500, 502, 503, 504} or attempt >= self.max_retries:
                    detail = exc.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"API request failed with HTTP {exc.code}: {detail}") from exc
            except URLError as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise RuntimeError(f"API request failed: {exc}") from exc

            time.sleep(min(2.0**attempt, 30.0))

        raise RuntimeError(f"API request failed after retries: {last_error}")

    @staticmethod
    def _parse_response(body: str) -> str:
        payload = json.loads(body)
        choices = payload.get("choices") or []
        if not choices:
            raise RuntimeError(f"API response did not include choices: {body[:500]}")

        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict):
                    parts.append(str(part.get("text") or part.get("content") or ""))
                else:
                    parts.append(str(part))
            return "\n".join(parts)
        return str(content)

    def close(self):
        return None
