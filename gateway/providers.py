"""Provider adapters. Every provider returns text and token counts, and raises ProviderError on failure."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import httpx


class ProviderError(RuntimeError):
    def __init__(self, message: str, transient: bool) -> None:
        super().__init__(message)
        self.transient = transient


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    name: str

    def complete(self, prompt: str, model: str, max_tokens: int) -> Completion: ...


class EchoProvider:
    """Deterministic provider for tests and offline use."""

    name = "echo"

    def complete(self, prompt: str, model: str, max_tokens: int) -> Completion:
        text = f"echo: {prompt}"[: max_tokens * 4]
        return Completion(text, _tokens(prompt), _tokens(text))


class FlakyProvider:
    """Wraps another provider and fails the first `failures` calls. Used to drill failover."""

    def __init__(self, inner: Provider, failures: int) -> None:
        self.inner = inner
        self.remaining = failures
        self.name = f"flaky-{inner.name}"

    def complete(self, prompt: str, model: str, max_tokens: int) -> Completion:
        if self.remaining > 0:
            self.remaining -= 1
            raise ProviderError("simulated outage", transient=True)
        return self.inner.complete(prompt, model, max_tokens)


class AnthropicProvider:
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, transport: httpx.BaseTransport | None = None) -> None:
        self.name = "anthropic"
        self._client = httpx.Client(timeout=20.0, transport=transport)
        self._headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}

    def complete(self, prompt: str, model: str, max_tokens: int) -> Completion:
        try:
            r = self._client.post(self.URL, headers=self._headers, json={
                "model": model, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}]})
        except httpx.TransportError as e:
            raise ProviderError(str(e), transient=True) from e
        if r.status_code == 429 or r.status_code >= 500:
            raise ProviderError(f"HTTP {r.status_code}", transient=True)
        if r.status_code >= 400:
            raise ProviderError(f"HTTP {r.status_code}", transient=False)
        body = r.json()
        text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
        usage = body.get("usage", {})
        return Completion(text, usage.get("input_tokens", 0), usage.get("output_tokens", 0))


def _tokens(s: str) -> int:
    return max(1, len(s) // 4)
