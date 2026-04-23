"""
LLM providers.

All providers implement the same minimal Protocol. The router does not know
the difference between OpenAI, Anthropic, or a local mock — it just calls
`complete()`. That single abstraction is what lets us swap models,
benchmark, and fall back across providers.

For non-technical readers: a "provider" is one company's AI model (OpenAI,
Anthropic, a fine-tuned open-source model). This file is the shared plug
socket; each concrete provider is one plug.
"""
from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import dataclass
from typing import Protocol

from src.types import Response


class ProviderError(Exception):
    """Any recoverable provider-side failure worth triggering a fallback for."""


class RateLimitError(ProviderError):
    """The provider told us to back off."""


class LLMProvider(Protocol):
    """Keep this interface minimal. One method."""

    name: str

    async def complete(self, prompt: str, timeout_ms: int = 3000) -> Response: ...


@dataclass
class MockProvider:
    """
    A zero-API-key provider for demos and tests.

    Deterministic text out, configurable fake latency, optional simulated
    failures. Lets the demo run out of the box and the tests run in CI
    with no secrets.
    """

    name: str = "mock"
    fake_latency_ms: int = 50
    fail_rate: float = 0.0
    cost_per_call_usd: float = 0.0

    async def complete(self, prompt: str, timeout_ms: int = 3000) -> Response:
        if self.fail_rate > 0 and random.random() < self.fail_rate:
            raise ProviderError(f"{self.name} simulated failure")
        await asyncio.sleep(self.fake_latency_ms / 1000.0)
        return Response(
            text=f"[{self.name}] parsed: {prompt[:80]}",
            model_used=self.name,
            latency_ms=self.fake_latency_ms,
            cost_usd=self.cost_per_call_usd,
        )


@dataclass
class OpenAIProvider:
    """Wraps the OpenAI SDK. Reads API key from env."""

    model: str = "gpt-4o-mini"
    name: str = "openai"

    async def complete(self, prompt: str, timeout_ms: int = 3000) -> Response:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        t0 = time.time()
        try:
            result = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                timeout=timeout_ms / 1000.0,
            )
        except Exception as e:
            raise ProviderError(f"OpenAI error: {e}") from e
        latency_ms = int((time.time() - t0) * 1000)
        text = (result.choices[0].message.content or "").strip()
        cost = _estimate_openai_cost(self.model, prompt, text)
        return Response(
            text=text,
            model_used=f"openai:{self.model}",
            latency_ms=latency_ms,
            cost_usd=cost,
        )


@dataclass
class AnthropicProvider:
    """Wraps the Anthropic SDK."""

    model: str = "claude-haiku-4-5-20251001"
    name: str = "anthropic"

    async def complete(self, prompt: str, timeout_ms: int = 3000) -> Response:
        from anthropic import AsyncAnthropic

        client = AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        t0 = time.time()
        try:
            result = await client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
                timeout=timeout_ms / 1000.0,
            )
        except Exception as e:
            raise ProviderError(f"Anthropic error: {e}") from e
        latency_ms = int((time.time() - t0) * 1000)
        text = result.content[0].text if result.content else ""
        cost = _estimate_anthropic_cost(self.model, prompt, text)
        return Response(
            text=text,
            model_used=f"anthropic:{self.model}",
            latency_ms=latency_ms,
            cost_usd=cost,
        )


@dataclass
class GoogleAIProvider:
    """Wraps Google AI Studio (Gemini). Reads API key from GOOGLE_API_KEY."""

    model: str = "gemini-2.0-flash"
    name: str = "google"

    async def complete(self, prompt: str, timeout_ms: int = 3000) -> Response:
        from google import genai

        client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
        t0 = time.time()
        try:
            result = await client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except Exception as e:
            raise ProviderError(f"Google AI error: {e}") from e
        latency_ms = int((time.time() - t0) * 1000)
        text = (result.text or "").strip()
        cost = _estimate_google_cost(self.model, prompt, text)
        return Response(
            text=text,
            model_used=f"google:{self.model}",
            latency_ms=latency_ms,
            cost_usd=cost,
        )


_OPENAI_PRICES = {"gpt-4o-mini": (0.15, 0.60), "gpt-4o": (2.50, 10.00)}
_ANTHROPIC_PRICES = {
    "claude-haiku-4-5-20251001": (0.80, 4.00),
    "claude-sonnet-4-6": (3.00, 15.00),
}
_GOOGLE_PRICES = {
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}


def _estimate_openai_cost(model: str, prompt: str, completion: str) -> float:
    in_price, out_price = _OPENAI_PRICES.get(model, (1.0, 4.0))
    return (len(prompt) / 4 * in_price + len(completion) / 4 * out_price) / 1_000_000


def _estimate_anthropic_cost(model: str, prompt: str, completion: str) -> float:
    in_price, out_price = _ANTHROPIC_PRICES.get(model, (1.0, 4.0))
    return (len(prompt) / 4 * in_price + len(completion) / 4 * out_price) / 1_000_000


def _estimate_google_cost(model: str, prompt: str, completion: str) -> float:
    in_price, out_price = _GOOGLE_PRICES.get(model, (0.10, 0.40))
    return (len(prompt) / 4 * in_price + len(completion) / 4 * out_price) / 1_000_000
