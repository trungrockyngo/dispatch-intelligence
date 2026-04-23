"""
Multi-model LLM router: the gist of this entire project.

Input:  a Request (free-text + optional metadata).
Output: a Response, with the model used, latency, and cost logged.

Why this file exists: different request complexities deserve different
models. Simple requests waste money on big models; complex requests fail
on small ones. The router picks the right model, caches semantically,
falls back on failure.

For non-technical readers: imagine a receptionist who looks at each
incoming question and decides — is this a "what are your hours?" question
(send to a junior) or a "diagnose my broken machine" question (send to
a senior)? That is the router. It also remembers answers it has given
before (the cache) and calls a colleague if the first person does not
respond (the fallback).

Read this file top-to-bottom to understand the whole project.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from src.cache import SemanticCache
from src.providers import LLMProvider, ProviderError, RateLimitError
from src.types import Complexity, Request, Response


@dataclass
class RouterConfig:
    """Tunable thresholds. All routing behaviour is controlled from here."""

    complexity_threshold_simple: float = 0.3
    complexity_threshold_complex: float = 0.7
    cache_similarity_threshold: float = 0.95
    timeout_ms_default: int = 3000


_COMPLEX_KEYWORDS_VI = {
    "không hoạt", "hỏng", "cháy", "chập", "rò rỉ", "gỉ",
    "báo lỗi", "không lên", "kêu to", "xì khói", "chảy nước", "không vắt",
    "không mát", "không làm lạnh", "bốc khói", "mất điện",
}
_COMPLEX_KEYWORDS_EN = {
    "not working", "broken", "burning", "leaking", "error code",
    "won't start", "won't drain", "smoke", "sparks", "flashing",
    "not cooling", "unusual sound",
}


@dataclass
class MultiModelRouter:
    """
    The core routing logic.

    Providers are a dict keyed by *role*, not by name:
      - "simple"   → cheap/fast model for trivial requests
      - "complex"  → expensive/capable model for hard requests
      - "fallback" → reliability backup if primary fails
    """

    providers: dict[str, LLMProvider]
    cache: SemanticCache
    config: RouterConfig = field(default_factory=RouterConfig)

    async def route(self, request: Request) -> Response:
        # 1. Semantic cache lookup — free answers have zero cost.
        cached = await self.cache.lookup(
            request.text, threshold=self.config.cache_similarity_threshold
        )
        if cached is not None:
            return cached

        # 2. Classify complexity (heuristic for MVP; classifier in prod).
        complexity = self._classify_complexity(request)

        # 3. Select primary provider by role.
        primary_key = self._select_provider_key(complexity)
        primary = self.providers[primary_key]

        # 4. Execute with fallback on any recoverable failure.
        prompt = self._build_prompt(request)
        try:
            response = await primary.complete(
                prompt=prompt, timeout_ms=self.config.timeout_ms_default
            )
        except (asyncio.TimeoutError, TimeoutError, RateLimitError, ProviderError) as e:
            response = await self.providers["fallback"].complete(
                prompt=prompt, timeout_ms=self.config.timeout_ms_default
            )
            response.fallback_reason = str(e)

        # 5. Cache for future lookups.
        await self.cache.store(request.text, response)
        return response

    def _classify_complexity(self, request: Request) -> Complexity:
        text = request.text.lower()
        length_score = min(len(text) / 200.0, 1.0)
        vi_hits = sum(1 for k in _COMPLEX_KEYWORDS_VI if k in text)
        en_hits = sum(1 for k in _COMPLEX_KEYWORDS_EN if k in text)
        keyword_score = min((vi_hits + en_hits) * 0.3, 1.0)
        score = 0.65 * keyword_score + 0.35 * length_score
        reasons: list[str] = [f"length={len(text)}"]
        if vi_hits:
            reasons.append(f"vi_keywords={vi_hits}")
        if en_hits:
            reasons.append(f"en_keywords={en_hits}")
        return Complexity(score=score, reasons=reasons)

    def _select_provider_key(self, complexity: Complexity) -> str:
        if complexity.score < self.config.complexity_threshold_simple:
            return "simple"
        if complexity.score > self.config.complexity_threshold_complex:
            return "complex"
        return "complex"

    def _build_prompt(self, request: Request) -> str:
        return (
            "You are a home-services intent parser for Vietnam. "
            "Return JSON with fields: service_type, urgency, brand_hints, "
            "skill_requirements, summary.\n\n"
            f"Customer says: {request.text}"
        )
