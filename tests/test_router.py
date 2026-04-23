"""Router tests — run without API keys via MockProvider."""
from __future__ import annotations

import asyncio

from src.engine.cache import HashEmbedder, SemanticCache
from src.engine.providers import MockProvider
from src.engine.router import MultiModelRouter, RouterConfig
from src.engine.types import Request


def _build(**overrides):
    providers = {
        "simple": MockProvider(name="simple", fake_latency_ms=1),
        "complex": MockProvider(name="complex", fake_latency_ms=1),
        "fallback": MockProvider(name="fallback", fake_latency_ms=1),
    }
    providers.update(overrides)
    return MultiModelRouter(
        providers=providers,
        cache=SemanticCache(embedder=HashEmbedder()),
        config=RouterConfig(),
    )


def test_simple_request_routes_to_simple_provider():
    router = _build()
    resp = asyncio.run(router.route(Request(text="hi")))
    assert resp.model_used == "simple"


def test_complex_request_routes_to_complex_provider():
    router = _build()
    req = Request(text="Máy giặt không hoạt động, báo lỗi E5, kêu to, bốc khói.")
    resp = asyncio.run(router.route(req))
    assert resp.model_used == "complex"


def test_fallback_kicks_in_on_primary_failure():
    failing = MockProvider(name="failing", fake_latency_ms=1, fail_rate=1.0)
    router = _build(simple=failing, complex=failing)
    resp = asyncio.run(router.route(Request(text="hello world")))
    assert resp.model_used == "fallback"
    assert resp.fallback_reason is not None


def test_cache_is_populated_after_route():
    router = _build()
    req = Request(text="Điều hòa hỏng")
    asyncio.run(router.route(req))
    resp2 = asyncio.run(router.route(req))
    assert resp2.cache_hit is True
