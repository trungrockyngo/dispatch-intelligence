"""Semantic cache tests."""
from __future__ import annotations

import asyncio

import numpy as np

from src.engine.cache import SemanticCache
from src.engine.types import Response


class FixedEmbedder:
    """Maps predefined texts to predefined unit vectors."""

    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, text):
        return self.mapping[text]


def _v(*x):
    v = np.array(x, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_miss_returns_none():
    cache = SemanticCache(embedder=FixedEmbedder({"q": _v(1, 0, 0)}))
    assert asyncio.run(cache.lookup("q")) is None


def test_exact_match_hits_and_sets_cache_hit_flag():
    vec = _v(1, 0, 0)
    cache = SemanticCache(embedder=FixedEmbedder({"q": vec}))
    asyncio.run(cache.store("q", Response(text="cached", model_used="m", latency_ms=1)))
    out = asyncio.run(cache.lookup("q"))
    assert out is not None
    assert out.cache_hit is True
    assert out.text == "cached"


def test_similarity_threshold_excludes_far_vectors():
    emb = FixedEmbedder({
        "near": _v(1, 0, 0),
        "far":  _v(0, 1, 0),
    })
    cache = SemanticCache(embedder=emb)
    asyncio.run(cache.store("near", Response(text="a", model_used="m", latency_ms=1)))
    assert asyncio.run(cache.lookup("far", threshold=0.95)) is None


def test_hit_rate_tracks_events():
    cache = SemanticCache(embedder=FixedEmbedder({"q": _v(1, 0, 0)}))
    asyncio.run(cache.lookup("q"))
    asyncio.run(cache.store("q", Response(text="x", model_used="m", latency_ms=1)))
    asyncio.run(cache.lookup("q"))
    assert cache.hit_rate == 0.5
