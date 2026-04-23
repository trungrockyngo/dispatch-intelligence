"""
Semantic cache.

Look up prior responses by meaning, not exact text match. If a new request
is semantically >= 95% similar to one we have answered before, return the
old answer for zero model cost.

For non-technical readers: a "semantic cache" is memory that recognises
'my washing machine will not spin' and 'máy giặt không vắt' as the same
question. It saves money because we do not call the expensive AI model
twice for the same underlying problem. At 40% hit rate that is 40% cost
reduction, permanently.

Production swaps the in-memory store for Qdrant; the interface does not change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np

from src.engine.types import Response


class EmbedderProto(Protocol):
    def encode(self, text: str) -> np.ndarray: ...


class Embedder:
    """
    Produces a unit-norm vector representing the meaning of a piece of text.

    Lazy-loads sentence-transformers on first use so imports are cheap and
    the module works offline after the model is cached.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ):
        self.model_name = model_name
        self._model = None

    def encode(self, text: str) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        vec = self._model.encode(text, convert_to_numpy=True).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-9)


@dataclass
class _Entry:
    vector: np.ndarray
    response: Response


@dataclass
class SemanticCache:
    """
    In-memory semantic cache.

    Stores (vector, response) tuples. Lookup scans all entries for cosine
    similarity. Fine up to ~10k entries; beyond that, swap the store for
    Qdrant. The interface (`lookup`, `store`) does not change.
    """

    embedder: EmbedderProto = field(default_factory=Embedder)
    _entries: list[_Entry] = field(default_factory=list)
    hits: int = 0
    misses: int = 0

    async def lookup(self, text: str, threshold: float = 0.95) -> Optional[Response]:
        if not self._entries:
            self.misses += 1
            return None
        query = self.embedder.encode(text)
        sims = np.array([float(np.dot(query, e.vector)) for e in self._entries])
        best_idx = int(sims.argmax())
        if sims[best_idx] >= threshold:
            self.hits += 1
            return self._entries[best_idx].response.model_copy(update={"cache_hit": True})
        self.misses += 1
        return None

    async def store(self, text: str, response: Response) -> None:
        vec = self.embedder.encode(text)
        self._entries.append(_Entry(vector=vec, response=response))

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class HashEmbedder:
    """
    Hash-based pseudo-embedder for tests and offline demos. Deterministic
    per-text vectors; no model download required.
    """

    def encode(self, text: str) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        vec = rng.standard_normal(64).astype(np.float32)
        return vec / (np.linalg.norm(vec) + 1e-9)
