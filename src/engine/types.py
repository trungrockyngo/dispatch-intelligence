"""
Engine-level data contracts.

Domain-agnostic types shared by every product built on this engine. A
second product (e.g., Horseef freight audit) imports these verbatim and
adds its own domain types alongside — see src/dispatch/types.py for the
Mechanic example.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field


class Request(BaseModel):
    """
    An incoming request. Generic across products: a freight-audit request
    and a home-services booking both fit this shape. Domain-specific
    parsing produces a domain Intent downstream.
    """

    text: str = Field(..., description="Free-text description from the caller.")
    customer_id: Optional[str] = Field(None, description="Known caller (for personalised routing).")
    language: str = Field("vi", description="BCP-47 tag; Vietnamese by default for our market.")
    location_lat: Optional[float] = None
    location_lng: Optional[float] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Complexity(BaseModel):
    """How complex the router thinks a request is. 0 = trivial, 1 = hardest."""

    score: float = Field(..., ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)


class Response(BaseModel):
    """
    The engine's answer for a single request. Every field is either a cost
    signal or a training signal. Nothing else belongs here.
    """

    text: str
    model_used: str
    latency_ms: int
    cost_usd: float = 0.0
    cache_hit: bool = False
    fallback_reason: Optional[str] = None


class PreferencePair(BaseModel):
    """
    A training pair for DPO. 'chosen' should be preferred over 'rejected'.
    In production, pairs come from contrasting outcomes on similar requests.
    """

    prompt: str
    chosen: str
    rejected: str
