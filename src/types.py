"""
Shared data contracts.

Every module imports types from here. If you need a new field anywhere, add it
here first. That keeps cross-module boundaries explicit and easy to evolve.

For non-technical readers: these are the "shapes" of data that flow through
the system — the request from the customer, the response we produce, and the
outcome we learn from.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ServiceType(str, Enum):
    """What kind of service the customer is booking."""

    APPLIANCE_REPAIR = "appliance_repair"   # washing machine, AC, fridge, stove
    PLUMBING = "plumbing"
    ELECTRICAL = "electrical"
    CLEANING = "cleaning"
    GENERAL = "general"
    UNKNOWN = "unknown"


class Urgency(str, Enum):
    """How soon the customer needs the service."""

    SCHEDULED = "scheduled"    # any time this week
    TODAY = "today"            # some time today
    IMMEDIATE = "immediate"    # within 2 hours


class Request(BaseModel):
    """
    An incoming booking request from a customer.

    `text` is the free-form description the customer typed; everything else is
    optional metadata. The router works on `text` alone in the minimum case.
    """

    text: str = Field(..., description="Free-text booking description from the customer.")
    customer_id: Optional[str] = Field(None, description="Known customer (for personalised routing).")
    language: str = Field("vi", description="BCP-47 tag; Vietnamese by default for our market.")
    location_lat: Optional[float] = None
    location_lng: Optional[float] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Complexity(BaseModel):
    """How complex a request appears to be. 0 = trivial, 1 = hardest."""

    score: float = Field(..., ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)


class Intent(BaseModel):
    """
    Structured parse of a free-text request.

    Once a request has been understood, this is what we have: what the customer
    wants, how urgent it is, and what brand/skill hints were extracted.
    """

    service_type: ServiceType = ServiceType.UNKNOWN
    urgency: Urgency = Urgency.SCHEDULED
    brand_hints: list[str] = Field(default_factory=list)
    skill_requirements: list[str] = Field(default_factory=list)
    summary: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class Response(BaseModel):
    """
    The router's answer for a single request.

    Fields capture everything we need to log: which model answered, how long it
    took, whether we hit cache, whether we fell back. Every field is a training
    signal or a cost signal.
    """

    text: str
    model_used: str
    latency_ms: int
    cost_usd: float = 0.0
    cache_hit: bool = False
    fallback_reason: Optional[str] = None


class Candidate(BaseModel):
    """A single technician considered for a booking, with an outcome-prediction score."""

    tech_id: str
    score: float = Field(..., ge=0.0, le=1.0)
    rationale: str = ""


class Outcome(BaseModel):
    """
    What actually happened after a booking was dispatched.

    Ground truth for the learning loop: rating from the customer, completion
    status from the tech, whether the customer came back. Every field here is
    a training signal for DPO.
    """

    booking_id: str
    tech_id: str
    customer_rating: Optional[float] = Field(None, ge=0.0, le=5.0)
    completed_successfully: Optional[bool] = None
    customer_rebooked_within_6mo: Optional[bool] = None
    tech_rating_of_customer: Optional[float] = Field(None, ge=0.0, le=5.0)


class PreferencePair(BaseModel):
    """
    A training pair for DPO.

    'chosen' is the response/decision the system should prefer; 'rejected' is
    the one it should prefer less. In production, pairs come from contrasting
    outcomes (5-star job vs 2-star job for similar requests).
    """

    prompt: str
    chosen: str
    rejected: str
