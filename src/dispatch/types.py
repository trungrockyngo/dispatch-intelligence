"""
Dispatch-domain data contracts.

These types are specific to home-services dispatch: service categories,
urgency enums, and the domain entities of the booking flow. They ride on
top of the engine's generic Request/Response/PreferencePair types.

A different product built on the same engine has a parallel types module
with its own domain enums — e.g., freight audit would have Carrier,
Invoice, Dispute instead of ServiceType, Candidate, Outcome.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ServiceType(str, Enum):
    """What kind of service the customer is booking."""

    APPLIANCE_REPAIR = "appliance_repair"
    PLUMBING = "plumbing"
    ELECTRICAL = "electrical"
    CLEANING = "cleaning"
    GENERAL = "general"
    UNKNOWN = "unknown"


class Urgency(str, Enum):
    """How soon the customer needs the service."""

    SCHEDULED = "scheduled"
    TODAY = "today"
    IMMEDIATE = "immediate"


class Intent(BaseModel):
    """
    Structured parse of a free-text request (dispatch domain).

    Once a request has been understood, this is what we have: what the
    customer wants, how urgent it is, and what brand/skill hints were
    extracted. Downstream candidate selection uses these fields.
    """

    service_type: ServiceType = ServiceType.UNKNOWN
    urgency: Urgency = Urgency.SCHEDULED
    brand_hints: list[str] = Field(default_factory=list)
    skill_requirements: list[str] = Field(default_factory=list)
    summary: str = ""
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class Candidate(BaseModel):
    """A technician considered for a booking, with an outcome-prediction score."""

    tech_id: str
    score: float = Field(..., ge=0.0, le=1.0)
    rationale: str = ""


class Outcome(BaseModel):
    """
    What actually happened after a booking was dispatched.

    Ground truth for the learning loop: rating from the customer,
    completion status from the tech, whether the customer came back.
    Every field here is a training signal for DPO.
    """

    booking_id: str
    tech_id: str
    customer_rating: Optional[float] = Field(None, ge=0.0, le=5.0)
    completed_successfully: Optional[bool] = None
    customer_rebooked_within_6mo: Optional[bool] = None
    tech_rating_of_customer: Optional[float] = Field(None, ge=0.0, le=5.0)
