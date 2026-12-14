"""Pydantic request and response models for the API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class OrderRequest(BaseModel):
    """Raw order fields known when the estimate / risk score is requested."""

    restaurant_id: int = Field(..., ge=1, examples=[17])
    order_ts: str = Field(..., pattern=r"^2\d{3}-\d{2}-\d{2} \d{2}:\d{2}$", examples=["2026-03-14 20:15"])
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1, le=100)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0, le=50)
    rider_load: int = Field(..., ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class EtaResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


class AskResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrails: dict
