"""
models.py
---------
Pydantic schemas for all request and response bodies handled by the API.

Keeping these in a dedicated module (separate from routing and business
logic) satisfies the "Modular Design" requirement (NFR-5) and gives FastAPI
everything it needs to auto-generate accurate OpenAPI/Swagger docs.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Request schemas
# --------------------------------------------------------------------------- #

class AnalyzeRequest(BaseModel):
    """Request body for POST /analyze."""

    text: str = Field(
        ...,
        description="Text to analyze (10-5000 characters).",
        json_schema_extra={"example": "I absolutely love my new iPhone! Tim Cook and Apple really outdid themselves this time."},
    )
    include_summary: bool = Field(
        default=True, description="Whether to generate a summary for long text."
    )
    min_confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for entity extraction (0.0-1.0).",
    )

    # Note: length/blank validation is intentionally NOT done here via a
    # Pydantic validator. All of it goes through utils.validate_text() so
    # that every rejection reason (empty, too short, too long, bad
    # encoding) produces the exact error_code/message/details schema
    # defined in the spec (Section 5.2.2), rather than FastAPI's generic
    # 422 validation error shape.


class BatchAnalyzeRequest(BaseModel):
    """Request body for POST /analyze/batch (bonus feature)."""

    texts: List[str] = Field(
        ..., description="List of texts to analyze in a single request (max 20)."
    )
    include_summary: bool = Field(default=True)
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)


# --------------------------------------------------------------------------- #
# Response sub-objects
# --------------------------------------------------------------------------- #

class SentimentResult(BaseModel):
    label: str = Field(..., description="POSITIVE, NEGATIVE, or NEUTRAL")
    score: float = Field(..., description="Probability score (0.0-1.0)")
    confidence: str = Field(..., description="very_high, high, medium, or low")


class EmotionResult(BaseModel):
    label: str = Field(..., description="Dominant emotion, e.g. joy, anger, sadness")
    score: float = Field(..., description="Probability score (0.0-1.0)")
    all_emotions: dict = Field(default_factory=dict, description="Full emotion distribution")


class Entity(BaseModel):
    text: str
    type: str = Field(..., description="PERSON, ORGANIZATION, LOCATION, PRODUCT, or MISC")
    confidence: float
    start_position: Optional[int] = None
    end_position: Optional[int] = None


class Keyword(BaseModel):
    text: str
    relevance: float = Field(..., description="Relevance score (0.0-1.0)")


class ToxicityResult(BaseModel):
    is_toxic: bool
    score: float = Field(..., description="Toxicity probability (0.0-1.0)")


class LanguageResult(BaseModel):
    language: str = Field(..., description="ISO 639-1 language code, e.g. 'en'")
    confidence: float
    is_english: bool
    warning: Optional[str] = None


class ResponseMetadata(BaseModel):
    model_versions: dict
    cache_hit: bool = False


# --------------------------------------------------------------------------- #
# Success response
# --------------------------------------------------------------------------- #

class AnalyzeResponse(BaseModel):
    status: str = "success"
    text_length: int
    processing_time_ms: float
    sentiment: SentimentResult
    entities: List[Entity]
    key_topics: List[str]
    keywords: List[Keyword] = Field(default_factory=list)
    summary: Optional[str] = None
    emotion: Optional[EmotionResult] = None
    toxicity: Optional[ToxicityResult] = None
    language: Optional[LanguageResult] = None
    metadata: ResponseMetadata


class BatchAnalyzeResponse(BaseModel):
    status: str = "success"
    count: int
    processing_time_ms: float
    results: List[AnalyzeResponse]


# --------------------------------------------------------------------------- #
# Error response
# --------------------------------------------------------------------------- #

class ErrorDetail(BaseModel):
    received_length: Optional[int] = None
    max_length: Optional[int] = None
    min_length: Optional[int] = None
    model: Optional[str] = None
    error_type: Optional[str] = None


class ErrorResponse(BaseModel):
    status: str = "error"
    error_code: str
    message: str
    details: dict = Field(default_factory=dict)
    timestamp: str


# --------------------------------------------------------------------------- #
# Health check
# --------------------------------------------------------------------------- #

class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float
    models_loaded: dict
    memory_usage_mb: float
