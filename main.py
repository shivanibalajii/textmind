"""
main.py
-------
FastAPI application entry point for the TextMind API.

This module wires together the API Gateway Layer and Business Logic Layer
from the architecture diagram: request validation, routing, error handling,
and result aggregation. All heavy ML lifting is delegated to
`nlp_processor.py`.

Run with:
    uvicorn main:app --reload
"""

import logging
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from config import settings
from models import (
    AnalyzeRequest,
    AnalyzeResponse,
    BatchAnalyzeRequest,
    BatchAnalyzeResponse,
    HealthResponse,
)
from nlp_processor import processor
from utils import (
    SimpleTTLCache,
    TextMindError,
    Timer,
    clean_text,
    utc_timestamp,
    validate_text,
)

logging.basicConfig(level=settings.LOG_LEVEL)
logger = logging.getLogger("textmind")

# --------------------------------------------------------------------------- #
# App & middleware setup
# --------------------------------------------------------------------------- #

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

limiter = Limiter(key_func=get_remote_address, enabled=settings.ENABLE_RATE_LIMITING)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

_START_TIME = time.time()
_cache = SimpleTTLCache(max_size=settings.CACHE_MAX_SIZE)


# --------------------------------------------------------------------------- #
# Error handling (NFR-4, FR-6)
# --------------------------------------------------------------------------- #

@app.exception_handler(TextMindError)
async def textmind_error_handler(request: Request, exc: TextMindError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "error_code": exc.error_code,
            "message": exc.message,
            "details": exc.details,
            "timestamp": utc_timestamp(),
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Translate FastAPI/Pydantic's default 422 shape into TextMind's error
    schema (Section 5.2.2), so clients always see the same envelope whether
    a field is missing, malformed, or out of range.
    """
    errors = exc.errors()
    error_code = "INVALID_PARAMETER"
    message = "One or more request parameters are invalid."

    for err in errors:
        loc = err.get("loc", ())
        if err.get("type") == "missing" and "text" in loc:
            error_code = "MISSING_REQUIRED_FIELD"
            message = "The 'text' field is required."
            break
        if err.get("type") == "missing" and "texts" in loc:
            error_code = "MISSING_REQUIRED_FIELD"
            message = "The 'texts' field is required."
            break
        if err.get("type") == "json_invalid":
            error_code = "INVALID_JSON"
            message = "Request body is not valid JSON."
            break

    return JSONResponse(
        status_code=400,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
            "details": {"errors": errors},
            "timestamp": utc_timestamp(),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled server error")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error_code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected error occurred while processing the request.",
            "details": {"error_type": type(exc).__name__},
            "timestamp": utc_timestamp(),
        },
    )


# --------------------------------------------------------------------------- #
# Core analysis logic (shared by single + batch endpoints)
# --------------------------------------------------------------------------- #

def _run_full_analysis(raw_text: str, include_summary: bool, min_confidence: float) -> dict:
    validate_text(raw_text)
    text = clean_text(raw_text)

    cache_key = None
    if settings.ENABLE_CACHE:
        cache_key = SimpleTTLCache.make_key(text, include_summary, min_confidence)
        cached = _cache.get(cache_key)
        if cached is not None:
            result = dict(cached)
            result["metadata"] = {**result["metadata"], "cache_hit": True}
            return result

    with Timer() as t:
        sentiment = processor.analyze_sentiment(text)
        entities = processor.extract_entities(text, min_confidence=min_confidence)
        topics, keywords = processor.extract_topics_and_keywords(text)
        summary = processor.summarize(text) if include_summary else None
        emotion = processor.detect_emotion(text)
        toxicity = processor.detect_toxicity(text)
        language = processor.detect_language(text)

    result = {
        "status": "success",
        "text_length": len(raw_text),
        "processing_time_ms": round(t.elapsed_ms, 2),
        "sentiment": sentiment,
        "entities": entities,
        "key_topics": topics,
        "keywords": keywords,
        "summary": summary,
        "emotion": emotion,
        "toxicity": toxicity,
        "language": language,
        "metadata": {
            "model_versions": {
                "sentiment": settings.SENTIMENT_MODEL,
                "ner": settings.NER_MODEL,
                "summarization": settings.SUMMARIZATION_MODEL,
                "emotion": settings.EMOTION_MODEL if emotion else None,
                "toxicity": settings.TOXICITY_MODEL if toxicity else None,
            },
            "cache_hit": False,
        },
    }

    if settings.ENABLE_CACHE and cache_key:
        _cache.set(cache_key, result)

    return result


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
async def health():
    """Health check endpoint for load balancers / uptime monitors (NFR-4)."""
    try:
        import psutil

        mem_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:  # noqa: BLE001
        mem_mb = 0.0

    return {
        "status": "healthy",
        "version": settings.APP_VERSION,
        "uptime_seconds": round(time.time() - _START_TIME, 1),
        "models_loaded": processor.models_loaded(),
        "memory_usage_mb": round(mem_mb, 1),
    }


@app.post("/analyze", response_model=AnalyzeResponse, tags=["Analysis"])
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def analyze(request: Request, payload: AnalyzeRequest):
    """
    Analyze a single piece of text for sentiment, entities, topics,
    keywords, and (optionally) a summary. See FR-1 through FR-6.
    """
    result = _run_full_analysis(payload.text, payload.include_summary, payload.min_confidence)
    return result


@app.post("/analyze/batch", response_model=BatchAnalyzeResponse, tags=["Analysis"])
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def analyze_batch(request: Request, payload: BatchAnalyzeRequest):
    """Batch processing bonus feature: analyze multiple texts in one request."""
    if len(payload.texts) == 0:
        raise TextMindError(400, "MISSING_REQUIRED_FIELD", "texts must contain at least one item.")
    if len(payload.texts) > settings.MAX_BATCH_SIZE:
        raise TextMindError(
            400,
            "INVALID_PARAMETER",
            f"Batch size exceeds maximum of {settings.MAX_BATCH_SIZE}.",
            {"received_length": len(payload.texts), "max_length": settings.MAX_BATCH_SIZE},
        )

    with Timer() as t:
        results = [
            _run_full_analysis(text, payload.include_summary, payload.min_confidence)
            for text in payload.texts
        ]

    return {
        "status": "success",
        "count": len(results),
        "processing_time_ms": round(t.elapsed_ms, 2),
        "results": results,
    }


@app.get("/", tags=["Meta"])
async def root():
    """Friendly root endpoint pointing users to the interactive docs."""
    return {
        "message": f"Welcome to {settings.APP_NAME} v{settings.APP_VERSION}",
        "docs": "/docs",
        "health": "/health",
    }
