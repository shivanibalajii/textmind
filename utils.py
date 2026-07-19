"""
utils.py
--------
Small, focused helper functions used across the app: input validation,
text preprocessing, confidence bucketing, and a lightweight in-memory
LRU-ish cache for the caching bonus feature.

Keeping these separate from nlp_processor.py and main.py keeps each file
focused on a single responsibility (NFR-5: Modular Design).
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Optional

from config import settings


class TextMindError(Exception):
    """Base exception carrying an HTTP status code + machine-readable error_code."""

    def __init__(self, status_code: int, error_code: str, message: str, details: Optional[dict] = None):
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = details or {}
        super().__init__(message)


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp string, e.g. 2026-06-28T04:27:09.641Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def validate_text(text: str) -> None:
    """Validate raw input text against FR-1 rules, raising TextMindError on failure."""
    if text is None:
        raise TextMindError(400, "MISSING_REQUIRED_FIELD", "The 'text' field is required.")

    stripped = text.strip()

    if len(stripped) == 0:
        raise TextMindError(
            400,
            "TEXT_TOO_SHORT",
            f"Text must be at least {settings.MIN_TEXT_LENGTH} characters.",
            {"received_length": 0, "min_length": settings.MIN_TEXT_LENGTH},
        )

    if len(text) < settings.MIN_TEXT_LENGTH:
        raise TextMindError(
            400,
            "TEXT_TOO_SHORT",
            f"Text must be at least {settings.MIN_TEXT_LENGTH} characters.",
            {"received_length": len(text), "min_length": settings.MIN_TEXT_LENGTH},
        )

    if len(text) > settings.MAX_TEXT_LENGTH:
        raise TextMindError(
            400,
            "TEXT_TOO_LONG",
            f"Text exceeds maximum allowed length of {settings.MAX_TEXT_LENGTH} characters.",
            {"received_length": len(text), "max_length": settings.MAX_TEXT_LENGTH},
        )

    # Ensure valid UTF-8 (FR-1: Validate input for proper encoding)
    try:
        text.encode("utf-8").decode("utf-8")
    except UnicodeError as exc:
        raise TextMindError(400, "INVALID_ENCODING", "Text is not valid UTF-8.") from exc


def clean_text(text: str) -> str:
    """Light preprocessing: normalize whitespace, strip control characters.

    Deliberately conservative — we do NOT lowercase or strip punctuation here
    because the transformer models are trained on natural, cased text and
    rely on punctuation/casing for accurate sentiment and NER predictions.
    """
    # Collapse consecutive whitespace/newlines into single spaces.
    text = re.sub(r"\s+", " ", text).strip()
    # Strip non-printable / control characters (keep standard punctuation & emoji).
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\t")
    return text


def word_count(text: str) -> int:
    return len(text.split())


def confidence_bucket(score: float) -> str:
    """Map a raw probability to the human-readable buckets defined in the spec."""
    if score > 0.95:
        return "very_high"
    if score > 0.80:
        return "high"
    if score > 0.60:
        return "medium"
    return "low"


class SimpleTTLCache:
    """A tiny in-memory cache with a max size and simple LRU eviction.

    This satisfies the "Caching" bonus feature without requiring Redis or
    any external service (keeping the project zero-cost per NFR-2).
    """

    def __init__(self, max_size: int = 512):
        self.max_size = max_size
        self._store: "OrderedDict[str, Any]" = OrderedDict()

    @staticmethod
    def make_key(*parts: Any) -> str:
        raw = "||".join(str(p) for p in parts)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        if key in self._store:
            self._store.move_to_end(key)
            return self._store[key]
        return None

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        if len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


class Timer:
    """Context manager for measuring elapsed wall-clock time in milliseconds."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
