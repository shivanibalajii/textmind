"""
config.py
---------
Centralized configuration for the TextMind API.

All tunable parameters (model names, size limits, thresholds) live here so
that nothing is hardcoded deep inside business logic. Values can be
overridden via environment variables (see .env.example).
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application-wide settings, loaded from environment variables with
    sensible defaults so the app runs out-of-the-box with zero configuration.
    """

    # --- API metadata ---
    APP_NAME: str = "TextMind API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "TextMind is a free, open-source REST API that analyzes text to "
        "detect sentiment, extract named entities, identify topics, and "
        "generate summaries using local Hugging Face transformer models."
    )

    # --- Input validation limits (FR-1) ---
    MIN_TEXT_LENGTH: int = int(os.getenv("MIN_TEXT_LENGTH", 10))
    MAX_TEXT_LENGTH: int = int(os.getenv("MAX_TEXT_LENGTH", 5000))
    MAX_BATCH_SIZE: int = int(os.getenv("MAX_BATCH_SIZE", 20))

    # --- Summarization thresholds (FR-5) ---
    SUMMARY_MIN_WORD_COUNT: int = int(os.getenv("SUMMARY_MIN_WORD_COUNT", 200))
    SUMMARY_MAX_RATIO: float = float(os.getenv("SUMMARY_MAX_RATIO", 0.30))
    SUMMARY_MIN_RATIO: float = float(os.getenv("SUMMARY_MIN_RATIO", 0.20))

    # --- Confidence defaults (FR-2, FR-3) ---
    DEFAULT_MIN_CONFIDENCE: float = float(os.getenv("DEFAULT_MIN_CONFIDENCE", 0.5))

    # --- Model identifiers (NFR-3) ---
    SENTIMENT_MODEL: str = os.getenv(
        "SENTIMENT_MODEL", "distilbert-base-uncased-finetuned-sst-2-english"
    )
    NER_MODEL: str = os.getenv("NER_MODEL", "dslim/bert-base-NER")
    SUMMARIZATION_MODEL: str = os.getenv("SUMMARIZATION_MODEL", "facebook/bart-large-cnn")
    EMOTION_MODEL: str = os.getenv(
        "EMOTION_MODEL", "j-hartmann/emotion-english-distilroberta-base"
    )
    TOXICITY_MODEL: str = os.getenv(
        "TOXICITY_MODEL", "unitary/toxic-bert"
    )

    # --- Performance (NFR-1) ---
    MODEL_INFERENCE_TIMEOUT_SECONDS: int = int(os.getenv("MODEL_TIMEOUT", 25))
    MAX_CONCURRENT_REQUESTS: int = int(os.getenv("MAX_CONCURRENT_REQUESTS", 10))

    # --- Caching (bonus feature) ---
    ENABLE_CACHE: bool = os.getenv("ENABLE_CACHE", "true").lower() == "true"
    CACHE_MAX_SIZE: int = int(os.getenv("CACHE_MAX_SIZE", 512))

    # --- Security (NFR-6) ---
    ENABLE_RATE_LIMITING: bool = os.getenv("ENABLE_RATE_LIMITING", "true").lower() == "true"
    RATE_LIMIT_PER_MINUTE: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", 60))
    CORS_ALLOWED_ORIGINS: list = os.getenv("CORS_ALLOWED_ORIGINS", "*").split(",")

    # --- Logging ---
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # --- Feature flags for bonus functionality (Section 6.3) ---
    ENABLE_LANGUAGE_DETECTION: bool = os.getenv("ENABLE_LANGUAGE_DETECTION", "true").lower() == "true"
    ENABLE_KEYWORD_EXTRACTION: bool = os.getenv("ENABLE_KEYWORD_EXTRACTION", "true").lower() == "true"
    ENABLE_EMOTION_DETECTION: bool = os.getenv("ENABLE_EMOTION_DETECTION", "true").lower() == "true"
    ENABLE_TOXICITY_DETECTION: bool = os.getenv("ENABLE_TOXICITY_DETECTION", "true").lower() == "true"


settings = Settings()
