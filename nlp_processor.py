"""
nlp_processor.py
----------------
All ML model loading and inference logic lives here, isolated from the API
routing layer (main.py) and schemas (models.py). This is the "ML Inference
Layer" described in the architecture diagram (Section 4.1 of the spec).

Design notes:
- Models are loaded lazily (on first use) and cached as singletons on the
  NLPProcessor instance. This keeps memory usage low until a feature is
  actually exercised, while still guaranteeing "load once, not per request"
  (NFR: Optimization Tips) once a model has been used.
- Graceful degradation (NFR-4): if one model fails to load or infer, we
  catch the error and return the other analyses instead of crashing the
  whole request.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

from config import settings
from utils import clean_text, confidence_bucket, word_count

logger = logging.getLogger("textmind")

# Deferred heavy imports (torch/transformers) happen inside functions so the
# app can start instantly and only pays the import cost when a model is
# actually needed.


class NLPProcessor:
    """Singleton-style holder for all NLP models used by TextMind."""

    def __init__(self):
        self._sentiment_pipeline = None
        self._ner_pipeline = None
        self._summarization_pipeline = None
        self._emotion_pipeline = None
        self._toxicity_pipeline = None
        self._model_load_errors: dict[str, str] = {}

    # ------------------------------------------------------------------ #
    # Lazy singleton loaders
    # ------------------------------------------------------------------ #

    def _get_sentiment_pipeline(self):
        if self._sentiment_pipeline is None:
            from transformers import pipeline

            logger.info("Loading sentiment model: %s", settings.SENTIMENT_MODEL)
            self._sentiment_pipeline = pipeline(
                "sentiment-analysis", model=settings.SENTIMENT_MODEL
            )
        return self._sentiment_pipeline

    def _get_ner_pipeline(self):
        if self._ner_pipeline is None:
            from transformers import pipeline

            logger.info("Loading NER model: %s", settings.NER_MODEL)
            self._ner_pipeline = pipeline(
                "ner", model=settings.NER_MODEL, aggregation_strategy="simple"
            )
        return self._ner_pipeline

    def _get_summarization_pipeline(self):
        if self._summarization_pipeline is None:
            from transformers import pipeline

            logger.info("Loading summarization model: %s", settings.SUMMARIZATION_MODEL)
            self._summarization_pipeline = pipeline(
                "summarization", model=settings.SUMMARIZATION_MODEL
            )
        return self._summarization_pipeline

    def _get_emotion_pipeline(self):
        if self._emotion_pipeline is None:
            from transformers import pipeline

            logger.info("Loading emotion model: %s", settings.EMOTION_MODEL)
            self._emotion_pipeline = pipeline(
                "text-classification",
                model=settings.EMOTION_MODEL,
                top_k=None,
            )
        return self._emotion_pipeline

    def _get_toxicity_pipeline(self):
        if self._toxicity_pipeline is None:
            from transformers import pipeline

            logger.info("Loading toxicity model: %s", settings.TOXICITY_MODEL)
            # unitary/toxic-bert is a multi-label classifier (toxic, severe_toxic,
            # obscene, threat, insult, identity_hate) — top_k=None returns the
            # score for every label instead of just the single highest-scoring
            # one, which matters because "toxic" competing against 5 other
            # labels is not the same problem as ordinary single-label sentiment.
            self._toxicity_pipeline = pipeline(
                "text-classification", model=settings.TOXICITY_MODEL, top_k=None
            )
        return self._toxicity_pipeline

    def models_loaded(self) -> dict:
        return {
            "sentiment": self._sentiment_pipeline is not None,
            "ner": self._ner_pipeline is not None,
            "summarization": self._summarization_pipeline is not None,
            "emotion": self._emotion_pipeline is not None,
            "toxicity": self._toxicity_pipeline is not None,
        }

    # ------------------------------------------------------------------ #
    # FR-2: Sentiment Analysis
    # ------------------------------------------------------------------ #

    def analyze_sentiment(self, text: str) -> dict:
        try:
            pipe = self._get_sentiment_pipeline()
            result = pipe(text, truncation=True)[0]
            label = result["label"].upper()
            score = float(result["score"])

            # The base DistilBERT SST-2 model is binary (POSITIVE/NEGATIVE).
            # We add a NEUTRAL zone for low-confidence calls so the API can
            # honestly report "Neutral" per FR-2, rather than forcing every
            # borderline sentence into a polarized bucket.
            if score < 0.60:
                label = "NEUTRAL"

            return {
                "label": label,
                "score": round(score, 4),
                "confidence": confidence_bucket(score),
            }
        except Exception as exc:  # noqa: BLE001 - graceful degradation (NFR-4)
            logger.error("Sentiment analysis failed: %s", exc)
            return {"label": "UNKNOWN", "score": 0.0, "confidence": "low", "error": str(exc)}

    # ------------------------------------------------------------------ #
    # FR-3: Named Entity Recognition
    # ------------------------------------------------------------------ #

    _ENTITY_TYPE_MAP = {
        "PER": "PERSON",
        "ORG": "ORGANIZATION",
        "LOC": "LOCATION",
        "MISC": "PRODUCT",  # dslim/bert-base-NER lumps products under MISC
    }

    def extract_entities(self, text: str, min_confidence: float = 0.5) -> List[dict]:
        try:
            pipe = self._get_ner_pipeline()
            raw_entities = pipe(text)
        except Exception as exc:  # noqa: BLE001
            logger.error("NER failed: %s", exc)
            return []

        seen = {}
        for ent in raw_entities:
            score = float(ent["score"])
            if score < min_confidence:
                continue

            entity_text = ent["word"].strip()
            entity_type = self._ENTITY_TYPE_MAP.get(ent["entity_group"], ent["entity_group"])

            # Deduplicate: keep the highest-confidence occurrence of each
            # (text, type) pair (FR-3: Deduplication).
            dedup_key = (entity_text.lower(), entity_type)
            if dedup_key in seen and seen[dedup_key]["confidence"] >= score:
                continue

            seen[dedup_key] = {
                "text": entity_text,
                "type": entity_type,
                "confidence": round(score, 4),
                "start_position": int(ent.get("start", -1)),
                "end_position": int(ent.get("end", -1)),
            }

        # Order by position of first appearance for a natural reading order.
        return sorted(seen.values(), key=lambda e: e["start_position"])

    # ------------------------------------------------------------------ #
    # FR-4: Topic & Theme Identification + Keyword Extraction (bonus)
    # ------------------------------------------------------------------ #

    _STOPWORDS = set(
        """a an the and or but if while is are was were be been being to of in on
        at by for with about against between into through during before after
        above below from up down out off over under again further then once
        here there all any both each few more most other some such no nor not
        only own same so than too very s t can will just don should now i you
        he she it we they this that these those my your his her its our their
        me him us them what which who whom as""".split()
    )

    def extract_topics_and_keywords(self, text: str, top_n: int = 8) -> tuple[list[str], list[dict]]:
        """Simple, fast, dependency-free keyword/topic extraction using a
        frequency-weighted approach (RAKE-like: favors multi-word phrases
        of non-stopwords). No external ML model needed -> zero added
        latency and zero cost (NFR-2).
        """
        words = re.findall(r"[A-Za-z][A-Za-z'\-]+", text.lower())
        content_words = [w for w in words if w not in self._STOPWORDS and len(w) > 2]

        if not content_words:
            return [], []

        freq: dict[str, int] = {}
        for w in content_words:
            freq[w] = freq.get(w, 0) + 1

        max_freq = max(freq.values())
        ranked = sorted(freq.items(), key=lambda kv: (-kv[1], content_words.index(kv[0])))

        keywords = [
            {"text": word, "relevance": round(count / max_freq, 4)}
            for word, count in ranked[:top_n]
        ]
        topics = [k["text"].replace(" ", "_") for k in keywords[: min(5, len(keywords))]]

        return topics, keywords

    # ------------------------------------------------------------------ #
    # FR-5: Text Summarization
    # ------------------------------------------------------------------ #

    def summarize(self, text: str) -> Optional[str]:
        wc = word_count(text)
        if wc < settings.SUMMARY_MIN_WORD_COUNT:
            return None  # Conditional execution per FR-5

        try:
            pipe = self._get_summarization_pipeline()
            max_len = max(20, int(wc * settings.SUMMARY_MAX_RATIO))
            min_len = max(10, int(wc * settings.SUMMARY_MIN_RATIO))
            result = pipe(
                text,
                max_length=min(max_len, 200),
                min_length=min(min_len, max_len - 1),
                do_sample=False,
                truncation=True,
            )
            return result[0]["summary_text"].strip()
        except Exception as exc:  # noqa: BLE001
            logger.error("Summarization failed: %s", exc)
            return None

    # ------------------------------------------------------------------ #
    # Bonus: Emotion Detection
    # ------------------------------------------------------------------ #

    def detect_emotion(self, text: str) -> Optional[dict]:
        if not settings.ENABLE_EMOTION_DETECTION:
            return None
        try:
            pipe = self._get_emotion_pipeline()
            scores = pipe(text, truncation=True)[0]
            scores_sorted = sorted(scores, key=lambda s: s["score"], reverse=True)
            top = scores_sorted[0]
            return {
                "label": top["label"],
                "score": round(float(top["score"]), 4),
                "all_emotions": {s["label"]: round(float(s["score"]), 4) for s in scores_sorted},
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("Emotion detection failed: %s", exc)
            return None

    # ------------------------------------------------------------------ #
    # Bonus: Toxicity Detection
    # ------------------------------------------------------------------ #

    def detect_toxicity(self, text: str) -> Optional[dict]:
        if not settings.ENABLE_TOXICITY_DETECTION:
            return None
        try:
            pipe = self._get_toxicity_pipeline()
            # With top_k=None this returns ALL labels for the input, e.g.:
            # [{"label": "toxic", "score": 0.92}, {"label": "insult", "score": 0.87}, ...]
            all_scores = pipe(text, truncation=True)[0]
            by_label = {s["label"].lower(): float(s["score"]) for s in all_scores}

            # "toxic" is the umbrella label; the other five (severe_toxic,
            # obscene, threat, insult, identity_hate) are sub-categories. We
            # report toxic if EITHER the umbrella label fires OR any
            # sub-category fires strongly, since a comment can be a pure
            # insult without tripping the general "toxic" head as hard.
            toxic_score = by_label.get("toxic", 0.0)
            other_scores = [v for k, v in by_label.items() if k != "toxic"]
            overall_score = max([toxic_score] + other_scores) if other_scores else toxic_score

            return {
                "is_toxic": overall_score > 0.5,
                "score": round(overall_score, 4),
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("Toxicity detection failed: %s", exc)
            return None

    # ------------------------------------------------------------------ #
    # Bonus: Language Detection
    # ------------------------------------------------------------------ #

    def detect_language(self, text: str) -> Optional[dict]:
        if not settings.ENABLE_LANGUAGE_DETECTION:
            return None
        try:
            from langdetect import detect_langs

            candidates = detect_langs(text)
            top = candidates[0]
            is_english = top.lang == "en"
            warning = None
            if not is_english:
                warning = (
                    f"Detected language '{top.lang}' is not English. Sentiment, "
                    "NER, and summarization models are English-only and may "
                    "produce unreliable results."
                )
            return {
                "language": top.lang,
                "confidence": round(float(top.prob), 4),
                "is_english": is_english,
                "warning": warning,
            }
        except Exception as exc:  # noqa: BLE001
            logger.error("Language detection failed: %s", exc)
            return None


# Module-level singleton, imported by main.py
processor = NLPProcessor()
