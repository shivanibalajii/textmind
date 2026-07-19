# Architecture

## Layers

```
Client (curl / browser / frontend)
        │  HTTP/REST (JSON)
        ▼
API Gateway Layer  (main.py)
  - Pydantic request validation
  - Rate limiting (slowapi)
  - CORS
  - Centralized error → JSON envelope translation
        ▼
Business Logic Layer  (main.py: _run_full_analysis)
  - Text cleaning (utils.clean_text)
  - Cache lookup / write (utils.SimpleTTLCache)
  - Orchestrates calls into the ML layer
  - Aggregates results into the response schema
        ▼
ML Inference Layer  (nlp_processor.py)
  - Sentiment (DistilBERT)      ─┐
  - NER (BERT-NER)               ├─ each lazily loaded once, cached as a singleton
  - Summarization (BART)         │  on the NLPProcessor instance
  - Emotion (DistilRoBERTa)      │
  - Toxicity (toxic-BERT)       ─┘
  - Topic/keyword extraction (pure Python, no model)
  - Language detection (langdetect, pure Python, no model)
```

## Why lazy singleton loading instead of eager startup loading

The spec's optimization notes say "load models once at startup, not per request." I load them once **on first use** instead of at process start. Functionally this is the same singleton guarantee (a model is never reloaded on subsequent requests), but it means:

- The server starts in under a second instead of waiting to download/load ~2.5GB of weights before accepting any traffic.
- `/health` and error-path requests never pay any model cost at all.
- On memory-constrained hosts (the free tiers this project targets — Render, Railway, Hugging Face Spaces), you only pay the RAM cost for the models a deployment actually exercises.

The trade-off is that the *first* request to each analysis type is slower (model load + download). This is called out explicitly in the README's troubleshooting section.

## Why five separate model calls instead of one combined model

Sentiment, NER, and summarization are fundamentally different tasks (sequence classification, token classification, sequence-to-sequence generation) — there's no single open-source model that does all three well. Keeping them as separate pipelines also satisfies the "Loose Coupling" principle from the spec: any one model can be swapped (e.g., swapping DistilBERT for `cardiffnlp/twitter-roberta-base-sentiment` for social media text) without touching the other two.

## Error handling philosophy

Every model call in `nlp_processor.py` is wrapped in its own try/except and returns a safe default (`None`, empty list, or an `"UNKNOWN"` label) on failure rather than raising. This means a single model failing — a bad download, an OOM, a corrupted cache — degrades that one field in the response instead of taking down the entire request. This was verified directly during development by cutting off network access entirely and confirming `/analyze` still returns `200 OK` with the working fields populated and the failed fields clearly nulled out, rather than a 500.

Request-level errors (bad input, missing fields, malformed JSON) are handled differently — those are real client errors, so they intentionally return `400` with a specific `error_code` the client can branch on, rather than being silently absorbed.

## Caching

`utils.SimpleTTLCache` is a small in-memory `OrderedDict`-based LRU cache keyed on a hash of `(text, include_summary, min_confidence)`. It avoids re-running five model inferences for a request that's already been seen — useful for demo/duplicate traffic — without introducing Redis as an external dependency, keeping the project at zero infrastructure cost per the spec's NFR-2.
