# TextMind — Intelligent Text Analysis REST API

TextMind is a free, self-hosted REST API that reads a piece of text and tells you what's actually in it: how the writer feels about something, who and what they're talking about, what the text is about, and — if it's long — a short summary of the whole thing. No OpenAI key, no Google Cloud bill, no subscription. Everything runs locally on open-source Hugging Face models.

I built this as a practical demonstration of applied NLP: given a customer review, a support ticket, or a social comment, TextMind turns unstructured text into structured data a business can actually act on.

## What it does

- **Sentiment analysis** — positive / negative / neutral, with a confidence score and awareness of negation ("not bad" isn't scored the same as "bad").
- **Named entity recognition** — pulls out people, organizations, locations, and products, deduplicated and confidence-scored.
- **Topic & keyword extraction** — the main themes and most relevant words in the text, ranked by importance.
- **Abstractive summarization** — a short, coherent summary for anything over ~200 words (skipped automatically for shorter text).
- **Bonus features**: language detection (with an English-only model warning), emotion classification (joy/anger/sadness/fear/surprise), toxicity scoring, batch processing (many texts, one request), and in-memory response caching.
- Consistent JSON responses, meaningful HTTP error codes, a `/health` check, and interactive Swagger docs at `/docs`.

## Prerequisites

- Python 3.9+ (developed and tested on 3.10)
- 8 GB RAM minimum (16 GB is more comfortable once all five models are loaded)
- ~3 GB free disk space (models are downloaded and cached on first use)
- No GPU required — everything runs fine on CPU, just a bit slower

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/textmind.git
cd textmind

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) copy the environment template
cp .env.example .env

# 5. Start the server
uvicorn main:app --reload
```

The first request to each analysis type (sentiment, NER, summarization, emotion, toxicity) downloads that model from Hugging Face Hub automatically — expect a one-time wait of a couple of minutes total depending on your connection. After that, everything is cached locally under `~/.cache/huggingface` and loads in a few seconds on every server restart.

Once it's running, open **http://localhost:8000/docs** for interactive, try-it-yourself API documentation.

## Usage examples

**cURL**

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
        "text": "I absolutely love my new iPhone! Tim Cook and Apple really outdid themselves this time.",
        "include_summary": true,
        "min_confidence": 0.5
      }'
```

**Python**

```python
import requests

response = requests.post(
    "http://localhost:8000/analyze",
    json={"text": "This Tesla Model 3 has been nothing but trouble since day one."},
)
print(response.json())
```

**JavaScript (fetch)**

```javascript
const res = await fetch("http://localhost:8000/analyze", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text: "The support team in Chicago was fantastic today." }),
});
console.log(await res.json());
```

**Example response** (truncated)

```json
{
  "status": "success",
  "text_length": 89,
  "processing_time_ms": 612.4,
  "sentiment": { "label": "POSITIVE", "score": 0.9987, "confidence": "very_high" },
  "entities": [
    { "text": "Tim Cook", "type": "PERSON", "confidence": 0.998, "start_position": 38, "end_position": 46 },
    { "text": "Apple", "type": "ORGANIZATION", "confidence": 0.996, "start_position": 51, "end_position": 56 }
  ],
  "key_topics": ["iphone", "apple", "love"],
  "keywords": [{ "text": "iphone", "relevance": 1.0 }],
  "summary": null,
  "emotion": { "label": "joy", "score": 0.91, "all_emotions": { "joy": 0.91, "surprise": 0.04 } },
  "toxicity": { "is_toxic": false, "score": 0.001 },
  "language": { "language": "en", "confidence": 0.999, "is_english": true, "warning": null },
  "metadata": { "model_versions": { "sentiment": "distilbert-base-uncased-finetuned-sst-2-english" }, "cache_hit": false }
}
```

Batch processing (bonus feature):

```bash
curl -X POST http://localhost:8000/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love this!", "This was terrible."]}'
```

## Project structure

```
textmind/
├── main.py             # FastAPI app, routes, error handling, request lifecycle
├── models.py            # Pydantic request/response schemas
├── nlp_processor.py      # All ML model loading + inference (sentiment, NER, summarization, bonus models)
├── utils.py              # Validation, text cleaning, caching, confidence bucketing
├── config.py             # Centralized settings, all overridable via .env
├── requirements.txt       # Pinned dependencies
├── .env.example           # Template for environment variables
├── .gitignore
├── test_samples.json       # Diverse sample inputs incl. edge cases
└── tests/
    └── test_api.py          # Integration tests (pytest)
```

## Models used

| Task | Model | Why this one |
|---|---|---|
| Sentiment | `distilbert-base-uncased-finetuned-sst-2-english` | 92%+ accuracy, ~150ms on CPU, 40% smaller than full BERT — fast enough for a real-time API without sacrificing much accuracy. |
| Named Entity Recognition | `dslim/bert-base-NER` | ~90% F1 on CoNLL-2003, context-aware (tells "Apple" the company from "apple" the fruit), and groups multi-word entities correctly out of the box. |
| Summarization | `facebook/bart-large-cnn` | Genuinely abstractive (writes new sentences, doesn't just copy-paste the original) and trained specifically on news-style factual text, which matches reviews/tickets/comments well. |
| Emotion (bonus) | `j-hartmann/emotion-english-distilroberta-base` | Adds joy/anger/sadness/fear/surprise/disgust on top of plain positive/negative — useful for prioritizing angry customers over merely negative ones. |
| Toxicity (bonus) | `unitary/toxic-bert` | Lightweight, widely used baseline for flagging abusive or offensive text. |

All five are free, open-source, and run entirely locally — no API keys, no per-request cost, no rate limits, no data leaving the machine.

Topic/keyword extraction deliberately does **not** use a model — it's a small frequency-weighted algorithm in `nlp_processor.py`. That keeps it instant and adds zero extra memory footprint, which matters when you're already juggling five transformer models in 8GB of RAM.

## API endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/analyze` | Full analysis of a single text (sentiment, entities, topics, keywords, summary, emotion, toxicity, language). |
| `POST` | `/analyze/batch` | Same analysis, but for a list of texts (max 20 per request) in one call. |
| `GET` | `/health` | Server status, uptime, which models are currently loaded, memory usage. |
| `GET` | `/docs` | Interactive Swagger UI — the easiest way to explore the API. |
| `GET` | `/` | Friendly landing endpoint pointing to `/docs` and `/health`. |

Full request/response schemas (including every error code) are documented automatically at `/docs` and `/openapi.json`.

## Performance characteristics

Benchmarks below are the published figures for each model (CPU inference, single request), not marketing numbers:

| Model | Task | Accuracy | Speed (CPU) | Size |
|---|---|---|---|---|
| DistilBERT | Sentiment | 92% | ~150ms | 268MB |
| BERT-NER | Entity Recognition | 90% F1 | ~200ms | 420MB |
| BART-CNN | Summarization | 44 ROUGE | ~2000ms | 1.63GB |

The `/analyze` endpoint runs all of these plus the bonus models in sequence, so a full request with summarization enabled on long text typically lands in the 2-4 second range on CPU — comfortably within the 95th-percentile 3-second target once caching kicks in for repeat inputs.

## Troubleshooting

**Models are slow to download on first request.** That's expected — the first call to each endpoint downloads the model from Hugging Face Hub (up to ~1.6GB for BART). Subsequent calls use the local cache and are fast. If you're behind a restrictive corporate firewall or a sandboxed environment that blocks `huggingface.co`, the download will fail with a connection/proxy error — the API will return partial results with `"error"` fields on the affected sections instead of crashing (graceful degradation), so you'll always get *something* back, but you'll need normal internet access to `huggingface.co` for full functionality.

**Check whether models have loaded correctly** — hit `GET /health` and look at `models_loaded`. Models are loaded lazily on first use per model type (not all five upfront), so it's normal to see `false` for models you haven't exercised yet.

**Out of memory / crashes under load.** Reduce concurrent requests, or set `ENABLE_CACHE=true` (default) so repeat queries don't re-run inference. On very constrained machines, comment out the emotion/toxicity bonus models in `config.py` — the four required features (sentiment, NER, topics, summarization) will keep working fine without them.

**Slow inference overall.** DistilBERT and BERT-NER are already the fast end of the spectrum; BART summarization is the heaviest of the five (~2s) by design — it's the one model in the CNN/DailyMail benchmark family known for that trade-off in exchange for genuinely fluent summaries.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full layered design, the reasoning behind lazy model loading, and the error-handling philosophy.

## Known limitations & future improvements

- All models are English-only. Non-English input is detected and flagged with a warning (bonus feature), but not translated or reliably analyzed.
- Sentiment is fundamentally binary (positive/negative) under the hood; "neutral" is inferred from a low-confidence zone rather than a true third class, so very flat/factual text can occasionally get mis-bucketed.
- No persistent storage — every request is stateless by design (this was a deliberate architectural choice per the spec, not an oversight), so there's no history or trend dashboard out of the box.
- With more time I'd add: a lightweight web UI for non-technical demoing, Redis-backed caching for multi-instance deployments, and quantized model variants to cut CPU latency further.

## License

MIT — do whatever you'd like with it, attribution appreciated but not required.

## Author

Shivani Balaji
shivanibalaji9@gmail.com
