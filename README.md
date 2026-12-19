# Creator Matching Engine

A multimodal search and learning-to-rank engine that matches brand briefs to Muslim content creators.

You give it a brief like *"modest-fashion brand launching a Ramadan collection, UK audience, 18–30, family-friendly"*. It returns a ranked shortlist of creators with an explanation for each one: why they fit, how safe they are for the brand, and how authentic their audience looks.

The engine was built to power creator discovery for Manzyl Media, an influencer marketing agency that connects brands with Muslim creators.

> **Status:** in active development. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Why this is hard

Keyword search fails on creator discovery. "Modest fashion" creators rarely use that phrase, and values fit (halal-friendly, family-safe) is implicit in *how* people talk, not *what* they tag. This project treats it as an information retrieval problem with a measurable ground truth:

- **Multimodal representation.** Each creator is embedded from video transcripts, titles and descriptions (text encoder) and thumbnails (vision-language encoder). Content embeddings are pooled into a creator profile with recency weighting.
- **Hybrid retrieval.** BM25 sparse retrieval and dense ANN search (HNSW in pgvector) are merged with Reciprocal Rank Fusion.
- **Learned re-ranking.** A cross-encoder scores brief–creator relevance. Then a LambdaMART learning-to-rank model combines relevance with engagement, growth, audience and safety features.
- **Brand safety and values fit.** A zero-shot NLI classifier, distilled into a small fine-tuned model, flags content against a configurable policy (e.g. alcohol, gambling, profanity).
- **Audience authenticity.** Anomaly detection on engagement-to-follower ratios and growth time series, plus a bot-comment classifier.
- **Rigorous evaluation.** A hand-labelled set of brief→creator relevance judgements, with NDCG@10, MRR and Recall@k reported for every ablation.

## Architecture

```mermaid
flowchart LR
  YT[YouTube Data API v3] --> ING[Async ingestion<br/>rate-limited, incremental]
  ING --> PG[(Postgres + pgvector)]
  PG --> FEAT[Feature pipeline<br/>text + image embeddings,<br/>safety, authenticity]
  FEAT --> PG
  BRIEF[Brand brief] --> API[FastAPI]
  API --> RET[Hybrid retrieval<br/>BM25 + HNSW + RRF]
  RET --> RR[Cross-encoder<br/>+ LambdaMART]
  RR --> API
  API --> UI[Web UI]
  EVAL[Offline eval harness<br/>NDCG / MRR / Recall] -.-> RET
  EVAL -.-> RR
```

Full design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

Python 3.11 · FastAPI · PostgreSQL + pgvector (HNSW) · BGE embeddings on ONNX Runtime (fastembed) · BM25 (own implementation) · LightGBM · pytest · Docker · GitHub Actions

## Getting started

```bash
cp .env.example .env            # add your YouTube Data API key
docker compose up -d db         # Postgres with pgvector
pip install -e ".[dev,db,ml]"
pytest
uvicorn creator_match.api.app:app --reload

# collect creators (stays inside the free 10,000 units/day)
cme crawl --seeds seeds.txt --query "modest fashion uk"

# search
cme search "modest-fashion brand, Ramadan collection, UK audience" --mode hybrid
```

## Results

| Pipeline | NDCG@10 | MRR | Recall@50 |
|---|---|---|---|
| BM25 only | – | – | – |
| Dense only | – | – | – |
| Hybrid (RRF) | – | – | – |
| Hybrid + cross-encoder | – | – | – |
| Full (LambdaMART) | – | – | – |

*Filled in as each milestone lands.*

## License

MIT
