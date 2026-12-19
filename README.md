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

Corpus: 1,425 channels and 27,369 videos crawled on 19 Dec 2026 from 30 niche searches. Evaluation: 29 briefs × 606 pooled candidates, graded 0 to 3 (see [evalset/README.md](evalset/README.md)). Means with 95% bootstrap CIs, and a paired bootstrap p-value against BM25 on NDCG@10.

| Pipeline | NDCG@10 | MRR | Recall@50 | p vs BM25 |
|---|---|---|---|---|
| BM25 only | 0.435 [0.36, 0.51] | 0.694 [0.57, 0.81] | 0.820 | – |
| Dense only (BGE-small) | 0.473 [0.40, 0.54] | 0.767 [0.65, 0.88] | 0.803 | 0.23 |
| **Hybrid (RRF)** | **0.552 [0.48, 0.62]** | **0.775 [0.66, 0.88]** | 0.977 | **0.001** |

Hybrid search improves NDCG@10 by **27%** over keyword search (p = 0.001). Neither keyword nor dense search alone is significantly better than the other: they fail on *different* briefs, which is why fusing them works.

### Re-ranking (M4)

The top 50 hybrid candidates per brief are re-ranked. Only about 40% of those candidates are in the labelled pool, so re-rankers are scored with **condensed** metrics: unjudged items are removed from every ranking before scoring (Sakai, SIGIR 2007). Otherwise any re-ranker that surfaces new candidates is penalised for it. LambdaMART results are **out-of-fold** (5-fold CV grouped by brief), so no brief is scored by a model that trained on it.

| Re-ranker (condensed) | NDCG@10 | MRR | p vs hybrid |
|---|---|---|---|
| Hybrid (no re-ranking) | 0.552 [0.48, 0.62] | 0.775 [0.66, 0.88] | – |
| Cross-encoder only (bge-reranker-base) | 0.501 [0.43, 0.56] | 0.770 [0.65, 0.88] | 0.90 |
| LambdaMART, query features only | 0.536 [0.48, 0.59] | 0.889 [0.79, 0.97] | 0.69 |
| LambdaMART, no cross-encoder | 0.686 [0.62, 0.75] | 0.937 [0.86, 1.00] | 0.003 |
| **LambdaMART, full** | **0.721 [0.67, 0.77]** | **0.977 [0.93, 1.00]** | **<0.001** |

**The full pipeline improves NDCG@10 by 31% over hybrid retrieval and 66% over keyword search.** What the ablations show:
- **An off-the-shelf cross-encoder doesn't help on its own.** It was trained on web passages (MS MARCO-style relevance), where "is this text about the topic" is the question. Here, an abaya *shop* is on-topic but the wrong answer.
- **Creator features do the heavy lifting.** Subscriber count, median views, engagement, first-person language in the bio and a shop/brand signal let the model tell creators from businesses. Query-only features get 0.536 and adding creator features gets 0.721.
- **The cross-encoder adds value as a feature** (0.686 → 0.721), even though it hurts as a standalone ranker.

*Caveats:* Recall@50 is computed over a top-10 pool, so it overstates absolute recall and is only meaningful as a comparison. Labels were AI-drafted and are being reviewed by hand. Common failure: shops and brands rank highly for product briefs (e.g. abaya stores for a modest-fashion brief). Fixing that is the job of the re-ranker in M4.

## License

MIT
