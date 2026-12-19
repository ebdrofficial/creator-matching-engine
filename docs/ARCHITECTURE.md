# Architecture

## 1. Data ingestion (`creator_match.ingest`)

- **Source:** YouTube Data API v3 (official, free quota of 10,000 units/day). Instagram and TikTok are out of scope because their terms forbid scraping. The source interface is pluggable so they can be added through official APIs later.
- **Seeding:** start from a hand-picked list of Muslim creators and expand through related channels and keyword searches (`search.list` costs 100 units, so the crawler keeps a quota budget).
- **Async crawler:** `httpx.AsyncClient` with a token-bucket rate limiter, exponential backoff and ETag-based incremental refresh. Every API call is logged with its quota cost.
- **Transcripts:** the official API only lets channel owners download captions, so v1 uses titles, descriptions and tags. Whisper transcription of a sample is a later option.
- **Storage:** Postgres tables `creator`, `video`, `video_stats_snapshot` (a time series for growth features), `embedding`, `safety_label`, `brief`, `judgement`.

## 2. Representation (`creator_match.features`)

- **Text:** `BAAI/bge-small-en-v1.5` (384-d) run on ONNX Runtime through fastembed, CPU-only and free. Each video's title, trimmed description and tags are embedded as a document. Briefs get BGE's query instruction prefix (asymmetric retrieval).
- **Image:** OpenCLIP ViT-B/32 over thumbnails.
- **Creator profile:** recency-weighted pooling of video embeddings (half-life `τ` tuned on the eval set). Text and image vectors are stored separately so their weight can be tuned at query time.
- **Structured features:** median views/subscriber, engagement rate, upload cadence, 30/90-day growth slope, audience country mix (from comment language as a proxy), safety scores, authenticity score.

## 3. Retrieval (`creator_match.retrieval`)

- **Sparse:** BM25 implemented from scratch (`retrieval/bm25.py`) with an inverted index and Lucene's always-positive IDF. Library BM25Okapi gives zero or negative IDF to terms in half the corpus, which breaks small corpora.
- **Dense:** the brief is embedded with the same text encoder and a CLIP text tower, then searched with an HNSW index in pgvector.
- **Fusion:** Reciprocal Rank Fusion, `score(d) = Σ_i w_i / (k + rank_i(d))`. Implemented in `retrieval/fusion.py`, with k and weights tuned on the eval set.
- **Hard filters:** country, size band, language, safety policy (applied before ranking).

## 4. Re-ranking (`creator_match.ranking`)

- **Stage 1:** a cross-encoder (`BAAI/bge-reranker-base` on ONNX) scores the top 50 brief–creator pairs. Each creator is represented by title, bio and recent video titles.
- **Stage 2:** a LightGBM `lambdarank` model over query features (RRF score, BM25 and dense reciprocal ranks, dense cosine, cross-encoder score) and creator features (log subscribers, log median views, engagement rate, views per subscriber, Shorts share, uploads in 90 days, shop/brand score, first-person bio language, UK flag). Trained only on judged pairs and validated with grouped 5-fold CV by brief, so there's no leakage.
- **Explanations:** the top contributing features per result (SHAP), plus the transcript snippets that best match the brief.

## 5. Brand safety and values fit (`creator_match.safety`)

- A policy is a YAML list of categories with natural-language descriptions.
- **v1:** zero-shot NLI (`facebook/bart-large-mnli`) over transcript chunks, aggregated per creator.
- **v2:** distil the v1 labels into a small fine-tuned classifier for a 20× speed-up, reporting the agreement.

## 6. Audience authenticity (`creator_match.safety.authenticity`, milestone 6)

- Robust z-scores of engagement rate against a log-log regression of engagement on subscriber count.
- Change-point detection on subscriber time series to catch bought-follower spikes.
- A bot-comment classifier trained on a public dataset (Cresci et al., 2015), applied to comment samples.

## 7. Evaluation (`creator_match.eval`)

- **Labelled set:** about 30 realistic briefs × about 40 pooled candidates each, graded 0–3 (Manzyl's real campaign briefs, anonymised).
- **Metrics:** NDCG@10, MRR, Recall@50 (in `eval/metrics.py`, unit-tested).
- **Ablations:** each pipeline stage is added in turn, with bootstrap confidence intervals over briefs.
- **Latency:** p50/p95 end-to-end with a target under 300 ms for retrieval + re-ranking on CPU.

## 8. Serving

- A FastAPI app with `/search`, `/creators/{id}` and `/health`, plus a minimal web UI (a brief form and a ranked result list with explanations).
- Docker Compose for the database and API. GitHub Actions for lint and tests.
