# Roadmap

Each milestone ends with something demoable and a row in the README results table.

- [x] **M0: Scaffold.** Repo, architecture, package layout, CI, RRF + IR metrics with tests.
- [x] **M1: Ingestion.** Async YouTube crawler with rate limiting and a quota budget, Postgres schema, about 300 seed creators. *(1,425 channels, 27k videos.)*
- [x] **M2: Embeddings + hybrid search.** Text embeddings, BM25, pgvector HNSW, RRF, a `/search` endpoint. *(Thumbnail (CLIP) embeddings deferred.)*
- [x] **M3: Eval set + baselines.** Label briefs, then BM25, dense and hybrid (RRF) numbers. *(Hybrid NDCG@10 0.552 vs BM25 0.435, p = 0.001.)*
- [x] **M4: Re-ranking.** Cross-encoder, then LambdaMART with grouped CV. *(NDCG@10 0.721, +31% over hybrid, p < 0.001. SHAP explanations and serving the trained model in `/search` move to M7.)*
- [ ] **M5: Brand safety.** Policy YAML, zero-shot NLI, then a distilled classifier.
- [ ] **M6: Authenticity.** Engagement anomaly model, change-point detection, bot-comment classifier.
- [ ] **M7: UI + deploy.** Web UI, Docker, a live demo, and a write-up with results.

CV-ready after **M4**, which gives a working engine with measured results.
