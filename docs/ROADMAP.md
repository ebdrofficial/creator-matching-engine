# Roadmap

Each milestone ends with something demoable and a row in the README results table.

- [x] **M0: Scaffold.** Repo, architecture, package layout, CI, RRF + IR metrics with tests.
- [ ] **M1: Ingestion.** Async YouTube crawler with rate limiting and a quota budget, Postgres schema, about 300 seed creators. *(Code and tests done. First real crawl waits on the API key.)*
- [ ] **M2: Embeddings + hybrid search.** Text embeddings, BM25, pgvector HNSW, RRF, a `/search` endpoint. *(Code and tests done. Runs on real data after the first crawl. Thumbnail (CLIP) embeddings follow once real data is in.)*
- [ ] **M3: Eval set + baselines.** Label briefs, then BM25, dense and hybrid (RRF) numbers. *(30 briefs, pooling, bootstrap CIs and paired significance tests done. Waiting on data and labels.)*
- [ ] **M4: Re-ranking.** Cross-encoder, then LambdaMART with grouped CV and SHAP explanations.
- [ ] **M5: Brand safety.** Policy YAML, zero-shot NLI, then a distilled classifier.
- [ ] **M6: Authenticity.** Engagement anomaly model, change-point detection, bot-comment classifier.
- [ ] **M7: UI + deploy.** Web UI, Docker, a live demo, and a write-up with results.

CV-ready after **M4**, which gives a working engine with measured results.
