# Notes for contributors

- Ebaad must be able to explain every part of this in an interview. Build milestone by milestone (docs/ROADMAP.md) and keep a short "how it works" note in each PR.
- Only use official APIs (YouTube Data API v3). No scraping of Instagram or TikTok.
- Every ranking change must report NDCG@10 / MRR / Recall@50 on the eval set.
- Run `ruff check . && pytest -q` before pushing.
