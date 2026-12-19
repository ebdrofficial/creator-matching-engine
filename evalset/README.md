# Evaluation set

- `briefs.jsonl`: 30 realistic brand briefs across fashion, food, finance, travel, education, gaming and charity.
- `judgements.csv`: graded relevance for the pooled candidates (`cme pool` writes it, then a person fills in `grade`).

## Grading scale

| Grade | Meaning |
|---|---|
| 3 | Perfect fit: I would pitch this creator for this brief today |
| 2 | Good fit: right niche, a minor mismatch (audience size, region) |
| 1 | Weak: related content but probably wouldn't pitch |
| 0 | Not relevant, or unsafe for the brand |

## Protocol

1. `cme pool --depth 20` pools the top 20 from BM25, dense and hybrid search for each brief.
2. Candidates are graded with the system that found them **hidden** (the `found_by` column is ignored during labelling) to avoid bias.
3. Labels are first drafted with AI assistance, then reviewed and corrected by a person who runs creator campaigns.
4. `cme eval` reports mean NDCG@10, MRR and Recall@50 with 95% bootstrap CIs, plus a paired-bootstrap p-value against the BM25 baseline.
