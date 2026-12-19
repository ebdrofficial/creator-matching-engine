from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from creator_match import __version__
from creator_match.retrieval.hybrid import HybridSearcher

app = FastAPI(title="Creator Matching Engine", version=__version__)


class Brief(BaseModel):
    text: str = Field(..., min_length=3, description="Natural-language brand brief")
    top_k: int = Field(20, ge=1, le=100)
    mode: str = Field("hybrid", pattern="^(hybrid|dense|bm25)$")


class Match(BaseModel):
    channel_id: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    dense_score: float | None


@lru_cache(maxsize=1)
def _default_searcher() -> HybridSearcher:
    from creator_match.config import settings
    from creator_match.features.build import build_searcher
    from creator_match.features.embedder import FastEmbedder
    from creator_match.retrieval.dense import PgVectorIndex
    from creator_match.storage import get_engine

    engine = get_engine(settings.database_url)
    embedder = FastEmbedder(settings.text_model)
    dense = PgVectorIndex(engine, embedder.dim, embedder.name) if settings.use_pgvector else None
    return build_searcher(engine, embedder, dense, settings.half_life_days)


def get_searcher() -> HybridSearcher:
    return _default_searcher()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/search", response_model=list[Match])
def search(
    brief: Brief, searcher: Annotated[HybridSearcher, Depends(get_searcher)]
) -> list[Match]:
    if not searcher.bm25.ids:
        raise HTTPException(503, "index is empty: run `cme crawl` first")
    return [Match(**vars(h)) for h in searcher.search(brief.text, brief.top_k, brief.mode)]
