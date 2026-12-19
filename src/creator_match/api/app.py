from fastapi import FastAPI
from pydantic import BaseModel, Field

from creator_match import __version__

app = FastAPI(title="Creator Matching Engine", version=__version__)


class Brief(BaseModel):
    text: str = Field(..., min_length=3, description="Natural-language brand brief")
    country: str | None = None
    top_k: int = Field(20, ge=1, le=100)


class Match(BaseModel):
    channel_id: str
    score: float
    reasons: list[str] = []


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/search", response_model=list[Match])
def search(brief: Brief) -> list[Match]:
    # Wired up in milestone M2 (dense retrieval) and M4 (re-ranking).
    return []
