"""Dense (vector) retrieval: an exact in-memory index and a pgvector HNSW index."""

from typing import Protocol

import numpy as np
from sqlalchemy import Column, MetaData, String, Table, delete, func, select, text
from sqlalchemy.engine import Engine


class DenseIndex(Protocol):
    def upsert(self, ids: list[str], vectors: np.ndarray) -> None: ...
    def search(self, query: np.ndarray, k: int = 100) -> list[tuple[str, float]]: ...


class ExactIndex:
    """Brute-force cosine search. O(N·d) per query, which is ~0.1 ms for a few thousand creators."""

    def __init__(self, dim: int):
        self.dim = dim
        self.ids: list[str] = []
        self.matrix = np.zeros((0, dim), np.float32)

    def upsert(self, ids: list[str], vectors: np.ndarray) -> None:
        pos = {cid: i for i, cid in enumerate(self.ids)}
        for cid, v in zip(ids, vectors):
            if cid in pos:
                self.matrix[pos[cid]] = v
            else:
                pos[cid] = len(self.ids)
                self.ids.append(cid)
                self.matrix = np.vstack([self.matrix, v[None, :]])

    def search(self, query: np.ndarray, k: int = 100) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        scores = self.matrix @ query
        k = min(k, len(self.ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(self.ids[i], float(scores[i])) for i in top]


class PgVectorIndex:
    """Approximate nearest-neighbour search in Postgres with an HNSW graph index.

    HNSW builds a layered proximity graph; a query greedily walks from a coarse top layer
    down to the dense bottom layer. `ef_search` trades recall for speed at query time.
    """

    def __init__(self, engine: Engine, dim: int, model: str, ef_search: int = 64):
        from pgvector.sqlalchemy import Vector

        self.engine, self.dim, self.model, self.ef_search = engine, dim, model, ef_search
        md = MetaData()
        self.table = Table(
            f"creator_embedding_{dim}", md,
            Column("channel_id", String, primary_key=True),
            Column("model", String, primary_key=True),
            Column("embedding", Vector(dim), nullable=False),
        )
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            md.create_all(conn)
            conn.execute(text(
                f"CREATE INDEX IF NOT EXISTS {self.table.name}_hnsw ON {self.table.name} "
                "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
            ))

    def upsert(self, ids: list[str], vectors: np.ndarray) -> None:
        t = self.table
        with self.engine.begin() as conn:
            conn.execute(delete(t).where(t.c.model == self.model, t.c.channel_id.in_(ids)))
            conn.execute(t.insert(), [
                {"channel_id": i, "model": self.model, "embedding": v.tolist()}
                for i, v in zip(ids, vectors)
            ])

    def search(self, query: np.ndarray, k: int = 100) -> list[tuple[str, float]]:
        t = self.table
        dist = t.c.embedding.cosine_distance(query.tolist())
        with self.engine.begin() as conn:
            conn.execute(text(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)}"))
            rows = conn.execute(
                select(t.c.channel_id, (1 - dist).label("score"))
                .where(t.c.model == self.model).order_by(dist).limit(k)
            ).all()
        return [(r.channel_id, float(r.score)) for r in rows]

    def count(self) -> int:
        with self.engine.connect() as conn:
            return conn.execute(select(func.count()).select_from(self.table)).scalar()
