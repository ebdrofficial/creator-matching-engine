"""Persistence. SQLAlchemy Core so the same code runs on Postgres (prod) and SQLite (tests).

Stats are stored as timestamped snapshots so growth features can be computed later.
"""

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    DateTime,
    ForeignKey,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    select,
)
from sqlalchemy.engine import Engine

from creator_match.ingest.models import Creator, Video

metadata = MetaData()

creator = Table(
    "creator", metadata,
    Column("channel_id", String, primary_key=True),
    Column("title", Text, nullable=False),
    Column("description", Text, default=""),
    Column("country", String(2)),
    Column("uploads_playlist", String),
    Column("first_seen", DateTime(timezone=True)),
)

creator_stats = Table(
    "creator_stats", metadata,
    Column("channel_id", ForeignKey("creator.channel_id"), primary_key=True),
    Column("observed_at", DateTime(timezone=True), primary_key=True),
    Column("subscriber_count", BigInteger),
    Column("video_count", BigInteger),
)

video = Table(
    "video", metadata,
    Column("video_id", String, primary_key=True),
    Column("channel_id", ForeignKey("creator.channel_id"), index=True, nullable=False),
    Column("title", Text, nullable=False),
    Column("description", Text, default=""),
    Column("tags", JSON, default=list),
    Column("published_at", DateTime(timezone=True)),
    Column("thumbnail_url", Text),
    Column("transcript", Text),
)

video_stats = Table(
    "video_stats", metadata,
    Column("video_id", ForeignKey("video.video_id"), primary_key=True),
    Column("observed_at", DateTime(timezone=True), primary_key=True),
    Column("view_count", BigInteger),
    Column("like_count", BigInteger),
    Column("comment_count", BigInteger),
)


video_embedding = Table(
    "video_embedding", metadata,
    Column("video_id", ForeignKey("video.video_id"), primary_key=True),
    Column("model", String, primary_key=True),
    Column("vector", LargeBinary, nullable=False),  # float32 bytes
)


def get_engine(url: str) -> Engine:
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    engine = create_engine(url)
    metadata.create_all(engine)
    return engine


def _upsert(conn, table, row: dict, keys: list[str]) -> None:
    where = [table.c[k] == row[k] for k in keys]
    if conn.execute(select(*[table.c[k] for k in keys]).where(*where)).first():
        conn.execute(table.update().where(*where).values(**row))
    else:
        conn.execute(table.insert().values(**row))


def save_creators(engine: Engine, creators: list[Creator], now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    with engine.begin() as conn:
        for c in creators:
            row = c.model_dump(include={"channel_id", "title", "description", "country",
                                        "uploads_playlist"})
            exists = conn.execute(
                select(creator.c.channel_id).where(creator.c.channel_id == c.channel_id)
            ).first()
            if not exists:
                row["first_seen"] = now
            _upsert(conn, creator, row, ["channel_id"])
            conn.execute(creator_stats.insert().values(
                channel_id=c.channel_id, observed_at=now,
                subscriber_count=c.subscriber_count, video_count=c.video_count,
            ))


def save_videos(engine: Engine, videos: list[Video], now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    with engine.begin() as conn:
        for v in videos:
            row = v.model_dump(include={"video_id", "channel_id", "title", "description", "tags",
                                        "published_at", "thumbnail_url", "transcript"})
            _upsert(conn, video, row, ["video_id"])
            conn.execute(video_stats.insert().values(
                video_id=v.video_id, observed_at=now, view_count=v.view_count,
                like_count=v.like_count, comment_count=v.comment_count,
            ))


def known_channel_ids(engine: Engine) -> set[str]:
    with engine.connect() as conn:
        return set(conn.execute(select(creator.c.channel_id)).scalars())
