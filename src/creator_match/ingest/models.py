from datetime import datetime

from pydantic import BaseModel


class Creator(BaseModel):
    channel_id: str
    title: str
    description: str = ""
    country: str | None = None
    subscriber_count: int | None = None
    video_count: int | None = None
    uploads_playlist: str | None = None


class Video(BaseModel):
    video_id: str
    channel_id: str
    title: str
    description: str = ""
    tags: list[str] = []
    published_at: datetime
    thumbnail_url: str | None = None
    view_count: int | None = None
    like_count: int | None = None
    comment_count: int | None = None
    transcript: str | None = None
