from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    youtube_api_key: str = ""
    youtube_daily_quota: int = 10_000
    database_url: str = "postgresql://cme:cme@localhost:5432/cme"
    text_model: str = "BAAI/bge-small-en-v1.5"
    rrf_k: int = 60
    half_life_days: float = 180
    use_pgvector: bool = True


settings = Settings()
