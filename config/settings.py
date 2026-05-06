from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    DATABASE_URL: str = Field(
        default=f"sqlite:///{(BASE_DIR / 'data' / 'football.db').as_posix()}"
    )
    FOOTBALL_DATA_API_KEY: str = Field(default="")
    LOG_LEVEL: str = Field(default="INFO")
    DEV_MODE: bool = Field(default=True)
    USER_AGENT: str = Field(
        default="FootballPredictor/0.1 (research; contact: your-email@example.com)"
    )
    REQUEST_DELAY_SECONDS: float = Field(default=2.0)
    DATA_DIR: Path = Field(default=BASE_DIR / "data")
    RAW_DIR: Path = Field(default=BASE_DIR / "data" / "raw")
    PROCESSED_DIR: Path = Field(default=BASE_DIR / "data" / "processed")


settings = Settings()
