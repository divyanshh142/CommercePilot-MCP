"""Application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration for CommercePilot MCP server and engines."""

    app_name: str = "CommercePilot"
    environment: str = "development"
    log_level: str = "INFO"

    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'commercepilot.db').as_posix()}"

    default_currency: str = "USD"
    default_overhead_allocation_pct: float = 0.05
    default_price_elasticity: float = -1.4

    model_dir: Path = BASE_DIR / "ml" / "saved_models"
    data_dir: Path = BASE_DIR / "data"
    sample_data_dir: Path = BASE_DIR / "data" / "sample"
    raw_data_dir: Path = BASE_DIR / "data" / "raw"

    forecast_default_horizon_days: int = 30
    min_history_days_for_ml: int = 21

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
