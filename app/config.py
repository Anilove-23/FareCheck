"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "FareCheck API"
    app_version: str = "1.0.0"
    environment: str = "production"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"

    # Artifacts (read-only; never retrained or recalibrated at runtime)
    model_path: str = "pipeline.pkl"
    audit_engine_path: str = "audit_engine.pkl"
    expected_sklearn_version: str = "1.10.0"
    strict_sklearn_version: bool = False

    # Prediction extrapolation safety bounds (used when audit_engine limits aren't loaded)
    # Historical dataset (Feb-Mar 2019) spans distance <= 36.7 mi, duration <= 6460 s.
    enforce_prediction_bounds: bool = True
    fallback_min_distance: float = Field(default=0.0001, gt=0)
    fallback_max_distance: float = Field(default=36.7, gt=0)
    fallback_min_duration: float = Field(default=3.0, gt=0)
    fallback_max_duration: float = Field(default=6460.0, gt=0)
    fallback_min_passengers: int = Field(default=1, ge=1)
    fallback_max_passengers: int = Field(default=6, ge=1)
    fallback_min_tolls: float = Field(default=0.0, ge=0)
    fallback_max_tolls: float = Field(default=24.02, ge=0)

    # Security & CORS
    api_key: Optional[str] = None
    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:8000"

    # Rate limiting (per client IP, sliding window)
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=120, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    # File upload & report storage limits
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)
    max_csv_rows: int = Field(default=50000, ge=1, le=500000)
    report_ttl_seconds: int = Field(default=900, ge=60, le=86400)
    max_stored_reports: int = Field(default=20, ge=1, le=200)
    temp_dir: Optional[str] = None

    # Auditing defaults
    default_review_budget_pct: float = Field(default=0.01, gt=0.0, le=1.0)

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_key_to_none(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        return str(value).strip().upper() or "INFO"

    @property
    def cors_origin_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if not raw:
            return []
        if raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
