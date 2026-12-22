"""Centralized application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"


class Settings(BaseSettings):
    """Typed environment-backed configuration for SkySentinel AI."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "SkySentinel AI"
    app_version: str = "1.0.0"
    app_env: str = "development"
    log_level: str = "INFO"

    # Database (Supabase PostgreSQL)
    supabase_db_url: str = Field(default="", alias="SUPABASE_DB_URL")
    supabase_url: str = Field(default="", alias="SUPABASE_URL")
    supabase_service_role_key: str = Field(default="", alias="SUPABASE_SERVICE_ROLE_KEY")
    supabase_storage_bucket: str = Field(default="skysentinel-media", alias="SUPABASE_STORAGE_BUCKET")

    # Gemini AI (optional — simulated mode & cached Vision demo work without it)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_vision_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_VISION_MODEL")
    gemini_text_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_TEXT_MODEL")
    gemini_batch_size: int = Field(default=4, ge=1, le=10)
    gemini_timeout_sec: float = Field(default=30.0, ge=5.0, le=120.0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)

    # CORS
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Upload & video processing guardrails
    max_video_size_mb: int = Field(default=50, ge=1, le=200)
    max_video_duration_sec: int = Field(default=180, ge=5, le=600)
    default_target_frames: int = Field(default=24, ge=5, le=30)
    max_extracted_frames: int = Field(default=30, ge=5, le=30)
    allowed_video_extensions: str = ".mp4,.mov"

    # Default deterministic alert engine configuration
    night_start_hour: int = Field(default=22, ge=0, le=23)
    night_end_hour: int = Field(default=5, ge=0, le=23)
    loitering_threshold_sec: int = Field(default=120, ge=15, le=3600)
    repeat_vehicle_min_gap_sec: int = Field(default=180, ge=30, le=86400)
    restricted_zones: str = "restricted_storage,fuel_depot,server_annex"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {e.strip().lower() for e in self.allowed_video_extensions.split(",") if e.strip()}

    @property
    def restricted_zone_set(self) -> set[str]:
        return {z.strip().lower() for z in self.restricted_zones.split(",") if z.strip()}

    @property
    def max_video_size_bytes(self) -> int:
        return self.max_video_size_mb * 1024 * 1024

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def supabase_db_configured(self) -> bool:
        return bool(self.supabase_db_url and self.supabase_db_url.strip())

    @property
    def supabase_storage_configured(self) -> bool:
        return bool(
            self.supabase_url
            and self.supabase_url.strip()
            and self.supabase_service_role_key
            and self.supabase_service_role_key.strip()
        )

    @property
    def demo_manifest_path(self) -> Path:
        return DATA_DIR / "demo_vision" / "cached_vision_demo.json"

    @property
    def eval_dataset_path(self) -> Path:
        return DATA_DIR / "eval_dataset.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
