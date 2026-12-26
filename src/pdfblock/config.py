"""Environment-only settings (mirrors graphx's env-configured worker: no DB, no secrets file)."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    redis_url: str = "redis://localhost:6381/0"
    processing_broker_url: str = "redis://localhost:6381/1"

    s3_endpoint: str = "http://localhost:9100"
    s3_public_endpoint: str = "http://localhost:9100"
    s3_region: str = "us-east-1"
    s3_bucket: str = "pdfblock"
    s3_access_key: str = "pdfblock"
    s3_secret_key: str = "pdfblock-secret"

    api_port: int = 8070
    presign_ttl_seconds: int = 3600
    preview_dpi: int = 150
    max_upload_bytes: int = 209_715_200  # 200 MiB

    # OCR fallback for rasterized text (optional extra; runs only on flagged pages)
    ocr_enabled: bool = True
    ocr_dpi: int = 220
    ocr_min_confidence: float = 0.4

    # placeholder cleanup (export): content-aware patch + alignment validation
    patch_dpi: int = 300            # resolution the content-aware background patch is embedded at
    patch_variance_max: float = 0.055  # a neighbour strip above/below this normalized luminance variance is "busy"
    clean_bg_align_tol: float = 2.0    # max page-size mismatch (pt) accepted for a supplied clean background
    clean_bg_diff_max: float = 0.18    # max mean raster diff outside block rects for clean-bg to be accepted


@lru_cache
def get_settings() -> Settings:
    return Settings()
