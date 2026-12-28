"""Redis-backed state for documents, fonts and export jobs (no SQL database)."""

from __future__ import annotations

from functools import lru_cache

import redis

from .config import get_settings
from .contracts import Document, ExportJob, FontAsset


@lru_cache
def _r() -> redis.Redis:
    return redis.Redis.from_url(get_settings().redis_url, decode_responses=True)


# ── documents ─────────────────────────────────────────────────────────────
def save_document(doc: Document) -> None:
    _r().set(f"doc:{doc.id}", doc.model_dump_json())


def get_document(doc_id: str) -> Document | None:
    raw = _r().get(f"doc:{doc_id}")
    return Document.model_validate_json(raw) if raw else None


# ── fonts ─────────────────────────────────────────────────────────────────
def save_font(font: FontAsset) -> None:
    _r().set(f"font:{font.id}", font.model_dump_json())
    _r().sadd("fonts:index", font.id)


def get_font(font_id: str) -> FontAsset | None:
    raw = _r().get(f"font:{font_id}")
    return FontAsset.model_validate_json(raw) if raw else None


def list_fonts() -> list[FontAsset]:
    ids = _r().smembers("fonts:index")
    out = [get_font(i) for i in ids]
    return sorted((f for f in out if f), key=lambda f: (f.family, f.style))


def match_font(family: str, style: str) -> FontAsset | None:
    """Library lookup by normalized (family, style) identity. Prefers a valid asset."""
    from .fontresolve import identity_key

    want = identity_key(family, style)
    candidates = [f for f in list_fonts() if identity_key(f.family, f.style) == want]
    valid = [f for f in candidates if f.valid]
    return (valid or candidates or [None])[0]


# ── export jobs ───────────────────────────────────────────────────────────
def save_export(job: ExportJob) -> None:
    _r().set(f"export:{job.id}", job.model_dump_json())


def get_export(job_id: str) -> ExportJob | None:
    raw = _r().get(f"export:{job_id}")
    return ExportJob.model_validate_json(raw) if raw else None
