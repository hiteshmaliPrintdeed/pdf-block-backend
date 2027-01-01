"""The stored font library: validate a font file and add it."""

from __future__ import annotations

import datetime
import io
import logging
import uuid

from fontTools.ttLib import TTCollection

from . import fontmatch, fontresolve, jobstore, storage
from .contracts import FontAsset
from .fonts import InvalidFont, normalize_font, validate_stored_font

log = logging.getLogger(__name__)


def _checked(raw: bytes):
    ttf, meta = normalize_font(raw)
    ok, reasons = validate_stored_font(ttf)
    if not ok:
        raise InvalidFont(f"font failed validation: {'; '.join(reasons)}")
    return ttf, meta


def _store(ttf: bytes, meta, font_id: str) -> FontAsset:
    key = f"fonts/library/{font_id}.{meta.ext}"
    storage.put_bytes(key, ttf, "font/ttf")
    font = FontAsset(
        id=font_id, family=meta.family, style=meta.style, postscript_name=meta.postscript_name,
        key=key, source="upload", glyph_count=meta.glyph_count, units_per_em=meta.units_per_em,
        valid=True, validation_reasons=[],
        validated_at=datetime.datetime.now(datetime.UTC).isoformat(),
    )
    jobstore.save_font(font)
    return font


def add_font(raw: bytes, font_id: str) -> FontAsset:
    """Validate one uploaded font and store it. Raises ``InvalidFont``."""
    ttf, meta = _checked(raw)
    return _store(ttf, meta, font_id)


def _faces(raw: bytes) -> list[bytes]:
    """The fonts in a file: one, or every face of a .ttc/.otc collection."""
    if raw[:4] != b"ttcf":
        return [raw]
    out = []
    for font in TTCollection(io.BytesIO(raw)).fonts:
        buf = io.BytesIO()
        font.save(buf)
        out.append(buf.getvalue())
    return out


def add_missing(files: dict[str, bytes]) -> list[str]:
    """Add the package's fonts that the library doesn't have yet. Returns a warning per unusable file."""
    warnings: list[str] = []
    for name, raw in files.items():
        try:
            for face in _faces(raw):
                ttf, meta = _checked(face)
                have = fontresolve.find_in_library(meta.postscript_name or f"{meta.family}-{meta.style}",
                                                   jobstore.list_fonts())
                if have is None or not have.valid:
                    _store(ttf, meta, uuid.uuid4().hex[:12])
        except Exception:  # noqa: BLE001  (fontTools raises many types on a broken font)
            log.warning("package font %s not usable", name, exc_info=True)
            warnings.append(f"the font file {name} could not be used; upload the font separately")
    return warnings


_widths: dict[str, fontmatch.Widths] = {}      # by font id; a stored font never changes


def widths() -> dict[str, fontmatch.Widths]:
    """Letter widths of every usable library font by PostScript name, for :func:`fontmatch.identify`."""
    fonts = [f for f in jobstore.list_fonts() if f.valid]
    for f in fonts:
        if f.id not in _widths:
            _widths[f.id] = fontmatch.file_widths(storage.get_bytes(f.key))
    return {f.postscript_name or f"{f.family}-{f.style}": _widths[f.id] for f in fonts}


def lookup(postscript_name: str, _family: str, _style: str) -> bytes | None:
    """The library's file for a font, for laying out and drawing IDML text."""
    match = fontresolve.find_in_library(postscript_name, jobstore.list_fonts())
    return storage.get_bytes(match.key) if match is not None and match.valid else None
