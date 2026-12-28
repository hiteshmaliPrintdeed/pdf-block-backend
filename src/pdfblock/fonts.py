"""Server font library: validate + normalize uploaded fonts and read metadata (fonttools).

Normalizes WOFF/WOFF2 to uncompressed sfnt (removes web compression); TrueType stays .ttf,
OpenType/CFF stays .otf. Mirrors graphx's font handling (``pdf_export/font_convert.py``).
"""

from __future__ import annotations

import io
from dataclasses import dataclass

from fontTools.ttLib import TTFont


class InvalidFont(Exception):
    pass


@dataclass
class FontMeta:
    family: str
    style: str
    postscript_name: str | None
    glyph_count: int
    units_per_em: int
    ext: str  # "ttf" or "otf"


def _name(font: TTFont, *ids: int) -> str | None:
    try:
        nm = font["name"]
    except Exception:
        return None
    for i in ids:
        rec = nm.getName(i, 3, 1, 0x409) or nm.getName(i, 1, 0, 0)
        if rec:
            try:
                return rec.toUnicode().strip()
            except Exception:
                continue
    return None


def normalize_font(data: bytes) -> tuple[bytes, FontMeta]:
    try:
        font = TTFont(io.BytesIO(data), fontNumber=0)
    except Exception as e:  # noqa: BLE001
        raise InvalidFont(f"Not a readable font: {e}") from e

    is_cff = "CFF " in font or font.sfntVersion == "OTTO"
    ext = "otf" if is_cff else "ttf"

    family = _name(font, 16, 1) or "Unknown"
    style = _name(font, 17, 2) or "Regular"
    psname = _name(font, 6)
    glyph_count = int(font["maxp"].numGlyphs) if "maxp" in font else 0
    upm = int(font["head"].unitsPerEm) if "head" in font else 0

    out = io.BytesIO()
    font.flavor = None  # strip WOFF/WOFF2 compression
    font.save(out)
    return out.getvalue(), FontMeta(family, style, psname, glyph_count, upm, ext)


def font_coverage(ttf_bytes: bytes, chars: str) -> tuple[bool, list[str]]:
    """Report whether ``ttf_bytes`` has a cmap glyph for every character in ``chars``.

    Returns ``(ok, missing_chars)``. An unreadable font (or one with no usable cmap) counts as
    covering nothing, so every requested character is reported missing.
    """
    want = sorted({c for c in chars})
    try:
        font = TTFont(io.BytesIO(ttf_bytes), fontNumber=0)
        cmap = font.getBestCmap()
    except Exception:  # noqa: BLE001
        return (len(want) == 0, want)
    if not cmap:
        return (len(want) == 0, want)
    missing = [c for c in want if ord(c) not in cmap]
    return (not missing, missing)


def validate_stored_font(ttf_bytes: bytes, chars: str | None = None) -> tuple[bool, list[str]]:
    """Integrity (+ optional coverage) check reused everywhere a stored font is trusted.

    Integrity: fonttools opens the bytes, ``numGlyphs > 0`` and ``unitsPerEm > 0``. When ``chars`` is
    given, also require cmap coverage of those characters. Returns ``(ok, reasons)`` where ``reasons``
    is empty on success and otherwise names each failure (``unreadable``, ``no_glyphs``,
    ``bad_units_per_em``, ``missing_glyphs:<sample>``).
    """
    reasons: list[str] = []
    try:
        font = TTFont(io.BytesIO(ttf_bytes), fontNumber=0)
    except Exception:  # noqa: BLE001
        return (False, ["unreadable"])
    glyph_count = int(font["maxp"].numGlyphs) if "maxp" in font else 0
    upm = int(font["head"].unitsPerEm) if "head" in font else 0
    if glyph_count <= 0:
        reasons.append("no_glyphs")
    if upm <= 0:
        reasons.append("bad_units_per_em")
    if chars:
        ok, missing = font_coverage(ttf_bytes, chars)
        if not ok:
            sample = "".join(missing[:12])
            reasons.append(f"missing_glyphs:{sample}")
    return (len(reasons) == 0, reasons)
