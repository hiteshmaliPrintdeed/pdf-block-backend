"""Blank ("start from scratch") documents: build an empty print-ready PDF from a trim size and bleed.

This is the one place the scratch-page geometry is derived. ``width_pt``/``height_pt`` are the TRIM
(finished) size; the bleed extends past it on every side, so each page gets

- ``/MediaBox`` = ``/BleedBox`` = ``[0 0 W+2b H+2b]``
- ``/TrimBox`` = ``[b b W+b H+b]``

Block rects stay in MediaBox top-left points like every uploaded document, so a block whose top-left
corner sits on the trim corner has ``rect.x == rect.y == bleed_pt``.
"""

from __future__ import annotations

import io

import pikepdf
from pikepdf import Array, Dictionary, Name


def _box(llx: float, lly: float, urx: float, ury: float) -> Array:
    return Array([round(v, 4) for v in (llx, lly, urx, ury)])


def build_blank_pdf(width_pt: float, height_pt: float, pages: int, bleed_pt: float) -> bytes:
    """Return the bytes of a ``pages``-page PDF of empty white pages with trim ``width_pt``×``height_pt``
    and ``bleed_pt`` of bleed on every side."""
    if width_pt <= 0 or height_pt <= 0:
        raise ValueError("width_pt and height_pt must be positive")
    if pages < 1:
        raise ValueError("pages must be at least 1")
    if bleed_pt < 0:
        raise ValueError("bleed_pt must not be negative")

    media_w = width_pt + 2 * bleed_pt
    media_h = height_pt + 2 * bleed_pt
    pdf = pikepdf.new()
    try:
        for _ in range(pages):
            page = Dictionary(
                Type=Name.Page,
                MediaBox=_box(0, 0, media_w, media_h),
                BleedBox=_box(0, 0, media_w, media_h),
                TrimBox=_box(bleed_pt, bleed_pt, width_pt + bleed_pt, height_pt + bleed_pt),
                Resources=Dictionary(),
                Contents=pdf.make_stream(b""),
            )
            pdf.pages.append(pikepdf.Page(pdf.make_indirect(page)))
        buf = io.BytesIO()
        pdf.save(buf)
        return buf.getvalue()
    finally:
        pdf.close()
