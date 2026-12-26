"""Normalize an uploaded .pdf / .ai / .idml into a working PDF the rest of the pipeline parses.

- PDF: used as-is.
- AI: Illustrator files saved "PDF Compatible" ARE PDFs (``%PDF`` header) — used as-is. A native /
  legacy .ai stream is rejected with a clear error (illustrator-exporter is a later option).
- IDML: a zip of XML (IDML). We read page geometry + text frames + stories and draw an approximate
  PDF with reportlab so the detector/preview have real geometry to work with.
"""

from __future__ import annotations

from typing import Literal

from . import idml

Kind = Literal["pdf", "ai", "idml"]


def detect_kind(filename: str, data: bytes) -> Kind:
    name = filename.lower()
    if name.endswith(".idml") or (data[:2] == b"PK" and b"designmap.xml" in data[:4000]):
        return "idml"
    if name.endswith(".ai"):
        return "ai"
    return "pdf"


class UnsupportedInput(Exception):
    pass


def normalize_to_pdf(kind: Kind, data: bytes) -> bytes:
    if kind in ("pdf", "ai"):
        if data[:5] != b"%PDF-":
            raise UnsupportedInput(
                "File is not a PDF-compatible stream "
                "(a native/legacy .ai needs Illustrator export first)."
            )
        return data
    if kind == "idml":
        # IDML is parsed natively (see ``idml.py``); this renders only the faithful preview PDF that
        # the pipeline previews and injects OPS blocks into. The blocks themselves come from
        # ``idml.detect_blocks`` on the original IDML bytes, not from re-detecting this PDF.
        return idml.render_pdf(data)
    raise UnsupportedInput(f"Unknown kind {kind}")
