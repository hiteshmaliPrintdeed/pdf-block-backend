"""Normalize an uploaded .pdf / .ai / .idml into a working PDF the rest of the pipeline parses.

- PDF: used as-is.
- AI: Illustrator files saved "PDF Compatible" ARE PDFs (``%PDF`` header) — used as-is. A native /
  legacy .ai stream is rejected with a clear error (illustrator-exporter is a later option).
- IDML: a zip of XML, or InDesign's package folder zipped. It is laid out and drawn by ``idml.py``; the
  worker prefers the PDF exported from InDesign as the artwork when it has one (``tasks.py``).
"""

from __future__ import annotations

from typing import Literal

from . import idml, idmlpackage

Kind = Literal["pdf", "ai", "idml"]


def detect_kind(filename: str, data: bytes) -> Kind:
    name = filename.lower()
    if name.endswith((".idml", ".zip")) or (data[:2] == b"PK" and b"designmap.xml" in data[:4000]):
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
        return idml.render_pdf(idml.read_layout(idmlpackage.read_upload(data).idml), markers=True)
    raise UnsupportedInput(f"Unknown kind {kind}")
