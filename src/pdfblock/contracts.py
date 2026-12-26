"""Pure-Pydantic boundary shared by the API and the Celery worker.

Kept free of pypdf/pikepdf/Pillow imports so it can later be lifted into graphx's
``graphx_processing/contracts.py`` unchanged.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

DocStatus = Literal["uploaded", "ingesting", "detecting", "ready", "failed"]
ExportStatus = Literal["queued", "running", "ready", "failed"]
BlockKind = Literal["text", "image"]
Fitting = Literal["asis", "shrink", "cutoff"]
Align = Literal["left", "center", "right", "justify"]
BlockSource = Literal["vector", "ocr"]  # how the block's text was found: live PDF text vs OCR of raster


class Color(BaseModel):
    space: Literal["cmyk", "rgb", "gray", "spot"] = "rgb"
    values: list[float] = Field(default_factory=list)  # 0..1 per channel
    spot_name: Optional[str] = None


class Rect(BaseModel):
    """Block box in PDF points, origin at the page's TOP-left (designer origin, y grows down)."""

    x: float
    y: float
    w: float
    h: float


class PageBox(BaseModel):
    media: Optional[list[float]] = None  # [llx, lly, urx, ury] in PDF points, bottom-left origin
    crop: Optional[list[float]] = None
    bleed: Optional[list[float]] = None
    trim: Optional[list[float]] = None
    art: Optional[list[float]] = None
    rotation: int = 0
    user_unit: float = 1.0
    width_pt: float = 0.0
    height_pt: float = 0.0


class DetectedBlock(BaseModel):
    id: str
    name: str                      # OPS placeholder slug
    kind: BlockKind
    page: int
    rect: Rect
    text: Optional[str] = None     # default value for text blocks
    font: Optional[str] = None
    size: Optional[float] = None
    color: Optional[Color] = None
    align: Align = "left"
    fitting: Fitting = "asis"
    rotation: float = 0.0
    exported: bool = True
    confidence: float = 1.0        # 0..1; low-confidence blocks are flagged for manual review
    source: BlockSource = "vector"  # "vector" = live PDF/IDML text, "ocr" = recovered from raster
    issues: list[str] = Field(default_factory=list)
    cleanup: Optional[str] = None  # cleanup method the export applied: remove|patch|clean_bg|flag|none


class PagePreview(BaseModel):
    page: int
    width_px: int
    height_px: int
    key: str                       # storage key of the PNG
    dpi: int


class Document(BaseModel):
    id: str
    filename: str
    kind: Literal["pdf", "ai", "idml"]
    status: DocStatus = "uploaded"
    input_key: str
    normalized_key: Optional[str] = None  # the working PDF (ai/idml normalized to pdf)
    clean_background_key: Optional[str] = None  # optional text-free artwork (PDF); injected onto directly
    clean_background_ok: bool = False           # set once the clean background passed alignment validation
    page_count: int = 0
    pages: list[PageBox] = Field(default_factory=list)
    blocks: list[DetectedBlock] = Field(default_factory=list)
    previews: list[PagePreview] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)  # non-fatal detection notes (e.g. rasterized text)
    error: Optional[str] = None


class FontAsset(BaseModel):
    id: str
    family: str
    style: str = "Regular"
    postscript_name: Optional[str] = None
    key: str                       # storage key of the normalized .ttf
    source: Literal["upload", "extracted"] = "upload"
    glyph_count: int = 0
    units_per_em: int = 0


class ExportJob(BaseModel):
    id: str
    document_id: str
    status: ExportStatus = "queued"
    result_key: Optional[str] = None  # the OPS zip
    error: Optional[str] = None
