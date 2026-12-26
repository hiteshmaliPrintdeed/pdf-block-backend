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
# How the placeholder's pixels/ops are structured, which decides the cleanup method (see analysis.py):
#   vector_text   — normal-fill show text (render mode 0/1/2); removed from the content stream
#   clipping_text — text used as a clip for a painted image/fill (mode 4–7); removed structurally
#   outlined_text — text converted to vector paths (no show ops); removed only when confidently matched
#   raster_text   — baked into a raster image (OCR-found); glyph-level inpainting of the covering image
#   hybrid_text   — clip/vector text AND a baked raster copy; structural removal then inpaint the residual
#   idml_frame    — an IDML text frame; excluded at re-render time
#   manual        — cannot be cleaned safely; flagged for manual review / clean-background input
TextClass = Literal[
    "vector_text", "clipping_text", "outlined_text", "raster_text", "hybrid_text", "idml_frame", "manual"
]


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


class ProtectedRegion(BaseModel):
    """A page region that cleanup must not alter (logo/vehicle/face/brand art). PDF points, top-left."""

    page: int
    rect: Rect
    kind: str = "artwork"   # artwork|logo|image|face|manual — informational
    reason: str = ""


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
    # The original placeholder box, frozen at detection. Cleanup ALWAYS removes/inpaints at origin_rect;
    # OPS placement + customer text use ``rect``. Moving/resizing a block in the UI changes ``rect`` only,
    # so it never shifts where the original placeholder is removed. None ⇒ not yet set (treat as == rect).
    origin_rect: Optional[Rect] = None
    text_class: Optional[TextClass] = None  # structural class decided by analysis.classify_block
    issues: list[str] = Field(default_factory=list)
    cleanup: Optional[str] = None  # cleanup method the export applied: remove|inpaint|clean_bg|flag|none
    cleanup_confidence: float = 1.0        # 0..1 confidence the cleanup was clean (low ⇒ review)
    requires_review: bool = False          # the export could not clean this block safely on its own
    review_reasons: list[str] = Field(default_factory=list)  # human-readable reasons review is needed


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
    # Artwork that must never be inpainted (logos, vehicles, faces, brand art), in PDF points, top-left
    # origin, keyed by page via ``page``. A cleanup mask that touches one of these forces manual review.
    protected_regions: list["ProtectedRegion"] = Field(default_factory=list)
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
