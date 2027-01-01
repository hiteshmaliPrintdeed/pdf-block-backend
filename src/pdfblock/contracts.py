"""Pure-Pydantic boundary shared by the API and the Celery worker.

Kept free of pypdf/pikepdf/Pillow imports so it can later be lifted into graphx's
``graphx_processing/contracts.py`` unchanged.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

DocStatus = Literal["uploaded", "ingesting", "detecting", "ready", "failed"]
ExportStatus = Literal["queued", "running", "ready", "failed", "blocked"]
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
    "vector_text", "clipping_text", "outlined_text", "raster_text", "hybrid_text", "idml_frame",
    "form_text", "manual"
]
# What the content is *for* (its print purpose), decided by classify.py from several signals. This is
# orthogonal to ``text_class`` (which says how the pixels/ops are structured): the role decides whether a
# block is an editable OPS field, a protected logo kept in the artwork, a shadow removed with its parent,
# or something that needs a human. ``manual_review`` means the classifier was not confident enough.
ContentRole = Literal[
    "dynamic_text",    # a customer-editable text field → OPS block, placeholder cleaned
    "dynamic_image",   # a customer-replaceable picture → OPS image block
    "static_text",     # fixed text kept as-is (not a field, not branding)
    "brand_wordmark",  # a brand name set as a wordmark → protected, preserved, not editable
    "logo",            # a logo mark → protected, preserved, not editable
    "text_shadow",     # a drop-shadow/stencil rendering of a text block → removed with its parent
    "decoration",      # decorative artwork → preserved
    "background",      # full-bleed background artwork → preserved
    "manual_review",   # classifier not confident → needs a human before export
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


class TextShadow(BaseModel):
    """A drop shadow drawn under a text block's (customer) text.

    Offsets are PDF points in the designer frame (top-left origin, +y down — same as ``Rect``).
    Exported to OPS as the PDFlib ``shadow`` text property, which is opaque: ``opacity`` is
    approximated at export by pre-blending the color toward the local background (see shadows.py).
    """

    enabled: bool = True
    color: Color = Field(default_factory=lambda: Color(space="rgb", values=[0.0, 0.0, 0.0]))
    offset_x: float = 1.0   # pt, + = right
    offset_y: float = 1.0   # pt, + = down
    opacity: float = Field(0.5, ge=0.0, le=1.0)
    source: Literal["detected", "manual"] = "manual"
    confidence: float = 1.0  # detection score; < 0.8 ⇒ a disabled suggestion awaiting review
    # Softness in pt. Shown in the editor only: a PDFlib Block shadow can't blur, so OPS prints it sharp.
    blur: float = Field(0.0, ge=0.0)
    # Where a detected shadow's values came from: Illustrator's own effect settings, measured from
    # the baked shadow artwork, or read back from an existing OPS block.
    source_detail: Optional[Literal["illustrator", "measured", "ops"]] = None


class ProtectedRegion(BaseModel):
    """A page region that cleanup must not alter (logo/vehicle/face/brand art). PDF points, top-left."""

    page: int
    rect: Rect
    kind: str = "artwork"   # artwork|logo|image|face|manual — informational
    reason: str = ""
    block_id: Optional[str] = None  # the block this region was seeded from (so overrides can recompute it)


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
    # Where the rest of the field's text was printed, when the artwork broke one e-mail or web address
    # across two lines. Cleanup removes it together with the text at origin_rect.
    extra_origin_rects: list[Rect] = Field(default_factory=list)
    text_class: Optional[TextClass] = None  # structural class decided by analysis.classify_block
    # Print purpose decided by classify.py (orthogonal to text_class). Drives editability/protection.
    content_role: Optional[ContentRole] = None
    role_confidence: float = 0.0            # 0..1 confidence in content_role (low ⇒ requires_review)
    protected: bool = False                 # artwork that must be preserved (logo/brand) — never cleaned
    editable: bool = True                   # exposed to OPS as a customer-editable field
    # The role the detector/classifier assigned, before any manual override. Lets the UI "reset to
    # detected role" and lets re-exports start from the detector's decision, not a prior override.
    detected_role: Optional[ContentRole] = None
    role_overridden: bool = False           # a human changed content_role away from detected_role
    issues: list[str] = Field(default_factory=list)
    cleanup: Optional[str] = None  # cleanup method the export applied: remove|inpaint|clean_bg|flag|none
    cleanup_confidence: float = 1.0        # 0..1 confidence the cleanup was clean (low ⇒ review)
    requires_review: bool = False          # the export could not clean this block safely on its own
    review_reasons: list[str] = Field(default_factory=list)  # human-readable reasons review is needed
    # IDML only: the text line this field came from. It never changes, so the re-rendered background can
    # leave the line out wherever the field was moved to.
    source_ref: Optional[str] = None
    # Drop shadow drawn under this (text) block's customer text — detected from the artwork or set by
    # staff. None ⇒ no shadow. A medium-confidence detection is stored here with enabled=False.
    shadow: Optional[TextShadow] = None
    # On a ``text_shadow`` block: the id of the text block it is the baked shadow of (erased with it).
    shadow_of: Optional[str] = None


class FontRequirement(BaseModel):
    """One font an editable-text group needs, and whether the server can supply a full, covering font.

    ``key`` is a URL-safe normalized identity slug (``family__style``) and is exactly what
    ``POST /documents/{id}/fonts/{req_key}/assign`` accepts. ``required_chars`` is the union of the
    characters across the group's block text plus a baseline personalization set; coverage is checked
    live against font bytes, never stored per-character.
    """

    key: str
    display_name: str
    block_ids: list[str] = Field(default_factory=list)
    required_chars: str = ""
    status: Literal["satisfied", "missing", "invalid"] = "missing"
    source: Literal["embedded_full", "library", "uploaded", "none"] = "none"
    font_id: Optional[str] = None
    assigned: bool = False      # staff chose ``font_id``; resolving again keeps that choice
    reasons: list[str] = Field(default_factory=list)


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
    origin: Literal["upload", "scratch"] = "upload"  # scratch = a blank page built by POST /documents/blank
    status: DocStatus = "uploaded"
    input_key: str
    normalized_key: Optional[str] = None  # the working PDF (ai/idml normalized to pdf)
    clean_background_key: Optional[str] = None  # optional text-free artwork (PDF); injected onto directly
    clean_background_ok: bool = False           # set once the clean background passed alignment validation
    # optional Illustrator file this PDF was made from; its exact shadow settings were copied onto the fields
    shadow_source_key: Optional[str] = None
    # IDML only: the PDF exported from InDesign, used as the artwork (from the package, or attached later)
    artwork_pdf_key: Optional[str] = None
    # IDML only: linked pictures nobody supplied. They would be missing in print, so they block the export.
    missing_links: list[str] = Field(default_factory=list)
    page_count: int = 0
    pages: list[PageBox] = Field(default_factory=list)
    # pages with a picture on them, whose text can be read on request (None: from before this was recorded)
    picture_pages: Optional[list[int]] = None
    blocks: list[DetectedBlock] = Field(default_factory=list)
    previews: list[PagePreview] = Field(default_factory=list)
    # Extra render variants for the staff before/after comparison view, keyed by variant name
    # ("cleaned" = the substrate after placeholder removal/repair; "personalized" = blocks injected).
    # "original" is served from ``previews``. The export task stores the source PDFs below; the preview
    # endpoint renders + caches each page's PNG here lazily on first view (cleared on every re-export).
    variant_previews: dict[str, list[PagePreview]] = Field(default_factory=dict)
    substrate_key: Optional[str] = None   # cleaned artwork PDF (source for the "cleaned" variant)
    block_pdf_key: Optional[str] = None   # blocks-injected PDF (source for the "personalized" variant)
    # Artwork that must never be inpainted (logos, vehicles, faces, brand art), in PDF points, top-left
    # origin, keyed by page via ``page``. A cleanup mask that touches one of these forces manual review.
    protected_regions: list["ProtectedRegion"] = Field(default_factory=list)
    # Required fonts for the editable-text blocks and whether the server can supply a full, covering
    # font for every one (resolved after detection and re-resolved on each font upload). The export is
    # hard-blocked until ``fonts_ready``. Defaults ready so a doc with no editable-text fonts, or whose
    # fonts are all embedded-full / library-matched, exports with no prompt.
    font_requirements: list["FontRequirement"] = Field(default_factory=list)
    fonts_ready: bool = True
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
    # Integrity validation of the stored object (fonttools opens, glyph_count>0, unitsPerEm>0), set on
    # register and refreshed by GET /fonts/validate. Coverage is checked live, not stored here.
    valid: bool = True
    validation_reasons: list[str] = Field(default_factory=list)
    validated_at: Optional[str] = None


class BlockedBlock(BaseModel):
    """One block that stops the export: a cleanup/classification that a human must resolve first."""

    block_id: str
    name: str
    reasons: list[str] = Field(default_factory=list)


class ExportJob(BaseModel):
    id: str
    document_id: str
    status: ExportStatus = "queued"
    result_key: Optional[str] = None  # the OPS zip
    error: Optional[str] = None
    # Set when status == "blocked": the unresolved blocks that stopped the export (never injected over a
    # placeholder that is still visible — S2). The UI lists these so staff can fix/reclassify, then retry.
    blocked: list[BlockedBlock] = Field(default_factory=list)
