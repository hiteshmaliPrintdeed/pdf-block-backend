"""FastAPI surface the UI clone drives. Thin: it mints presigned URLs, stores state, and enqueues
Celery tasks. All heavy work runs in the worker.

Run:  uvicorn pdfblock.api:app --port 8070 --reload
"""

from __future__ import annotations

import datetime
import logging
import re
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from typing import Optional

from . import blank, classify, fontlib, fontresolve, idmlpackage, jobstore, ocr, processing, storage
from . import shadows
from .config import get_settings
from .contracts import ContentRole, DetectedBlock, Document, ExportJob, FontAsset, PagePreview, Rect
from .fonts import InvalidFont, validate_stored_font
from .ingest import UnsupportedInput, detect_kind, normalize_to_pdf
from .tasks import (artwork_pdf_key, check_artwork_pdf, export_document, idml_layout, missing_link_blocks,
                    process_document, rebuild_substrate, refresh_idml_positions)

log = logging.getLogger(__name__)

app = FastAPI(title="PDF Block Builder API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    try:
        storage.ensure_bucket()
    except Exception:  # noqa: BLE001
        pass


@app.get("/health")
def health() -> dict:
    return {"ok": True}


# ── documents ──────────────────────────────────────────────────────────────
class CreateDocumentReq(BaseModel):
    filename: str


@app.post("/documents")
def create_document(req: CreateDocumentReq) -> dict:
    from .ingest import detect_kind

    doc_id = uuid.uuid4().hex[:12]
    kind = detect_kind(req.filename, b"")
    input_key = f"documents/{doc_id}/input/{req.filename}"
    doc = Document(id=doc_id, filename=req.filename, kind=kind, input_key=input_key)
    jobstore.save_document(doc)
    return {"document_id": doc_id, "upload": {"method": "PUT", "url": storage.presigned_put(input_key)}}


_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


class CreateBlankDocumentReq(BaseModel):
    """A blank ("start from scratch") document. Sizes are the TRIM size in PDF points; the bleed is
    added on every side (``blank.build_blank_pdf``)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80, description="Document name; stored as <name>.pdf")
    width_pt: float = Field(ge=36, le=3600, description="Trim width in PDF points")
    height_pt: float = Field(ge=36, le=3600, description="Trim height in PDF points")
    pages: int = Field(ge=1, le=20, description="Number of blank pages")
    bleed_pt: float = Field(ge=0, le=36, description="Bleed on every side in PDF points")

    @field_validator("name")
    @classmethod
    def _safe_filename(cls, v: str) -> str:
        stem = v.strip()
        if stem.lower().endswith(".pdf"):
            stem = stem[:-4]
        stem = _UNSAFE_FILENAME_CHARS.sub("_", stem).strip("._-")
        if not stem:
            raise ValueError("name must contain at least one letter or digit")
        return f"{stem}.pdf"


@app.post("/documents/blank")
def create_blank_document(req: CreateBlankDocumentReq) -> dict:
    doc_id = uuid.uuid4().hex[:12]
    pdf = blank.build_blank_pdf(req.width_pt, req.height_pt, req.pages, req.bleed_pt)
    input_key = f"documents/{doc_id}/input/{req.name}"
    storage.put_bytes(input_key, pdf, "application/pdf")
    doc = Document(id=doc_id, filename=req.name, kind="pdf", origin="scratch", input_key=input_key)
    jobstore.save_document(doc)
    process_document.delay(doc_id)
    return _document_view(doc)


@app.post("/documents/{doc_id}/ingested")
def document_ingested(doc_id: str) -> Document:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    process_document.delay(doc_id)
    return doc


def _document_view(doc: Document) -> dict:
    data = doc.model_dump()
    data["preview_urls"] = [
        {"page": p.page, "url": storage.presigned_get(p.key), "width_px": p.width_px, "height_px": p.height_px}
        for p in doc.previews
    ]
    return data


@app.get("/documents/{doc_id}")
def get_document(doc_id: str) -> dict:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    return _document_view(doc)


# Which stored PDF backs each lazily-rendered comparison variant.
_VARIANT_SOURCE = {"cleaned": "substrate_key", "personalized": "block_pdf_key"}


def _render_variant_page(doc: Document, variant: str, page: int) -> Optional[PagePreview]:
    """Render + cache one page of a comparison variant on first view (lazy). Returns None if the source
    PDF for the variant does not exist yet (no export has produced it)."""
    src_key = getattr(doc, _VARIANT_SOURCE[variant], None)
    if not src_key:
        return None
    try:
        pdf_bytes = storage.get_bytes(src_key)
    except Exception:
        return None
    dpi = get_settings().preview_dpi
    png, w, h = processing.render_page_png(pdf_bytes, page, dpi)
    key = f"documents/{doc.id}/{variant}_p{page}.png"
    storage.put_bytes(key, png, "image/png")
    pv = PagePreview(page=page, width_px=w, height_px=h, key=key, dpi=dpi)
    doc.variant_previews.setdefault(variant, []).append(pv)
    jobstore.save_document(doc)
    return pv


@app.get("/documents/{doc_id}/preview")
def document_preview(doc_id: str, page: int = 0, variant: str = "original") -> dict:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    if variant == "original":
        pv = next((p for p in doc.previews if p.page == page), None)
    else:
        if variant not in _VARIANT_SOURCE:
            raise HTTPException(422, f"unknown variant {variant}")
        pv = next((p for p in doc.variant_previews.get(variant, []) if p.page == page), None)
        if pv is None:
            pv = _render_variant_page(doc, variant, page)  # lazy render + cache on first view
    if pv is None:
        raise HTTPException(404, f"preview not ready (variant={variant})")
    return {"url": storage.presigned_get(pv.key), "width_px": pv.width_px, "height_px": pv.height_px,
            "variant": variant}


class SaveBlocksReq(BaseModel):
    blocks: list[DetectedBlock]


def _cleanup_signature(blocks: list[DetectedBlock]) -> frozenset:
    """What the cleaned substrate depends on: the exported/protected set at each block's frozen
    origin_rect. Unchanged by a move/resize of ``rect`` (cleanup runs at origin_rect), so comparing
    this before/after a save tells us whether the substrate must be rebuilt. An absorbed baked shadow
    is erased whenever its parent is exported, so that membership is part of the signature too."""
    erased_shadows = shadows.shadow_cleanup_ids(blocks)
    out = set()
    for b in blocks:
        r = b.origin_rect or b.rect
        out.add((b.id, bool(b.exported), bool(b.protected), b.id in erased_shadows,
                 round(r.x, 1), round(r.y, 1), round(r.w, 1), round(r.h, 1)))
    return frozenset(out)


def _invalidate_cleaned(doc: Document) -> None:
    """Drop the cleaned substrate + its cached previews so a background rebuild regenerates them
    (the caller enqueues ``rebuild_substrate`` after saving)."""
    doc.substrate_key = None
    doc.variant_previews.pop("cleaned", None)
    doc.variant_previews.pop("personalized", None)
    doc.block_pdf_key = None


_MIN_BLOCK_DIM_PT = 2.0  # smallest allowed block side (pt) — never persist a zero/negative box


def _clamp_rect(r: Rect, page_w: float, page_h: float) -> Rect:
    """Keep a block box valid and on-page: positive min size, non-negative origin, inside the media box.

    The frontend clamps too (``clampRect``); this is the server-side guard so a bad or crafted client
    can never persist an off-page or zero/negative rect. Uses the same page ``width_pt``/``height_pt``
    the UI uses for its pt⇄% conversion, so both ends agree on bounds.
    """
    w = min(max(r.w, _MIN_BLOCK_DIM_PT), page_w)
    h = min(max(r.h, _MIN_BLOCK_DIM_PT), page_h)
    x = min(max(r.x, 0.0), max(page_w - w, 0.0))
    y = min(max(r.y, 0.0), max(page_h - h, 0.0))
    return Rect(x=x, y=y, w=w, h=h)


def _is_confirmed_shadow_layer(b: DetectedBlock) -> bool:
    """An absorbed shadow layer (High, or staff chose Use as shadow) — not a possible-shadow candidate,
    which stays a visible, movable block until staff decide."""
    return (b.content_role == "text_shadow" and b.shadow_of is not None
            and shadows.REVIEW_REASON not in b.review_reasons)


def _keep_shadow_fields(b: DetectedBlock, before: Optional[DetectedBlock]) -> None:
    """A client that predates ``blur``/``source_detail`` sends a shadow without them; keep the stored
    values instead of resetting them to their defaults."""
    if b.shadow is None or before is None or before.shadow is None:
        return
    sent = b.shadow.model_fields_set
    kept = {f: getattr(before.shadow, f) for f in ("blur", "source_detail") if f not in sent}
    if kept:
        b.shadow = b.shadow.model_copy(update=kept)


@app.put("/documents/{doc_id}/blocks")
def save_blocks(doc_id: str, req: SaveBlocksReq) -> dict:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    before_sig = _cleanup_signature(doc.blocks)
    prior = {b.id: b for b in doc.blocks}
    for b in req.blocks:
        # Freeze cleanup geometry: keep origin_rect at the detected position even if the client
        # dropped it, so moving/resizing rect never shifts where the original placeholder is removed.
        if b.origin_rect is None and b.id in prior:
            b.origin_rect = prior[b.id].origin_rect or prior[b.id].rect
        if b.id in prior:
            b.source_ref = prior[b.id].source_ref
            b.extra_origin_rects = prior[b.id].extra_origin_rects
        _keep_shadow_fields(b, prior.get(b.id))
        if _is_confirmed_shadow_layer(b):
            # an absorbed shadow layer belongs to its field's artwork, not to the canvas: it never
            # moves, whatever geometry a (stale) client sends for it
            if b.id in prior and prior[b.id].origin_rect is not None:
                b.origin_rect = prior[b.id].origin_rect
            b.rect = b.origin_rect or b.rect
        # Server-side geometry validation (both-ends invariant).
        if 0 <= b.page < len(doc.pages):
            pb = doc.pages[b.page]
            if pb.width_pt and pb.height_pt:
                b.rect = _clamp_rect(b.rect, pb.width_pt, pb.height_pt)
    doc.blocks = req.blocks
    doc.protected_regions = classify.protected_regions_for(doc.blocks)
    # A move/resize changes OPS placement (rect) but not the cleaned substrate (cleanup runs at the
    # frozen origin_rect), so only the personalized variant + injected PDF go stale — drop those so a
    # later export/Compare re-injects at the new geometry; the cleaned preview stays valid.
    doc.variant_previews.pop("personalized", None)
    doc.block_pdf_key = None
    if _cleanup_signature(doc.blocks) != before_sig:
        # The cleaned set changed (e.g. "Export to OPS" toggled) → the substrate is stale. Drop it +
        # its cleaned preview and rebuild in the background so the editor backdrop catches up.
        doc.substrate_key = None
        doc.variant_previews.pop("cleaned", None)
        jobstore.save_document(doc)
        rebuild_substrate.delay(doc_id)
    else:
        jobstore.save_document(doc)
    return {"saved": len(req.blocks)}


# ── content-role override / reset (S4: reversible, recomputed from the immutable original) ───────────
class ReclassifyReq(BaseModel):
    content_role: ContentRole
    editable: Optional[bool] = None   # override the role's default editability
    protected: Optional[bool] = None  # override the role's default protection


def _apply_role(b: DetectedBlock, role: str, editable: Optional[bool], protected: Optional[bool],
                *, overridden: bool) -> None:
    de, dp, drev = classify.role_defaults(role)
    b.content_role = role
    b.editable = de if editable is None else editable
    b.protected = dp if protected is None else protected
    # back to what was detected: a picture found in the artwork starts switched off
    b.exported = b.editable and (overridden or classify.DETECTED_PICTURE not in b.issues)
    b.role_overridden = overridden
    b.role_confidence = 1.0 if overridden else b.role_confidence
    # a resolved override clears the review flag it carried; an explicit manual_review keeps it
    b.requires_review = drev
    if not drev and "uncertain_brand_vs_field" in b.review_reasons:
        b.review_reasons.remove("uncertain_brand_vs_field")


def _find_block(doc: Document, block_id: str) -> DetectedBlock:
    b = next((x for x in doc.blocks if x.id == block_id), None)
    if b is None:
        raise HTTPException(404, "block not found")
    return b


@app.patch("/documents/{doc_id}/blocks/{block_id}")
def reclassify_block(doc_id: str, block_id: str, req: ReclassifyReq) -> dict:
    """Manually set a block's content role. The original artwork is immutable and cleanup always
    regenerates from it, so this only updates the role + protected regions; the next export reflects it.
    """
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    b = _find_block(doc, block_id)
    if b.detected_role is None:
        b.detected_role = b.content_role
    _apply_role(b, req.content_role, req.editable, req.protected, overridden=True)
    doc.protected_regions = classify.protected_regions_for(doc.blocks)
    _invalidate_cleaned(doc)  # role/protection change alters the cleaned set → rebuild the substrate
    jobstore.save_document(doc)
    rebuild_substrate.delay(doc_id)
    return _document_view(doc)


@app.post("/documents/{doc_id}/blocks/{block_id}/reset")
def reset_block(doc_id: str, block_id: str) -> dict:
    """Revert a block to the role the detector assigned (undo a manual override)."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    b = _find_block(doc, block_id)
    role = b.detected_role or b.content_role or "dynamic_text"
    _apply_role(b, role, None, None, overridden=False)
    doc.protected_regions = classify.protected_regions_for(doc.blocks)
    _invalidate_cleaned(doc)
    jobstore.save_document(doc)
    rebuild_substrate.delay(doc_id)
    return _document_view(doc)


@app.post("/documents/{doc_id}/blocks/reset")
def reset_all_blocks(doc_id: str) -> dict:
    """Restore every block to its detected role (restore original artwork / clear all overrides)."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    for b in doc.blocks:
        if b.role_overridden and b.detected_role:
            _apply_role(b, b.detected_role, None, None, overridden=False)
    doc.protected_regions = classify.protected_regions_for(doc.blocks)
    _invalidate_cleaned(doc)
    jobstore.save_document(doc)
    rebuild_substrate.delay(doc_id)
    return _document_view(doc)


# ── optional clean background ───────────────────────────────────────────────
class CleanBackgroundReq(BaseModel):
    filename: str


@app.post("/documents/{doc_id}/clean-background")
def create_clean_background(doc_id: str, req: CleanBackgroundReq) -> dict:
    """Optional: begin an upload of a text-free version of the artwork. When supplied and validated,
    the export injects blocks straight onto it (no masking). The app works without it."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    key = f"documents/{doc_id}/clean_background/{req.filename}"
    doc.clean_background_key = key
    doc.clean_background_ok = False
    jobstore.save_document(doc)
    return {"upload": {"method": "PUT", "url": storage.presigned_put(key)}}


@app.post("/documents/{doc_id}/clean-background/registered")
def register_clean_background(doc_id: str) -> dict:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    if not doc.clean_background_key:
        raise HTTPException(404, "no clean background uploaded for this document")
    if not doc.normalized_key:
        raise HTTPException(409, "document not analyzed yet")
    raw = storage.get_bytes(doc.clean_background_key)
    kind = detect_kind(doc.clean_background_key.rsplit("/", 1)[-1], raw)
    if kind == "idml":
        raise HTTPException(422, "clean background must be a PDF or PDF-compatible AI, not IDML")
    try:
        clean_pdf = normalize_to_pdf(kind, raw)
    except UnsupportedInput as e:
        raise HTTPException(422, str(e)) from e
    work = storage.get_bytes(doc.normalized_key)
    cfg = get_settings()
    exported = [b for b in doc.blocks if b.exported]
    ok, reason = processing.validate_clean_background(
        work, clean_pdf, exported, cfg.clean_bg_align_tol, cfg.clean_bg_diff_max,
    )
    if ok:
        norm_key = f"documents/{doc_id}/clean_background/normalized.pdf"
        storage.put_bytes(norm_key, clean_pdf, "application/pdf")
        doc.clean_background_key = norm_key
    doc.clean_background_ok = ok
    jobstore.save_document(doc)
    if not ok:
        raise HTTPException(422, f"clean background rejected: {reason}")
    return {"ok": True, "clean_background_key": doc.clean_background_key}


# ── optional shadow source: the Illustrator file a PDF was made from ───────
_SHADOW_SOURCE_SIZE_TOL_PT = 1.0


class ShadowSourceReq(BaseModel):
    filename: str = Field(min_length=1, max_length=255)


@app.post("/documents/{doc_id}/shadow-source")
def create_shadow_source(doc_id: str, req: ShadowSourceReq) -> dict:
    """Optional: begin an upload of the ``.ai`` file a PDF was made from. Once registered, its exact
    shadow settings are copied onto the PDF's fields; its artwork is never used."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    if doc.kind != "pdf":
        raise HTTPException(422, "only a PDF document takes its shadows from an Illustrator file")
    filename = _UNSAFE_FILENAME_CHARS.sub("_", req.filename).strip("._-")
    if not filename.lower().endswith(".ai"):
        raise HTTPException(422, "the shadow source must be an Illustrator (.ai) file")
    doc.shadow_source_key = f"documents/{doc_id}/shadow_source/{filename}"
    jobstore.save_document(doc)
    return {"upload": {"method": "PUT", "url": storage.presigned_put(doc.shadow_source_key)}}


@app.post("/documents/{doc_id}/shadow-source/registered")
def register_shadow_source(doc_id: str) -> dict:
    """Copy the uploaded ``.ai`` file's shadows onto the fields lying where its texts are
    (:func:`shadows.copy_shadows`). Returns the document plus ``shadow_match``: fields ``matched`` and
    shadows ``updated``. 422 when the file can't be read or its pages differ from the document's."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    if not doc.shadow_source_key:
        raise HTTPException(404, "no shadow source uploaded for this document")
    if doc.status != "ready":
        raise HTTPException(409, "document not analyzed yet")
    try:
        source_pdf = normalize_to_pdf("ai", storage.get_bytes(doc.shadow_source_key))
        _, pages = processing.analyze(source_pdf)
        source_blocks, _ = processing.detect_blocks(source_pdf, fontlib.widths)
    except UnsupportedInput as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        log.exception("shadow source of %s not readable", doc_id)
        raise HTTPException(422, "the Illustrator file could not be read") from e
    same_size = len(pages) == len(doc.pages) and all(
        abs(a.width_pt - b.width_pt) <= _SHADOW_SOURCE_SIZE_TOL_PT
        and abs(a.height_pt - b.height_pt) <= _SHADOW_SOURCE_SIZE_TOL_PT for a, b in zip(pages, doc.pages))
    if not same_size:
        raise HTTPException(422, "the Illustrator file's pages don't match this document's")
    doc = jobstore.get_document(doc_id) or doc  # detection took a while: apply to the latest blocks
    matched, updated = shadows.copy_shadows(doc.blocks, source_blocks)
    if updated:
        doc.variant_previews.pop("personalized", None)
        doc.block_pdf_key = None
        jobstore.save_document(doc)
    return {**_document_view(doc), "shadow_match": {"matched": matched, "updated": updated}}


# ── optional artwork: the PDF exported from InDesign for an IDML ────────────
def _artwork_upload_key(doc_id: str) -> str:
    return f"documents/{doc_id}/artwork/upload.pdf"


def _idml_document(doc_id: str) -> Document:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    if doc.kind != "idml":
        raise HTTPException(422, "only an IDML document takes its artwork from a PDF")
    if doc.status not in ("ready", "failed"):
        raise HTTPException(409, "document not analyzed yet")
    return doc


@app.post("/documents/{doc_id}/artwork-pdf")
def create_artwork_pdf(doc_id: str) -> dict:
    """Optional: begin an upload of the PDF exported from InDesign. An IDML only links to its pictures;
    the PDF contains them."""
    _idml_document(doc_id)
    return {"upload": {"method": "PUT", "url": storage.presigned_put(_artwork_upload_key(doc_id))}}


@app.post("/documents/{doc_id}/artwork-pdf/registered")
def register_artwork_pdf(doc_id: str) -> dict:
    """Use the uploaded PDF as the artwork and detect the fields again (edits are replaced). 422 with the
    reason when the PDF is not this document's; the document is then left as it was."""
    doc = _idml_document(doc_id)
    key = _artwork_upload_key(doc_id)
    if not storage.exists(key):
        raise HTTPException(404, "no PDF uploaded for this document")
    try:
        layout = idml_layout(idmlpackage.read_upload(storage.get_bytes(doc.input_key)))
    except ValueError as e:     # InvalidPackage / InvalidIdml carry a message for the user
        raise HTTPException(422, str(e)) from e
    reason, _pdf, _pages, _blocks = check_artwork_pdf(layout, storage.get_bytes(key))
    if reason is not None:
        raise HTTPException(422, f"PDF not used: {reason}")
    doc.artwork_pdf_key = artwork_pdf_key(doc_id)
    storage.put_bytes(doc.artwork_pdf_key, storage.get_bytes(key), "application/pdf")
    doc.status = "uploaded"
    jobstore.save_document(doc)
    process_document.delay(doc_id)
    return _document_view(doc)


# ── export ─────────────────────────────────────────────────────────────────
@app.post("/documents/{doc_id}/export")
def start_export(doc_id: str) -> dict:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    if doc.status != "ready":
        raise HTTPException(409, f"document not ready (status={doc.status})")
    # Synchronous pre-gate (S2): unresolved classifications are known before cleanup runs — refuse now so
    # the UI can surface them immediately. Cleanup-time failures are gated again in the worker.
    pre_blocked = [
        {"block_id": b.id, "name": b.name,
         "reasons": (b.review_reasons or ["requires_review"])}
        for b in doc.blocks
        if b.content_role == "manual_review" or shadows.review_blocks_export(b, doc.blocks)
    ]
    # Font gate: re-resolve against the current library (a just-uploaded font should unblock) and refuse
    # the export while any required font is unsatisfied, naming each missing font.
    _resolve_doc_fonts(doc)
    pre_blocked += [
        {"block_id": r.key, "name": r.display_name, "reasons": ["missing font"] + r.reasons}
        for r in doc.font_requirements
        if r.status != "satisfied"
    ]
    pre_blocked += [b.model_dump() for b in missing_link_blocks(doc)]
    if pre_blocked:
        raise HTTPException(409, detail={
            "error": f"{len(pre_blocked)} item(s) must be fixed before export",
            "blocked": pre_blocked,
        })
    job = ExportJob(id=uuid.uuid4().hex[:12], document_id=doc_id)
    jobstore.save_export(job)
    export_document.delay(job.id)
    return {"job_id": job.id}


@app.get("/exports/{job_id}")
def get_export(job_id: str) -> dict:
    job = jobstore.get_export(job_id)
    if job is None:
        raise HTTPException(404, "export not found")
    data = job.model_dump()
    data["download_url"] = storage.presigned_get(job.result_key) if job.result_key else None
    return data


# ── fonts ──────────────────────────────────────────────────────────────────
class CreateFontReq(BaseModel):
    filename: str


@app.post("/fonts")
def create_font(req: CreateFontReq) -> dict:
    font_id = uuid.uuid4().hex[:12]
    upload_key = f"fonts/uploads/{font_id}/{req.filename}"
    # stash the upload key on a placeholder so /registered knows where to read it
    jobstore._r().set(f"fontupload:{font_id}", upload_key)  # noqa: SLF001
    return {"font_id": font_id, "upload": {"method": "PUT", "url": storage.presigned_put(upload_key)}}


@app.post("/fonts/{font_id}/registered")
def register_font(font_id: str) -> FontAsset:
    upload_key = jobstore._r().get(f"fontupload:{font_id}")  # noqa: SLF001
    if not upload_key:
        raise HTTPException(404, "no pending upload for this font id")
    try:
        return fontlib.add_font(storage.get_bytes(upload_key), font_id)
    except InvalidFont as e:
        raise HTTPException(422, str(e)) from e


@app.get("/fonts")
def list_fonts() -> list[FontAsset]:
    return jobstore.list_fonts()


@app.get("/fonts/validate")
def validate_library() -> list[dict]:
    """Fetch each library FontAsset from S3 and run the integrity check, persisting the verdict.

    Reports readable (valid) vs corrupt (invalid, with reasons) vs missing-in-S3.
    """
    report: list[dict] = []
    for font in jobstore.list_fonts():
        try:
            data = storage.get_bytes(font.key)
            ok, reasons = validate_stored_font(data)
        except Exception:  # noqa: BLE001
            ok, reasons = False, ["missing_in_s3"]
        font.valid = ok
        font.validation_reasons = reasons
        font.validated_at = datetime.datetime.now(datetime.UTC).isoformat()
        jobstore.save_font(font)
        report.append({"id": font.id, "family": font.family, "valid": ok, "reasons": reasons})
    return report


@app.get("/fonts/{font_id}")
def get_font(font_id: str) -> dict:
    font = jobstore.get_font(font_id)
    if font is None:
        raise HTTPException(404, "font not found")
    data = font.model_dump()
    data["download_url"] = storage.presigned_get(font.key)
    return data


# ── document font requirements ───────────────────────────────────────────────
def _resolve_doc_fonts(doc: Document) -> None:
    """Re-run font resolution for a document against the current library and update readiness."""
    if not doc.normalized_key:
        raise HTTPException(409, "document not analyzed yet")
    pdf_bytes = storage.get_bytes(doc.normalized_key)
    doc.font_requirements = fontresolve.resolve_requirements(
        doc, pdf_bytes, jobstore.list_fonts(), lambda fa: storage.get_bytes(fa.key)
    )
    doc.fonts_ready = all(r.status == "satisfied" for r in doc.font_requirements)
    refreshed = False
    try:
        refreshed = refresh_idml_positions(doc)
    except Exception:  # noqa: BLE001  (positions stay approximate, and the warning says so)
        log.exception("could not refresh the text positions of %s", doc.id)
    if refreshed:        # text that stays in the artwork is drawn with the new font too
        doc.block_pdf_key = None
        doc.substrate_key = None
        doc.variant_previews = {}
    jobstore.save_document(doc)
    if refreshed:
        rebuild_substrate.delay(doc.id)


@app.get("/documents/{doc_id}/fonts")
def get_document_fonts(doc_id: str) -> dict:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    return {
        "font_requirements": [r.model_dump() for r in doc.font_requirements],
        "fonts_ready": doc.fonts_ready,
    }


@app.post("/documents/{doc_id}/fonts/resolve")
def resolve_document_fonts(doc_id: str) -> dict:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    _resolve_doc_fonts(doc)
    return _document_view(doc)


class AssignFontReq(BaseModel):
    font_id: str


@app.post("/documents/{doc_id}/fonts/{req_key}/assign")
def assign_document_font(doc_id: str, req_key: str, req: AssignFontReq) -> dict:
    """Staff override: bind a library/uploaded font to a requirement and re-validate coverage."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    requirement = next((r for r in doc.font_requirements if r.key == req_key), None)
    if requirement is None:
        raise HTTPException(404, "font requirement not found")
    font = jobstore.get_font(req.font_id)
    if font is None:
        raise HTTPException(404, "font not found")
    try:
        data = storage.get_bytes(font.key)
    except Exception:  # noqa: BLE001
        requirement.status = "invalid"
        requirement.font_id = font.id
        requirement.reasons = ["missing_in_s3"]
        doc.fonts_ready = all(r.status == "satisfied" for r in doc.font_requirements)
        jobstore.save_document(doc)
        return _document_view(doc)
    if requirement.key == fontresolve.NO_FONT_KEY:     # these fields had no font at all: now they have one
        for b in doc.blocks:
            if b.id in requirement.block_ids:
                b.font = font.postscript_name or f"{font.family}-{font.style}"
        doc.block_pdf_key = None
        _resolve_doc_fonts(doc)
        return _document_view(doc)
    ok, reasons = validate_stored_font(data, requirement.required_chars)
    requirement.font_id = font.id
    requirement.assigned = True
    requirement.source = "uploaded" if font.source == "upload" else "library"
    if ok:
        requirement.status = "satisfied"
        requirement.reasons = []
    else:
        requirement.status = "invalid"
        requirement.reasons = reasons
    doc.fonts_ready = all(r.status == "satisfied" for r in doc.font_requirements)
    jobstore.save_document(doc)
    return _document_view(doc)


# ── text inside pictures ─────────────────────────────────────────────────────
@app.post("/documents/{doc_id}/find-text")
def find_text(doc_id: str) -> dict:
    """Read the text inside the document's pictures and add it as fields, none of them exported; existing
    fields are left as they are. Returns the document plus ``text_found``: how many were added."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    if doc.status != "ready" or not doc.normalized_key:
        raise HTTPException(409, "document not analyzed yet")
    if doc.kind == "idml":
        raise HTTPException(422, "an InDesign document's text is read from the file itself")
    if not ocr.available():
        raise HTTPException(503, "text recognition is not installed on the server")
    cfg = get_settings()
    found = processing.find_picture_text(storage.get_bytes(doc.normalized_key), doc.blocks, cfg.ocr_dpi,
                                         cfg.ocr_min_confidence)
    doc = jobstore.get_document(doc_id) or doc      # reading took a while: add to the latest fields
    if found:
        doc.blocks += found
        doc.protected_regions = classify.protected_regions_for(doc.blocks)
        jobstore.save_document(doc)
    return {**_document_view(doc), "text_found": len(found)}


# ── possible-shadow review (Track B) ─────────────────────────────────────────
class ShadowActionReq(BaseModel):
    action: shadows.ShadowAction  # "attach" (use as shadow) | "dismiss" (keep as artwork)


@app.post("/documents/{doc_id}/blocks/{block_id}/shadow")
def resolve_block_shadow(doc_id: str, block_id: str, req: ShadowActionReq) -> dict:
    """Resolve a medium-confidence detected shadow on a text block (its copy's id is accepted too).

    ``attach`` promotes it to the High path (the copy becomes an erased ``text_shadow``, the parent's
    shadow is enabled); ``dismiss`` keeps the copy as artwork and drops the suggestion. When that
    changes what cleanup erases, the substrate is invalidated and rebuilt like ``save_blocks`` does."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    _find_block(doc, block_id)
    try:
        changed = shadows.apply_shadow_action(doc, block_id, req.action)
    except LookupError as e:
        raise HTTPException(409, str(e)) from e
    doc.protected_regions = classify.protected_regions_for(doc.blocks)
    doc.variant_previews.pop("personalized", None)
    doc.block_pdf_key = None
    if changed:
        doc.substrate_key = None
        doc.variant_previews.pop("cleaned", None)
        jobstore.save_document(doc)
        rebuild_substrate.delay(doc_id)
    else:
        jobstore.save_document(doc)
    return _document_view(doc)
