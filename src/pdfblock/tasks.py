"""Celery tasks: process a document (ingest→detect→preview) and export the OPS package.

The worker touches no DB: it reads/writes objects by storage key and document/job state in the
Redis jobstore. Swapping storage/jobstore for graphx's presigned claim/report is a localized change.
"""

from __future__ import annotations

import io
import logging
import zipfile

from . import blocks as blocks_mod
from . import classify, fontresolve, idml, ingest, jobstore, processing, storage
from .celery_app import app
from .contracts import BlockedBlock, PagePreview
from .config import get_settings

log = logging.getLogger(__name__)


@app.task(name="pdfblock.process_document", queue="ingest")
def process_document(doc_id: str) -> None:
    doc = jobstore.get_document(doc_id)
    if doc is None:
        log.warning("process_document: unknown doc %s", doc_id)
        return
    try:
        doc.status = "ingesting"
        jobstore.save_document(doc)
        raw = storage.get_bytes(doc.input_key)
        pdf_bytes = ingest.normalize_to_pdf(doc.kind, raw)
        doc.normalized_key = f"documents/{doc_id}/normalized.pdf"
        storage.put_bytes(doc.normalized_key, pdf_bytes, "application/pdf")

        doc.status = "detecting"
        jobstore.save_document(doc)
        page_count, pages = processing.analyze(pdf_bytes)
        doc.page_count = page_count
        doc.pages = pages
        cfg = get_settings()
        if doc.kind == "idml":
            # IDML blocks come straight from the InDesign XML (accurate font/size/colour/rect),
            # not from re-detecting the rendered preview PDF.
            doc.blocks, doc.warnings = idml.detect_blocks(raw)
        else:
            doc.blocks, doc.warnings = processing.detect_blocks(
                pdf_bytes,
                enable_ocr=cfg.ocr_enabled,
                ocr_dpi=cfg.ocr_dpi,
                ocr_min_conf=cfg.ocr_min_confidence,
            )

        # Seed protected regions from the classified roles (logos/brands/uncertain), so cleanup never
        # removes or inpaints that artwork. Rebuilt from the current roles; the original is never mutated.
        doc.protected_regions = classify.protected_regions_for(doc.blocks)

        # Resolve each editable-text group's font against embedded fonts + the S3 library; the export is
        # hard-blocked until every requirement is satisfied.
        doc.font_requirements = fontresolve.resolve_requirements(
            doc, pdf_bytes, jobstore.list_fonts(), lambda fa: storage.get_bytes(fa.key)
        )
        doc.fonts_ready = all(r.status == "satisfied" for r in doc.font_requirements)

        dpi = get_settings().preview_dpi
        previews: list[PagePreview] = []
        for pidx in range(page_count):
            png, w, h = processing.render_page_png(pdf_bytes, pidx, dpi)
            key = f"documents/{doc_id}/preview_p{pidx}.png"
            storage.put_bytes(key, png, "image/png")
            previews.append(PagePreview(page=pidx, width_px=w, height_px=h, key=key, dpi=dpi))
        doc.previews = previews

        doc.status = "ready"
        doc.error = None
        jobstore.save_document(doc)
        log.info("document %s ready: %d pages, %d blocks", doc_id, page_count, len(doc.blocks))
    except Exception as e:  # noqa: BLE001
        log.exception("process_document failed for %s", doc_id)
        doc.status = "failed"
        doc.error = f"{type(e).__name__}: {e}"
        jobstore.save_document(doc)


@app.task(name="pdfblock.export_document", queue="export")
def export_document(export_id: str) -> None:
    job = jobstore.get_export(export_id)
    if job is None:
        return
    try:
        job.status = "running"
        jobstore.save_export(job)
        doc = jobstore.get_document(job.document_id)
        if doc is None or not doc.normalized_key:
            raise RuntimeError("document not ready for export")

        pdf_bytes = storage.get_bytes(doc.normalized_key)
        page_heights = [p.height_pt for p in doc.pages]
        cfg = get_settings()
        exported = [b for b in doc.blocks if b.exported]

        # Cleanup ladder — produce the clean substrate the OPS blocks inject onto, best-quality first:
        if doc.clean_background_key and doc.clean_background_ok:
            # 1) a validated clean-background artwork was supplied → inject directly, no masking.
            substrate = storage.get_bytes(doc.clean_background_key)
            for b in exported:
                b.cleanup = "clean_bg"
        elif doc.kind == "idml":
            # 3) IDML → re-render the background with the editable frames omitted (nothing to mask).
            raw = storage.get_bytes(doc.input_key)
            exclude = {idml._frame_key(b.page, b.rect.x, b.rect.y) for b in exported}  # noqa: SLF001
            substrate = idml.render_pdf(raw, exclude=exclude)
            for b in exported:
                b.cleanup = "clean_bg"
        else:
            # 2/4/5) structural per-glyph removal of editable/clipping text, glyph-level inpainting of
            # any baked residual, else flag for review (never a visible rectangle).
            substrate, cleanup_warnings = blocks_mod.clean_placeholders(
                pdf_bytes, doc.blocks, doc.pages,
                protected_regions=doc.protected_regions, dpi=float(cfg.cleanup_dpi),
            )
            for w in cleanup_warnings:
                log.info("export %s: %s", export_id, w)

        # Store the cleaned substrate PDF (cheap — bytes already in hand). The "cleaned" comparison preview
        # is rendered lazily from this on first view (S2 diagnostic), not eagerly on every export. Clearing
        # variant_previews invalidates any PNGs cached from a previous export of an older substrate.
        doc.substrate_key = f"documents/{doc.id}/substrate.pdf"
        storage.put_bytes(doc.substrate_key, substrate, "application/pdf")
        doc.block_pdf_key = None
        doc.variant_previews = {}

        # ── export gate (S2): never inject customer text over a placeholder that is still visible. A
        # block that could not be cleaned (requires_review) or whose classification is unresolved
        # (manual_review) blocks the whole ZIP until a human fixes/reclassifies it. A confirmed protected
        # logo does NOT block. Diagnostic previews already exist, so staff can see what failed.
        jobstore.save_document(doc)  # persist cleanup methods + review flags before gating
        blocking = [
            BlockedBlock(block_id=b.id, name=b.name,
                         reasons=(b.review_reasons or ["requires_review"]))
            for b in doc.blocks
            if b.requires_review or b.content_role == "manual_review"
        ]
        # Font gate (mirrors the sync pre-gate): re-resolve against the current library, then block the
        # whole ZIP while any required font is unsatisfied (missing full font / coverage gap).
        doc.font_requirements = fontresolve.resolve_requirements(
            doc, pdf_bytes, jobstore.list_fonts(), lambda fa: storage.get_bytes(fa.key)
        )
        doc.fonts_ready = all(r.status == "satisfied" for r in doc.font_requirements)
        jobstore.save_document(doc)
        blocking += [
            BlockedBlock(block_id=r.key, name=r.display_name, reasons=["missing font"] + r.reasons)
            for r in doc.font_requirements
            if r.status != "satisfied"
        ]
        if blocking:
            job.status = "blocked"
            job.blocked = blocking
            job.error = (f"export blocked: {len(blocking)} block(s) need review before export "
                         f"({', '.join(b.name for b in blocking[:8])})")
            jobstore.save_export(job)
            log.warning("export %s blocked by %d unresolved block(s)", export_id, len(blocking))
            return

        block_pdf = blocks_mod.inject_blocks(substrate, doc.blocks, page_heights)
        # Ship the resolved FULL font under each satisfied block's /fontname (embedded-full or the S3
        # library/uploaded font), so OPS resolves a full font for every editable block.
        fonts = fontresolve.build_font_set(
            doc, pdf_bytes, jobstore.list_fonts(), lambda fa: storage.get_bytes(fa.key)
        )

        # Store the injected PDF (cheap); the "personalized" comparison preview renders lazily from it.
        doc.block_pdf_key = f"documents/{doc.id}/block.pdf"
        storage.put_bytes(doc.block_pdf_key, block_pdf, "application/pdf")
        jobstore.save_document(doc)  # persist per-block cleanup method + any review flags

        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"{doc.filename.rsplit('.', 1)[0]}_block.pdf", block_pdf)
            for name, data in fonts.items():
                z.writestr(f"fonts/{name}.ttf", data)
            for pv in doc.previews:
                try:
                    z.writestr(f"previews/page_{pv.page}.png", storage.get_bytes(pv.key))
                except Exception:
                    pass
        result_key = f"exports/{export_id}/ops_package.zip"
        storage.put_bytes(result_key, zbuf.getvalue(), "application/zip")

        job.result_key = result_key
        job.status = "ready"
        job.error = None
        jobstore.save_export(job)
        log.info("export %s ready (%d fonts)", export_id, len(fonts))
    except Exception as e:  # noqa: BLE001
        log.exception("export_document failed for %s", export_id)
        job.status = "failed"
        job.error = f"{type(e).__name__}: {e}"
        jobstore.save_export(job)
