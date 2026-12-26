"""Celery tasks: process a document (ingest→detect→preview) and export the OPS package.

The worker touches no DB: it reads/writes objects by storage key and document/job state in the
Redis jobstore. Swapping storage/jobstore for graphx's presigned claim/report is a localized change.
"""

from __future__ import annotations

import io
import logging
import zipfile

from . import blocks as blocks_mod
from . import classify, idml, ingest, jobstore, processing, storage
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

        # Diagnostic "cleaned" preview (allowed even when the export is gated — S2): render the substrate
        # so staff can inspect the repair in the comparison view before any ZIP is produced.
        try:
            dpi = get_settings().preview_dpi
            cleaned_pvs: list[PagePreview] = []
            for pidx in range(doc.page_count):
                png, w, h = processing.render_page_png(substrate, pidx, dpi)
                key = f"documents/{doc.id}/cleaned_p{pidx}.png"
                storage.put_bytes(key, png, "image/png")
                cleaned_pvs.append(PagePreview(page=pidx, width_px=w, height_px=h, key=key, dpi=dpi))
            doc.variant_previews["cleaned"] = cleaned_pvs
        except Exception:
            log.exception("cleaned preview render failed for export %s", export_id)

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
        if blocking:
            job.status = "blocked"
            job.blocked = blocking
            job.error = (f"export blocked: {len(blocking)} block(s) need review before export "
                         f"({', '.join(b.name for b in blocking[:8])})")
            jobstore.save_export(job)
            log.warning("export %s blocked by %d unresolved block(s)", export_id, len(blocking))
            return

        block_pdf = blocks_mod.inject_blocks(substrate, doc.blocks, page_heights)
        fonts = blocks_mod.extract_embedded_fonts(pdf_bytes)

        # "personalized" preview variant (blocks injected) for the comparison view
        try:
            dpi = get_settings().preview_dpi
            pers_pvs: list[PagePreview] = []
            for pidx in range(doc.page_count):
                png, w, h = processing.render_page_png(block_pdf, pidx, dpi)
                key = f"documents/{doc.id}/personalized_p{pidx}.png"
                storage.put_bytes(key, png, "image/png")
                pers_pvs.append(PagePreview(page=pidx, width_px=w, height_px=h, key=key, dpi=dpi))
            doc.variant_previews["personalized"] = pers_pvs
        except Exception:
            log.exception("personalized preview render failed for export %s", export_id)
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
