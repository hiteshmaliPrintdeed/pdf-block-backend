"""Celery tasks: process a document (ingest→detect→preview) and export the OPS package.

The worker touches no DB: it reads/writes objects by storage key and document/job state in the
Redis jobstore. Swapping storage/jobstore for graphx's presigned claim/report is a localized change.
"""

from __future__ import annotations

import io
import logging
import zipfile

from . import blocks as blocks_mod
from . import (classify, clipfix, fontlib, fontresolve, idml, idmlpackage, ingest, jobstore, processing,
               shadows, storage)
from .celery_app import app
from .contracts import BlockedBlock, PagePreview
from .config import get_settings

log = logging.getLogger(__name__)

# prefix of the warning naming a font that text staying in an IDML's artwork needs; it stops the export
FIXED_TEXT_FONT = "font missing for fixed text: "


def idml_layout(package: idmlpackage.Package) -> idml.Layout:
    """Lay out an InDesign upload with its own pictures and the library's fonts."""
    return idml.read_layout(package.idml, idml.Assets(links=package.links, font=fontlib.lookup))


def check_artwork_pdf(layout: idml.Layout, pdf: bytes):
    """Try a PDF exported from InDesign as the artwork. Returns (reason it can't be used or None,
    cleaned-up PDF, its pages, its fields with the IDML's exact styles)."""
    try:
        pdf_bytes, _ = clipfix.drop_invisible_paints(ingest.normalize_to_pdf("pdf", pdf))
        _, pages = processing.analyze(pdf_bytes)
        # whole lines, as the IDML has them
        blocks, _ = processing.detect_blocks(pdf_bytes, fontlib.widths, split_details=False)
    except Exception:  # noqa: BLE001  (pikepdf/pypdf/pdfium raise many types on a broken file)
        log.warning("artwork PDF not readable", exc_info=True)
        return "the PDF could not be read", b"", [], []
    reason = idml.match_pdf(layout, blocks, pages)
    if reason is None:
        idml.apply_to_pdf_blocks(layout, blocks, pages)
    return reason, pdf_bytes, pages, blocks


def refresh_idml_positions(doc) -> bool:
    """Place an IDML's text exactly once a font that was missing has arrived. Returns whether one did."""
    if doc.kind != "idml" or doc.artwork_pdf_key or not any(w.startswith(idml.APPROXIMATE) for w in doc.warnings):
        return False
    layout = idml_layout(idmlpackage.read_upload(storage.get_bytes(doc.input_key)))
    _blocks, now = idml.detect_blocks(layout)
    warnings = [w for w in doc.warnings if not w.startswith(idml.APPROXIMATE) or w in now]
    if warnings == doc.warnings:
        return False
    idml.reposition(layout, doc.blocks)
    doc.warnings = warnings
    return True


def artwork_pdf_key(doc_id: str) -> str:
    return f"documents/{doc_id}/artwork/artwork.pdf"


def _ingest_idml(doc, raw: bytes) -> bytes:
    """Set an InDesign document's fields, warnings and artwork; returns the PDF everything is drawn on."""
    package = idmlpackage.read_upload(raw)
    warnings = fontlib.add_missing(package.fonts)
    layout = idml_layout(package)
    candidates = ([("the attached PDF", storage.get_bytes(doc.artwork_pdf_key))] if doc.artwork_pdf_key
                  else package.pdfs)
    for name, pdf in candidates:
        reason, pdf_bytes, _pages, blocks = check_artwork_pdf(layout, pdf)
        if reason is None:
            # the PDF is the finished artwork, so what the IDML alone can't show no longer matters
            doc.artwork_pdf_key = artwork_pdf_key(doc.id)
            storage.put_bytes(doc.artwork_pdf_key, pdf_bytes, "application/pdf")
            doc.missing_links = []
            doc.blocks, doc.warnings = blocks, warnings
            return pdf_bytes
        warnings.append(f"{name} was not used as the artwork: {reason}")
    doc.artwork_pdf_key = None
    doc.missing_links = layout.missing_links
    doc.blocks, layout_warnings = idml.detect_blocks(layout)
    doc.warnings = warnings + layout_warnings
    return idml.render_pdf(layout, markers=True)


def missing_link_blocks(doc) -> list[BlockedBlock]:
    """The linked pictures nobody supplied, as reasons not to export (the card would print without them)."""
    if doc.clean_background_key and doc.clean_background_ok:
        return []     # the supplied background replaces the drawn one, pictures included
    return [BlockedBlock(block_id=f"link:{name}", name=name,
                         reasons=["missing picture", "attach the PDF exported from InDesign, or upload the "
                                  "package .zip"])
            for name in doc.missing_links]


def _build_substrate(doc, cfg) -> tuple[bytes, list[str]]:
    """Run the cleanup ladder → store ``doc.substrate_key`` (the clean artwork the OPS blocks inject
    onto), and drop the now-stale injected PDF + cached variant previews. Returns (substrate_bytes,
    warnings). Mutates per-block cleanup flags. Requires ``doc.normalized_key``.

    Shared by export and by the editor: cleanup always runs at each block's frozen ``origin_rect``, so
    the substrate is invariant across a move/resize — it only needs rebuilding when the exported /
    protected set changes.
    """
    if not doc.normalized_key:
        raise RuntimeError("document not normalized")
    pdf_bytes = storage.get_bytes(doc.normalized_key)
    exported = [b for b in doc.blocks if b.exported]
    warnings: list[str] = []
    blocks_mod.clear_cleanup_review(doc.blocks)     # each cleanup decides afresh what needs a review
    # Cleanup ladder — best-quality first:
    if doc.clean_background_key and doc.clean_background_ok:
        # 1) a validated clean-background artwork was supplied → inject directly, no masking.
        substrate = storage.get_bytes(doc.clean_background_key)
        for b in exported:
            b.cleanup = "clean_bg"
    elif doc.kind == "idml" and not doc.artwork_pdf_key:
        # 3) IDML → re-render the background without the editable lines (nothing to mask). They are found
        # by source_ref: a moved field must not leave its old text behind.
        layout = idml_layout(idmlpackage.read_upload(storage.get_bytes(doc.input_key)))
        # Detected fields (confidence below 1; one added by hand has 1) without a source_ref come from
        # before it existed: their old text could not be left out.
        if any(b.kind == "text" and b.confidence < 1 and not b.source_ref for b in exported) or \
                [round(p.width, 1) for p in layout.pages] != [round(p.width_pt, 1) for p in doc.pages]:
            raise RuntimeError("this IDML was imported by an older version; upload it again")
        exclude = {b.source_ref for b in exported if b.source_ref}
        # the "missing picture" boxes are for the editor; an export is refused while any is missing
        substrate = idml.render_pdf(layout, exclude=exclude, markers=bool(doc.missing_links))
        warnings = [f"{FIXED_TEXT_FONT}{f}" for f in idml.fonts_missing_for_fixed_text(layout, exclude)]
        for b in exported:
            b.cleanup = "clean_bg"
    else:
        # 2/4/5) structural per-glyph removal + glyph-level inpainting of baked residual, else review.
        substrate, warnings = blocks_mod.clean_placeholders(
            pdf_bytes, doc.blocks, doc.pages,
            protected_regions=doc.protected_regions, dpi=float(cfg.cleanup_dpi),
        )
    # Store the cleaned substrate PDF; clear the injected PDF + cached variant PNGs so stale previews
    # from an older substrate are dropped.
    doc.substrate_key = f"documents/{doc.id}/substrate.pdf"
    storage.put_bytes(doc.substrate_key, substrate, "application/pdf")
    doc.block_pdf_key = None
    doc.variant_previews = {}
    return substrate, warnings


_CLEANUP_FIELDS = ("text_class", "cleanup", "cleanup_confidence", "requires_review", "review_reasons", "issues")


def _save_cleanup(doc) -> None:
    """Store what a cleanup found on the latest version of the document: staff may have edited it while the
    cleanup ran. When they switched fields on or off, this result is out of date (the edit started another
    cleanup) and is dropped."""
    def switches(d) -> set:
        return {(b.id, b.exported, b.protected) for b in d.blocks if b.exported or b.protected}

    latest = jobstore.get_document(doc.id)
    if latest is None or switches(latest) != switches(doc):
        return
    cleaned = {b.id: b for b in doc.blocks}
    for b in latest.blocks:
        for name in _CLEANUP_FIELDS if b.id in cleaned else ():
            setattr(b, name, getattr(cleaned[b.id], name))
    latest.substrate_key, latest.block_pdf_key = doc.substrate_key, doc.block_pdf_key
    latest.variant_previews = doc.variant_previews
    jobstore.save_document(latest)


@app.task(name="pdfblock.rebuild_substrate", queue="render")
def rebuild_substrate(doc_id: str) -> None:
    """Rebuild the cleaned substrate after an edit that changed the exported/protected set (the editor
    uses it as its backdrop). A plain move/resize does NOT enqueue this — the substrate stays valid."""
    doc = jobstore.get_document(doc_id)
    if doc is None:
        return
    try:
        _build_substrate(doc, get_settings())
        _save_cleanup(doc)
        log.info("rebuilt substrate for %s", doc_id)
    except Exception:  # noqa: BLE001
        log.exception("rebuild_substrate failed for %s", doc_id)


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
        if doc.kind == "idml":
            pdf_bytes = _ingest_idml(doc, raw)
        else:
            pdf_bytes = ingest.normalize_to_pdf(doc.kind, raw)
            # paint under a provably empty clip is invisible, but pdfium paints it anyway (it can cover
            # a logo); removing it keeps previews, cleanup and the export faithful to the file
            pdf_bytes, _ = clipfix.drop_invisible_paints(pdf_bytes)
        doc.normalized_key = f"documents/{doc_id}/normalized.pdf"
        storage.put_bytes(doc.normalized_key, pdf_bytes, "application/pdf")

        doc.status = "detecting"
        jobstore.save_document(doc)
        page_count, pages = processing.analyze(pdf_bytes)
        doc.page_count = page_count
        doc.pages = pages
        doc.picture_pages = processing.picture_pages(pdf_bytes)
        cfg = get_settings()
        if doc.kind != "idml":     # an IDML's fields were set while reading it
            doc.blocks, doc.warnings = processing.detect_blocks(pdf_bytes, fontlib.widths)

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

        # Build the cleaned substrate now so the editor can back the canvas with it (no "shadow" of the
        # old baked text when a block is moved). Best-effort: on failure the editor falls back to the
        # original preview and export rebuilds it anyway.
        try:
            _, cleanup_warnings = _build_substrate(doc, cfg)
            for w in cleanup_warnings:
                log.info("process %s: %s", doc_id, w)
        except Exception:  # noqa: BLE001
            log.exception("substrate build failed for %s (editor falls back to original)", doc_id)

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

        # Cleanup ladder — produce the clean substrate the OPS blocks inject onto (shared with the
        # editor's at-upload build). Rebuilds here so a reclassify/export-toggle since detection is
        # reflected; the "cleaned"/"personalized" comparison previews re-render lazily from it.
        substrate, cleanup_warnings = _build_substrate(doc, cfg)
        for w in cleanup_warnings:
            log.info("export %s: %s", export_id, w)

        # ── export gate (S2): never inject customer text over a placeholder that is still visible. A
        # block that could not be cleaned (requires_review) or whose classification is unresolved
        # (manual_review) blocks the whole ZIP until a human fixes/reclassifies it. A confirmed protected
        # logo does NOT block. Diagnostic previews already exist, so staff can see what failed.
        jobstore.save_document(doc)  # persist cleanup methods + review flags before gating
        blocking = [
            BlockedBlock(block_id=b.id, name=b.name,
                         reasons=(b.review_reasons or ["requires_review"]))
            for b in doc.blocks
            if shadows.review_blocks_export(b, doc.blocks) or b.content_role == "manual_review"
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
        blocking += missing_link_blocks(doc)
        blocking += [
            BlockedBlock(block_id=f"font:{w[len(FIXED_TEXT_FONT):]}", name=w[len(FIXED_TEXT_FONT):],
                         reasons=["missing font", "needed by text that is not a field"])
            for w in cleanup_warnings if w.startswith(FIXED_TEXT_FONT)
        ]
        if blocking:
            job.status = "blocked"
            job.blocked = blocking
            job.error = (f"export blocked: {len(blocking)} item(s) must be fixed before export "
                         f"({', '.join(b.name for b in blocking[:8])})")
            jobstore.save_export(job)
            log.warning("export %s blocked by %d unresolved block(s)", export_id, len(blocking))
            return

        # PDFlib shadows are opaque: pre-blend each shadow's opacity toward the cleaned substrate under
        # its footprint (one render per page that needs it), and warn where that is approximate.
        shadow_colors, shadow_warnings = shadows.export_shadow_colors(
            substrate, doc.blocks, float(cfg.preview_dpi), render=processing.render_page_png
        )
        doc.warnings = [w for w in doc.warnings if not shadows.is_shadow_warning(w)] + shadow_warnings
        block_pdf = blocks_mod.inject_blocks(substrate, doc.blocks, page_heights,
                                             shadow_colors=shadow_colors)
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
