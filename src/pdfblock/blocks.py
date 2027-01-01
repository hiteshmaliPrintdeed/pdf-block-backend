"""Low-level PDF authoring for OnPrintShop: placeholder cleanup, PDFlib Block injection, and
embedded-font extraction. Uses pikepdf (MPL-2.0) + fonttools.

Cleanup is structural-first (``clean_placeholders``): editable/clipping text is removed from the content
streams glyph-by-glyph (revealing the true artwork losslessly), and only text that is *also baked into*
a raster image — or purely rasterized — is repaired by glyph-level inpainting of that image (see
:mod:`analysis`, :mod:`inpaint`, :mod:`imageio`). Nothing is ever painted as a rectangle; a region that
cannot be cleaned safely is flagged for manual review instead.

The PDFlib Block dictionary (``inject_blocks``/``_block_dict``) is matched to the user's real OPS
exports and kept in one place so reconciling it stays a localized edit.
"""

from __future__ import annotations

import datetime
import io
import logging

import pikepdf
from pikepdf import Array, Dictionary, Name, Operator, String

from . import analysis, classify, imageio, inpaint, shadows
from .analysis import GlyphRun
from .contracts import DetectedBlock, PageBox, ProtectedRegion

log = logging.getLogger(__name__)

# classes removed structurally from the content stream vs. repaired on the covering image
_STRUCTURAL = {"vector_text", "clipping_text", "form_text"}
_RASTER = {"raster_text", "hybrid_text"}


# ── show-op rebuilding (advance-preserving per-glyph removal) ────────────────
def _rebuild_op(runs: list[GlyphRun], drop: set[int]):
    """Rebuild a show-op keeping the non-dropped glyphs and inserting an equal advance for each dropped
    glyph, so following glyphs do not shift (external review, Improvement 1). Returns a (operands, op)
    pair as a ``TJ``, or None when every glyph is dropped (caller removes the op entirely)."""
    runs = sorted(runs, key=lambda g: g.glyph_index)
    two = runs[0].two_byte
    elements: list = []
    buf = bytearray()
    for g in runs:
        if g.glyph_index in drop:
            if buf:
                elements.append(String(bytes(buf)))
                buf = bytearray()
            # TJ numeric n displaces by -n/1000·fs; n = -width1000 advances right by the glyph's width
            elements.append(-float(g.width1000))
        elif two:
            buf += bytes([(g.code >> 8) & 0xFF, g.code & 0xFF])
        else:
            buf += bytes([g.code & 0xFF])
    if buf:
        elements.append(String(bytes(buf)))
    if not any(isinstance(e, String) for e in elements):
        return None
    while elements and not isinstance(elements[-1], String):
        elements.pop()  # a trailing pen-move after the last kept glyph is unnecessary
    return ([Array(elements)], Operator("TJ"))


def _get_object(pdf, objgen):
    try:
        return pdf.get_object(objgen)
    except Exception:
        try:
            return pdf.get_object(objgen[0], objgen[1])
        except Exception:
            return None


def _resolve_owner(pdf, path):
    """The stream object that holds a container's content: the page, or a form on the path."""
    page = pdf.pages[path[0][1]]
    owner = page
    for step in path[1:]:
        if step[0] == "form":
            obj = _get_object(pdf, step[1])
            if obj is None:
                return None
            owner = obj
    return owner


def _write_container(pdf, owner, instr) -> None:
    data = pikepdf.unparse_content_stream(instr)
    if hasattr(owner, "Contents"):     # a page
        owner.Contents = pdf.make_stream(data)
    else:                              # a form stream
        owner.write(data)


def _apply_removal(pdf, structure: analysis.Structure, removable: list[DetectedBlock],
                   pages: list[PageBox], keep_glyphs: set | None = None,
                   keep_dos: set | None = None, pictures: dict[tuple, set[int]] | None = None) -> int:
    """Remove the glyphs of each removable block from the content streams that draw them, per glyph and
    per container (page or nested form). A clip group whose every glyph is removed is dropped whole
    (so its clipped image paint stops); a partly-removed show-op is split to preserve advancement.

    ``keep_glyphs`` ((path, op_index, glyph_index)) and ``keep_dos`` ((page, page Do index)) are artwork
    another block keeps — a text copy or stencil left in place as a possible/dismissed shadow — that
    lies inside a removed block's band and must survive it. ``pictures`` (path → ``Do`` op indices) are
    image paints to drop."""
    keep_glyphs = keep_glyphs or set()
    keep_dos = keep_dos or set()
    # all glyph runs grouped by (path, op_index) — the full glyph set of each show-op
    op_glyphs: dict[tuple, list[GlyphRun]] = {}
    for g in structure.glyph_runs:
        op_glyphs.setdefault((g.path, g.op_index), []).append(g)

    drops_by_path: dict[tuple, dict[int, set]] = {}
    for b in removable:
        if b.kind == "image" and b.content_role == "text_shadow":
            continue  # a stencil shadow is removed by its form's Do below, never by glyph band
        ph = pages[b.page].height_pt
        for g in analysis.glyphs_in_block(structure, b, ph):
            if (g.path, g.op_index, g.glyph_index) in keep_glyphs:
                continue
            drops_by_path.setdefault(g.path, {}).setdefault(g.op_index, set()).add(g.glyph_index)

    # form_text: drop the single page-level `Do /FmN` that paints the block's solo-form stencil. Only the
    # confirmed placement is removed (its exact op index on the page), never a form shared with other art
    # (form_stencil_for_block requires form_solo), so this is a lossless copy-on-write of that one op.
    op_drops_by_path: dict[tuple, set[int]] = {p: set(ops) for p, ops in (pictures or {}).items()}
    for b in removable:
        if b.text_class != "form_text":
            continue
        ph = pages[b.page].height_pt
        ip = analysis.form_stencil_for_block(structure, b, ph)
        if ip is not None and ip.page_do_index is not None and (b.page, ip.page_do_index) not in keep_dos:
            page_path = (("page", b.page),)
            op_drops_by_path.setdefault(page_path, set()).add(ip.page_do_index)

    # clip groups fully covered by the removals → delete the whole q..Q range
    del_ranges: dict[tuple, list[tuple]] = {}
    for grp in structure.clip_groups:
        d = drops_by_path.get(grp.path, {})
        full = True
        for opi in grp.glyph_op_indices:
            all_gi = {g.glyph_index for g in op_glyphs.get((grp.path, opi), [])}
            if not all_gi or d.get(opi, set()) < all_gi:
                full = False
                break
        if full and grp.glyph_op_indices:
            del_ranges.setdefault(grp.path, []).append((grp.q_index, grp.q_close_index))

    removed_total = 0
    all_paths = set(drops_by_path) | set(del_ranges) | set(op_drops_by_path)
    for path in all_paths:
        drops = drops_by_path.get(path, {})
        owner = _resolve_owner(pdf, path)
        if owner is None:
            continue
        try:
            instr = list(pikepdf.parse_content_stream(owner))
        except Exception:
            log.debug("removal: parse failed for %s", path, exc_info=True)
            continue
        ranges = del_ranges.get(path, [])
        op_drops = op_drops_by_path.get(path, set())
        out = []
        for idx, (operands, op) in enumerate(instr):
            if idx in op_drops:
                removed_total += 1
                continue  # a confirmed form-stencil or picture Do op → drop this one placement
            if any(q <= idx <= qc for (q, qc) in ranges):
                removed_total += 1
                continue
            if idx in drops:
                runs = op_glyphs.get((path, idx), [])
                rebuilt = _rebuild_op(runs, drops[idx]) if runs else None
                removed_total += 1
                if rebuilt is None:
                    continue  # whole op dropped
                out.append(rebuilt)
                continue
            out.append((operands, op))
        _write_container(pdf, owner, out)
    return removed_total


# ── pictures ────────────────────────────────────────────────────────────────
_PICTURE_TOL_PT = 1.0       # a picture field and the image it stands for agree within this on every side


def _picture_paint(structure: analysis.Structure, b: DetectedBlock, page_h: float):
    """(image paint a picture field stands for or None, why it can't be taken out of the artwork or "")."""
    rect = analysis.block_rect_dev(b, page_h)
    same = [ip for ip in structure.image_paints if ip.page == b.page
            and max(abs(a - c) for a, c in zip(ip.device_rect, rect)) <= _PICTURE_TOL_PT]
    if not same:
        # only a picture found in the artwork must be there; a field staff drew may lie anywhere
        return None, ("the picture could not be found in the artwork"
                      if classify.DETECTED_PICTURE in b.issues else "")
    ip = max(same, key=lambda i: i.paint_order)
    if sum(1 for o in structure.image_paints if o.path[-1][:2] == ip.path[-1][:2]
           and o.op_index == ip.op_index) > 1:
        return None, "the picture is drawn in several places at once"
    if any(g.path == ip.path and ip.op_index in g.paint_op_indices for g in structure.clip_groups):
        return None, "the picture fills text"
    return ip, ""


ARTWORK_BENEATH = "artwork_beneath"     # issue on a switched-on picture: taking it out uncovered other artwork
_PLAIN_MAX_SPREAD = 6.0                 # mean difference from the area's usual colour that still counts as plain


def _note_artwork_beneath(pdf_bytes: bytes, pictures: list[DetectedBlock]) -> None:
    """Tell staff when something shows where a picture was taken out (a photo, or an older logo it covered):
    it stays visible around a customer's picture that is smaller or has transparent parts."""
    import numpy as np
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        pages: dict[int, "np.ndarray"] = {}
        for b in pictures:
            if b.page not in pages:
                pages[b.page] = np.asarray(doc[b.page].render(scale=1).to_pil().convert("RGB"), dtype=np.float32)
            r = b.origin_rect or b.rect
            area = pages[b.page][int(max(r.y, 0)) + 1:int(r.y + r.h) - 1, int(max(r.x, 0)) + 1:int(r.x + r.w) - 1]
            if area.size and float(np.abs(area - np.median(area, axis=(0, 1))).mean()) > _PLAIN_MAX_SPREAD:
                b.issues.append(ARTWORK_BENEATH)
    finally:
        doc.close()


# ── protected regions → device rects ────────────────────────────────────────
def _protected_dev(regions: list[ProtectedRegion], page: int, page_h: float) -> list[tuple]:
    out = []
    for pr in regions:
        if pr.page != page:
            continue
        r = pr.rect
        out.append((r.x, page_h - (r.y + r.h), r.x + r.w, page_h - r.y))
    return out


# ── public cleanup ──────────────────────────────────────────────────────────
def clean_placeholders(
    pdf_bytes: bytes,
    blocks: list[DetectedBlock],
    pages: list[PageBox],
    *,
    structure: analysis.Structure | None = None,
    protected_regions: list[ProtectedRegion] | None = None,
    dpi: float = 300.0,
) -> tuple[bytes, list[str]]:
    """Produce the clean substrate the OPS blocks inject onto, never painting a visible box.

    Phase 1 — structural removal: classify every exported block from the PDF structure and remove the
    glyphs of ``vector_text``/``clipping_text`` placeholders from the content streams (lossless; the
    true artwork behind them is revealed). An absorbed baked drop shadow (a ``text_shadow`` block whose
    parent is exported, see :mod:`shadows`) is removed with it at the shadow's own origin_rect — a
    vector copy from the content stream, a stencil by dropping its solo form's ``Do`` — so no ghost of
    the old shadow remains under the shadow OPS draws on the customer's text. A copy kept as artwork (a
    possible or dismissed shadow) survives the removal of the field it overlaps.

    Phase 2 — glyph-level inpainting: for text that is baked into a raster image (``raster_text`` or a
    hybrid whose baked copy survives removal), repair only the glyph pixels of the covering image in its
    own colour space (:mod:`inpaint`). Blocks that cannot be cleaned safely (unsupported image, protected
    overlap, outlined text, no structure) are left and flagged ``requires_review``.

    An exported picture field takes its picture out of the artwork, and nothing else: text printed over it
    stays.

    Mutates ``blocks`` in place (``text_class``, ``cleanup``, ``cleanup_confidence``, ``requires_review``,
    ``review_reasons``). Returns (pdf_bytes, warnings).
    """
    protected_regions = protected_regions or []
    warnings: list[str] = []
    structure = structure or analysis.analyze_structure(pdf_bytes)

    clear_cleanup_review(blocks)
    pictures = [b for b in blocks if b.exported and b.kind == "image"]
    exported = [b for b in blocks if b.exported and b.kind == "text"]
    # absorbed baked shadows of exported fields: erased at their own origin_rect (structurally only —
    # the parent's own cleanup covers any baked raster residue under it)
    shadow_ids = shadows.shadow_cleanup_ids(blocks)
    baked_shadows = [b for b in blocks if b.id in shadow_ids]
    for b in exported + baked_shadows:
        if b.origin_rect is None:
            b.origin_rect = b.rect
        ph = pages[b.page].height_pt if b.page < len(pages) else 0.0
        b.text_class = analysis.classify_block(structure, b, ph)

    # ── phase 1: structural removal ─────────────────────────────────────────
    removable = [b for b in exported + baked_shadows if b.text_class in _STRUCTURAL]
    for b in baked_shadows:
        if b.text_class not in _STRUCTURAL:
            log.info("baked shadow %s (%s) is not structurally removable; left in the artwork",
                     b.name, b.text_class)
    picture_ops: dict[tuple, set[int]] = {}
    for b in pictures:
        ip, problem = _picture_paint(structure, b, pages[b.page].height_pt if b.page < len(pages) else 0.0)
        if problem:
            _flag(b, problem)
        elif ip is not None:
            picture_ops.setdefault(ip.path, set()).add(ip.op_index)
            b.cleanup = "remove"
    mid = pdf_bytes
    if removable or picture_ops:
        removing_ids = {b.id for b in removable}
        keep_glyphs = shadows.kept_copy_glyphs(structure, blocks, removing_ids, pages)
        keep_dos = shadows.kept_stencil_dos(structure, blocks, removing_ids, pages)
        pdf = pikepdf.open(io.BytesIO(pdf_bytes))
        try:
            _apply_removal(pdf, structure, removable, pages, keep_glyphs, keep_dos, picture_ops)
            buf = io.BytesIO()
            pdf.save(buf)
            mid = buf.getvalue()
        finally:
            pdf.close()
        for b in removable:
            b.cleanup = "remove"

    # outlined text is not auto-removed (risky) → review
    for b in exported:
        if b.text_class == "outlined_text":
            _flag(b, "outlined_text_review")

    # ── phase 2: glyph-level inpainting of baked residual ───────────────────
    # candidates: anything baked (raster) plus removed clip/vector text that may have a baked copy.
    candidates = [b for b in exported if b.text_class in _RASTER or b.text_class in _STRUCTURAL]
    final = mid
    if candidates:
        pdf2 = pikepdf.open(io.BytesIO(mid))
        try:
            structure2 = analysis.analyze_structure(mid)
            # assign each candidate to the image LAYER that actually holds its baked ink: stacked
            # full-page composites put text in different layers, so probe them topmost-first and pick
            # the first whose pixels under the block show ink (a block with none was pure clip — clean).
            decoded_cache: dict[tuple, object] = {}

            def _layer_with_ink(page_i: int, rect_dev: tuple):
                for ip in structure2.images_covering(page_i, rect_dev):
                    xo = inpaint._resolve_image(pdf2, ip)
                    if xo is None or imageio.support_reason(xo) is not None:
                        continue
                    if ip.objgen not in decoded_cache:
                        decoded_cache[ip.objgen] = imageio.load_image(xo)
                    d = decoded_cache[ip.objgen]
                    if d is None:
                        continue
                    bbox = inpaint._image_px_bbox(ip, rect_dev)
                    seg = inpaint._mask_from_segmentation(d.array, bbox)
                    if int((seg > 0).sum()) >= 6 and inpaint._has_residual(d.array, seg):
                        return ip
                return None

            groups: dict[tuple, list] = {}
            order: list[tuple] = []
            for b in candidates:
                ph = pages[b.page].height_pt
                rect_dev = analysis.block_rect_dev(b, ph)
                ip = _layer_with_ink(b.page, rect_dev)
                if ip is None:
                    # no baked ink in any layer → structural removal already cleaned it (pure clip);
                    # a raster_text block with nothing to clean means detection found no live text to
                    # remove and no baked copy either — leave it, but note it for review.
                    if b.source == "ocr":      # the words were read from a picture: they are still there
                        _flag(b, _BAKED_IN)
                    elif b.text_class in _RASTER and structure2.image_covering(b.page, rect_dev) is None:
                        _flag(b, "no covering image to repair")
                    continue
                key = (b.page, ip.objgen, ip.op_index, ip.name)
                if key not in groups:
                    groups[key] = []
                    order.append((key, ip))
                groups[key].append(b)

            repaired_ct = 0
            review_ct = 0
            for key, ip in order:
                batch = groups[key]
                pw = pages[ip.page].width_pt
                ph = pages[ip.page].height_pt
                prot = _protected_dev(protected_regions, ip.page, ph)
                targets = [(b, b.text_class) for b in batch]
                reps, _edited = inpaint.inpaint_covering_image(
                    pdf2, structure2, ip.page, pw, ph, ip, targets,
                    pdf_bytes_for_mask=pdf_bytes, protected_rects_dev=prot,
                    current_pdf_bytes=mid, dpi=dpi,
                )
                rep_by_id = {r.block_id: r for r in reps}
                for b in batch:
                    r = rep_by_id.get(b.id)
                    if r is None:
                        continue
                    if r.repaired:
                        b.cleanup = "inpaint" if b.text_class in _RASTER else "remove+inpaint"
                        b.cleanup_confidence = round(r.confidence, 2)
                        repaired_ct += 1
                    elif b.source == "ocr" and r.mask_px == 0:
                        _flag(b, _BAKED_IN)
                        review_ct += 1
                    elif r.reason.startswith("clean") or "no ink" in r.reason or "no residual" in r.reason:
                        # structural removal was sufficient (pure clip text) — nothing baked to repair
                        pass
                    else:
                        _flag(b, r.reason)
                        review_ct += 1
            buf = io.BytesIO()
            pdf2.save(buf)
            final = buf.getvalue()
            if repaired_ct:
                log.info("cleanup inpainted %d baked block(s)", repaired_ct)
        finally:
            pdf2.close()

    taken_out = [b for b in pictures if b.cleanup == "remove"]
    if taken_out:
        _note_artwork_beneath(final, taken_out)
    flagged = [b for b in exported + pictures if b.requires_review]
    if flagged:
        warnings.append(
            f"{len(flagged)} block(s) flagged for manual review — the artwork behind them could not be "
            "cleaned automatically; supply a clean-background PDF or review these fields: "
            + ", ".join(b.name for b in flagged[:12])
        )
    return final, warnings


_BAKED_IN = "the old text could not be erased from the picture"
# review reasons that come from classifying a block, not from cleaning it
_ROLE_REASONS = {"uncertain_brand_vs_field", "unassociated_stencil", shadows.REVIEW_REASON}


def clear_cleanup_review(blocks: list[DetectedBlock]) -> None:
    """Forget what an earlier cleanup flagged; the next one decides again. Without this a field that was
    switched off, or cleaned by other means since, would stop the export for ever."""
    for b in blocks:
        if ARTWORK_BENEATH in b.issues:
            b.issues.remove(ARTWORK_BENEATH)
        if "cleanup_review" not in b.issues:
            continue
        b.issues.remove("cleanup_review")
        b.review_reasons = [r for r in b.review_reasons if r in _ROLE_REASONS]
        b.requires_review = b.content_role == "manual_review" or shadows.REVIEW_REASON in b.review_reasons
        b.cleanup, b.cleanup_confidence = None, 1.0


def _flag(b: DetectedBlock, reason: str) -> None:
    b.requires_review = True
    b.cleanup = b.cleanup or "flag"
    b.cleanup_confidence = min(b.cleanup_confidence, 0.3)
    if reason not in b.review_reasons:
        b.review_reasons.append(reason)
    if "cleanup_review" not in b.issues:
        b.issues.append("cleanup_review")


# ── PDFlib Block injection ─────────────────────────────────────────────────
# Schema matched byte-for-byte against the user's real OPS exports (PDFSS/Acura_*.pdf):
#   /Type=/Block always, /Subtype=/Text|/Image, /Name a Name object matching the dict key,
#   /ID int, /Rect [llx lly urx ury] (bottom-left origin), /fillcolor+/strokecolor [/DeviceRGB [...]],
#   /backgroundcolor+/bordercolor [/None], /fitmethod, and (text blocks) /position [x 50] — the
#   horizontal anchor OnPrintShop reads for alignment. Under /PieceInfo/PDFlib/Private/Blocks.
#   A text block with an enabled shadow adds the PDFlib Composite /shadow (see _shadow_dict).
_FIT = {"asis": Name.nofit, "shrink": Name.auto, "cutoff": Name.clip}
# OPS/PDFlib textline alignment is the x% of the /position anchor: 0 left, 50 center, 100 right
# (matched against the real PDFSS exports; y stays 50 = vertical centre). Textline has no justify,
# so justify anchors left.
_POSITION_X = {"left": 0, "center": 50, "right": 100, "justify": 0}


def _rgb(color) -> list[float] | None:
    if color and color.space == "rgb" and len(color.values) == 3:
        return [round(v, 6) for v in color.values]
    return None


def _shadow_dict(shadow, color: tuple | None) -> Dictionary:
    """PDFlib text-block ``shadow`` (Composite): ``<< /fillcolor [/DeviceRGB [r g b]] /offset [dx dy] >>``.

    Offsets are absolute points; PDFlib's +y is UP while ``TextShadow.offset_y`` is +down (top-left
    frame), so y is negated. ``color`` is the export colour (opacity pre-blended, see
    :func:`shadows.export_shadow_colors`); None writes the shadow's own colour."""
    rgb = color if color is not None else shadows.shadow_rgb(shadow.color)
    dx = round(float(shadow.offset_x), 3) + 0.0
    dy = round(-float(shadow.offset_y), 3) + 0.0
    return Dictionary(
        fillcolor=Array([Name.DeviceRGB, Array([round(float(v), 6) for v in rgb])]),
        offset=Array([dx, dy]),
    )


def _block_dict(b: DetectedBlock, page_h: float, block_id: int,
                shadow_color: tuple | None = None) -> Dictionary:
    llx = b.rect.x
    urx = b.rect.x + b.rect.w
    ury = page_h - b.rect.y
    lly = page_h - (b.rect.y + b.rect.h)
    d = Dictionary(
        ID=block_id,
        Name=Name("/" + b.name),
        Rect=Array([round(llx, 2), round(lly, 2), round(urx, 2), round(ury, 2)]),
        Type=Name.Block,
        Subtype=(Name.Text if b.kind == "text" else Name.Image),
        backgroundcolor=Array([Name("/None")]),
        bordercolor=Array([Name("/None")]),
        fitmethod=_FIT.get(b.fitting, Name.auto),
    )
    if b.kind == "text":
        d[Name.position] = Array([_POSITION_X.get(b.align, 0), 50])
        if b.font:
            d[Name.fontname] = String(b.font)
        if b.size:
            d[Name.fontsize] = b.size
        rgb = _rgb(b.color)
        if rgb:
            d[Name.fillcolor] = Array([Name.DeviceRGB, Array(rgb)])
            d[Name.strokecolor] = Array([Name.DeviceRGB, Array(rgb)])
        if b.shadow is not None and b.shadow.enabled:
            d[Name("/shadow")] = _shadow_dict(b.shadow, shadow_color)
            if b.shadow.blur > 0:
                log.info("shadow blur %.2f pt on %s not exported: a PDFlib Block shadow is sharp",
                         b.shadow.blur, b.name)
    return d


def inject_blocks(pdf_bytes: bytes, blocks: list[DetectedBlock], page_heights: list[float],
                  shadow_colors: dict[str, tuple] | None = None) -> bytes:
    """Write every exported block as a PDFlib Block. ``shadow_colors`` maps a block id to the export
    colour of its shadow (opacity pre-blended by :func:`shadows.export_shadow_colors`); a block with
    an enabled shadow and no entry gets its shadow's own colour."""
    shadow_colors = shadow_colors or {}
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    try:
        now = datetime.datetime.now(datetime.UTC).strftime("D:%Y%m%d%H%M%SZ")
        by_page: dict[int, list[DetectedBlock]] = {}
        for b in blocks:
            if b.exported:
                by_page.setdefault(b.page, []).append(b)
        for pidx, items in by_page.items():
            page = pdf.pages[pidx]
            blocks_dict = Dictionary()
            for i, b in enumerate(items, start=1):
                blocks_dict[Name("/" + b.name)] = _block_dict(b, page_heights[pidx], i,
                                                              shadow_colors.get(b.id))
            # /PluginVersion + /Version identify the file as a PDFlib Blocks container; OnPrintShop's
            # parser requires them (without them it reports "No Block Found"). Values and nesting match
            # the Illustrator-plugin exports OPS accepts (PDFSS/Acura_*.pdf: PluginVersion 6.1p3,
            # Version 11.0). The page /LastModified is set to match the PDFlib /LastModified.
            pieceinfo = Dictionary(
                PDFlib=Dictionary(
                    LastModified=String(now),
                    Private=Dictionary(
                        Blocks=blocks_dict,
                        Version=pikepdf.Object.parse(b"11.0"),
                        PluginVersion=String("6.1p3"),
                    ),
                )
            )
            page.obj[Name.PieceInfo] = pieceinfo
            page.obj[Name.LastModified] = String(now)
        out = io.BytesIO()
        pdf.save(out)
        return out.getvalue()
    finally:
        pdf.close()


# ── embedded-font extraction ───────────────────────────────────────────────
def extract_embedded_fonts(pdf_bytes: bytes) -> dict[str, bytes]:
    """Return {basefont_name: ttf_bytes} for TrueType (/FontFile2) embedded fonts. CFF/Type1 are
    noted but skipped in v1 (wrapping CFF→OTF is a later refinement)."""
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    fonts: dict[str, bytes] = {}
    try:
        for page in pdf.pages:
            res = page.obj.get(Name.Resources)
            if res is None or Name.Font not in res:
                continue
            for _k, font in dict(res.Font).items():
                desc = font.get(Name.FontDescriptor)
                if desc is None:
                    sub = font.get(Name.DescendantFonts)
                    if sub is not None and len(sub) > 0:
                        desc = sub[0].get(Name.FontDescriptor)
                if desc is None:
                    continue
                name = str(font.get(Name.BaseFont, "font")).lstrip("/")
                name = name.split("+", 1)[-1]  # drop subset tag
                ff2 = desc.get(Name.FontFile2)
                if ff2 is not None and name not in fonts:
                    try:
                        fonts[name] = bytes(ff2.read_bytes())
                    except Exception:
                        pass
        return fonts
    finally:
        pdf.close()
