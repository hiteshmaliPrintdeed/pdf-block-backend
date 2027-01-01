"""Read authoritative OnPrintShop/PDFlib block definitions already embedded in a PDF.

OnPrintShop exports carry their editable field definitions under each page's
``/PieceInfo /PDFlib /Private /Blocks`` dictionary (one entry per field: ``/Type /Block``,
``/Subtype /Text`` or ``/Image``, ``/Rect``, ``/Name``, ``/fontname``, ``/fontsize``, ``/fillcolor``,
``/fitmethod``, optionally ``/position`` and the Composite ``/shadow``). When a PDF already carries these, they are the
authoritative editable set and must be used verbatim instead of re-deriving fields heuristically.

This module is the exact INVERSE of :func:`pdfblock.blocks._block_dict` (and its ``_FIT`` /
``_POSITION_X`` tables), so a read here followed by :func:`pdfblock.blocks.inject_blocks` round-trips
to the same ``/Rect``. All coordinate conversion goes through the single helper
:func:`pdf_rect_to_editor_rect`; it is never re-implemented inline.
"""

from __future__ import annotations

import hashlib
import io
import logging

import pikepdf
from pikepdf import Name

from .contracts import Color, DetectedBlock, PageBox, Rect, TextShadow

log = logging.getLogger(__name__)

# ── inverse of blocks._FIT / blocks._POSITION_X ────────────────────────────
# blocks._FIT = {"asis": Name.nofit, "shrink": Name.auto, "cutoff": Name.clip}
_FIT_INVERSE = {"/nofit": "asis", "/auto": "shrink", "/clip": "cutoff"}
# blocks._POSITION_X = {"left": 0, "center": 50, "right": 100, "justify": 0}; read the x% anchor back.
_POSITION_X_INVERSE = {0: "left", 50: "center", 100: "right"}

_CONF_EMBEDDED = 0.98  # authoritative OPS field — trusted far above any heuristic detection


def _num(value) -> float | None:
    """Best-effort float from a pikepdf numeric (handles Decimal/int/float); None if not numeric."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pdf_rect_to_editor_rect(page_box: PageBox, rect_array) -> Rect:
    """Convert a PDFlib ``/Rect`` ``[llx, lly, urx, ury]`` (PDF bottom-left origin) to the editor's
    top-left-origin :class:`Rect`, in PDF points.

    This is the exact inverse of :func:`pdfblock.blocks._block_dict`, which does
    ``llx=x, urx=x+w, ury=page_h-y, lly=page_h-(y+h)`` with ``page_h`` taken from the MediaBox. The
    page origin/height come from ``page_box.media`` (the same MediaBox :func:`processing.analyze`
    uses), so read -> inject round-trips to the identical ``/Rect``. Non-zero MediaBox origins are
    handled; the PDFSS files are origin-0 / unrotated / UserUnit 1 (verified) but the helper stays
    general.
    """
    llx = _num(rect_array[0]) or 0.0
    lly = _num(rect_array[1]) or 0.0
    urx = _num(rect_array[2]) or 0.0
    ury = _num(rect_array[3]) or 0.0
    # normalise a possibly reversed rect so w/h are non-negative
    if urx < llx:
        llx, urx = urx, llx
    if ury < lly:
        lly, ury = ury, lly
    media = page_box.media or [0.0, 0.0, page_box.width_pt, page_box.height_pt]
    media_llx = float(media[0])
    media_ury = float(media[3])
    x = llx - media_llx
    y = media_ury - ury
    w = urx - llx
    h = ury - lly
    return Rect(x=round(x, 2), y=round(y, 2), w=round(w, 2), h=round(h, 2))


def _color_from_fillcolor(fillcolor) -> Color | None:
    """Parse ``/fillcolor [/DeviceRGB [r,g,b]]`` into an rgb :class:`Color`; None otherwise."""
    try:
        if fillcolor is None or len(fillcolor) < 2:
            return None
        space = str(fillcolor[0])
        channels = fillcolor[1]
        if space == "/DeviceRGB" and len(channels) == 3:
            values = [round(_num(c) or 0.0, 6) for c in channels]
            return Color(space="rgb", values=values)
    except Exception:
        log.exception("failed to parse /fillcolor %r", fillcolor)
    return None


def _shadow_color(fillcolor) -> Color:
    """``/fillcolor`` of a shadow in DeviceRGB / DeviceGray / DeviceCMYK; black when absent/unknown."""
    try:
        if fillcolor is not None and len(fillcolor) >= 2:
            space = str(fillcolor[0])
            values = [round(_num(c) or 0.0, 6) for c in fillcolor[1]]
            kind = {"/DeviceRGB": ("rgb", 3), "/DeviceGray": ("gray", 1), "/DeviceCMYK": ("cmyk", 4)}
            if space in kind and len(values) == kind[space][1]:
                return Color(space=kind[space][0], values=values)
    except Exception:
        log.exception("failed to parse shadow /fillcolor %r", fillcolor)
    return Color(space="rgb", values=[0.0, 0.0, 0.0])


def _offset_pt(value, fontsize: float | None) -> float:
    """One PDFlib shadow offset: a number (points) or a percentage of the font size ("5%")."""
    n = _num(value)
    if n is not None:
        return n
    text = str(value).strip()
    if text.endswith("%"):
        pct = _num(text[:-1])
        if pct is not None:
            return pct / 100.0 * (fontsize or 0.0)
    raise ValueError(f"unreadable shadow offset {value!r}")


def _shadow_from_dict(shadow, fontsize: float | None) -> TextShadow | None:
    """Read a PDFlib text-block ``/shadow`` Composite back into a :class:`TextShadow` — the inverse of
    ``blocks._shadow_dict``: PDFlib's offset y is +UP, the editor's +down, so y is negated. PDFlib's
    default offset {5% -5%} applies when ``/offset`` is absent. PDFlib shadows are opaque (opacity 1)
    and sharp (blur 0)."""
    if shadow is None or not isinstance(shadow, pikepdf.Dictionary):
        return None
    try:
        offset = shadow.get(Name.offset)
        if offset is not None and len(offset) >= 2:
            dx, dy = _offset_pt(offset[0], fontsize), _offset_pt(offset[1], fontsize)
        else:
            dx, dy = _offset_pt("5%", fontsize), _offset_pt("-5%", fontsize)
        return TextShadow(enabled=True, color=_shadow_color(shadow.get(Name.fillcolor)),
                          offset_x=round(dx, 3), offset_y=round(-dy, 3) + 0.0, opacity=1.0,
                          source="detected", confidence=1.0, blur=0.0, source_detail="ops")
    except Exception:
        log.exception("failed to parse /shadow %r", shadow)
        return None


def _align_from_position(position) -> str:
    """Invert ``/position [x, 50]`` into an alignment; default 'left' when absent/unknown."""
    try:
        if position is not None and len(position) >= 1:
            x = _num(position[0])
            if x is not None:
                return _POSITION_X_INVERSE.get(int(round(x)), "left")
    except Exception:
        log.exception("failed to parse /position %r", position)
    return "left"


def _fitting_from_fitmethod(fitmethod) -> str:
    """Invert ``/fitmethod`` (/nofit|/auto|/clip) into the editor fitting; default 'shrink'."""
    try:
        if fitmethod is not None:
            return _FIT_INVERSE.get(str(fitmethod), "shrink")
    except Exception:
        log.exception("failed to parse /fitmethod %r", fitmethod)
    return "shrink"


def _stable_block_id(page_index: int, name: str, origin_rect: Rect, occurrence: int) -> str:
    """Deterministic id from (page, ops name, rounded origin rect, duplicate-occurrence index).

    Using a short blake2 hex (not uuid4) so reprocessing the same bytes yields the same ids, giving
    embedded blocks a stable authoritative key for compare/export/``save_blocks``.
    """
    key = (
        f"{page_index}|{name}|"
        f"{round(origin_rect.x, 2)},{round(origin_rect.y, 2)},"
        f"{round(origin_rect.w, 2)},{round(origin_rect.h, 2)}|{occurrence}"
    )
    return hashlib.blake2b(key.encode("utf-8"), digest_size=6).hexdigest()  # 12 hex chars


def _iter_block_dict(page_obj):
    """Yield (key, block_dict) for a page's PDFlib Blocks, or nothing if the page carries none."""
    try:
        pieceinfo = page_obj.get(Name.PieceInfo)
        if pieceinfo is None:
            return
        pdflib = pieceinfo.get(Name.PDFlib)
        if pdflib is None:
            return
        private = pdflib.get(Name("/Private"))
        if private is None:
            return
        blocks = private.get(Name("/Blocks"))
        if blocks is None:
            return
        for key, bdict in blocks.items():
            yield key, bdict
    except Exception:
        log.exception("failed to read PDFlib Blocks container on a page")
        return


def has_pdflib_blocks(pdf_bytes: bytes) -> set[int]:
    """Return the set of 0-based page indices that carry PDFlib text or image blocks.

    Cheap probe used to decide, per page, whether to prefer embedded blocks over heuristic detection.
    """
    pages_with_blocks: set[int] = set()
    try:
        pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    except Exception:
        log.exception("has_pdflib_blocks: failed to open PDF")
        return pages_with_blocks
    try:
        for pidx, page in enumerate(pdf.pages):
            try:
                for _key, bdict in _iter_block_dict(page.obj):
                    try:
                        if str(bdict.get(Name.Subtype)) in ("/Text", "/Image"):
                            pages_with_blocks.add(pidx)
                            break
                    except Exception:
                        continue
            except Exception:
                log.exception("has_pdflib_blocks: failed on page %d", pidx)
                continue
    finally:
        pdf.close()
    return pages_with_blocks


def read_pdflib_blocks(pdf_bytes: bytes, page_boxes: list[PageBox]) -> list[DetectedBlock]:
    """Read every page's embedded PDFlib text and image blocks into authoritative editable
    :class:`DetectedBlock`\\ s.

    Each block becomes an editable ``dynamic_text`` / ``dynamic_image`` field (``exported=True``,
    ``source="vector"``, ``editable=True``, ``protected=False``) with a deterministic id. Malformed or
    other block dicts are skipped (logged). Coordinate conversion goes through :func:`pdf_rect_to_editor_rect`.
    """
    out: list[DetectedBlock] = []
    try:
        pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    except Exception:
        log.exception("read_pdflib_blocks: failed to open PDF")
        return out
    try:
        for pidx, page in enumerate(pdf.pages):
            if pidx >= len(page_boxes):
                log.warning("read_pdflib_blocks: no PageBox for page %d; skipping", pidx)
                continue
            page_box = page_boxes[pidx]
            occurrences: dict[str, int] = {}
            for key, bdict in _iter_block_dict(page.obj):
                try:
                    subtype = str(bdict.get(Name.Subtype))
                    if subtype not in ("/Text", "/Image"):
                        log.debug("skip unsupported PDFlib block %r (subtype %s) on page %d",
                                  key, subtype, pidx)
                        continue
                    rect_array = bdict.get(Name.Rect)
                    if rect_array is None or len(rect_array) < 4:
                        log.warning("skip PDFlib block %r on page %d: missing/short /Rect", key, pidx)
                        continue
                    name_obj = bdict.get(Name.Name)
                    name = str(name_obj).lstrip("/") if name_obj is not None else str(key).lstrip("/")
                    rect = pdf_rect_to_editor_rect(page_box, rect_array)

                    font_obj = bdict.get(Name.fontname)
                    font = str(font_obj) if font_obj is not None else None
                    size = _num(bdict.get(Name.fontsize))
                    color = _color_from_fillcolor(bdict.get(Name.fillcolor))
                    fitting = _fitting_from_fitmethod(bdict.get(Name.fitmethod))
                    align = _align_from_position(bdict.get(Name.position))
                    shadow = _shadow_from_dict(bdict.get(Name("/shadow")), size)

                    occ = occurrences.get(name, 0)
                    occurrences[name] = occ + 1
                    block_id = _stable_block_id(pidx, name, rect, occ)
                    role = "dynamic_text" if subtype == "/Text" else "dynamic_image"

                    out.append(DetectedBlock(
                        id=block_id,
                        name=name,
                        kind="text" if subtype == "/Text" else "image",
                        page=pidx,
                        rect=rect,
                        origin_rect=rect,
                        font=font,
                        size=size if size else None,
                        color=color,
                        align=align,  # type: ignore[arg-type]
                        fitting=fitting,  # type: ignore[arg-type]
                        exported=True,
                        confidence=_CONF_EMBEDDED,
                        source="vector",
                        content_role=role,  # type: ignore[arg-type]
                        detected_role=role,  # type: ignore[arg-type]
                        role_confidence=_CONF_EMBEDDED,
                        editable=True,
                        protected=False,
                        shadow=shadow,
                    ))
                except Exception:
                    log.exception("read_pdflib_blocks: skipping malformed block %r on page %d",
                                  key, pidx)
                    continue
    finally:
        pdf.close()
    return out
