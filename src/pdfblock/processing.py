"""PDF parse / detect / render — the reusable heavy logic.

Adapted from graphx's approach in ``graphx_processing/pdf`` (pypdf for structure + boxes,
pypdfium2 for object geometry and rasters; NO PyMuPDF). Kept dependency-light so it can later be
folded into ``graphx_processing/pdf``.

Detection recovers OPS-style editable blocks from flattened / Illustrator PDFs whose text is drawn
one glyph per object: glyphs are clustered back into text lines by shared baseline and split into one
block per piece of information (columns, and the details of :mod:`contacts`). Fonts come from the page's
font resources; one with a made-up name is recognised by its letter widths (:mod:`fontmatch`). Pictures
stay in the artwork: each is listed as a field nobody exports until staff switch it on. Text baked into a
picture is never read on its own; :func:`find_picture_text` (OCR) does that when staff ask for it.
"""

from __future__ import annotations

import ctypes
import io
import logging
import math
import re
import statistics
import uuid
from dataclasses import dataclass, field, replace
from typing import Callable

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from pypdf import PdfReader

from . import aieffects, analysis, classify, contacts, fontmatch, ocr, opsblocks, shadows
from .contracts import Color, DetectedBlock, PageBox, Rect
from .fontresolve import clean_font_name

log = logging.getLogger(__name__)

# ── tunables (named, not Acura-specific) ───────────────────────────────────
_BASELINE_TOL_FACTOR = 0.45   # glyphs share a line if baselines are within this × font size
_COLUMN_GAP_FACTOR = 1.2      # a horizontal gap wider than this × size starts a new column/block …
_TRACKING_FACTOR = 2.5        # … unless the line's letters are all spaced out: then this × their usual gap
_WRAP_LEADING_FACTOR = 1.7    # a broken-off end of a detail lies at most this × size below it
_CENTER_TOL_PT = 2.0          # a line this close to the middle of the page is centred on it
_EDGE_TOL_PT = 1.5            # lines whose edges are this close share the edge
_SPACE_GAP_FACTOR = 0.28      # a gap wider than this × size becomes a space in reconstructed text
_MIN_W, _MIN_H = 1.0, 0.5     # drop degenerate slivers
_BG_IMAGE_AREA_FRAC = 0.55    # an image covering ≥ this fraction of the page is background → drop
_DECOR_IMAGE_AREA_FRAC = 0.004  # an image smaller than this fraction is decorative → drop
_FULLBLEED_FRAC = 0.60        # an image this large marks the page as having baked-in artwork
_SPARSE_TEXT_BLOCKS = 4       # ≤ this many text lines + a full-bleed image ⇒ likely rasterized text
_CONF_TEXT = 0.95
_CONF_TEXT_FONT_FALLBACK = 0.85
_CONF_TEXT_AMBIGUOUS = 0.75
_CONF_IMAGE = 0.4
_CONF_OCR_CAP = 0.6           # OCR-recovered blocks never score above this (always review)
_OCR_DEDUP_IOU = 0.3          # an OCR line overlapping a field this much is a duplicate …
_OCR_DEDUP_COVER = 0.5        # … and so is one that fields together cover this much of
# offset-copy layers (a baked drop shadow / echo of the same text): looser than shadows.py's scoring on
# purpose — this only keeps the two layers apart; shadows.attach_shadows decides what the copy is.
_LAYER_SIZE_TOL = 0.30        # sizes within this fraction are candidate copies
_LAYER_OFFSET_FACTOR = 0.60   # copies offset by at most this × size (or _LAYER_OFFSET_MIN_PT) on each axis
_LAYER_OFFSET_MIN_PT = 6.0
_LAYER_COLOR_DIFF = 0.04      # a channel difference above this = a different paint
_LAYER_ALPHA_DIFF = 0.05



# ── geometry & page boxes (reads what analyze.py reads) ────────────────────
def _box(page_obj, name: str) -> list[float] | None:
    """Return [llx,lly,urx,ury] only if the box is explicitly on the page dict."""
    raw = page_obj.get(name)
    if raw is None:
        return None
    try:
        r = raw.get_object()
        return [float(r[0]), float(r[1]), float(r[2]), float(r[3])]
    except Exception:
        return None


def analyze(pdf_bytes: bytes) -> tuple[int, list[PageBox]]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[PageBox] = []
    for page in reader.pages:
        mb = page.mediabox
        media = [float(mb.left), float(mb.bottom), float(mb.right), float(mb.top)]
        try:
            user_unit = float(page.user_unit)
        except Exception:
            user_unit = 1.0
        pages.append(
            PageBox(
                media=media,
                crop=_box(page, "/CropBox"),
                bleed=_box(page, "/BleedBox"),
                trim=_box(page, "/TrimBox"),
                art=_box(page, "/ArtBox"),
                rotation=int(page.rotation or 0),
                user_unit=user_unit,
                width_pt=round(media[2] - media[0], 3),
                height_pt=round(media[3] - media[1], 3),
            )
        )
    return len(reader.pages), pages


# ── font-name resolution (fixes pdfium's font=None on subset fonts) ─────────
def _page_font_lists(pdf_bytes: bytes) -> list[list[str]]:
    """Per page, the distinct cleaned BaseFont names declared in /Resources/Font.

    Flattened/Illustrator PDFs embed subset fonts whose base name pdfium cannot read back; the page
    resources still carry it, so a page with exactly one text font lets us assign it unambiguously.
    """
    out: list[list[str]] = []
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception:
        return out
    for page in reader.pages:
        names: list[str] = []
        try:
            res = page.get("/Resources")
            res = res.get_object() if res is not None else None
            fonts = res.get("/Font") if res is not None else None
            fonts = fonts.get_object() if fonts is not None else None
            if fonts:
                for _k, fref in fonts.items():
                    try:
                        bf = fref.get_object().get("/BaseFont")
                    except Exception:
                        bf = None
                    if bf:
                        nm = clean_font_name(str(bf))
                        if nm and nm not in names:
                            names.append(nm)
        except Exception:
            pass
        out.append(names)
    return out


# ── pdfium object readers ──────────────────────────────────────────────────
def _pdfium_font_name(text_obj) -> str | None:
    """The name inside the embedded font file. Often only the family, and empty for a stripped font, so
    the page's own font entry (:class:`_PageFonts`) is asked first."""
    font = pdfium_c.FPDFTextObj_GetFont(text_obj.raw)
    if not font:
        return None
    buf = ctypes.create_string_buffer(256)
    if not pdfium_c.FPDFFont_GetFontName(font, buf, len(buf)):
        return None
    return clean_font_name(buf.value.decode("utf-8", "ignore")) or None


class _PageFonts:
    """Which font each text object of a page uses, by the glyphs the page's content draws there."""

    _BAND_PT = 8.0

    def __init__(self, structure: analysis.Structure | None, page_index: int):
        self._bands: dict[int, list] = {}
        for g in structure.glyphs_for_page(page_index) if structure is not None else []:
            name = structure.base_fonts.get((g.path, g.font_name))
            if name:
                self._bands.setdefault(int(g.origin[1] // self._BAND_PT), []).append((g.origin, name))

    def base_font(self, left: float, bottom: float, right: float, top: float, size: float) -> str | None:
        reach = 0.5 * max(size, 1.0)       # ink starts a little beside and below/above the pen position
        found: dict[str, int] = {}
        for band in range(int((bottom - reach) // self._BAND_PT), int((top + reach) // self._BAND_PT) + 1):
            for (x, y), name in self._bands.get(band, []):
                if left - reach <= x <= right and bottom - reach <= y <= top + reach:
                    found[name] = found.get(name, 0) + 1
        return max(found, key=found.__getitem__) if found else None


class _PageChars:
    """The characters of a page in reading order, and where each text object's own ones are."""

    def __init__(self, textpage):
        self._tp = textpage
        self._all = "".join(chr(pdfium_c.FPDFText_GetUnicode(textpage.raw, i))
                            for i in range(textpage.count_chars()))

    def start_of(self, text: str, left: float, bottom: float) -> int | None:
        """Index of the first character of an object's text; the occurrence nearest to the object."""
        best, at = None, self._all.find(text) if text else -1
        while at >= 0:
            x0, y0, _x1, _y1 = self._tp.get_charbox(at)
            far = abs(x0 - left) + abs(y0 - bottom)
            if best is None or far < best[0]:
                best = (far, at)
            at = self._all.find(text, at + 1)
        return best[1] if best else None

    def ink(self, start: int, n: int) -> list[tuple[float, float]]:
        boxes = [self._tp.get_charbox(i) for i in range(start, start + n)]
        return [(b[0], b[2]) for b in boxes]

    def widths(self, start: int, text: str, scale: float) -> dict[str, float]:
        """Advance of each letter in 1/1000 of the text size."""
        out = {}
        for i, ch in enumerate(text, start):
            left, _b, right, _t = self._tp.get_charbox(i, loose=True)
            out.setdefault(ch, (right - left) / scale * 1000)
        return out


def _is_invisible(text_obj, box: tuple, page_index: int, structure: analysis.Structure | None) -> bool:
    """Text drawn in the invisible mode is no field — unless a picture of its own shows the words (an
    Illustrator text with a soft shadow is a stencil with the live text laid over it, unseen)."""
    if pdfium_c.FPDFTextObj_GetTextRenderMode(text_obj.raw) != pdfium_c.FPDF_TEXTRENDERMODE_INVISIBLE:
        return False
    return not any(ip.page == page_index and ip.is_stencil and ip.form_solo
                   and analysis._containment(box, ip.device_rect) >= 0.5
                   for ip in (structure.image_paints if structure is not None else []))


def _own_text(text_obj, textpage) -> str:
    """The text of this one text object (not of whatever lies inside its bounds — overlapping layers
    of the same words would otherwise leak into each other)."""
    try:
        n = pdfium_c.FPDFTextObj_GetText(text_obj.raw, textpage.raw, None, 0)
        if n <= 2:
            return ""
        buf = (ctypes.c_ushort * n)()
        pdfium_c.FPDFTextObj_GetText(text_obj.raw, textpage.raw, buf, n)
        return bytes(buf).decode("utf-16-le", "ignore").rstrip("\x00").strip()
    except Exception:
        log.debug("text object text unreadable", exc_info=True)
        return ""


def _font_size(text_obj) -> float | None:
    try:
        size = ctypes.c_float()
        if pdfium_c.FPDFTextObj_GetFontSize(text_obj.raw, ctypes.byref(size)):
            return round(float(size.value), 2)
    except Exception:
        pass
    return None


def _fill_rgba(obj) -> tuple[Color | None, float]:
    """(fill colour, fill alpha 0..1) of a page object as pdfium reports it."""
    try:
        r = ctypes.c_uint(); g = ctypes.c_uint(); b = ctypes.c_uint(); a = ctypes.c_uint()
        if pdfium_c.FPDFPageObj_GetFillColor(
            obj.raw, ctypes.byref(r), ctypes.byref(g), ctypes.byref(b), ctypes.byref(a)
        ):
            return (Color(space="rgb", values=[r.value / 255, g.value / 255, b.value / 255]),
                    a.value / 255)
    except Exception:
        log.debug("fill colour unreadable", exc_info=True)
    return None, 1.0


def _lum(px) -> float:
    return 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]


def _sample_text_color(pil, px0: float, py0: float, px1: float, py1: float) -> Color | None:
    """True visual colour of a text line from the rendered raster, not the content-stream fill op.

    White/clipping/overprinted glyphs report a fill of black (or an unrelated clip colour) in the PDF
    operators, so the injected block colour comes out wrong. Here we read what the page actually shows:
    take the line's background luminance from a thin ring just outside the box, then return the median
    RGB of the "ink" pixels inside the box — those whose luminance differs most from that background.
    White text on a dark photo ⇒ white; black on white ⇒ black; a solid colour ⇒ that colour. Returns
    None when there is no clear ink/background separation (tiny box, empty line), so the caller can fall
    back to the operator colour.
    """
    if pil is None:
        return None
    W, H = pil.size
    x0, y0 = max(0, int(px0)), max(0, int(py0))
    x1, y1 = min(W, int(round(px1))), min(H, int(round(py1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    off = 3
    ring = []
    for xx in range(x0, x1, max(1, (x1 - x0) // 16)):
        for yy in (y0 - off, y1 + off - 1):
            if 0 <= yy < H:
                ring.append(pil.getpixel((xx, yy)))
    for yy in range(y0, y1, max(1, (y1 - y0) // 8)):
        for xx in (x0 - off, x1 + off - 1):
            if 0 <= xx < W:
                ring.append(pil.getpixel((xx, yy)))
    inside = []
    stride = max(1, int(((x1 - x0) * (y1 - y0) / 4000) ** 0.5))
    for yy in range(y0, y1, stride):
        for xx in range(x0, x1, stride):
            inside.append(pil.getpixel((xx, yy)))
    if len(inside) < 4:
        return None
    ring = [p[:3] if isinstance(p, tuple) else (p, p, p) for p in ring]
    inside = [p[:3] if isinstance(p, tuple) else (p, p, p) for p in inside]
    ring_lum = sorted(_lum(p) for p in ring)
    bg = ring_lum[len(ring_lum) // 2] if ring_lum else sorted(_lum(p) for p in inside)[len(inside) // 2]
    inside.sort(key=lambda p: abs(_lum(p) - bg))
    ink = inside[int(len(inside) * 0.85):] or inside[-1:]
    if abs(sum(_lum(p) for p in ink) / len(ink) - bg) < 22:
        return None  # no clear text/background contrast — don't trust a sampled colour
    ink.sort(key=lambda p: p[0] + p[1] + p[2])
    r, g, b = ink[len(ink) // 2]
    return Color(space="rgb", values=[round(r / 255, 4), round(g / 255, 4), round(b / 255, 4)])


def _horizontal_scale(obj) -> float:
    m = obj.get_matrix()
    return math.hypot(m.a, m.b)


def _matrix_scale(obj) -> float | None:
    """Uniform scale of a page object's own matrix — flattened/exported PDFs draw text at nominal
    size 1 and carry the real size in this matrix."""
    try:
        m = obj.get_matrix()
        return math.sqrt(abs(m.a * m.d - m.b * m.c))
    except Exception:
        return None


def _effective_size(obj, height: float) -> float | None:
    raw = _font_size(obj)
    scale = _matrix_scale(obj)
    if raw and scale:
        eff = round(raw * scale, 1)
        if eff >= 2:
            return eff
    if raw and raw >= 2:
        return raw
    return round(height, 1) if height >= 2 else (raw or None)


# ── text clustering: glyphs → lines → blocks ───────────────────────────────
@dataclass
class _Glyph:
    left: float
    bottom: float
    right: float
    top: float
    text: str
    size: float
    font: str | None
    color: Color | None
    order: int = 0       # paint order on the page (pdfium object order)
    alpha: float = 1.0   # fill alpha
    own_text: str = ""   # the object's own text (``text`` is read from its bounds and can bleed)
    ink: list[tuple[float, float]] | None = None    # left/right of each character of ``own_text``


def _paint_differs(a: _Glyph, b: _Glyph) -> bool:
    if abs(a.alpha - b.alpha) > _LAYER_ALPHA_DIFF:
        return True
    if a.color is None or b.color is None:
        return False
    return max(abs(x - y) for x, y in zip(a.color.values, b.color.values)) > _LAYER_COLOR_DIFF


def _split_duplicate_layers(glyphs: list[_Glyph]) -> tuple[list[_Glyph], list[_Glyph]]:
    """Separate a baked offset copy of text (a drop shadow, an echo) from the text it copies.

    Two text objects with the same text and size, a small offset and a different paint are drawn as
    two layers; clustered together they would fuse into one garbled line ("NameName"). The copy
    painted FIRST (beneath) goes to its own layer so each becomes its own block; whether the copy is a
    shadow is then scored by :func:`shadows.attach_shadows` — nothing is decided here."""
    copies: set[int] = set()
    layered: list[_Glyph] = []
    by_text: dict[str, list[_Glyph]] = {}
    for g in glyphs:
        by_text.setdefault(g.own_text or g.text, []).append(g)
    pairs = ((a, b) for same in by_text.values() if len(same) > 1
             for i, a in enumerate(same) for b in same[i + 1:])
    for a, b in pairs:
        lower, upper = (a, b) if a.order < b.order else (b, a)
        size = max(lower.size, upper.size, 1.0)
        if abs(lower.size - upper.size) > _LAYER_SIZE_TOL * size:
            continue
        dx, dy = lower.left - upper.left, lower.bottom - upper.bottom
        reach = max(_LAYER_OFFSET_FACTOR * size, _LAYER_OFFSET_MIN_PT)
        if abs(dx) > reach or abs(dy) > reach or (abs(dx) < 0.1 and abs(dy) < 0.1):
            continue
        if _paint_differs(lower, upper):
            copies.add(id(lower))
            layered += [lower, upper]
    if not copies:
        return glyphs, []
    for g in layered:
        # the two layers overlap, so text read from either's bounds holds both; use each object's own
        g.text = g.own_text or g.text
    return ([g for g in glyphs if id(g) not in copies], [g for g in glyphs if id(g) in copies])


@dataclass
class _Line:
    base: float
    n: int
    glyphs: list[_Glyph] = field(default_factory=list)


@dataclass
class _LineBlock:
    left: float
    bottom: float
    right: float
    top: float
    text: str
    size: float
    font: str | None
    color: Color | None
    line_left: float = 0.0       # the whole line this is a part of
    line_right: float = 0.0
    part: int = 0                # which part of that line, of how many
    parts: int = 1
    wrapped: list["_LineBlock"] = field(default_factory=list)   # lines its broken-off end was printed on


def _column_gap(seg: list[_Glyph], size: float) -> float:
    """The gap that starts a new column. In a line of single, widely spaced letters ("J O H N") the usual
    gap between letters sets the measure, so that the word stays whole."""
    gaps = [b.left - a.right for a, b in zip(seg, seg[1:])]
    if len(gaps) >= 4 and all(len(g.text) <= 1 for g in seg):
        return max(_COLUMN_GAP_FACTOR * size, _TRACKING_FACTOR * statistics.median(gaps))
    return _COLUMN_GAP_FACTOR * size


def _segment_text(seg: list[_Glyph]) -> tuple[str, list[tuple[float, float] | None]]:
    """The text of glyphs on one line, and the left/right of each character (None where unknown)."""
    text, ink = "", []
    for prev, cur in zip([None, *seg], seg):
        if prev is not None and cur.left - prev.right > _SPACE_GAP_FACTOR * max(cur.size, 1.0):
            text += " "
            ink.append(None)
        text += cur.text
        if len(cur.text) == 1:
            ink.append((cur.left, cur.right))
        elif cur.ink is not None and cur.own_text == cur.text:
            ink += cur.ink
        else:
            ink += [None] * len(cur.text)
    return text, ink


def _split_details(block: _LineBlock, text: str, ink: list) -> list[_LineBlock]:
    """One block per contact detail of a line that holds several (:func:`contacts.split_spans`)."""
    spans = contacts.split_spans(text)
    if not spans or any(ink[s] is None or ink[e - 1] is None for s, e in spans):
        return [block]
    boxes = [(ink[s][0], ink[e - 1][1]) for s, e in spans]
    inside = all(block.left - 1 <= a < b <= block.right + 1 for a, b in boxes)
    if not inside or any(b > c for (_a, b), (c, _d) in zip(boxes, boxes[1:])):
        return [block]      # letter positions that don't fit the line (rotated text): leave it whole
    return [replace(block, left=a, right=b, text=text[s:e], part=i, parts=len(spans))
            for i, ((s, e), (a, b)) in enumerate(zip(spans, boxes))]


def _join_wrapped(blocks: list[_LineBlock]) -> list[_LineBlock]:
    """Join the end of an e-mail or web address that the artwork broke onto the next line back to it."""
    gone: set[int] = set()
    for b in blocks:
        if id(b) in gone or b.part != b.parts - 1:
            continue
        for o in blocks:
            if o is b or id(o) in gone or o.parts > 1 or o.font != b.font \
                    or abs(o.size - b.size) > 0.1 * max(b.size, 1.0):
                continue
            aligned = min(abs(o.left - b.line_left), abs(o.right - b.line_right),
                          abs((o.left + o.right) - (b.line_left + b.line_right)) / 2) <= _EDGE_TOL_PT
            below = 0 < b.bottom - o.bottom <= _WRAP_LEADING_FACTOR * max(b.size, 1.0)
            if aligned and below and contacts.continues(b.text, o.text):
                b.text += o.text
                b.wrapped.append(o)
                gone.add(id(o))
                break
    return [b for b in blocks if id(b) not in gone]


def _cluster_text_lines(glyphs: list[_Glyph], split_details: bool = True) -> list[_LineBlock]:
    """Group per-glyph text objects into lines by shared baseline, then make one block per piece of
    information: a line is split at a wide gap (a second column) and between contact details."""
    if not glyphs:
        return []
    med = statistics.median([g.size for g in glyphs if g.size]) or 8.0
    glyphs = sorted(glyphs, key=lambda g: (-g.bottom, g.left))
    lines: list[_Line] = []
    for g in glyphs:
        tol = _BASELINE_TOL_FACTOR * max(g.size or med, med)
        for ln in lines:
            if abs(g.bottom - ln.base) <= tol:
                ln.glyphs.append(g)
                ln.base = (ln.base * ln.n + g.bottom) / (ln.n + 1)
                ln.n += 1
                break
        else:
            lines.append(_Line(base=g.bottom, n=1, glyphs=[g]))

    blocks: list[_LineBlock] = []
    for ln in lines:
        gs = sorted(ln.glyphs, key=lambda g: g.left)
        segments: list[list[_Glyph]] = [[gs[0]]]
        for prev, cur in zip(gs, gs[1:]):
            if cur.left - prev.right > _column_gap(gs, max(cur.size, prev.size, 1.0)):
                segments.append([cur])
            else:
                segments[-1].append(cur)
        for seg in segments:
            text, ink = _segment_text(seg)
            if not text.strip():
                continue
            sizes = [g.size for g in seg if g.size]
            colors = [g.color for g in seg if g.color]
            fonts = [g.font for g in seg if g.font]
            left, right = min(g.left for g in seg), max(g.right for g in seg)
            whole = _LineBlock(
                left=left,
                bottom=min(g.bottom for g in seg),
                right=right,
                top=max(g.top for g in seg),
                text=text.strip(),
                size=round(statistics.median(sizes), 1) if sizes else round(med, 1),
                font=fonts[0] if fonts else None,
                color=colors[0] if colors else None,
                line_left=left,
                line_right=right,
            )
            blocks += _split_details(whole, text, ink) if split_details else [whole]
    blocks = _join_wrapped(blocks)
    blocks.sort(key=lambda b: (-b.top, b.left))
    return blocks


def _alignments(blocks: list[_LineBlock], page_w: float) -> list[str]:
    """Which way each line grows when its text gets longer or shorter: from the middle of the page, from
    the edge it shares with other lines, or from the nearest side. The outer parts of a split line grow
    outwards, away from each other."""
    def shared(edge, b) -> int:
        return sum(1 for o in blocks if o is not b and abs(edge(o) - edge(b)) <= _EDGE_TOL_PT)

    def left(b): return b.left
    def right(b): return b.right
    def middle(b): return (b.left + b.right) / 2

    out = []
    for b in blocks:
        if b.parts > 1:
            out.append("right" if b.part == 0 else "left" if b.part == b.parts - 1 else "center")
            continue
        if abs(middle(b) - page_w / 2) <= _CENTER_TOL_PT:
            out.append("center")
            continue
        partners = [(shared(left, b), "left"), (shared(right, b), "right"), (shared(middle, b), "center")]
        most = max(n for n, _ in partners)
        if most:
            out.append(next(name for n, name in partners if n == most))
        else:
            out.append(min([(b.left, "left"), (page_w - b.right, "right"),
                            (abs(middle(b) - page_w / 2), "center")])[1])
    return out


def _slug(text: str, used: set[str], index: int) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    base = re.sub(r"_+", "_", base)[:40] or f"field_{index}"
    name = base
    i = 2
    while name in used:
        name = f"{base}_{i}"
        i += 1
    used.add(name)
    return name


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


_DETECT_DPI = 220       # render used to read each line's true colour


def detect_blocks(
    pdf_bytes: bytes,
    library_widths: Callable[[], dict[str, fontmatch.Widths]] | None = None,
    split_details: bool = True,
) -> tuple[list[DetectedBlock], list[str]]:
    """Return (blocks, warnings). Warnings are non-fatal notes such as pages without live text.

    ``library_widths`` gives the letter widths of the font library's fonts, to recognise a font whose name
    in the PDF is made up. ``split_details=False`` keeps a line holding several contact details whole."""
    doc = pdfium.PdfDocument(pdf_bytes)
    page_fonts = _page_font_lists(pdf_bytes)
    blocks: list[DetectedBlock] = []
    warnings: list[str] = []
    used: set[str] = set()
    page_heights: list[float] = []
    # Pages that already carry authoritative OnPrintShop/PDFlib block definitions. On a page with text
    # blocks those are the editable set and heuristic detection is skipped; other pages are detected as
    # usual (mixed documents work).
    embedded_by_page: dict[int, list[DetectedBlock]] = {}
    if opsblocks.has_pdflib_blocks(pdf_bytes):
        try:
            _, page_boxes = analyze(pdf_bytes)
            for eb in opsblocks.read_pdflib_blocks(pdf_bytes, page_boxes):
                embedded_by_page.setdefault(eb.page, []).append(eb)
        except Exception:
            log.exception("failed to read embedded PDFlib blocks; falling back to heuristics")
            embedded_by_page = {}
    used_embedded = False
    structure = None
    try:
        structure = analysis.analyze_structure(pdf_bytes)
    except Exception:
        log.exception("page structure not readable; keeping raw detection")
    try:
        for pidx in range(len(doc)):
            page = doc[pidx]
            pw, ph = page.get_size()
            page_heights.append(ph)

            # Authoritative page: use its embedded OPS blocks and skip heuristic detection entirely.
            # (Image blocks alone say nothing about its texts; they are added to what is detected below.)
            if any(b.kind == "text" for b in embedded_by_page.get(pidx, [])):
                blocks.extend(embedded_by_page[pidx])
                used_embedded = True
                continue
            page_area = max(pw * ph, 1.0)
            fonts_here = page_fonts[pidx] if pidx < len(page_fonts) else []
            single_font = fonts_here[0] if len(fonts_here) == 1 else None

            textpage = page.get_textpage()
            chars = _PageChars(textpage)
            page_font = _PageFonts(structure, pidx)
            made_up: dict[str, tuple[fontmatch.Widths, list[_Glyph]]] = {}
            glyphs: list[_Glyph] = []
            images: list[tuple[float, float, float, float]] = []
            try:
                for order, obj in enumerate(page.get_objects(
                    filter=(pdfium_c.FPDF_PAGEOBJ_TEXT, pdfium_c.FPDF_PAGEOBJ_IMAGE), max_depth=6
                )):
                    try:
                        left, bottom, right, top = obj.get_pos()
                    except Exception:
                        continue
                    if obj.type == pdfium_c.FPDF_PAGEOBJ_TEXT:
                        try:
                            text = textpage.get_text_bounded(
                                left=left, bottom=bottom, right=right, top=top
                            ).strip()
                        except Exception:
                            text = ""
                        if not text:
                            continue
                        if _is_invisible(obj, (left, bottom, right, top), pidx, structure):
                            continue
                        fill, alpha = _fill_rgba(obj)
                        size = _effective_size(obj, top - bottom) or 0.0
                        own = _own_text(obj, textpage)
                        base = page_font.base_font(left, bottom, right, top, size)
                        name = (clean_font_name(base) if base else None) or _pdfium_font_name(obj)
                        unnamed = fontmatch.is_made_up(name)
                        glyph = _Glyph(left, bottom, right, top, text, size, name or None, fill,
                                       order=order, alpha=alpha, own_text=own or text)
                        glyphs.append(glyph)
                        if not own or (len(own) < 2 and not unnamed):
                            continue
                        start = chars.start_of(own, left, bottom)
                        if start is None:
                            continue
                        glyph.ink = chars.ink(start, len(own))
                        scale = (_font_size(obj) or 0.0) * _horizontal_scale(obj)
                        if unnamed and scale > 0:
                            widths, users = made_up.setdefault(base or name or "", ({}, []))
                            users.append(glyph)
                            for ch, w in chars.widths(start, own, scale).items():
                                widths.setdefault(ch, w)
                    else:
                        images.append((left, bottom, right, top))
            finally:
                textpage.close()
            for widths, users in made_up.values():
                found = fontmatch.identify(widths, library_widths)
                for glyph in users if found else []:
                    glyph.font = found

            # render the page once (top-left origin, y down): used to read each text line's true
            # visual colour. The content-stream fill operator is
            # unreliable for white/clipping/overprinted glyphs, so colour comes from the raster.
            detect_scale = _DETECT_DPI / 72.0
            try:
                pil_r = page.render(scale=detect_scale).to_pil().convert("RGB")
            except Exception:
                log.exception("detect render failed on page %d", pidx)
                pil_r = None

            def _rect_color(rect: Rect, fallback: Color | None) -> Color | None:
                c = _sample_text_color(
                    pil_r, rect.x * detect_scale, rect.y * detect_scale,
                    (rect.x + rect.w) * detect_scale, (rect.y + rect.h) * detect_scale,
                )
                return c or fallback

            # text lines → blocks. An offset copy painted beneath its text (a baked shadow/echo) is
            # clustered on its own so the two never fuse into one line; its colour is its own fill (the
            # raster under it is mostly the text on top). shadows.attach_shadows scores the pair later.
            main_glyphs, copy_glyphs = _split_duplicate_layers(glyphs)
            line_blocks = _cluster_text_lines(main_glyphs, split_details)
            copy_lines = _cluster_text_lines(copy_glyphs, split_details)
            aligns = _alignments(line_blocks, pw) + _alignments(copy_lines, pw)
            copy_ids = {id(lb) for lb in copy_lines}
            for i, lb in enumerate(line_blocks + copy_lines):
                rect = Rect(x=round(lb.left, 2), y=round(ph - lb.top, 2),
                            w=round(lb.right - lb.left, 2), h=round(lb.top - lb.bottom, 2))
                if rect.w <= _MIN_W or rect.h <= _MIN_H:
                    continue
                font = lb.font or single_font
                issues: list[str] = []
                if lb.font:
                    conf = _CONF_TEXT
                elif single_font:
                    conf = _CONF_TEXT_FONT_FALLBACK
                    issues.append("font_from_resources")
                elif fonts_here:
                    conf = _CONF_TEXT_AMBIGUOUS
                    issues.append("font_ambiguous:" + ",".join(fonts_here[:4]))
                else:
                    conf = _CONF_TEXT_AMBIGUOUS
                    issues.append("no_font_file")
                blocks.append(DetectedBlock(
                    id=uuid.uuid4().hex[:12], name=_slug(lb.text, used, i), kind="text", page=pidx,
                    rect=rect, text=lb.text, font=font, size=lb.size or None,
                    color=(lb.color or _rect_color(rect, None)) if id(lb) in copy_ids
                    else _rect_color(rect, lb.color),
                    align=aligns[i], confidence=round(conf, 2), source="vector", issues=issues,
                    extra_origin_rects=[Rect(x=round(o.left, 2), y=round(ph - o.top, 2),
                                             w=round(o.right - o.left, 2), h=round(o.top - o.bottom, 2))
                                        for o in lb.wrapped],
                ))

            # pictures a customer could replace (not the background, not decoration): listed, but part of
            # the artwork until staff switch one on
            has_fullbleed = False
            for (left, bottom, right, top) in images:
                area = max((right - left) * (top - bottom), 0.0)
                frac = area / page_area
                if frac >= _FULLBLEED_FRAC:
                    has_fullbleed = True
                if frac >= _BG_IMAGE_AREA_FRAC or frac <= _DECOR_IMAGE_AREA_FRAC:
                    continue  # background or decoration — not an editable block
                rect = Rect(x=round(left, 2), y=round(ph - top, 2),
                            w=round(right - left, 2), h=round(top - bottom, 2))
                if rect.w <= _MIN_W or rect.h <= _MIN_H:
                    continue
                blocks.append(DetectedBlock(
                    id=uuid.uuid4().hex[:12], name=_slug("image", used, len(blocks)), kind="image",
                    page=pidx, rect=rect, confidence=_CONF_IMAGE, issues=[classify.DETECTED_PICTURE],
                    exported=False,
                ))

            # image blocks an OPS file defines on a page without text blocks of its own
            for eb in embedded_by_page.get(pidx, []):
                blocks = [b for b in blocks if not (b.page == pidx and b.kind == "image"
                                                    and _iou(_corners(b.rect), _corners(eb.rect)) > 0.8)]
                blocks.append(eb)

            live = sum(1 for b in blocks if b.page == pidx and b.kind == "text")
            if has_fullbleed and live <= _SPARSE_TEXT_BLOCKS:
                warnings.append(f"page {pidx}: only {live} live text line(s) over a full-page picture; "
                                "any other text is part of the picture")
        # Freeze each block's cleanup geometry at detection: cleanup removes/repairs at origin_rect,
        # while a later UI move only changes rect (the OPS placement), so moving a field never shifts
        # or re-exposes the artwork the cleanup already cleared.
        for b in blocks:
            if b.origin_rect is None:
                b.origin_rect = b.rect
        # Content-role classification: assign each block its print purpose (editable field vs protected
        # brand vs a text block's own baked stencil/shadow), then pair baked drop shadows with the text
        # they shadow (scored; only strong evidence absorbs a copy — see shadows.py).
        try:
            if structure is not None:
                blocks = classify.classify_document(
                    blocks, structure, page_heights,
                    preserve_authoritative_roles=used_embedded or bool(embedded_by_page),
                )
        except Exception:
            log.exception("content-role classification failed; keeping raw detection")
        if structure is not None:
            # Illustrator's exact drop-shadow settings refine the measured soft raster shadows; read
            # only when the artwork has one (the reader finds nothing in a non-Illustrator file)
            ai_effects = (aieffects.read_drop_shadows(pdf_bytes)
                          if any(ip.is_stencil and ip.has_smask for ip in structure.image_paints)
                          else [])
            try:
                shadows.attach_shadows(blocks, structure, page_heights, pdf_bytes=pdf_bytes,
                                       ai_effects=ai_effects)
            except Exception:
                log.exception("shadow pairing failed; blocks kept as classified")
                shadows.drop_unresolved_stencils(blocks)
        return blocks, warnings
    finally:
        doc.close()


def picture_pages(pdf_bytes: bytes) -> list[int]:
    """The pages that show a picture large enough to hold text."""
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        out = []
        for pidx in range(len(doc)):
            page = doc[pidx]
            pw, ph = page.get_size()
            for obj in page.get_objects(filter=(pdfium_c.FPDF_PAGEOBJ_IMAGE,), max_depth=6):
                left, bottom, right, top = obj.get_pos()
                if (right - left) * (top - bottom) > _DECOR_IMAGE_AREA_FRAC * pw * ph:
                    out.append(pidx)
                    break
        return out
    finally:
        doc.close()


def _corners(r: Rect) -> tuple[float, float, float, float]:
    return (r.x, r.y, r.x + r.w, r.y + r.h)


def find_picture_text(pdf_bytes: bytes, blocks: list[DetectedBlock], dpi: int, min_conf: float,
                      ) -> list[DetectedBlock]:
    """New fields for the text inside a document's pictures (OCR), none of them exported: staff switch on
    the ones a customer should edit. Text that already is a field is skipped; ``blocks`` is not changed."""
    found: list[DetectedBlock] = []
    used = {b.name for b in blocks}
    structure = analysis.analyze_structure(pdf_bytes)
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        for pidx in range(len(doc)):
            page = doc[pidx]
            pw, ph = page.get_size()
            pictures = [ip.device_rect for ip in structure.image_paints if ip.page == pidx]
            if not pictures:
                continue
            fields = [_corners(r) for b in blocks if b.page == pidx and b.kind == "text"
                      for r in (b.origin_rect or b.rect, *b.extra_origin_rects)]
            pil = page.render(scale=dpi / 72).to_pil().convert("RGB")
            lines: list[_LineBlock] = []
            kept: list[tuple[ocr.OcrLine, Rect]] = []
            for ln in ocr.recover_page_text(pil, pw, ph, min_conf):
                rect = Rect(x=ln.x, y=ln.y, w=ln.w, h=ln.h)
                box = _corners(rect)
                cx, cy = ln.x + ln.w / 2, ph - (ln.y + ln.h / 2)
                if ln.w <= _MIN_W or ln.h <= _MIN_H \
                        or not any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in pictures):
                    continue
                covered = sum(max(0.0, min(box[2], f[2]) - max(box[0], f[0]))
                              * max(0.0, min(box[3], f[3]) - max(box[1], f[1])) for f in fields)
                if covered >= _OCR_DEDUP_COVER * ln.w * ln.h or \
                        any(_iou(box, f) >= _OCR_DEDUP_IOU for f in fields):
                    continue
                fields.append(box)
                kept.append((ln, rect))
                lines.append(_LineBlock(left=ln.x, bottom=ph - ln.y - ln.h, right=ln.x + ln.w, top=ph - ln.y,
                                        text=ln.text, size=ln.size, font=None, color=None))
            scale = dpi / 72
            for (ln, rect), align in zip(kept, _alignments(lines, pw)):
                found.append(DetectedBlock(
                    id=uuid.uuid4().hex[:12], name=_slug(ln.text, used, len(blocks) + len(found)), kind="text",
                    page=pidx, rect=rect, origin_rect=rect, text=ln.text, size=ln.size or None,
                    color=_sample_text_color(pil, *(v * scale for v in _corners(rect))), align=align,
                    confidence=round(min(ln.confidence, _CONF_OCR_CAP), 2), source="ocr", issues=["ocr"]))
        # a logo's own lettering is told from a field here, and then protected
        heights = [doc[i].get_size()[1] for i in range(len(doc))]
        classify.classify_document([*blocks, *found], structure, heights, preserve_authoritative_roles=True)
        _grow_brand_blocks(doc, [*blocks, *found], grow=found)
        for b in found:
            b.exported = False
        return found
    finally:
        doc.close()


# ── brand block growth ───────────────────────────────────────────────────────
_BRAND_GROW_SCALE = 2.0        # render scale (px per pt) for measuring the logo's ink
_BRAND_BG_TOL = 12             # a frame pixel within this many grey levels of the median is background
_BRAND_BG_MAX_OFF = 0.15       # grow only if at most this share of the frame is not background
_BRAND_INK_DELTA = 40          # a pixel this far from the background is artwork ink
_BRAND_GAP = 0.8               # ink within this × wordmark height of the box joins it
_BRAND_MAX_W = 2.5             # grown box may be at most this × the wordmark's width …
_BRAND_MAX_H = 8.0             # … and this × its height; larger means it is not one logo


def _grow_brand_blocks(doc, blocks: list[DetectedBlock], grow: list[DetectedBlock] | None = None) -> None:
    """Grow an OCR'd brand wordmark ("ACURA") to the whole logo around it (emblem + word).

    Only on a uniform background: the box grows by absorbing nearby artwork ink until no more ink lies
    within a small gap of it. On a photo there is no clean edge, so the block keeps its OCR rect. Growth
    stops (and is undone) if it would reach another block or exceed a plausible logo size. ``grow``: the
    blocks that may change (default all).
    """
    import numpy as np

    renders: dict[int, "np.ndarray"] = {}
    s = _BRAND_GROW_SCALE
    for b in blocks if grow is None else grow:
        if b.content_role != "brand_wordmark" or b.source != "ocr":
            continue
        if b.page not in renders:
            renders[b.page] = np.asarray(doc[b.page].render(scale=s).to_pil().convert("L"), dtype=np.int16)
        img = renders[b.page]
        H, W = img.shape
        r = b.rect
        gap = max(2, int(_BRAND_GAP * r.h * s))
        x0, y0, x1, y1 = int(r.x * s), int(r.y * s), int((r.x + r.w) * s), int((r.y + r.h) * s)

        def border(bx0, by0, bx1, by1):
            bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(W, bx1), min(H, by1)
            if bx1 - bx0 < 3 or by1 - by0 < 3:
                return np.array([], dtype=np.int16)
            return np.concatenate([img[by0, bx0:bx1], img[by1 - 1, bx0:bx1],
                                   img[by0:by1, bx0], img[by0:by1, bx1 - 1]])

        # a wide frame around the word: on a plain background nearly all of it is one grey level (the
        # emblem may cross part of it); on a photo most of it differs from its own median
        fw, fh = int(r.w * s), int(r.h * s * 4)
        ring = border(x0 - fw, y0 - fh, x1 + fw, y1 + fh)
        if ring.size == 0:
            continue
        bg = float(np.median(ring))
        if float(np.mean(np.abs(ring - bg) > _BRAND_BG_TOL)) > _BRAND_BG_MAX_OFF:
            continue
        ink = np.abs(img - bg) > _BRAND_INK_DELTA
        for _ in range(40):
            wx0, wy0, wx1, wy1 = max(0, x0 - gap), max(0, y0 - gap), min(W, x1 + gap), min(H, y1 + gap)
            ys, xs = np.nonzero(ink[wy0:wy1, wx0:wx1])
            if ys.size == 0:
                break
            nx0, ny0 = min(x0, wx0 + int(xs.min())), min(y0, wy0 + int(ys.min()))
            nx1, ny1 = max(x1, wx0 + int(xs.max()) + 1), max(y1, wy0 + int(ys.max()) + 1)
            if (nx0, ny0, nx1, ny1) == (x0, y0, x1, y1):
                break
            x0, y0, x1, y1 = nx0, ny0, nx1, ny1
        grown = Rect(x=x0 / s, y=y0 / s, w=(x1 - x0) / s, h=(y1 - y0) / s)
        if grown.w > _BRAND_MAX_W * r.w or grown.h > _BRAND_MAX_H * r.h:
            continue
        if any(o is not b and o.page == b.page
               and o.content_role not in ("background", "decoration", "text_shadow") and _iou(
                (grown.x, grown.y, grown.x + grown.w, grown.y + grown.h),
                (o.rect.x, o.rect.y, o.rect.x + o.rect.w, o.rect.y + o.rect.h)) > 0
               for o in blocks):
            continue
        if grown.w * grown.h <= r.w * r.h * 1.05:
            continue
        b.rect = grown
        b.origin_rect = grown


# ── optional clean-background validation ────────────────────────────────────
def validate_clean_background(
    work_pdf: bytes, clean_pdf: bytes, exported_blocks, tol_pt: float, diff_max: float,
) -> tuple[bool, str]:
    """Confirm a supplied clean-background PDF lines up with the working artwork before the export
    injects blocks straight onto it: same page count, matching page sizes (within ``tol_pt``), and a
    low raster difference *outside* the editable block rects (where the two should be identical — the
    clean copy differs only where the placeholder text was removed). Returns (ok, reason)."""
    a = pdfium.PdfDocument(work_pdf)
    b = pdfium.PdfDocument(clean_pdf)
    try:
        if len(a) != len(b):
            return False, f"page count differs (artwork {len(a)}, clean background {len(b)})"
        rects_by_page: dict[int, list] = {}
        for blk in exported_blocks:
            rects_by_page.setdefault(blk.page, []).append(blk.rect)
        dpi = 100.0
        scale = dpi / 72.0
        for i in range(len(a)):
            aw, ah = a[i].get_size()
            bw, bh = b[i].get_size()
            if abs(aw - bw) > tol_pt or abs(ah - bh) > tol_pt:
                return False, (f"page {i} size differs (artwork {aw:.0f}×{ah:.0f}pt, "
                               f"clean {bw:.0f}×{bh:.0f}pt)")
            ia = a[i].render(scale=scale).to_pil().convert("L")
            ib = b[i].render(scale=scale).to_pil().convert("L")
            if ia.size != ib.size:
                ib = ib.resize(ia.size)
            W, H = ia.size
            masks = []
            for r in rects_by_page.get(i, []):
                masks.append((int(r.x * scale), int(r.y * scale),
                              int((r.x + r.w) * scale), int((r.y + r.h) * scale)))
            pa, pb = ia.load(), ib.load()
            tot = 0.0
            cnt = 0
            step = max(1, int((W * H / 20000) ** 0.5)) if W * H > 20000 else 1
            for yy in range(0, H, step):
                for xx in range(0, W, step):
                    if any(mx0 <= xx <= mx1 and my0 <= yy <= my1 for (mx0, my0, mx1, my1) in masks):
                        continue
                    tot += abs(pa[xx, yy] - pb[xx, yy]) / 255.0
                    cnt += 1
            if cnt and (tot / cnt) > diff_max:
                return False, (f"page {i}: clean background differs from the artwork outside the text "
                               f"areas (mean diff {tot / cnt:.2f} > {diff_max}) — is it the right file?")
        return True, ""
    finally:
        a.close()
        b.close()


# ── preview rendering ──────────────────────────────────────────────────────
def render_page_png(pdf_bytes: bytes, page_index: int, dpi: int) -> tuple[bytes, int, int]:
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page = doc[page_index]
        pil = page.render(scale=dpi / 72).to_pil().convert("RGB")
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue(), pil.width, pil.height
    finally:
        doc.close()
