"""Text drop shadows: detect a baked shadow in the artwork, carry it onto the editable block, export it.

One module owns shadow pairing and its export colour:

- :func:`attach_shadows` pairs a text block with an offset copy of itself painted beneath it — a vector
  duplicate (the same words in another fill), a stencil/soft-mask image the classifier found over the
  text, or, on a page carrying embedded OnPrintShop blocks, an offset copy of the placeholder glyphs in
  the artwork. A pair is never *assumed* to be a shadow: it is scored from independent signals
  (offset vs font size, paint order, colour/alpha, shape, consistency with other pairs, roles) and only
  strong evidence (High, ≥ :data:`HIGH`) absorbs the copy — it becomes a ``text_shadow`` block that
  cleanup erases, and the parent gets a detected :class:`TextShadow`. Medium evidence erases nothing:
  the copy stays artwork flagged ``possible_shadow`` and the parent holds a *disabled* suggestion for
  staff to accept (:func:`apply_shadow_action` ``"attach"``) or reject (``"dismiss"``). Low evidence
  leaves detection's blocks exactly as they were.
- :func:`export_shadow_colors` / :func:`shadow_export_color` compute the colour written to the PDFlib
  ``shadow`` property.

**Opacity limitation.** A PDFlib Block text shadow is opaque — it has a fill colour and an offset but
no transparency. Opacity is therefore approximated by pre-blending the shadow colour toward the local
background, ``C = α·C_shadow + (1 − α)·C_bg``, where ``C_bg`` is the median of the cleaned substrate
under the shadow's own footprint (the block rect shifted by the offset, minus the text's rect). Over a
solid background this is exact; over a photograph or gradient one colour cannot follow the background
the way the editor preview does, so the exported shadow is approximate there and the document carries
a warning naming the block.
"""

from __future__ import annotations

import io
import logging
import math
import re
import statistics
from dataclasses import dataclass, field, replace
from typing import Callable, Literal, Optional

from . import aieffects, analysis
from .classify import STENCIL_CANDIDATE, _overlap_fraction, _rect_tuple
from .contracts import Color, DetectedBlock, Document, Rect, TextShadow

log = logging.getLogger(__name__)

# ── confidence bands ──
HIGH = 0.80     # ≥ ⇒ absorb: the copy becomes a text_shadow erased by cleanup, parent gets the shadow
MEDIUM = 0.50   # [MEDIUM, HIGH) ⇒ suggest: nothing erased, copy flagged, parent holds a disabled shadow
REVIEW_REASON = "possible_shadow"
ShadowAction = Literal["attach", "dismiss"]
_VETO_CAP = 0.45  # any design-like signal caps the score in the Low band (never absorbed or suggested)

# ── signal weights (sum 1.0); score = 0.5 + 0.5 · Σ weight · signal, each signal in [-1, +1] ──
_WEIGHTS = {"offset": 0.25, "order": 0.15, "color": 0.20, "shape": 0.15, "consistency": 0.10,
            "role": 0.15}

# ── geometry, relative to the font size ──
_SHADOW_OFFSET = 0.15   # an offset ≤ this × size on both axes is shadow-like
_DESIGN_OFFSET = 0.35   # an offset > this × size is a separate design element
_MIN_OVERLAP = 0.50     # copy ∩ parent / smaller area below this ⇒ not a shadow of it
_TINY_OFFSET_PT = 0.25  # an axis offset below max(this, 2% of size) counts as zero
_PAIR_REACH = 0.60      # candidate pairs are searched (and scored) up to this × size …
_PAIR_REACH_MIN_PT = 6.0  # … or this many points, so design-like pairs are scored and logged too
_SIZE_SAME, _SIZE_DIFF = 0.03, 0.10
_EXTENT_SAME, _EXTENT_DIFF = 0.05, 0.15
_PATTERN_REPEATS = 3    # the copy's words appear this often on the page ⇒ a repeated pattern/watermark
_CONSISTENT_PT = 0.30   # two pairs share an offset within this, per axis …
_CONSISTENT_RGB = 0.05  # … and a colour within this, per channel

# ── colour classes ──
_NEUTRAL_SAT = 0.15     # max−min channel spread at or below this is a neutral (grey/black/white)
_SATURATED = 0.25
_HUE_FAMILY_DEG = 40.0
_HIGHLIGHT_LUM = 0.85   # a near-white copy brighter than its text is a highlight/echo, not a shadow
_SOFT_DEFAULT_ALPHA = 0.5  # a soft-masked stencil whose mask could not be decoded

# ── soft raster shadows, measured by shape (see _measure_soft) ──
# a measured soft raster weighs its shape match most: it is the one signal a design element can't fake
_SOFT_WEIGHTS = {"offset": 0.15, "order": 0.15, "color": 0.15, "shape": 0.30, "consistency": 0.10,
                 "role": 0.15}
_CORR_HIGH = 0.85       # shape correlation ≥ this lifts the single-axis / zero-offset vetoes (soft only)
_CORR_LOW = 0.50        # shape correlation < this: the raster is not the text's shape (veto)
_GLOW_MIN_BLUR = 0.04   # a zero-offset soft raster is a glow only when its blur is ≥ this × font size
_GLYPH_PAD = 0.25       # the parent's glyph boxes, padded by this × font size, bound its text-only render
_GLYPH_PAD_MIN_PT = 0.3
_MIN_INK = 1.0          # summed coverage (pixels) below this: nothing to measure
_SIGMAS_PX = (0.0, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0)
_SUPERSAMPLE = 4        # glyphs are rendered this much finer than the shadow's grid, then averaged down
_MAX_RENDER_PX = 24_000_000  # … or less, to keep that render at most this big
_MAX_GRID_PX = 6_000_000     # a shadow raster (with its search border) above this is not measured
_AGREE_PX = 1.5         # one effect's offsets differ by at most this many raster pixels between texts
_AGREE_BLUR = 0.25      # … and its blurs by at most this fraction
_BLUR_PER_SIGMA = 1.0   # blur (pt) = this × the fitted Gaussian σ (Illustrator's drop-shadow blur ≈ σ)
_TEXT_ONLY_OPS = frozenset({"q", "Q", "cm", "BT", "ET", "Tc", "Tw", "Tz", "TL", "Tf", "Tr", "Ts", "Td",
                            "TD", "Tm", "T*", "Tj", "TJ", "'", '"', "d0", "d1"})
# Illustrator's own effect values replace the measured ones when they agree within these
_AI_OFFSET_TOL = 0.12   # × font size, per axis (at least _AI_OFFSET_TOL_MIN_PT)
_AI_OFFSET_TOL_MIN_PT = 0.5
_AI_BLUR_TOL = 1.0      # |blur − effect blur| ≤ this × max(effect blur, measured blur, _AI_BLUR_TOL_MIN_PT)
_AI_BLUR_TOL_MIN_PT = 0.5

# ── export background sampling ──
_MIN_SAMPLE_PX = 20
_NONUNIFORM_IQR = 24.0  # per-channel inter-quartile range (0..255) above this ⇒ gradient/photo
_WHITE = (1.0, 1.0, 1.0)
_WARNING_FMT = 'Shadow opacity on "{name}" is approximate over a non-uniform background'
_WARNING_RE = re.compile(r'^Shadow opacity on ".*" is approximate over a non-uniform background$')


# ── colour helpers ──────────────────────────────────────────────────────────
def shadow_rgb(color: Optional[Color]) -> tuple:
    """RGB (0..1) of a contracts Color in any space; black when unknown (a spot uses its tint)."""
    if color is None or not color.values:
        return (0.0, 0.0, 0.0)
    v = [max(0.0, min(1.0, float(x))) for x in color.values]
    if color.space == "rgb" and len(v) >= 3:
        return (v[0], v[1], v[2])
    if color.space == "gray":
        return (v[0], v[0], v[0])
    if color.space == "cmyk" and len(v) >= 4:
        return analysis._cmyk_to_rgb(*v[:4])
    g = 1.0 - v[0]
    return (g, g, g)


def _lum(rgb: tuple) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _sat(rgb: tuple) -> float:
    return max(rgb) - min(rgb)


def _hue(rgb: tuple) -> float:
    r, g, b = rgb
    mx, mn = max(rgb), min(rgb)
    d = mx - mn
    if d <= 1e-9:
        return 0.0
    if mx == r:
        h = ((g - b) / d) % 6
    elif mx == g:
        h = (b - r) / d + 2
    else:
        h = (r - g) / d + 4
    return h * 60.0


def _hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def blend(shadow: tuple, alpha: float, background: tuple) -> tuple:
    """``α·shadow + (1 − α)·background`` per channel, rounded for the block dict."""
    a = max(0.0, min(1.0, alpha))
    return tuple(round(a * s + (1.0 - a) * g, 4) for s, g in zip(shadow, background))


# ── pairing model ───────────────────────────────────────────────────────────
@dataclass
class _Layer:
    """One painted copy of the text: where it is and how it was painted."""

    rect: tuple                 # (x0, y0, x1, y1) PDF points, top-left origin
    size: float                 # font size (pt)
    font: Optional[str]
    rgb: Optional[tuple]        # fill colour; None = unknown
    alpha: float = 1.0
    order: Optional[int] = None  # paint order; None = unknown
    soft: bool = False          # a soft-masked stencil (blurred shadow)
    glyph_keys: frozenset = frozenset()  # (path, op_index, glyph_index) of the copy's glyphs, if vector

    @property
    def center(self) -> tuple:
        return ((self.rect[0] + self.rect[2]) / 2.0, (self.rect[1] + self.rect[3]) / 2.0)


@dataclass
class _Measure:
    """A soft raster shadow measured against its text's glyphs (top-left frame, +y down)."""

    offset: tuple   # (dx, dy) pt: the shift at which the glyphs best match the shadow
    corr: float     # normalised cross-correlation of the shadow with the blurred, offset glyphs
    blur: float     # pt (``_BLUR_PER_SIGMA`` × the best-fitting Gaussian σ)
    pixel: float = 0.0  # pt: size of the shadow's own raster pixel


@dataclass
class _Pair:
    kind: str                       # "vector" | "stencil" | "embedded"
    parent: DetectedBlock
    copy: Optional[DetectedBlock]   # None for an embedded copy found only in the artwork
    p: _Layer
    c: _Layer
    signals: dict = field(default_factory=dict)
    vetoes: list = field(default_factory=list)
    score: float = 0.0
    measure: Optional[_Measure] = None   # a soft raster measured by shape
    effect: Optional[aieffects.AiDropShadow] = None  # the Illustrator effect its values came from

    @property
    def offset(self) -> tuple:
        if self.measure is not None:
            return self.measure.offset
        (px, py), (cx, cy) = self.p.center, self.c.center
        return (cx - px, cy - py)


def _norm_text(text: Optional[str]) -> str:
    return " ".join((text or "").lower().split())


def _size_of(b: DetectedBlock) -> float:
    r = b.origin_rect or b.rect
    return float(b.size) if b.size else max(r.h, 1.0)


def _dev_to_tl(bbox: tuple, page_h: float) -> tuple:
    return (bbox[0], page_h - bbox[3], bbox[2], page_h - bbox[1])


def _tl_to_dev(rect: tuple, page_h: float) -> tuple:
    return (rect[0], page_h - rect[3], rect[2], page_h - rect[1])


def _paint_key(g: analysis.GlyphRun) -> tuple:
    rgb = tuple(round(v, 3) for v in g.fill_rgb) if g.fill_rgb is not None else None
    return (rgb, round(g.fill_alpha, 2))


def _glyphs_in_tl(structure: analysis.Structure, page: int, rect: tuple, page_h: float) -> list:
    x0, y0, x1, y1 = _tl_to_dev(rect, page_h)
    out = []
    for g in structure.glyphs_for_page(page):
        if g.tr in (3, 7):
            continue  # invisible text is not a painted layer
        cx, cy = (g.bbox[0] + g.bbox[2]) / 2.0, (g.bbox[1] + g.bbox[3]) / 2.0
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            out.append(g)
    return out


def _paint_groups(glyphs: list) -> dict:
    groups: dict[tuple, list] = {}
    for g in glyphs:
        groups.setdefault(_paint_key(g), []).append(g)
    return groups


def _group_bbox(glyphs: list) -> tuple:
    return (min(g.bbox[0] for g in glyphs), min(g.bbox[1] for g in glyphs),
            max(g.bbox[2] for g in glyphs), max(g.bbox[3] for g in glyphs))


def _union(a: tuple, b: tuple, pad: float = 1.0) -> tuple:
    return (min(a[0], b[0]) - pad, min(a[1], b[1]) - pad, max(a[2], b[2]) + pad, max(a[3], b[3]) + pad)


def _split_layers(structure, page: int, page_h: float, a: DetectedBlock, b: DetectedBlock):
    """The glyph groups (one paint each) that draw blocks ``a`` and ``b``: (glyphs_a, glyphs_b), or None
    when the two cannot be told apart by paint. Groups are matched to the blocks by least squared
    centre distance, which is invariant to the systematic offset between pdfium's object bounds and
    the font-metric glyph boxes (both layers share it)."""
    ra, rb = _rect_tuple(a), _rect_tuple(b)
    groups = [gs for gs in _paint_groups(_glyphs_in_tl(structure, page, _union(ra, rb), page_h)).values()]
    if len(groups) < 2:
        return None
    ca = ((ra[0] + ra[2]) / 2, (ra[1] + ra[3]) / 2)
    cb = ((rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2)
    centers = []
    for gs in groups:
        x0, y0, x1, y1 = _dev_to_tl(_group_bbox(gs), page_h)
        centers.append(((x0 + x1) / 2, (y0 + y1) / 2))

    def d2(p, q):
        return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2

    best = None
    for i in range(len(groups)):
        for j in range(len(groups)):
            if i == j:
                continue
            cost = d2(centers[i], ca) + d2(centers[j], cb)
            if best is None or cost < best[0]:
                best = (cost, i, j)
    return groups[best[1]], groups[best[2]]


def _layer_from_glyphs(rect: tuple, size: float, font: Optional[str], glyphs: list,
                       fallback_rgb: Optional[tuple]) -> _Layer:
    rgbs = [g.fill_rgb for g in glyphs if g.fill_rgb is not None]
    rgb = max(set(rgbs), key=rgbs.count) if rgbs else fallback_rgb
    alphas = sorted(g.fill_alpha for g in glyphs)
    # the content stream's font resource is authoritative for "same font?"; the detected name is often
    # missing (subset/standard fonts) or shared by two weights after cleaning
    fonts = [g.font_name for g in glyphs if g.font_name]
    return _Layer(
        rect=rect, size=size, font=max(set(fonts), key=fonts.count) if fonts else font, rgb=rgb,
        alpha=alphas[len(alphas) // 2] if alphas else 1.0,
        order=min(g.paint_order for g in glyphs) if glyphs else None,
        glyph_keys=frozenset((g.path, g.op_index, g.glyph_index) for g in glyphs),
    )


def _block_rgb(b: DetectedBlock) -> Optional[tuple]:
    return shadow_rgb(b.color) if b.color is not None and b.color.values else None


# ── signals ─────────────────────────────────────────────────────────────────
def _sig_offset(pair: _Pair) -> float:
    size = max(pair.p.size or pair.c.size, 1.0)
    dx, dy = pair.offset
    tiny = max(_TINY_OFFSET_PT, 0.02 * size)
    ratio = max(abs(dx), abs(dy)) / size
    if _overlap_fraction(pair.p.rect, pair.c.rect) < _MIN_OVERLAP:
        pair.vetoes.append("low_overlap")
        return -1.0
    if ratio > _DESIGN_OFFSET:
        pair.vetoes.append("offset_large")
        return -1.0
    still_x, still_y = abs(dx) <= tiny, abs(dy) <= tiny
    # a soft raster that is unmistakably the text's blurred shape may fall straight down or sit centred
    # as a glow; a hard (vector/stencil) copy keeps these vetoes, which separate design echoes
    lifted = pair.measure is not None and pair.measure.corr >= _CORR_HIGH
    if still_x and still_y:
        if lifted and pair.measure.blur >= _GLOW_MIN_BLUR * size:
            return 1.0
        pair.vetoes.append("no_offset")  # an exact overlay is the text's own rendering, not a shadow
        return -1.0
    if still_x != still_y:
        if lifted:
            return 1.0 if ratio <= _SHADOW_OFFSET else -0.4
        pair.vetoes.append("single_axis")
        return -1.0
    if ratio <= _SHADOW_OFFSET and (dx > 0) == (dy > 0):
        return 1.0
    return -0.4  # a plausible but unusual offset (moderate distance, or mixed light direction)


def _sig_order(pair: _Pair) -> float:
    if pair.c.order is None or pair.p.order is None:
        return 0.0
    if pair.c.order < pair.p.order:
        return 1.0
    pair.vetoes.append("painted_on_top")
    return -1.0


def _sig_color(pair: _Pair) -> float:
    c, p = pair.c, pair.p
    if c.soft:
        return 1.0
    if c.alpha < p.alpha - 0.05:
        return 1.0
    if c.rgb is None:
        return 0.0
    prgb = p.rgb if p.rgb is not None else (0.0, 0.0, 0.0)
    lum_c, lum_p = _lum(c.rgb), _lum(prgb)
    if lum_c > _HIGHLIGHT_LUM and lum_c > lum_p + 0.15:
        pair.vetoes.append("brighter")
        return -1.0
    if _sat(c.rgb) <= _NEUTRAL_SAT:
        return 1.0
    if (_sat(c.rgb) > _SATURATED and _sat(prgb) > _SATURATED
            and _hue_distance(_hue(c.rgb), _hue(prgb)) <= _HUE_FAMILY_DEG and lum_c < lum_p):
        return 0.5  # a darker tone of the text's own hue
    if _sat(c.rgb) > _SATURATED:
        pair.vetoes.append("saturated_or_other_hue")
        return -1.0
    return 0.0


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-6)


def _sig_shape(pair: _Pair) -> float:
    p, c = pair.p, pair.c
    pw, ph = p.rect[2] - p.rect[0], p.rect[3] - p.rect[1]
    cw, ch = c.rect[2] - c.rect[0], c.rect[3] - c.rect[1]
    if pair.kind == "stencil" or c.soft:
        if c.soft:
            if pair.measure is None:
                return 0.0  # a blurred shadow's image carries padding; its extent says nothing
            corr = pair.measure.corr
            if corr < _CORR_LOW:
                pair.vetoes.append("shape_mismatch")
                return -1.0
            return min(1.0, (corr - _CORR_LOW) / (_CORR_HIGH - _CORR_LOW))
        ext = max(_rel(pw, cw), _rel(ph, ch))
        if ext > _EXTENT_DIFF:
            pair.vetoes.append("extent_differs")
            return -1.0
        return 1.0 if ext <= _EXTENT_SAME else 0.0
    if p.font and c.font and p.font != c.font:
        pair.vetoes.append("font_differs")
        return -1.0
    ds = _rel(p.size, c.size)
    if ds > _SIZE_DIFF:
        pair.vetoes.append("size_differs")
        return -1.0
    dw = _rel(pw, cw)
    if dw > _EXTENT_DIFF:
        pair.vetoes.append("extent_differs")
        return -1.0
    return 1.0 if ds <= _SIZE_SAME and dw <= _EXTENT_SAME else 0.0


def _sig_role(pair: _Pair, blocks: list[DetectedBlock]) -> float:
    parent = pair.parent
    if not parent.exported:
        pair.vetoes.append("parent_not_exported")
        return -1.0
    if pair.copy is not None and pair.copy.kind == "text":
        words = _norm_text(pair.copy.text)
        repeats = sum(1 for b in blocks if b.page == pair.copy.page and b.kind == "text"
                      and b.id != parent.id and _norm_text(b.text) == words)
        if repeats >= _PATTERN_REPEATS:
            pair.vetoes.append("repeated_pattern")
            return -1.0
    return 1.0 if parent.content_role == "dynamic_text" else 0.0


def _sig_consistency(pair: _Pair, pairs: list[_Pair]) -> float:
    dx, dy = pair.offset
    for other in pairs:
        if other is pair or other.parent.page != pair.parent.page:
            continue
        odx, ody = other.offset
        if abs(odx - dx) > _CONSISTENT_PT or abs(ody - dy) > _CONSISTENT_PT:
            continue
        a, b = pair.c.rgb, other.c.rgb
        if a is None or b is None or max(abs(x - y) for x, y in zip(a, b)) <= _CONSISTENT_RGB:
            return 1.0
    return 0.0


def _score(pairs: list[_Pair], blocks: list[DetectedBlock]) -> None:
    for pair in pairs:
        pair.signals = {
            "offset": _sig_offset(pair), "order": _sig_order(pair), "color": _sig_color(pair),
            "shape": _sig_shape(pair), "role": _sig_role(pair, blocks),
        }
    for pair in pairs:
        pair.signals["consistency"] = _sig_consistency(pair, pairs)
        weights = _SOFT_WEIGHTS if pair.measure is not None else _WEIGHTS
        total = sum(weights[k] * v for k, v in pair.signals.items())
        score = max(0.0, min(1.0, 0.5 + 0.5 * total))
        if pair.vetoes:
            score = min(score, _VETO_CAP)
        pair.score = round(score, 3)
        dx, dy = pair.offset
        m = pair.measure
        log.info(
            "shadow pair %s: parent=%s copy=%s offset=(%.2f, %.2f)pt%s signals=%s vetoes=%s score=%.3f",
            pair.kind, pair.parent.name, pair.copy.name if pair.copy else "<artwork>", dx, dy,
            f" corr={m.corr:.3f} blur={m.blur:.2f}pt" if m is not None else "",
            {k: round(v, 2) for k, v in pair.signals.items()}, pair.vetoes, pair.score,
        )


# ── soft raster measurement ────────────────────────────────────────────────
def _text_only_pdf(pdf_bytes: bytes, page_index: int, keep: frozenset) -> bytes:
    """A one-page copy of page ``page_index`` that paints, in black, only the text show-ops in ``keep``
    — ``(container path, op index)`` as :mod:`analysis` numbers them. Every other show-op is drawn
    invisible (render mode 3, so later glyphs keep their positions); colour, paths, clips, images,
    shadings and forms holding nothing kept are dropped. Each kept form invocation gets its own copy,
    so a form shared with other artwork is never changed for it."""
    import pikepdf

    prefixes = {path[:k] for path, _op in keep for k in range(1, len(path) + 1)}
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        for i in reversed(range(len(pdf.pages))):
            if i != page_index:
                del pdf.pages[i]
        page = pdf.pages[0]
        for key in ("/PieceInfo", "/Annots"):
            if key in page.obj:
                del page.obj[key]

        def op(operands, name):
            return pikepdf.ContentStreamInstruction(operands, pikepdf.Operator(name))

        def rewrite(owner, resources, path, mode: int) -> tuple:
            xobjects = resources.get("/XObject") if resources is not None else None
            forms = pikepdf.Dictionary()
            kept = [op([0], "g"), op([0], "G")]
            saved: list[int] = []   # text render mode is graphics state: q/Q save and restore it
            for idx, item in enumerate(pikepdf.parse_content_stream(owner)):
                if isinstance(item, pikepdf.ContentStreamInlineImage):
                    continue
                name = str(item.operator)
                if name == "Do":
                    xobj = xobjects.get(item.operands[0]) if xobjects is not None else None
                    if xobj is None or xobj.get("/Subtype") != "/Form":
                        continue
                    child = path + (("form", tuple(xobj.objgen), idx),)
                    if child not in prefixes:
                        continue
                    content, res = rewrite(xobj, xobj.get("/Resources") or resources, child, mode)
                    key = pikepdf.Name(f"/TxOnly{len(forms)}")
                    forms[key] = pdf.make_stream(
                        content, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Form,
                        BBox=xobj.get("/BBox"), Matrix=xobj.get("/Matrix", [1, 0, 0, 1, 0, 0]),
                        Resources=res)
                    kept.append(op([key], "Do"))
                elif name in ("Tj", "TJ", "'", '"') and (path, idx) not in keep:
                    kept += [op([3], "Tr"), item, op([mode], "Tr")]
                elif name in _TEXT_ONLY_OPS:
                    if name == "Tr":
                        mode = int(item.operands[0])
                    elif name == "q":
                        saved.append(mode)
                    elif name == "Q" and saved:
                        mode = saved.pop()
                    kept.append(item)
            res = pikepdf.Dictionary({k: v for k, v in resources.items() if k != "/XObject"}
                                     if resources is not None else {})
            res[pikepdf.Name.XObject] = forms
            return pikepdf.unparse_content_stream(kept), res

        content, res = rewrite(page.obj, page.resources, (("page", page_index),), 0)
        page.obj.Contents = pdf.make_stream(content)
        page.obj.Resources = res
        buf = io.BytesIO()
        pdf.save(buf)
        return buf.getvalue()


class _TextOnlyPages:
    """Text-only renders of chosen glyphs of a document's pages (see :func:`_text_only_pdf`)."""

    def __init__(self, pdf_bytes: bytes):
        self.pdf_bytes = pdf_bytes
        self.docs: dict = {}

    def _page(self, index: int, glyphs: list):
        key = (index, frozenset((g.path, g.op_index) for g in glyphs))
        if key not in self.docs:
            import pypdfium2 as pdfium

            try:
                doc = pdfium.PdfDocument(_text_only_pdf(self.pdf_bytes, index, key[1]))
                page = doc[0]
                self.docs[key] = (doc, page) if not page.get_rotation() else (doc, None)
            except Exception:
                log.exception("text-only render of page %d failed; soft shadows not measured", index)
                self.docs[key] = (None, None)
        return self.docs[key][1]

    def ink(self, index: int, glyphs: list, rect: tuple, width: int, height: int):
        """Coverage (float32 0..1, rows top→bottom) of ``glyphs`` alone on page ``index`` over the device
        ``rect`` (llx, lly, urx, ury), sampled exactly onto a ``width`` × ``height`` pixel grid; None
        if the page can't be rendered."""
        import ctypes

        import numpy as np
        import pypdfium2.raw as pdfium_c

        page = self._page(index, glyphs)
        if page is None or width <= 0 or height <= 0:
            return None
        cl, _cb, _cr, ct = page.get_cropbox()
        pw, ph = page.get_size()
        sx, sy = width / (rect[2] - rect[0]), height / (rect[3] - rect[1])
        # pdfium first maps the page onto int(width) × int(height) top-left pixels; undo that rounding
        # and place rect's top-left corner at pixel 0
        kx, ky = pw / max(int(pw), 1), ph / max(int(ph), 1)
        bitmap = pdfium_c.FPDFBitmap_Create(width, height, 0)
        try:
            pdfium_c.FPDFBitmap_FillRect(bitmap, 0, 0, width, height, 0xFFFFFFFF)
            matrix = pdfium_c.FS_MATRIX(sx * kx, 0.0, 0.0, sy * ky, -(rect[0] - cl) * sx,
                                        -(ct - rect[3]) * sy)
            clip = pdfium_c.FS_RECTF(0.0, 0.0, float(width), float(height))
            pdfium_c.FPDF_RenderPageBitmapWithMatrix(bitmap, page.raw, ctypes.byref(matrix),
                                                     ctypes.byref(clip), 0)
            stride = pdfium_c.FPDFBitmap_GetStride(bitmap)
            buf = ctypes.cast(pdfium_c.FPDFBitmap_GetBuffer(bitmap), ctypes.POINTER(ctypes.c_ubyte))
            px = np.ctypeslib.as_array(buf, shape=(height * stride,)).reshape(height, stride)
            bgr = px[:, : width * 4].reshape(height, width, 4)[:, :, :3].astype(np.float32)
            return 1.0 - bgr.mean(axis=2) / 255.0
        finally:
            pdfium_c.FPDFBitmap_Destroy(bitmap)

    def close(self) -> None:
        for doc, _page in self.docs.values():
            if doc is not None:
                doc.close()
        self.docs.clear()


def _ncc(a, b) -> float:
    """Normalised cross-correlation of two same-shape arrays (0 when either is flat)."""
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum()) / den if den > 1e-12 else 0.0


def _box_mask(box: tuple, rect: tuple, width: int, height: int):
    """1 where a pixel of the ``width`` × ``height`` grid over device ``rect`` lies inside device
    ``box``, else 0."""
    import numpy as np

    sx, sy = width / (rect[2] - rect[0]), height / (rect[3] - rect[1])
    xs = rect[0] + (np.arange(width) + 0.5) / sx
    ys = rect[3] - (np.arange(height) + 0.5) / sy
    mask = np.zeros((height, width), dtype=np.float32)
    mask[np.ix_((ys >= box[1]) & (ys <= box[3]), (xs >= box[0]) & (xs <= box[2]))] = 1.0
    return mask


def _oriented_smask(ip: analysis.ImagePaint):
    """The /SMask samples as laid on the page (rows top→bottom, columns left→right), or None for an
    undecoded mask or a rotated/skewed placement."""
    import numpy as np

    if ip.smask is None:
        return None
    a, b, c, d = ip.ctm[:4]
    if abs(b) > 1e-6 or abs(c) > 1e-6 or abs(a) < 1e-9 or abs(d) < 1e-9:
        return None
    m = ip.smask
    if a < 0:
        m = m[:, ::-1]
    if d < 0:
        m = m[::-1, :]
    return np.ascontiguousarray(m, dtype=np.float32)


def _peak(a: float, m: float, z: float) -> float:
    """Where the parabola through three equally spaced samples around a peak tops out, in samples from
    the middle one (within ±0.5)."""
    den = a - 2 * m + z
    return max(-0.5, min(0.5, 0.5 * (a - z) / den)) if den < 0 else 0.0


def _best_shift(alpha, spectrum, ink, reach_x: int, reach_y: int, sigma: float) -> tuple:
    """(match, x, y): the pixel shift within ±reach at which ``ink``, blurred by ``sigma``, best covers
    ``alpha``, and how alike the two then are.

    Every shift is tried at once by cross-correlation (FFT; ``spectrum`` is ``alpha``'s and ``ink`` a
    spectrum too), refined below one pixel. Both arrays carry ``reach`` pixels of empty border so no
    shift wraps content around; the match is scored inside it, on the shadow's own raster — over the
    border, any box of the right size would look like the text."""
    import numpy as np

    h, w = alpha.shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    blurred = ink * np.exp(-2.0 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy)) if sigma > 0 else ink
    corr = np.fft.irfft2(spectrum * np.conj(blurred), (h, w))
    win = np.roll(corr, (reach_y, reach_x), (0, 1))[: 2 * reach_y + 1, : 2 * reach_x + 1]
    y, x = (int(v) for v in np.unravel_index(int(win.argmax()), win.shape))
    dx, dy = float(x - reach_x), float(y - reach_y)
    if 0 < x < 2 * reach_x:
        dx += _peak(float(win[y, x - 1]), float(win[y, x]), float(win[y, x + 1]))
    if 0 < y < 2 * reach_y:
        dy += _peak(float(win[y - 1, x]), float(win[y, x]), float(win[y + 1, x]))
    moved = np.fft.irfft2(blurred * np.exp(-2j * math.pi * (fx * dx + fy * dy)), (h, w))
    own = np.s_[reach_y:h - reach_y, reach_x:w - reach_x]
    return _ncc(alpha[own], moved[own]), dx, dy


def _measure_soft(ip: analysis.ImagePaint, glyphs: list, parent_dev: tuple, size: float,
                  pages: Optional[_TextOnlyPages]) -> Optional[_Measure]:
    """Measure a soft raster shadow against the glyphs of the text it lies under, by shape.

    Only the parent's own show-ops are rendered (text-only, black), over the shadow's own pixel grid,
    bounded by the parent's box (``parent_dev`` ∪ its glyph boxes, padded). The glyphs, blurred at
    candidate σ, are slid over the shadow's mask: the shift with the highest normalised
    cross-correlation is the offset, the best σ the blur, that correlation the shape match. (Comparing
    the two centroids instead is not reliable: on a line many times wider than the offset, a fraction
    of a percent more ink at one end moves the centroid by as much as the shadow itself.) The glyphs are
    rendered finer than the shadow's grid and averaged down, because pdfium snaps small text to whole
    pixels, which would quantise the offset. None when anything is missing (no render, undecoded mask,
    rotated placement, no ink)."""
    import numpy as np

    alpha = _oriented_smask(ip)
    if alpha is None or pages is None or not glyphs or float(alpha.sum()) < _MIN_INK:
        return None
    h, w = alpha.shape
    rect = ip.device_rect
    pt_x, pt_y = (rect[2] - rect[0]) / w, (rect[3] - rect[1]) / h
    reach_pt = max(_PAIR_REACH * size, _PAIR_REACH_MIN_PT)
    rx, ry = int(math.ceil(reach_pt / pt_x)), int(math.ceil(reach_pt / pt_y))
    gw, gh = w + 2 * rx, h + 2 * ry
    if gw * gh > _MAX_GRID_PX:
        return None
    grid = (rect[0] - rx * pt_x, rect[1] - ry * pt_y, rect[2] + rx * pt_x, rect[3] + ry * pt_y)
    fine = max(1, min(_SUPERSAMPLE, int(math.sqrt(_MAX_RENDER_PX / (gw * gh)))))
    ink = pages.ink(ip.page, glyphs, grid, gw * fine, gh * fine)
    if ink is None:
        return None
    pad = max(_GLYPH_PAD_MIN_PT, _GLYPH_PAD * size)
    ink = ink * _box_mask(_union(_group_bbox(glyphs), parent_dev, pad), grid, gw * fine, gh * fine)
    ink = ink.reshape(gh, fine, gw, fine).mean(axis=(1, 3))
    if float(ink.sum()) < _MIN_INK:
        return None
    alpha = np.pad(alpha, ((ry, ry), (rx, rx)))
    spectrum, ink = np.fft.rfft2(alpha), np.fft.rfft2(ink)
    fits = [(*_best_shift(alpha, spectrum, ink, rx, ry, s), s) for s in _SIGMAS_PX]
    best = max(range(len(fits)), key=lambda i: fits[i][0])
    corr, dx, dy, sigma = fits[best]
    if 0 < best < len(fits) - 1:
        # parabolic refinement of σ between the neighbouring candidates
        t = _peak(fits[best - 1][0], corr, fits[best + 1][0])
        sigma += t * (fits[best + 1][3] - sigma if t > 0 else sigma - fits[best - 1][3])
    blur = _BLUR_PER_SIGMA * sigma * (pt_x + pt_y) / 2.0
    return _Measure(offset=(round(dx * pt_x, 3), round(dy * pt_y, 3)), corr=round(corr, 3),
                    blur=round(blur, 3), pixel=max(pt_x, pt_y))


def _agree_on_offsets(pairs: list[_Pair]) -> None:
    """Soft shadows of one page that look like one effect (same colour and blur, offsets within
    ``_AGREE_PX`` raster pixels) share their median offset.

    Illustrator bakes each shadow on a whole-pixel grid, so the same effect lands up to a pixel off from
    one text to the next; the median of several is closer to the setting than any one of them. Shadows
    further apart than that are different effects and keep their own offsets."""
    left = [p for p in pairs if p.measure is not None and p.measure.corr >= _CORR_HIGH]

    def alike(a: _Pair, b: _Pair) -> bool:
        ma, mb = a.measure, b.measure
        tol = _AGREE_PX * min(ma.pixel, mb.pixel)
        ca, cb = a.c.rgb, b.c.rgb
        return (a.parent.page == b.parent.page
                and abs(ma.offset[0] - mb.offset[0]) <= tol and abs(ma.offset[1] - mb.offset[1]) <= tol
                and abs(ma.blur - mb.blur) <= max(_AGREE_BLUR * max(ma.blur, mb.blur), ma.pixel / 2.0)
                and (ca is None or cb is None
                     or max(abs(x - y) for x, y in zip(ca, cb)) <= _CONSISTENT_RGB))

    while left:
        group = max(([q for q in left if alike(p, q)] for p in left), key=len)
        if len(group) < 2:
            return
        offset = tuple(round(statistics.median(q.measure.offset[i] for q in group), 3) for i in (0, 1))
        for q in group:
            log.info("shadow of %s: offset %s taken as %s, agreed by %d shadows", q.parent.name,
                     q.measure.offset, offset, len(group))
        taken = {id(q) for q in group}
        for q in group:
            q.measure = replace(q.measure, offset=offset)
        left = [p for p in left if id(p) not in taken]


def _match_effect(pair: _Pair, effects: list) -> Optional[aieffects.AiDropShadow]:
    """The Illustrator drop-shadow effect that best explains a measured soft raster, if one agrees with
    the measured offset and blur within tolerance."""
    m = pair.measure
    if m is None or not effects:
        return None
    size = max(pair.p.size or pair.c.size, 1.0)
    tol = max(_AI_OFFSET_TOL_MIN_PT, _AI_OFFSET_TOL * size)
    best = None
    for e in effects:
        ex, ey = abs(e.horz - m.offset[0]), abs(e.vert - m.offset[1])
        eb = abs(e.blur - m.blur)
        if ex > tol or ey > tol or eb > _AI_BLUR_TOL * max(e.blur, m.blur, _AI_BLUR_TOL_MIN_PT):
            continue
        cost = ex + ey + eb
        if best is None or cost < best[0]:
            best = (cost, e)
    return best[1] if best is not None else None


# ── candidate generation ───────────────────────────────────────────────────
def _within_reach(a: tuple, b: tuple, size: float) -> bool:
    reach = max(_PAIR_REACH * size, _PAIR_REACH_MIN_PT)
    (ax, ay), (bx, by) = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return abs(ax - bx) <= reach and abs(ay - by) <= reach


def _vector_pairs(blocks, structure, page_heights) -> list[_Pair]:
    """Two text blocks with the same words near each other, painted as separable layers; the one
    painted first is the candidate shadow (it lies beneath)."""
    texts = [b for b in blocks if b.kind == "text" and _norm_text(b.text) and b.shadow_of is None]
    pairs = []
    for i, a in enumerate(texts):
        for b in texts[i + 1:]:
            if a.page != b.page or _norm_text(a.text) != _norm_text(b.text):
                continue
            ra, rb = _rect_tuple(a), _rect_tuple(b)
            if not _within_reach(ra, rb, max(_size_of(a), _size_of(b))):
                continue
            ph = page_heights[a.page] if a.page < len(page_heights) else 0.0
            split = _split_layers(structure, a.page, ph, a, b)
            if split is None:
                log.info("shadow pair skipped: %s / %s share one paint (no separable layers)", a.name, b.name)
                continue
            la = _layer_from_glyphs(ra, _size_of(a), a.font, split[0], _block_rgb(a))
            lb = _layer_from_glyphs(rb, _size_of(b), b.font, split[1], _block_rgb(b))
            if (lb.order or 0) < (la.order or 0):
                a_, b_, la, lb = b, a, lb, la
            else:
                a_, b_ = a, b
            # a_ painted first ⇒ the candidate shadow; b_ is the text it would shadow
            pairs.append(_Pair(kind="vector", parent=b_, copy=a_, p=lb, c=la))
    return pairs


def _stencil_paint(structure, b: DetectedBlock, page_h: float) -> Optional[analysis.ImagePaint]:
    img_dev = analysis.block_rect_dev(b, page_h)
    for ip in structure.image_paints:
        if ip.page == b.page and ip.is_stencil and ip.form_solo and \
                _overlap_fraction(img_dev, ip.device_rect) >= 0.5:
            return ip
    return None


def _stencil_pairs(blocks, structure, page_heights,
                   pages: Optional[_TextOnlyPages] = None) -> list[_Pair]:
    """Each pass-1 stencil candidate against the text block it lies over. A soft (blurred) one is
    measured by shape when ``pages`` can render the text (see :func:`_measure_soft`); its colour is
    its own pixels'."""
    pairs = []
    texts = [b for b in blocks if b.kind == "text"]
    for img in blocks:
        if img.kind != "image" or STENCIL_CANDIDATE not in img.issues:
            continue
        ri = _rect_tuple(img)
        over = [(t, _overlap_fraction(ri, _rect_tuple(t))) for t in texts if t.page == img.page]
        over = [(t, f) for t, f in over if f >= 0.5]
        if not over:
            continue
        parent = max(over, key=lambda tf: tf[1])[0]
        ph = page_heights[img.page] if img.page < len(page_heights) else 0.0
        ip = _stencil_paint(structure, img, ph)
        rp = _rect_tuple(parent)
        p_glyphs = _glyphs_in_tl(structure, parent.page, rp, ph)
        p_layer = _layer_from_glyphs(rp, _size_of(parent), parent.font, p_glyphs, _block_rgb(parent))
        soft = bool(ip is not None and ip.has_smask)
        alpha = ip.fill_alpha if ip is not None else 1.0
        measure = None
        if soft:
            alpha *= ip.smask_alpha if ip.smask_alpha is not None else _SOFT_DEFAULT_ALPHA
            try:
                measure = _measure_soft(ip, p_glyphs, analysis.block_rect_dev(parent, ph),
                                        _size_of(parent), pages)
            except Exception:
                log.exception("soft shadow of %s not measured; scored from its bounding box",
                              parent.name)
        rgb = None
        if ip is not None:
            rgb = ip.pixel_rgb if (soft and ip.pixel_rgb is not None) else ip.fill_rgb
        c_layer = _Layer(rect=ri, size=_size_of(parent), font=None, rgb=rgb, alpha=alpha,
                         order=ip.paint_order if ip is not None else None, soft=soft)
        pairs.append(_Pair(kind="stencil", parent=parent, copy=img, p=p_layer, c=c_layer,
                           measure=measure))
    return pairs


def _codes(glyphs: list) -> tuple:
    return tuple(g.code for g in sorted(glyphs, key=lambda g: (round(-g.origin[1], 1), g.origin[0])))


def _awaits_shadow(b: DetectedBlock) -> bool:
    """An exported embedded OPS field whose shadow the artwork may still tell: it has none, or one stored
    without an offset (it would lie exactly under its text, so it says nothing of where it falls)."""
    if b.kind != "text" or b.text or not b.exported:
        return False
    return b.shadow is None or (b.shadow.source_detail == "ops" and not b.shadow.offset_x
                                and not b.shadow.offset_y)


def _embedded_soft_pairs(blocks, structure, page_heights,
                         pages: Optional[_TextOnlyPages] = None) -> list[_Pair]:
    """The soft (blurred) stencils under embedded OPS fields, measured against the placeholder glyphs in
    the artwork. An OPS page has no image blocks, so they come straight from the page structure; one that
    can't be measured is left alone — the field's box says nothing about where its shadow falls."""
    pairs = []
    fields = [b for b in blocks if _awaits_shadow(b)]
    for ip in structure.image_paints if fields and pages is not None else []:
        if not (ip.is_stencil and ip.form_solo and ip.has_smask):
            continue
        ph = page_heights[ip.page] if ip.page < len(page_heights) else 0.0
        rect = _dev_to_tl(ip.device_rect, ph)
        over = [(b, _overlap_fraction(rect, _rect_tuple(b))) for b in fields if b.page == ip.page]
        parent, overlap = max(over, key=lambda bf: bf[1], default=(None, 0.0))
        if overlap < _MIN_OVERLAP:
            continue
        glyphs = _glyphs_in_tl(structure, ip.page, _rect_tuple(parent), ph)
        if not glyphs:
            continue
        size = sorted(g.font_size for g in glyphs)[len(glyphs) // 2] or _size_of(parent)
        try:
            measure = _measure_soft(ip, glyphs, _group_bbox(glyphs), size, pages)
        except Exception:
            log.exception("soft shadow of %s not measured", parent.name)
            measure = None
        if measure is None:
            continue
        alpha = ip.fill_alpha * (ip.smask_alpha if ip.smask_alpha is not None else _SOFT_DEFAULT_ALPHA)
        p_layer = _layer_from_glyphs(_dev_to_tl(_group_bbox(glyphs), ph), size, None, glyphs,
                                     _block_rgb(parent))
        c_layer = _Layer(rect=rect, size=size, font=None, alpha=alpha, order=ip.paint_order, soft=True,
                         rgb=ip.pixel_rgb if ip.pixel_rgb is not None else ip.fill_rgb)
        pairs.append(_Pair(kind="embedded", parent=parent, copy=None, p=p_layer, c=c_layer,
                           measure=measure))
    return pairs


def _embedded_pairs(blocks, structure, page_heights) -> list[_Pair]:
    """An embedded OPS field has no detected text, but its placeholder may be baked in the artwork with
    an offset copy beneath it: two paint groups under the field with the same glyph codes."""
    pairs = []
    for parent in blocks:
        if not _awaits_shadow(parent):
            continue
        ph = page_heights[parent.page] if parent.page < len(page_heights) else 0.0
        size = _size_of(parent)
        reach = max(_PAIR_REACH * size, _PAIR_REACH_MIN_PT)
        r = _rect_tuple(parent)
        area = (r[0] - reach, r[1] - reach, r[2] + reach, r[3] + reach)
        groups = list(_paint_groups(_glyphs_in_tl(structure, parent.page, area, ph)).values())
        best = None
        for i, g1 in enumerate(groups):
            for g2 in groups[i + 1:]:
                if _codes(g1) != _codes(g2):
                    continue
                if best is None or len(g1) > len(best[0]):
                    best = (g1, g2)
        if best is None:
            continue
        g1, g2 = best
        if min(g.paint_order for g in g2) < min(g.paint_order for g in g1):
            g1, g2 = g2, g1   # g1 painted first ⇒ the candidate shadow
        sizes = sorted(g.font_size for g in g2) or [size]
        c_sizes = sorted(g.font_size for g in g1) or [size]
        p_layer = _layer_from_glyphs(_dev_to_tl(_group_bbox(g2), ph), sizes[len(sizes) // 2],
                                     g2[0].font_name, g2, None)
        c_layer = _layer_from_glyphs(_dev_to_tl(_group_bbox(g1), ph), c_sizes[len(c_sizes) // 2],
                                     g1[0].font_name, g1, None)
        pairs.append(_Pair(kind="embedded", parent=parent, copy=None, p=p_layer, c=c_layer))
    return pairs


# ── applying a decision ─────────────────────────────────────────────────────
def _detected_shadow(pair: _Pair, enabled: bool) -> TextShadow:
    """The parent's shadow from a pair: Illustrator's exact effect values when one matched (its colour
    too, unless the effect darkens the object's own colour), else the measured ones."""
    e = pair.effect
    if e is not None:
        dx, dy, opacity, blur = e.horz, e.vert, e.opacity, e.blur
        rgb = e.rgb if e.rgb is not None else pair.c.rgb
    else:
        dx, dy = pair.offset
        opacity, blur = pair.c.alpha, pair.measure.blur if pair.measure is not None else 0.0
        rgb = pair.c.rgb
    rgb = rgb if rgb is not None else (0.0, 0.0, 0.0)
    return TextShadow(
        enabled=enabled,
        color=Color(space="rgb", values=[round(v, 4) for v in rgb]),
        offset_x=round(dx, 2), offset_y=round(dy, 2),
        opacity=round(max(0.0, min(1.0, opacity)), 3),
        source="detected", confidence=pair.score,
        blur=round(max(0.0, blur), 2),
        source_detail="illustrator" if e is not None else "measured",
    )


def _make_text_shadow(copy: DetectedBlock, parent: DetectedBlock, conf: float) -> None:
    copy.content_role = "text_shadow"
    copy.detected_role = "text_shadow"
    copy.role_confidence = round(conf, 3)
    copy.editable = False
    copy.exported = False
    copy.protected = False
    copy.shadow_of = parent.id
    if STENCIL_CANDIDATE in copy.issues:
        copy.issues.remove(STENCIL_CANDIDATE)
    if REVIEW_REASON in copy.review_reasons:
        copy.review_reasons.remove(REVIEW_REASON)
    copy.requires_review = bool(copy.review_reasons)


def _synth_copy_block(pair: _Pair, blocks: list[DetectedBlock]) -> DetectedBlock:
    parent = pair.parent
    used = {b.name for b in blocks}
    name = f"{parent.name}_shadow"
    n = 2
    while name in used:
        name = f"{parent.name}_shadow_{n}"
        n += 1
    x0, y0, x1, y1 = pair.c.rect
    rect = Rect(x=round(x0, 2), y=round(y0, 2), w=round(x1 - x0, 2), h=round(y1 - y0, 2))
    if pair.c.soft:
        return DetectedBlock(id=f"{parent.id}s", name=name, kind="image", page=parent.page, rect=rect,
                             origin_rect=rect, exported=False, editable=False)
    return DetectedBlock(id=f"{parent.id}s", name=name, kind="text", page=parent.page, rect=rect,
                         origin_rect=rect, font=parent.font, size=pair.c.size or None,
                         color=Color(space="rgb", values=list(pair.c.rgb)) if pair.c.rgb else None,
                         exported=False, editable=False)


def _absorb(pair: _Pair, blocks: list[DetectedBlock]) -> DetectedBlock:
    copy = pair.copy
    if copy is None:
        copy = _synth_copy_block(pair, blocks)
        blocks.append(copy)
    _make_text_shadow(copy, pair.parent, pair.score)
    pair.parent.shadow = _detected_shadow(pair, enabled=True)
    return copy


def _suggest(pair: _Pair) -> None:
    copy = pair.copy
    if copy is not None:
        if pair.kind == "stencil":
            # the stencil stays as artwork (it was never a picture field)
            copy.content_role = "decoration"
            copy.detected_role = "decoration"
            copy.role_confidence = round(pair.score, 3)
            copy.editable = False
            copy.protected = False
            if STENCIL_CANDIDATE in copy.issues:
                copy.issues.remove(STENCIL_CANDIDATE)
        copy.exported = False  # kept as artwork: never erased while the suggestion is open
        copy.shadow_of = pair.parent.id
        copy.requires_review = True
        if REVIEW_REASON not in copy.review_reasons:
            copy.review_reasons.append(REVIEW_REASON)
    pair.parent.shadow = _detected_shadow(pair, enabled=False)


def drop_unresolved_stencils(blocks: list[DetectedBlock]) -> None:
    """Remove the stencil candidates no shadow claimed — a text block's own rendering, which the
    classifier always dropped (cleanup removes it with the text via its form_text path)."""
    blocks[:] = [b for b in blocks if STENCIL_CANDIDATE not in b.issues]


def attach_shadows(blocks: list[DetectedBlock], structure: analysis.Structure,
                   page_heights: list[float], pdf_bytes: Optional[bytes] = None,
                   ai_effects: Optional[list] = None) -> set[str]:
    """Pair text blocks with their baked drop shadows (scored) and apply each decision in place.

    High (≥ HIGH): the copy becomes ``text_shadow`` (``shadow_of`` = parent, not editable/exported) and
    the parent gets ``TextShadow(source="detected", confidence=score)``. On an embedded-OPS page the
    copy exists only in the artwork, so a ``text_shadow`` block is created for it at the copy's own
    glyph box (cleanup erases it there). Medium: nothing is erased — the copy is kept as artwork
    (``exported=False``), flagged ``requires_review`` / ``possible_shadow`` with ``shadow_of`` set, and
    the parent holds the suggestion with ``enabled=False``. Embedded-OPS pages report Medium pairs in
    the log only (there is no copy block to flag); a shadow stored in the OPS block keeps its values
    unless its offset is (0, 0), which the artwork may replace. Low: untouched — except a pass-1 stencil candidate,
    which is dropped as the classifier always did. Mutates ``blocks`` in place; returns the ids of the
    absorbed shadow blocks.

    ``pdf_bytes`` (the document) lets a soft raster shadow be measured by shape against its text's
    glyphs; ``ai_effects`` (:func:`aieffects.read_drop_shadows`) then replace a measured pair's values
    with Illustrator's exact ones when they agree. The effects only refine values: the band comes from
    the geometric score alone, so they never turn a suggestion into an absorbed shadow."""
    pages = _TextOnlyPages(pdf_bytes) if pdf_bytes is not None else None
    try:
        pairs = (_vector_pairs(blocks, structure, page_heights)
                 + _stencil_pairs(blocks, structure, page_heights, pages)
                 + _embedded_pairs(blocks, structure, page_heights)
                 + _embedded_soft_pairs(blocks, structure, page_heights, pages))
    finally:
        if pages is not None:
            pages.close()
    _agree_on_offsets(pairs)
    _score(pairs, blocks)
    absorbed: set[str] = set()
    used: set[str] = set()
    for pair in sorted(pairs, key=lambda p: -p.score):
        ids = {pair.parent.id} | ({pair.copy.id} if pair.copy is not None else set())
        if ids & used or pair.score < MEDIUM:
            continue
        if pair.kind == "embedded" and pair.score < HIGH:
            continue
        used |= ids
        pair.effect = _match_effect(pair, ai_effects or [])
        if pair.effect is not None:
            log.info("shadow of %s: Illustrator effect (%.2f, %.2f) blur %.2f opacity %.2f",
                     pair.parent.name, pair.effect.horz, pair.effect.vert, pair.effect.blur,
                     pair.effect.opacity)
        if pair.score >= HIGH:
            absorbed.add(_absorb(pair, blocks).id)
        else:
            _suggest(pair)
    drop_unresolved_stencils(blocks)
    return absorbed


# ── shadows from the matching Illustrator file ──────────────────────────────
def copy_shadows(blocks: list[DetectedBlock], source: list[DetectedBlock]) -> tuple[int, int]:
    """Give the text fields of a document the shadows found in ``source``, the blocks detected in the
    Illustrator file it was made from: (fields matched, shadows set).

    A PDF whose placeholder text was removed before saving holds no trace of its shadows, but its fields
    still lie where that text was. A field and a source text match when each overlaps the other more than
    any other on the page, at the place they were detected (moving a field doesn't matter). A shadow set
    by staff (``manual``) is never replaced, a switched-off one or an open suggestion gets the values but
    stays off, and a field whose source text has no shadow keeps what it has."""
    fields = [b for b in blocks if b.kind == "text" and b.exported and b.shadow_of is None]
    texts = [b for b in source if b.kind == "text" and b.shadow_of is None]

    def best(b: DetectedBlock, others: list[DetectedBlock]) -> Optional[DetectedBlock]:
        rect = _rect_tuple(b)
        scored = [(_overlap_fraction(rect, _rect_tuple(o)), o) for o in others if o.page == b.page]
        overlap, other = max(scored, key=lambda s: s[0], default=(0.0, None))
        return other if overlap >= _MIN_OVERLAP else None

    matched = updated = 0
    for field_ in fields:
        text = best(field_, texts)
        if text is None or best(text, fields) is not field_:
            continue
        matched += 1
        if text.shadow is None or not text.shadow.enabled:
            continue
        current = field_.shadow
        if current is not None and current.source == "manual":
            continue
        enabled = current.enabled if current is not None else True
        field_.shadow = text.shadow.model_copy(update={"enabled": enabled}, deep=True)
        updated += 1
    log.info("shadow source: %d field(s) matched, %d shadow(s) set", matched, updated)
    return matched, updated


# ── review actions + cleanup bookkeeping ───────────────────────────────────
def shadow_cleanup_ids(blocks: list[DetectedBlock]) -> set[str]:
    """Absorbed shadow blocks cleanup must erase: ``text_shadow`` blocks whose parent is exported. A
    copy still flagged as a possible shadow is artwork until staff decide, so it is never erased."""
    exported = {b.id for b in blocks if b.exported}
    return {b.id for b in blocks
            if b.content_role == "text_shadow" and b.shadow_of is not None and b.shadow_of in exported
            and REVIEW_REASON not in b.review_reasons}


def _cleanup_state(blocks: list[DetectedBlock]) -> frozenset:
    return frozenset(shadow_cleanup_ids(blocks)) | frozenset((b.id, b.exported) for b in blocks)


def apply_shadow_action(doc: Document, parent_id: str, action: str) -> bool:
    """Resolve a possible (medium-confidence) shadow on ``parent_id`` (the copy's id is accepted too).

    ``"attach"`` takes the High path: the copy becomes an absorbed ``text_shadow`` (erased by cleanup
    when the parent is exported) and the parent's suggestion is enabled. ``"dismiss"`` keeps the copy
    as artwork: its review flag and ``shadow_of`` are cleared and the disabled suggestion dropped.
    Pure document mutation. Returns whether what cleanup erases changed (the caller rebuilds the
    substrate). Raises KeyError for an unknown block, LookupError when there is nothing to resolve,
    ValueError for an unknown action."""
    if action not in ("attach", "dismiss"):
        raise ValueError(f"unknown shadow action {action!r}")
    by_id = {b.id: b for b in doc.blocks}
    target = by_id.get(parent_id)
    if target is None:
        raise KeyError(parent_id)
    parent = by_id.get(target.shadow_of, target) if target.shadow_of else target
    copy = next((b for b in doc.blocks
                 if b.shadow_of == parent.id and REVIEW_REASON in b.review_reasons), None)
    suggestion = parent.shadow if (parent.shadow is not None and not parent.shadow.enabled) else None
    before = _cleanup_state(doc.blocks)
    if action == "attach":
        if copy is None or suggestion is None:
            raise LookupError("no possible shadow to attach on this block")
        _make_text_shadow(copy, parent, max(copy.role_confidence, suggestion.confidence))
        parent.shadow = suggestion.model_copy(update={"enabled": True, "confidence": 1.0})
    else:
        if copy is None and suggestion is None:
            raise LookupError("no possible shadow to dismiss on this block")
        if copy is not None:
            copy.review_reasons.remove(REVIEW_REASON)
            copy.requires_review = bool(copy.review_reasons)
            copy.shadow_of = None
        if suggestion is not None and suggestion.source == "detected":
            parent.shadow = None
    changed = _cleanup_state(doc.blocks) != before
    log.info("shadow %s on %s (copy %s): cleanup %s", action, parent.name,
             copy.name if copy else "-", "changed" if changed else "unchanged")
    return changed


def review_blocks_export(b: DetectedBlock, blocks: list[DetectedBlock]) -> bool:
    """Whether ``b``'s review flag stops the export (S2). A copy flagged only as a possible shadow is
    staff-resolvable and blocks only when it overlaps an exported field (a visible duplicate would show
    under the customer's text)."""
    if not b.requires_review:
        return False
    if not b.review_reasons or any(r != REVIEW_REASON for r in b.review_reasons):
        return True
    rb = _rect_tuple(b)
    return any(o.id != b.id and o.exported and o.kind == "text" and o.page == b.page
               and _overlap_fraction(rb, _rect_tuple(o)) > 0 for o in blocks)


def _removal_twins(structure, blocks, removing_ids, pages):
    """(kept copy, removed block, page height) for every non-removed text copy that shares its words
    and place with a block cleanup removes — a kept shadow suggestion or a dismissed one."""
    removing = [b for b in blocks if b.id in removing_ids and b.kind == "text" and _norm_text(b.text)]
    for k in blocks:
        if k.id in removing_ids or k.kind != "text" or not _norm_text(k.text):
            continue
        for r in removing:
            if r.page != k.page or _norm_text(r.text) != _norm_text(k.text):
                continue
            if _within_reach(_rect_tuple(k), _rect_tuple(r), max(_size_of(k), _size_of(r))):
                ph = pages[k.page].height_pt if k.page < len(pages) else 0.0
                yield k, r, ph


def kept_copy_glyphs(structure: analysis.Structure, blocks: list[DetectedBlock],
                     removing_ids: set[str], pages) -> set[tuple]:
    """Glyph keys ``(path, op_index, glyph_index)`` that cleanup must NOT remove: the paint layer of a
    text copy kept as artwork (a possible or dismissed shadow) that lies inside the band of a block
    being removed. Without this the parent's band removal would also erase the kept copy."""
    keep: set[tuple] = set()
    for k, r, ph in _removal_twins(structure, blocks, removing_ids, pages):
        split = _split_layers(structure, k.page, ph, k, r)
        if split is not None:
            keep |= {(g.path, g.op_index, g.glyph_index) for g in split[0]}
    return keep


def kept_stencil_dos(structure: analysis.Structure, blocks: list[DetectedBlock],
                     removing_ids: set[str], pages) -> set[tuple]:
    """``(page, page_do_index)`` of solo-form stencils that belong to an image block kept as artwork
    (not removed, not an absorbed shadow): a parent's form_text removal must not drop them."""
    keep: set[tuple] = set()
    for b in blocks:
        if b.kind != "image" or b.id in removing_ids or b.content_role == "text_shadow":
            continue
        ph = pages[b.page].height_pt if b.page < len(pages) else 0.0
        rect_dev = analysis.block_rect_dev(b, ph)
        for ip in structure.image_paints:
            if ip.page != b.page or not (ip.is_stencil and ip.form_solo) or ip.page_do_index is None:
                continue
            if _overlap_fraction(rect_dev, ip.device_rect) >= 0.9:
                keep.add((ip.page, ip.page_do_index))
    return keep


# ── export colour ───────────────────────────────────────────────────────────
def is_shadow_warning(text: str) -> bool:
    return bool(_WARNING_RE.match(text or ""))


def _sample_background(image, rect: Rect, offset_x: float, offset_y: float, dpi: float):
    """(median rgb 0..1, non-uniform?) of the substrate under the shadow's footprint — the block rect
    shifted by the offset, minus the block rect itself (the new text's area) — widening to a ring
    around the block when that region is too small. ``image`` is an RGB PIL image of the page."""
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    H, W = arr.shape[:2]
    s = dpi / 72.0

    def box(x0, y0, x1, y1):
        return (max(0, int(round(x0 * s))), max(0, int(round(y0 * s))),
                min(W, int(round(x1 * s))), min(H, int(round(y1 * s))))

    px = box(rect.x, rect.y, rect.x + rect.w, rect.y + rect.h)
    sh = box(rect.x + offset_x, rect.y + offset_y, rect.x + rect.w + offset_x, rect.y + rect.h + offset_y)
    mask = np.zeros((H, W), dtype=bool)
    mask[sh[1]:sh[3], sh[0]:sh[2]] = True
    mask[px[1]:px[3], px[0]:px[2]] = False
    if int(mask.sum()) < _MIN_SAMPLE_PX:
        band = max(3.0 / s, 2.0, abs(offset_x), abs(offset_y))
        ux0, uy0 = min(rect.x, rect.x + offset_x), min(rect.y, rect.y + offset_y)
        ux1 = max(rect.x + rect.w, rect.x + rect.w + offset_x)
        uy1 = max(rect.y + rect.h, rect.y + rect.h + offset_y)
        outer = box(ux0 - band, uy0 - band, ux1 + band, uy1 + band)
        inner = box(ux0, uy0, ux1, uy1)
        mask[:] = False
        mask[outer[1]:outer[3], outer[0]:outer[2]] = True
        mask[inner[1]:inner[3], inner[0]:inner[2]] = False
    pixels = arr[mask]
    if pixels.size == 0:
        return _WHITE, False
    med = np.median(pixels, axis=0)
    iqr = np.percentile(pixels, 75, axis=0) - np.percentile(pixels, 25, axis=0)
    return tuple(round(float(v) / 255.0, 4) for v in med[:3]), bool(float(iqr.max()) > _NONUNIFORM_IQR)


def shadow_export_color(shadow: TextShadow, rect: Rect, page_image, dpi: float) -> tuple[tuple, bool]:
    """The opaque colour to write for ``shadow`` on a block at ``rect``: (rgb, approximate?).

    Opacity 1 is exact (no sampling). Otherwise the shadow is pre-blended toward the median of the
    cleaned substrate under its footprint; ``page_image`` None (render failed) blends toward white.
    ``approximate`` is True when that background is non-uniform (gradient/photo)."""
    rgb = shadow_rgb(shadow.color)
    if shadow.opacity >= 1.0:
        return tuple(round(v, 4) for v in rgb), False
    if page_image is None:
        return blend(rgb, shadow.opacity, _WHITE), False
    bg, nonuniform = _sample_background(page_image, rect, shadow.offset_x, shadow.offset_y, dpi)
    return blend(rgb, shadow.opacity, bg), nonuniform


def export_shadow_colors(
    substrate_pdf: bytes, blocks: list[DetectedBlock], dpi: float,
    render: Optional[Callable] = None,
) -> tuple[dict[str, tuple], list[str]]:
    """Export colour per exported text block with an enabled shadow: ({block id: rgb}, warnings).

    Each page that needs sampling is rendered once from the cleaned substrate (no placeholder, no old
    shadow) at ``dpi``; ``render(pdf_bytes, page, dpi) -> (png, w, h)`` defaults to
    ``processing.render_page_png``."""
    from PIL import Image

    if render is None:
        from .processing import render_page_png as render
    targets = [b for b in blocks
               if b.exported and b.kind == "text" and b.shadow is not None and b.shadow.enabled]
    colors: dict[str, tuple] = {}
    warnings: list[str] = []
    images: dict[int, object] = {}
    for b in targets:
        if b.shadow.opacity < 1.0 and b.page not in images:
            try:
                png, _w, _h = render(substrate_pdf, b.page, dpi)
                images[b.page] = Image.open(io.BytesIO(png)).convert("RGB")
            except Exception:
                log.exception("shadow background render failed on page %d; blending toward white", b.page)
                images[b.page] = None
        rgb, approximate = shadow_export_color(b.shadow, b.rect, images.get(b.page), dpi)
        colors[b.id] = rgb
        if approximate:
            warnings.append(_WARNING_FMT.format(name=b.name))
    return colors, warnings
