"""Structural PDF analysis for placeholder cleanup.

Recursively walks a page's content stream and its nested Form XObjects with pikepdf, tracking the full
graphics + text state, and emits a structural model of what is actually drawn:

- **glyph runs** — one entry *per glyph* (not per show-op), with its device box, render mode, owning
  container path + op index, and the raw width needed to preserve advancement when a glyph is removed.
  Decoding each ``Tj/TJ/'/"`` string through the font's widths is what lets cleanup split a show-op and
  drop only the targeted glyphs (external review, Improvement 1).
- **clip groups** — a ``q … Q`` span whose text uses render mode 4–7 (text-as-clip), together with the
  image/fill paint ops inside it. Removing such a group is lossless: the clipped paint simply stops.
- **image paints** — every ``Do`` of an image XObject, with its placement matrix, device rect, colour
  space and the nested-form path + specific ``Do`` op index (so copy-on-write edits the right placement,
  Improvement 8). These are the covering images glyph-level inpainting edits.
- **outlined-text candidates** — dense path-construction runs with no text ops (text converted to
  vector outlines by Illustrator/InDesign), flagged for confident-only removal (Improvement 7).

``classify_block`` maps a detected block's *origin* rect to this model to pick its cleanup class. No
object ids or resource names are hardcoded — everything is derived from the structure.

Public API: ``analyze_structure(pdf_bytes) -> Structure``; ``classify_block(block, structure, ...)``;
matrix helpers ``mat6/mmul/mapply/minv``.

Coordinates are PDF user space of the page (points, bottom-left origin, y up), i.e. device space after
the page's own transform, matching ``blocks.py`` and detection's ``page_heights`` convention.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import pikepdf

log = logging.getLogger(__name__)

# A container path identifies one *invocation* of a content stream: (("page", pidx),) for the page, or
# (("page", pidx), ("form", objgen, do_op_index), ...) for a form invoked at a given Do. The op index at
# each step is the index within the parent container's own instruction list, so the same shared form
# invoked twice has two distinct paths — the key to per-placement copy-on-write.
Path = tuple

_IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_MAX_FORM_DEPTH = 12


# ── affine helpers (PDF row-vector convention: [x y 1] · M) ─────────────────
def mat6(operands) -> tuple:
    try:
        return tuple(float(v) for v in operands[:6])
    except Exception:
        return _IDENTITY


def mmul(m1: tuple, m2: tuple) -> tuple:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


def mapply(m: tuple, x: float, y: float) -> tuple:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def minv(m: tuple) -> tuple:
    a, b, c, d, e, f = m
    det = a * d - b * c
    if abs(det) < 1e-12:
        return _IDENTITY
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    return (ia, ib, ic, id_, -(ia * e + ic * f), -(ib * e + id_ * f))


# ── data model ──────────────────────────────────────────────────────────────
@dataclass
class GlyphRun:
    page: int
    path: Path            # container invocation path
    op_index: int         # index of the show-op within that container's instruction list
    glyph_index: int      # index of this glyph within the show-op
    code: int             # raw character code
    origin: tuple         # (x, y) device baseline origin, PDF page space (bottom-left, y up)
    bbox: tuple           # (llx, lly, urx, ury) device, approximate glyph box
    tr: int               # text render mode
    width1000: float      # glyph advance width in /1000 text units (for advance-preserving removal)
    group_id: Optional[int]  # index into Structure.clip_groups if inside a text-clip group
    font_name: str        # the Tf resource name that selected the font
    two_byte: bool = False  # the font is 2-byte (Type0/CID) — code encodes as 2 bytes when rebuilt


@dataclass
class ClipGroup:
    page: int
    path: Path
    q_index: int          # op index of the opening q
    q_close_index: int    # op index of the closing Q
    glyph_op_indices: list[int] = field(default_factory=list)   # show-ops that build the clip
    paint_op_indices: list[int] = field(default_factory=list)   # image Do / fill ops the clip reveals
    image_names: list[str] = field(default_factory=list)        # image XObject names painted in it


@dataclass
class ImagePaint:
    page: int
    path: Path
    op_index: int         # the Do op index within its container
    name: str             # XObject resource name (e.g. "/Im0")
    objgen: tuple         # (objid, gen) of the image stream, for identity/dedup
    ctm: tuple            # placement matrix: unit square → device (page space)
    device_rect: tuple    # (llx, lly, urx, ury) device bounds of the placement
    colorspace: str       # "DeviceCMYK" | "DeviceRGB" | "DeviceGray" | "ICCBased:N" | other
    width: int
    height: int


@dataclass
class OutlinedRun:
    page: int
    path: Path
    start_index: int
    end_index: int
    bbox: tuple           # device bounds of the filled path run
    subpaths: int


@dataclass
class ContainerInfo:
    path: Path
    resources: object     # the effective /Resources dict used while parsing this container
    op_count: int


@dataclass
class Structure:
    page_count: int
    glyph_runs: list[GlyphRun] = field(default_factory=list)
    clip_groups: list[ClipGroup] = field(default_factory=list)
    image_paints: list[ImagePaint] = field(default_factory=list)
    outlined_runs: list[OutlinedRun] = field(default_factory=list)
    containers: dict = field(default_factory=dict)   # path -> ContainerInfo

    def glyphs_for_page(self, page: int) -> list[GlyphRun]:
        return [g for g in self.glyph_runs if g.page == page]

    def image_covering(self, page: int, rect_dev: tuple) -> Optional[ImagePaint]:
        """The image paint on ``page`` whose placement contains the device rect centre, topmost first
        (the visible layer for a baked-text block); the caller may probe lower layers for the ink."""
        covering = self.images_covering(page, rect_dev)
        return covering[0] if covering else None

    def images_covering(self, page: int, rect_dev: tuple) -> list:
        """Every image paint on ``page`` whose placement contains the device rect centre, ordered
        topmost (last-painted) first. Baked text can live in any layer of a stacked composite, so a
        repair probes them in this order and edits the first that actually contains the ink."""
        cx = (rect_dev[0] + rect_dev[2]) / 2
        cy = (rect_dev[1] + rect_dev[3]) / 2
        hits = []
        for order, ip in enumerate(self.image_paints):
            if ip.page != page:
                continue
            llx, lly, urx, ury = ip.device_rect
            if llx <= cx <= urx and lly <= cy <= ury:
                area = (urx - llx) * (ury - lly)
                hits.append((order, area, ip))
        hits.sort(key=lambda t: (-t[0], -t[1]))  # last-painted first; larger area breaks ties
        return [ip for _o, _a, ip in hits]


# ── font metrics (widths + code splitting) ─────────────────────────────────
class _FontMetrics:
    """Minimal width model: split a show string into character codes and return each code's advance
    width in /1000 text units. Supports simple fonts (1-byte, /Widths) and Type0/CID Identity fonts
    (2-byte, /W + /DW). Unknown widths fall back to a nominal advance so positioning degrades, not
    breaks. Ascent/descent come from the FontDescriptor for the glyph-box height."""

    def __init__(self, font_obj):
        self.two_byte = False
        self.default_width = 500.0
        self.widths: dict[int, float] = {}
        self.ascent = 750.0
        self.descent = -200.0
        try:
            self._build(font_obj)
        except Exception:
            log.debug("font metrics build failed", exc_info=True)

    def _desc_metrics(self, desc):
        try:
            if desc is not None:
                if "/Ascent" in desc:
                    self.ascent = float(desc["/Ascent"])
                if "/Descent" in desc:
                    self.descent = float(desc["/Descent"])
                if "/MissingWidth" in desc:
                    self.default_width = float(desc["/MissingWidth"]) or self.default_width
        except Exception:
            pass

    def _build(self, font):
        subtype = str(font.get("/Subtype", ""))
        if subtype == "/Type0":
            self.two_byte = True   # Identity-H/V is 2-byte; the common case
            desc_fonts = font.get("/DescendantFonts")
            cid = desc_fonts[0] if desc_fonts is not None and len(desc_fonts) > 0 else None
            if cid is not None:
                try:
                    self.default_width = float(cid.get("/DW", 1000))
                except Exception:
                    self.default_width = 1000.0
                self._parse_cid_widths(cid.get("/W"))
                self._desc_metrics(cid.get("/FontDescriptor"))
            return
        # simple font
        self._desc_metrics(font.get("/FontDescriptor"))
        first = font.get("/FirstChar")
        widths = font.get("/Widths")
        if first is not None and widths is not None:
            try:
                fc = int(first)
                for i, w in enumerate(widths):
                    self.widths[fc + i] = float(w)
            except Exception:
                pass

    def _parse_cid_widths(self, w):
        if w is None:
            return
        try:
            items = list(w)
            i = 0
            while i < len(items):
                first = int(items[i])
                if i + 1 < len(items) and isinstance(items[i + 1], pikepdf.Array):
                    arr = items[i + 1]
                    for j, wv in enumerate(arr):
                        self.widths[first + j] = float(wv)
                    i += 2
                elif i + 2 < len(items):
                    last = int(items[i + 1])
                    wv = float(items[i + 2])
                    for c in range(first, last + 1):
                        self.widths[c] = wv
                    i += 3
                else:
                    break
        except Exception:
            log.debug("CID /W parse failed", exc_info=True)

    def codes(self, raw: bytes) -> list[int]:
        if self.two_byte:
            return [(raw[i] << 8) | raw[i + 1] for i in range(0, len(raw) - 1, 2)]
        return list(raw)

    def width1000(self, code: int) -> float:
        return self.widths.get(code, self.default_width)


# ── the walker ──────────────────────────────────────────────────────────────
@dataclass
class _TextState:
    tm: tuple = _IDENTITY
    tlm: tuple = _IDENTITY
    tf_name: str = ""
    tfs: float = 0.0
    tc: float = 0.0
    tw: float = 0.0
    th: float = 1.0        # Tz / 100
    tl: float = 0.0
    trise: float = 0.0
    tr: int = 0


def _resource(resources, cat: str, name: str):
    try:
        sub = resources.get(cat) if resources is not None else None
        if sub is None:
            return None
        return sub.get(name)
    except Exception:
        return None


def _colorspace_name(image) -> str:
    try:
        cs = image.get("/ColorSpace")
        if cs is None:
            return "unknown"
        if isinstance(cs, pikepdf.Name):
            return str(cs).lstrip("/")
        if isinstance(cs, pikepdf.Array) and len(cs) >= 1:
            head = str(cs[0]).lstrip("/")
            if head == "ICCBased":
                try:
                    n = int(cs[1].get("/N", 0))
                except Exception:
                    n = 0
                return f"ICCBased:{n}"
            return head
    except Exception:
        pass
    return "unknown"


class _Walker:
    def __init__(self, pdf, structure: Structure, page_resources):
        self.pdf = pdf
        self.st = structure
        self.page_resources = page_resources

    def walk(self, page_index: int, owner, resources, path: Path, base_ctm: tuple, depth: int,
             seen_objgens: frozenset):
        try:
            instructions = list(pikepdf.parse_content_stream(owner))
        except Exception:
            log.debug("parse_content_stream failed for %s", path, exc_info=True)
            return
        self.st.containers[path] = ContainerInfo(path=path, resources=resources, op_count=len(instructions))

        ctm = base_ctm
        ctm_stack: list[tuple] = []
        ts = _TextState()
        font_cache: dict[str, _FontMetrics] = {}

        # clip-group tracking: a frame per open q, so nesting is handled; emit on the matching Q
        group_stack: list[dict] = []
        # outlined-text tracking: count path-construction ops since the last paint boundary
        path_ops = 0
        path_start = 0
        path_pts: list[tuple] = []
        path_subpaths = 0

        def font_metrics(name: str) -> _FontMetrics:
            if name not in font_cache:
                fobj = _resource(resources, "/Font", name) or _resource(self.page_resources, "/Font", name)
                font_cache[name] = _FontMetrics(fobj) if fobj is not None else _FontMetrics(pikepdf.Dictionary())
            return font_cache[name]

        def flush_outlined(end_idx: int):
            nonlocal path_ops, path_pts, path_subpaths
            if path_ops >= 8 and path_subpaths >= 2 and path_pts:
                xs = [p[0] for p in path_pts]; ys = [p[1] for p in path_pts]
                self.st.outlined_runs.append(OutlinedRun(
                    page=page_index, path=path, start_index=path_start, end_index=end_idx,
                    bbox=(min(xs), min(ys), max(xs), max(ys)), subpaths=path_subpaths))
            path_ops = 0
            path_pts = []
            path_subpaths = 0

        for idx, (operands, op) in enumerate(instructions):
            o = str(op)

            # ── graphics state ──
            if o == "q":
                ctm_stack.append(ctm)
                group_stack.append(dict(q_index=idx, glyphs=[], paints=[], images=[], has_cliptext=False))
            elif o == "Q":
                if ctm_stack:
                    ctm = ctm_stack.pop()
                if group_stack:
                    fr = group_stack.pop()
                    if fr["has_cliptext"]:
                        gid = len(self.st.clip_groups)
                        self.st.clip_groups.append(ClipGroup(
                            page=page_index, path=path, q_index=fr["q_index"], q_close_index=idx,
                            glyph_op_indices=fr["glyphs"], paint_op_indices=fr["paints"],
                            image_names=fr["images"]))
                        for g in self.st.glyph_runs:
                            if g.path == path and g.op_index in fr["glyphs"] and g.group_id is None:
                                g.group_id = gid
            elif o == "cm":
                ctm = mmul(mat6(operands), ctm)

            # ── path construction (outlined-text heuristic) ──
            elif o in ("m", "l"):
                if path_ops == 0:
                    path_start = idx
                if o == "m":
                    path_subpaths += 1
                path_ops += 1
                try:
                    path_pts.append(mapply(ctm, float(operands[0]), float(operands[1])))
                except Exception:
                    pass
            elif o in ("c", "v", "y", "re", "h"):
                if path_ops == 0:
                    path_start = idx
                if o == "re":
                    path_subpaths += 1
                    try:
                        x, y, w, h = (float(v) for v in operands[:4])
                        for cx, cy in ((x, y), (x + w, y + h)):
                            path_pts.append(mapply(ctm, cx, cy))
                    except Exception:
                        pass
                path_ops += 1
            elif o in ("f", "F", "f*", "B", "B*", "b", "b*", "S", "s", "n"):
                flush_outlined(idx)
                if group_stack and o in ("f", "F", "f*", "B", "B*", "b", "b*"):
                    group_stack[-1]["paints"].append(idx)

            # ── text state ──
            elif o == "BT":
                ts.tm = ts.tlm = _IDENTITY
            elif o == "Tf":
                try:
                    ts.tf_name = str(operands[0]); ts.tfs = float(operands[1])
                except Exception:
                    pass
            elif o == "Tc":
                try:
                    ts.tc = float(operands[0])
                except Exception:
                    pass
            elif o == "Tw":
                try:
                    ts.tw = float(operands[0])
                except Exception:
                    pass
            elif o == "Tz":
                try:
                    ts.th = float(operands[0]) / 100.0
                except Exception:
                    pass
            elif o == "TL":
                try:
                    ts.tl = float(operands[0])
                except Exception:
                    pass
            elif o == "Ts":
                try:
                    ts.trise = float(operands[0])
                except Exception:
                    pass
            elif o == "Tr":
                try:
                    ts.tr = int(operands[0])
                except Exception:
                    ts.tr = 0
            elif o == "Tm":
                ts.tm = ts.tlm = mat6(operands)
            elif o in ("Td", "TD"):
                try:
                    tx, ty = float(operands[0]), float(operands[1])
                except Exception:
                    tx = ty = 0.0
                if o == "TD":
                    ts.tl = -ty
                ts.tlm = mmul((1.0, 0.0, 0.0, 1.0, tx, ty), ts.tlm)
                ts.tm = ts.tlm
            elif o == "T*":
                ts.tlm = mmul((1.0, 0.0, 0.0, 1.0, 0.0, -ts.tl), ts.tlm)
                ts.tm = ts.tlm

            # ── show text ──
            if o in ("Tj", "TJ", "'", '"'):
                if o in ("'", '"'):
                    ts.tlm = mmul((1.0, 0.0, 0.0, 1.0, 0.0, -ts.tl), ts.tlm)
                    ts.tm = ts.tlm
                    if o == '"':
                        try:
                            ts.tw = float(operands[0]); ts.tc = float(operands[1])
                        except Exception:
                            pass
                elements = operands[0] if o == "TJ" else (operands[-1] if o == '"' else operands[0])
                self._show(page_index, path, idx, ts, ctm, elements, o, font_metrics, group_stack)

            # record image / form Do
            if o == "Do":
                self._do(page_index, path, idx, operands, resources, ctm, depth, seen_objgens, group_stack)

        flush_outlined(len(instructions))

    def _show(self, page_index, path, op_index, ts, ctm, elements, op, font_metrics, group_stack):
        fm = font_metrics(ts.tf_name)
        if op == "TJ":
            try:
                seq = list(elements)
            except Exception:
                seq = []
        else:
            seq = [elements]
        gidx = 0
        for el in seq:
            if isinstance(el, (int, float)):
                # numeric adjust: moves the pen left by el/1000 * fs * Th (no glyph)
                tx = -float(el) / 1000.0 * ts.tfs * ts.th
                ts.tm = mmul((1.0, 0.0, 0.0, 1.0, tx, 0.0), ts.tm)
                continue
            try:
                raw = bytes(el)
            except Exception:
                continue
            for code in fm.codes(raw):
                w1000 = fm.width1000(code)
                trm = mmul((ts.tfs * ts.th, 0.0, 0.0, ts.tfs, 0.0, ts.trise), mmul(ts.tm, ctm))
                ox, oy = mapply(trm, 0.0, 0.0)
                asc = fm.ascent / 1000.0
                desc = fm.descent / 1000.0
                w0 = w1000 / 1000.0
                corners = [mapply(trm, 0.0, desc), mapply(trm, w0, desc),
                           mapply(trm, 0.0, asc), mapply(trm, w0, asc)]
                xs = [c[0] for c in corners]; ys = [c[1] for c in corners]
                is_space = (code == 32 and not fm.two_byte)
                if group_stack and ts.tr in (4, 5, 6, 7):
                    group_stack[-1]["has_cliptext"] = True
                    if op_index not in group_stack[-1]["glyphs"]:
                        group_stack[-1]["glyphs"].append(op_index)
                self.st.glyph_runs.append(GlyphRun(
                    page=page_index, path=path, op_index=op_index, glyph_index=gidx, code=code,
                    origin=(ox, oy), bbox=(min(xs), min(ys), max(xs), max(ys)), tr=ts.tr,
                    width1000=w1000, group_id=None, font_name=ts.tf_name, two_byte=fm.two_byte))
                gidx += 1
                tx = (w0 * ts.tfs + ts.tc + (ts.tw if is_space else 0.0)) * ts.th
                ts.tm = mmul((1.0, 0.0, 0.0, 1.0, tx, 0.0), ts.tm)

    def _do(self, page_index, path, op_index, operands, resources, ctm, depth, seen_objgens, group_stack):
        try:
            name = str(operands[0])
        except Exception:
            return
        xobj = _resource(resources, "/XObject", name)
        if xobj is None:
            return
        subtype = str(xobj.get("/Subtype", ""))
        if subtype == "/Image":
            try:
                objgen = (xobj.objgen[0], xobj.objgen[1])
            except Exception:
                objgen = (0, 0)
            corners = [mapply(ctm, 0.0, 0.0), mapply(ctm, 1.0, 0.0),
                       mapply(ctm, 0.0, 1.0), mapply(ctm, 1.0, 1.0)]
            xs = [c[0] for c in corners]; ys = [c[1] for c in corners]
            try:
                w = int(xobj.get("/Width", 0)); h = int(xobj.get("/Height", 0))
            except Exception:
                w = h = 0
            self.st.image_paints.append(ImagePaint(
                page=page_index, path=path, op_index=op_index, name=name, objgen=objgen, ctm=ctm,
                device_rect=(min(xs), min(ys), max(xs), max(ys)),
                colorspace=_colorspace_name(xobj), width=w, height=h))
            if group_stack:
                group_stack[-1]["paints"].append(op_index)
                group_stack[-1]["images"].append(name)
        elif subtype == "/Form":
            if depth >= _MAX_FORM_DEPTH:
                return
            try:
                objgen = (xobj.objgen[0], xobj.objgen[1])
            except Exception:
                objgen = (0, 0)
            if objgen in seen_objgens:
                return  # guard against recursive forms
            form_matrix = mat6(xobj.get("/Matrix", [1, 0, 0, 1, 0, 0])) if "/Matrix" in xobj else _IDENTITY
            form_ctm = mmul(form_matrix, ctm)
            form_res = xobj.get("/Resources") or resources
            sub_path = path + (("form", objgen, op_index),)
            self.walk(page_index, xobj, form_res, sub_path, form_ctm, depth + 1,
                      seen_objgens | {objgen})


def analyze_structure(pdf_bytes: bytes) -> Structure:
    """Parse every page (and nested forms) into a :class:`Structure`."""
    import io

    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    try:
        st = Structure(page_count=len(pdf.pages))
        for pidx, page in enumerate(pdf.pages):
            resources = page.obj.get("/Resources")
            walker = _Walker(pdf, st, resources)
            walker.walk(pidx, page, resources, (("page", pidx),), _IDENTITY, 0, frozenset())
        return st
    finally:
        pdf.close()


# ── classification ──────────────────────────────────────────────────────────
def _rect_overlap(a: tuple, b: tuple) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    return iw * ih


def block_rect_dev(block, page_height: float) -> tuple:
    """A block's origin rect in device/page space (bottom-left origin), from its top-left-origin Rect."""
    r = block.origin_rect or block.rect
    llx = r.x
    urx = r.x + r.w
    ury = page_height - r.y
    lly = page_height - (r.y + r.h)
    return (llx, lly, urx, ury)


def glyphs_in_block(structure: Structure, block, page_height: float, pad: float = 1.0) -> list[GlyphRun]:
    """Glyph runs whose glyph box overlaps the block's origin rect (the ones cleanup owns).

    Box overlap (not just the baseline origin) is used so an edge glyph whose pen origin sits a hair
    outside the detected rect — the first letter of a line, typically — is still matched and removed;
    missing it leaves a stray clip that keeps painting one orphan letter. The vertical overlap still
    separates lines, so a neighbouring block on another line is not pulled in."""
    llx, lly, urx, ury = block_rect_dev(block, page_height)
    out = []
    for g in structure.glyphs_for_page(block.page):
        gx0, gy0, gx1, gy1 = g.bbox
        gcy = (gy0 + gy1) / 2.0
        # horizontal: box overlap, so an edge glyph (first/last of a line) whose pen origin sits a hair
        # outside the rect is still caught. vertical: the glyph's CENTRE must be in the band, so a tall
        # ascender/descender does not pull in a glyph that really belongs to the line above or below.
        if gx1 >= llx - pad and gx0 <= urx + pad and lly - pad <= gcy <= ury + pad:
            out.append(g)
    return out


def classify_block(structure: Structure, block, page_height: float) -> str:
    """Decide the structural cleanup class for one block from the analyzed structure.

    - glyphs present with render mode 4–7 → ``clipping_text``
    - glyphs present with render mode 0/1/2 → ``vector_text``
    - no glyphs but an outlined-path run overlaps the box → ``outlined_text``
    - OCR-sourced / no vector evidence but a covering raster image → ``raster_text``
    - otherwise ``manual`` (nothing safe to do automatically)
    Hybrid is confirmed later (after structural removal still leaves baked pixels).
    """
    if getattr(block, "source", "vector") == "ocr":
        rect_dev = block_rect_dev(block, page_height)
        return "raster_text" if structure.image_covering(block.page, rect_dev) else "manual"

    gls = glyphs_in_block(structure, block, page_height)
    if gls:
        clip = sum(1 for g in gls if g.tr in (4, 5, 6, 7))
        norm = sum(1 for g in gls if g.tr in (0, 1, 2))
        if clip >= norm and clip > 0:
            return "clipping_text"
        return "vector_text"

    rect_dev = block_rect_dev(block, page_height)
    for run in structure.outlined_runs:
        if run.page == block.page and _rect_overlap(rect_dev, run.bbox) > 0:
            return "outlined_text"
    if structure.image_covering(block.page, rect_dev):
        return "raster_text"
    return "manual"
