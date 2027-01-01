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

Each glyph run and image paint also records the non-stroking paint state it was drawn with (fill colour
as RGB, ``/ExtGState /ca`` alpha) and a page-wide paint order, which :mod:`shadows` uses to tell a baked
drop shadow (painted first, offset, darker/translucent) from the text it shadows.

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

from . import fontmatch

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
    # — paint state at the show-op (shadow pairing, see shadows.py) —
    fill_rgb: Optional[tuple] = None  # non-stroking colour as (r, g, b) 0..1; None = pattern/unknown
    fill_alpha: float = 1.0           # non-stroking alpha (/ExtGState /ca)
    paint_order: int = 0              # page-wide paint sequence (glyphs + image Dos), lower = beneath
    font_size: float = 0.0            # effective glyph height in device points (Tf size × matrices)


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
    path: Path            # container invocation path; path[1] is the page-level step when inside a form
    op_index: int         # the Do op index within its container
    name: str             # XObject resource name (e.g. "/Im0")
    objgen: tuple         # (objid, gen) of the image stream, for identity/dedup
    ctm: tuple            # placement matrix: unit square → device (page space)
    device_rect: tuple    # (llx, lly, urx, ury) device bounds of the placement
    colorspace: str       # "DeviceCMYK" | "DeviceRGB" | "DeviceGray" | "ICCBased:N" | other
    width: int
    height: int
    # — stencil / text-effect signals (set at _do time), used by the form-stencil association —
    bpc: int = 0               # /BitsPerComponent (1 ⇒ a stencil, not a photo)
    image_mask: bool = False   # /ImageMask true
    has_smask: bool = False    # carries a soft mask (drop-shadow signature)
    indexed: bool = False      # Indexed colour space (1-bit stencils are usually Indexed)
    in_form: bool = False      # painted inside a Form XObject (path has a ("form", …) step)
    # — set after the full walk by _annotate_forms —
    page_do_index: Optional[int] = None  # op index of the page-level `Do /FmN` that introduces its form
    form_solo: bool = False    # the page-level form subtree paints ONLY this image and no visible glyphs
    # — paint state at the Do (shadow pairing, see shadows.py) —
    fill_rgb: Optional[tuple] = None  # an /ImageMask stencil paints in this fill colour; None otherwise
    fill_alpha: float = 1.0           # non-stroking alpha (/ExtGState /ca) at the Do
    paint_order: int = 0              # page-wide paint sequence shared with GlyphRun.paint_order
    smask_alpha: Optional[float] = None  # stencil with a soft mask: its core opacity (0..1), if decoded
    # — a soft-masked stencil's own pixels, decoded when cheap (shadow shape measurement) —
    # /SMask samples as float32 0..1, rows top→bottom in image space (H × W); None when not decoded
    smask: Optional[object] = field(default=None, compare=False, repr=False)
    pixel_rgb: Optional[tuple] = None  # SMask-weighted mean colour of the image's own samples (0..1)

    @property
    def is_stencil(self) -> bool:
        """A 1-bit / ImageMask / Indexed image — a text stencil, never a continuous-tone photo."""
        return self.image_mask or self.bpc == 1 or self.indexed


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
    base_fonts: dict = field(default_factory=dict)   # (path, font resource name) -> BaseFont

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
        if not self.widths:
            encoding = font.get("/Encoding")
            if isinstance(encoding, pikepdf.Dictionary):
                encoding = encoding.get("/BaseEncoding")
            self.widths = fontmatch.code_widths(str(font.get("/BaseFont", "")), str(encoding or ""))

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


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _cmyk_to_rgb(c: float, m: float, y: float, k: float) -> tuple:
    return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))


def _components_to_rgb(values: list[float], family: str) -> Optional[tuple]:
    """Approximate RGB of a fill given its component values and colour-space family. A Separation /
    DeviceN tint has an unknown alternate here, so it is approximated as a grey of equal darkness."""
    vals = [_clamp01(v) for v in values]
    if family in ("Separation", "DeviceN") and vals:
        g = 1.0 - vals[0]
        return (g, g, g)
    if len(vals) == 1:
        return (vals[0], vals[0], vals[0])
    if len(vals) == 3:
        return (vals[0], vals[1], vals[2])
    if len(vals) == 4:
        return _cmyk_to_rgb(*vals)
    return None


def _colorspace_family(resources, page_resources, name: str) -> tuple:
    """(family, default rgb) for a ``cs`` operand: a device space name or a /ColorSpace resource."""
    bare = name.lstrip("/")
    if bare in ("DeviceGray", "G", "CalGray"):
        return "DeviceGray", (0.0, 0.0, 0.0)
    if bare in ("DeviceRGB", "RGB", "CalRGB", "Lab"):
        return "DeviceRGB", (0.0, 0.0, 0.0)
    if bare in ("DeviceCMYK", "CMYK"):
        return "DeviceCMYK", (0.0, 0.0, 0.0)
    if bare == "Pattern":
        return "Pattern", None
    cs = _resource(resources, "/ColorSpace", name) or _resource(page_resources, "/ColorSpace", name)
    try:
        if isinstance(cs, pikepdf.Name):
            return _colorspace_family(None, None, str(cs))
        if isinstance(cs, pikepdf.Array) and len(cs) >= 1:
            head = str(cs[0]).lstrip("/")
            if head == "ICCBased":
                n = int(cs[1].get("/N", 3))
                return {1: "DeviceGray", 4: "DeviceCMYK"}.get(n, "DeviceRGB"), (0.0, 0.0, 0.0)
            if head in ("Separation", "DeviceN"):
                return head, (0.0, 0.0, 0.0)
            if head in ("CalGray", "CalRGB", "Lab"):
                return _colorspace_family(None, None, head)
            if head == "Pattern":
                return "Pattern", None
            return head, None
    except Exception:
        log.debug("colour space %s not resolved", name, exc_info=True)
    return "unknown", None


def _ext_gstate_alpha(resources, page_resources, name: str) -> Optional[float]:
    """The /ca (non-stroking alpha) of an /ExtGState resource, or None if it sets none."""
    gs = _resource(resources, "/ExtGState", name) or _resource(page_resources, "/ExtGState", name)
    try:
        if gs is not None and "/ca" in gs:
            return _clamp01(float(gs["/ca"]))
    except Exception:
        log.debug("ExtGState %s /ca unreadable", name, exc_info=True)
    return None


_SMASK_MAX_PIXELS = 4_000_000  # decode a stencil's soft mask for its opacity only when this cheap


def _soft_stencil(xobj) -> tuple:
    """(core opacity, /SMask samples, mean colour) of a soft-masked stencil, each None if not decoded.

    The core opacity is the 95th percentile of the /SMask samples (a blurred drop shadow fades out at
    its edges, so the mean would understate the opacity of its body). The samples (float32 0..1, rows
    top→bottom) let :mod:`shadows` measure the shadow's shape; the colour is the image's own samples
    weighted by that mask."""
    try:
        smask = xobj.get("/SMask")
        if smask is None:
            return None, None, None
        w, h = int(smask.get("/Width", 0)), int(smask.get("/Height", 0))
        if w <= 0 or h <= 0 or w * h > _SMASK_MAX_PIXELS:
            return None, None, None
        import numpy as np

        arr = np.asarray(pikepdf.PdfImage(smask).as_pil_image().convert("L"), dtype=np.float32)
        ink = arr[arr > 0]
        if ink.size == 0:
            return None, None, None
        alpha = arr / 255.0
        return round(float(np.percentile(ink, 95)) / 255.0, 3), alpha, _weighted_rgb(xobj, alpha)
    except Exception:
        log.debug("soft mask not decoded", exc_info=True)
        return None, None, None


def _components(space) -> tuple:
    """(component count, family) of an image colour space object; (0, "") when unsupported."""
    if isinstance(space, pikepdf.Array) and len(space) >= 1:
        head = str(space[0]).lstrip("/")
        if head == "ICCBased":
            n = int(space[1].get("/N", 0))
            return n, {1: "DeviceGray", 3: "DeviceRGB", 4: "DeviceCMYK"}.get(n, "")
        if head in ("Separation", "DeviceN"):
            return (1 if head == "Separation" else len(space[1])), head
        if head in ("CalGray", "CalRGB"):
            return (1, "DeviceGray") if head == "CalGray" else (3, "DeviceRGB")
        return 0, ""
    family = _colorspace_family(None, None, str(space))[0]
    return {"DeviceGray": 1, "DeviceRGB": 3, "DeviceCMYK": 4}.get(family, 0), family


def _samples(raw: bytes, bpc: int, per_row: int, rows: int):
    """Unpacked integer samples (rows × per_row) of a ``bpc``-bit image, rows padded to a byte."""
    import numpy as np

    if bpc == 8:
        buf = np.frombuffer(raw, dtype=np.uint8)[: per_row * rows]
        return buf.reshape(rows, per_row).astype(np.int32)
    if bpc not in (1, 2, 4):
        raise ValueError(f"unsupported bits per component {bpc}")
    stride = (per_row * bpc + 7) // 8
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)[: stride * rows].reshape(rows, stride),
                         axis=1)[:, : per_row * bpc]
    weights = (1 << np.arange(bpc - 1, -1, -1)).astype(np.int32)
    return (bits.reshape(rows, per_row, bpc).astype(np.int32) * weights).sum(axis=2)


def _weighted_rgb(xobj, alpha) -> Optional[tuple]:
    """Mean colour (RGB 0..1) of an image's own samples weighted by ``alpha`` (its decoded /SMask):
    an Indexed image through its palette, CMYK/Separation like a fill colour (``_components_to_rgb``)."""
    import numpy as np

    try:
        w, h = int(xobj.get("/Width", 0)), int(xobj.get("/Height", 0))
        bpc = int(xobj.get("/BitsPerComponent", 8))
        if w <= 0 or h <= 0 or w * h > _SMASK_MAX_PIXELS or xobj.get("/ImageMask", False):
            return None
        space = xobj.get("/ColorSpace")
        raw = xobj.read_bytes()
        if isinstance(space, pikepdf.Array) and str(space[0]) == "/Indexed":
            n, family = _components(space[1])
            hival = int(space[2])
            lookup = space[3]
            table = lookup.read_bytes() if isinstance(lookup, pikepdf.Stream) else bytes(lookup)
            if n <= 0 or len(table) < (hival + 1) * n:
                return None
            palette = np.frombuffer(table, dtype=np.uint8)[: (hival + 1) * n].reshape(-1, n) / 255.0
            comps = palette[np.clip(_samples(raw, bpc, w, h), 0, hival)]
        else:
            n, family = _components(space)
            if n <= 0:
                return None
            comps = _samples(raw, bpc, w * n, h).reshape(h, w, n) / float((1 << bpc) - 1)
        weight = alpha
        if weight.shape != (h, w):
            from PIL import Image

            weight = np.asarray(Image.fromarray(alpha.astype(np.float32), mode="F").resize((w, h)))
        total = float(weight.sum())
        if total <= 0:
            return None
        mean = (comps * weight[:, :, None]).sum(axis=(0, 1)) / total
        rgb = _components_to_rgb([float(v) for v in mean], family)
        return tuple(round(v, 4) for v in rgb) if rgb is not None else None
    except Exception:
        log.debug("soft stencil colour not decoded", exc_info=True)
        return None


class _Walker:
    def __init__(self, pdf, structure: Structure, page_resources):
        self.pdf = pdf
        self.st = structure
        self.page_resources = page_resources
        self.paint_seq = 0  # page-wide paint order (one walker per page; forms share it)

    def _next_paint(self) -> int:
        self.paint_seq += 1
        return self.paint_seq

    def walk(self, page_index: int, owner, resources, path: Path, base_ctm: tuple, depth: int,
             seen_objgens: frozenset, base_fill: tuple = ("DeviceGray", (0.0, 0.0, 0.0), 1.0)):
        try:
            instructions = list(pikepdf.parse_content_stream(owner))
        except Exception:
            log.debug("parse_content_stream failed for %s", path, exc_info=True)
            return
        self.st.containers[path] = ContainerInfo(path=path, resources=resources, op_count=len(instructions))

        ctm = base_ctm
        ctm_stack: list[tuple] = []
        # non-stroking paint state (colour-space family, rgb, alpha), saved/restored with q/Q; a form
        # inherits the state current at its Do.
        fill = base_fill
        fill_stack: list[tuple] = []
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
                if fobj is not None and fobj.get("/BaseFont") is not None:
                    self.st.base_fonts[(path, name)] = str(fobj.get("/BaseFont"))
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
                fill_stack.append(fill)
                group_stack.append(dict(q_index=idx, glyphs=[], paints=[], images=[], has_cliptext=False))
            elif o == "Q":
                if ctm_stack:
                    ctm = ctm_stack.pop()
                if fill_stack:
                    fill = fill_stack.pop()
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

            # ── non-stroking paint state (fill colour + alpha) ──
            elif o in ("g", "rg", "k"):
                try:
                    vals = [float(v) for v in operands]
                    family = {"g": "DeviceGray", "rg": "DeviceRGB", "k": "DeviceCMYK"}[o]
                    fill = (family, _components_to_rgb(vals, family), fill[2])
                except Exception:
                    log.debug("bad %s operands", o, exc_info=True)
            elif o == "cs":
                try:
                    family, default = _colorspace_family(resources, self.page_resources, str(operands[0]))
                    fill = (family, default, fill[2])
                except Exception:
                    log.debug("bad cs operands", exc_info=True)
            elif o in ("sc", "scn"):
                nums = [v for v in operands if not isinstance(v, pikepdf.Name)]
                if len(nums) != len(operands) or fill[0] == "Pattern":
                    fill = (fill[0], None, fill[2])   # a pattern fill has no single colour
                else:
                    try:
                        fill = (fill[0], _components_to_rgb([float(v) for v in nums], fill[0]), fill[2])
                    except Exception:
                        fill = (fill[0], None, fill[2])
            elif o == "gs":
                try:
                    ca = _ext_gstate_alpha(resources, self.page_resources, str(operands[0]))
                except Exception:
                    ca = None
                if ca is not None:
                    fill = (fill[0], fill[1], ca)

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
                self._show(page_index, path, idx, ts, ctm, elements, o, font_metrics, group_stack, fill)

            # record image / form Do
            if o == "Do":
                self._do(page_index, path, idx, operands, resources, ctm, depth, seen_objgens, group_stack,
                         fill)

        flush_outlined(len(instructions))

    def _show(self, page_index, path, op_index, ts, ctm, elements, op, font_metrics, group_stack, fill):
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
                    width1000=w1000, group_id=None, font_name=ts.tf_name, two_byte=fm.two_byte,
                    fill_rgb=fill[1], fill_alpha=fill[2], paint_order=self._next_paint(),
                    font_size=round((trm[2] ** 2 + trm[3] ** 2) ** 0.5, 3)))
                gidx += 1
                tx = (w0 * ts.tfs + ts.tc + (ts.tw if is_space else 0.0)) * ts.th
                ts.tm = mmul((1.0, 0.0, 0.0, 1.0, tx, 0.0), ts.tm)

    def _do(self, page_index, path, op_index, operands, resources, ctm, depth, seen_objgens, group_stack,
            fill):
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
            try:
                bpc = int(xobj.get("/BitsPerComponent", 0))
            except Exception:
                bpc = 0
            image_mask = bool(xobj.get("/ImageMask", False))
            has_smask = xobj.get("/SMask") is not None
            cs_name = _colorspace_name(xobj)
            indexed = cs_name.startswith("Indexed")
            stencil = image_mask or bpc == 1 or indexed
            core_alpha, smask, pixel_rgb = (_soft_stencil(xobj) if (stencil and has_smask)
                                            else (None, None, None))
            self.st.image_paints.append(ImagePaint(
                page=page_index, path=path, op_index=op_index, name=name, objgen=objgen, ctm=ctm,
                device_rect=(min(xs), min(ys), max(xs), max(ys)),
                colorspace=cs_name, width=w, height=h,
                bpc=bpc, image_mask=image_mask, has_smask=has_smask,
                indexed=indexed,
                in_form=any(step[0] == "form" for step in path[1:]),
                # an /ImageMask stencil is painted in the current fill colour; other images carry their own
                fill_rgb=fill[1] if image_mask else None, fill_alpha=fill[2],
                paint_order=self._next_paint(),
                smask_alpha=core_alpha, smask=smask, pixel_rgb=pixel_rgb))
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
                      seen_objgens | {objgen}, fill)


def _page_do_step(path: Path):
    """The page-level form step on a container path — ``("form", objgen, do_index)`` where ``do_index``
    is the ``Do`` op index in the PAGE content stream — or None if the path is not inside a form.
    path[0] is ("page", pidx); path[1], when present and a form step, is that page-level Do."""
    if len(path) >= 2 and path[1][0] == "form":
        return path[1]
    return None


def _annotate_forms(st: Structure) -> None:
    """After the walk, mark each form-nested image paint with the page-level ``Do`` op index that
    introduces its form, and whether that whole form subtree is 'solo' — it paints exactly this one
    image and contains no visible glyphs and no other image. Only a solo form is safe to remove by
    dropping its page-level ``Do`` (S1: never drop a form that also holds unrelated artwork)."""
    # group everything drawn under each page-level form Do, keyed by (page, page_do_step)
    imgs_under: dict[tuple, list[ImagePaint]] = {}
    visible_glyphs_under: dict[tuple, int] = {}
    for ip in st.image_paints:
        step = _page_do_step(ip.path)
        if step is not None:
            imgs_under.setdefault((ip.page, step), []).append(ip)
    for g in st.glyph_runs:
        step = _page_do_step(g.path)
        if step is not None and g.tr not in (3, 7):  # 3/7 = invisible: not visible artwork
            visible_glyphs_under[(g.page, step)] = visible_glyphs_under.get((g.page, step), 0) + 1
    for ip in st.image_paints:
        step = _page_do_step(ip.path)
        if step is None:
            continue
        ip.page_do_index = step[2]
        key = (ip.page, step)
        ip.form_solo = (len(imgs_under.get(key, [])) == 1 and visible_glyphs_under.get(key, 0) == 0)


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
        _annotate_forms(st)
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


def _rects_dev(block, page_height: float) -> list[tuple]:
    """The block's origin rect, then the boxes of the rest of its text (a detail broken across lines)."""
    extra = [(r.x, page_height - (r.y + r.h), r.x + r.w, page_height - r.y)
             for r in getattr(block, "extra_origin_rects", None) or []]
    return [block_rect_dev(block, page_height), *extra]


def glyphs_in_block(structure: Structure, block, page_height: float, pad: float = 1.0) -> list[GlyphRun]:
    """Glyph runs whose glyph box overlaps one of the block's origin rects (the ones cleanup owns).

    Box overlap (not just the baseline origin) is used so an edge glyph whose pen origin sits a hair
    outside the detected rect — the first letter of a line, typically — is still matched and removed;
    missing it leaves a stray clip that keeps painting one orphan letter. The vertical overlap still
    separates lines, so a neighbouring block on another line is not pulled in."""
    rects = _rects_dev(block, page_height)
    out = []
    for g in structure.glyphs_for_page(block.page):
        gx0, gy0, gx1, gy1 = g.bbox
        gcy = (gy0 + gy1) / 2.0
        # horizontal: box overlap, so an edge glyph (first/last of a line) whose pen origin sits a hair
        # outside the rect is still caught. vertical: the glyph's CENTRE must be in the band, so a tall
        # ascender/descender does not pull in a glyph that really belongs to the line above or below.
        if any(gx1 >= llx - pad and gx0 <= urx + pad and lly - pad <= gcy <= ury + pad
               for llx, lly, urx, ury in rects):
            out.append(g)
    return out


def _containment(inner: tuple, outer: tuple) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer`` (0..1)."""
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    if area <= 0:
        return 0.0
    return _rect_overlap(inner, outer) / area


def form_stencil_for_block(structure: Structure, block, page_height: float, min_overlap: float = 0.55):
    """The solo-form stencil ImagePaint that renders this text block, or None.

    Multi-signal (S1 — never bbox alone): the image must be (1) a stencil, not a photo
    (ImageMask / 1-bit / Indexed), (2) painted inside a Form whose whole subtree is solo (only this
    image, no visible glyphs, no other artwork — so dropping its page-level ``Do`` removes nothing
    else), and (3) geometrically aligned with the block (its placement mostly covers the block rect, or
    vice-versa — a drop shadow is offset, so overlap, not exact match, is required). A real photograph
    behind text is continuous-tone (fails 1) or shares its form with other art (fails 2), so it is never
    taken for a stencil. Returns the ImagePaint (its ``page_do_index`` is the op to drop)."""
    rect_dev = block_rect_dev(block, page_height)
    best = None
    best_ov = min_overlap
    for ip in structure.image_paints:
        if ip.page != block.page or not ip.in_form:
            continue
        if not (ip.is_stencil and ip.form_solo and ip.page_do_index is not None):
            continue
        ov = max(_containment(ip.device_rect, rect_dev), _containment(rect_dev, ip.device_rect))
        if ov >= best_ov:
            best_ov = ov
            best = ip
    return best


def classify_block(structure: Structure, block, page_height: float) -> str:
    """Decide the structural cleanup class for one block from the analyzed structure.

    - glyphs present with render mode 4–7 → ``clipping_text``
    - glyphs present with render mode 0/1/2 → ``vector_text``
    - no glyphs but an outlined-path run overlaps the box → ``outlined_text``
    - OCR-sourced / no vector evidence but a covering raster image → ``raster_text``
    - otherwise ``manual`` (nothing safe to do automatically)
    Hybrid is confirmed later (after structural removal still leaves baked pixels).
    """
    # A text block rendered by a dedicated solo-form stencil (drop-shadowed baked text): removable by
    # dropping the form's page-level Do op — lossless, no inpaint. Checked first since such a block's own
    # visible pixels are the stencil, not live glyphs (its paired overlay text is usually invisible).
    if form_stencil_for_block(structure, block, page_height) is not None:
        return "form_text"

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
