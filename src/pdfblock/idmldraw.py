"""Draw an IDML layout as a PDF (pikepdf content streams).

Colours stay what the designer chose: CMYK stays CMYK, and a spot colour becomes a Separation plate. Text
is drawn as outlines, so no font is embedded; only text whose font is missing falls back to Helvetica.
"""

from __future__ import annotations

import io
import logging
import zlib

import pikepdf
from fontTools.pens.basePen import BasePen
from pikepdf import Array, Dictionary, Name, String

from .idmlxml import Paint, apply, compose

log = logging.getLogger(__name__)

_MAX_PIXELS = 100_000_000
_BLENDS = {"Multiply", "Screen", "Overlay", "SoftLight", "HardLight", "ColorDodge", "ColorBurn", "Darken",
           "Lighten", "Difference", "Exclusion", "Hue", "Saturation", "Color", "Luminosity"}
_LAB = Array([Name.Lab, Dictionary(WhitePoint=Array([0.9642, 1, 0.8249]), Range=Array([-128, 127, -128, 127]))])


# ── pictures ────────────────────────────────────────────────────────────────
def _is_pdf(data: bytes) -> bool:
    return b"%PDF-" in data[:1024]     # an Illustrator file saved "PDF compatible" is one too


def _open_image(data: bytes):
    from PIL import Image

    im = Image.open(io.BytesIO(data))
    if im.format in ("EPS", "WMF"):
        raise ValueError("vector format")
    if im.width * im.height > _MAX_PIXELS:
        raise ValueError("picture too large")
    return im


def placeable(data: bytes | None, page: int = 0) -> bool:
    """Whether the picture can be drawn: PDF, PDF-compatible AI, or a common pixel format. EPS can't."""
    if not data:
        return False
    try:
        if _is_pdf(data):
            with pikepdf.open(io.BytesIO(data)) as pdf:
                return page < len(pdf.pages)
        _open_image(data).verify()
        return True
    except Exception:  # noqa: BLE001  (Pillow/pikepdf raise many types on a broken file)
        return False


def _n(v: float) -> str:
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _cm(m: tuple) -> str:
    return " ".join(f"{v:.6f}" for v in m) + " cm"


class _GlyphPen(BasePen):
    def __init__(self, glyphs):
        super().__init__(glyphs)
        self.ops: list[str] = []

    def _moveTo(self, p):
        self.ops.append(f"{_n(p[0])} {_n(p[1])} m")

    def _lineTo(self, p):
        self.ops.append(f"{_n(p[0])} {_n(p[1])} l")

    def _curveToOne(self, a, b, c):
        self.ops.append(" ".join(_n(v) for q in (a, b, c) for v in q) + " c")

    def _closePath(self):
        self.ops.append("h")


class _PageWriter:
    def __init__(self, pdf: pikepdf.Pdf, layout, page, lines, markers: bool, cache: dict):
        self.pdf, self.layout, self.page, self.lines, self.markers = pdf, layout, page, lines, markers
        self.cache = cache             # shared by the pages: spot plates, pictures, glyph outlines
        self.ops: list[str] = []
        self.res: dict[str, dict] = {"ColorSpace": {}, "ExtGState": {}, "XObject": {}, "Font": {}}

    # ── resources ──
    def _use(self, kind: str, prefix: str, key, make) -> str:
        """The resource name of a cached object, creating and registering it as needed."""
        slot = self.cache.setdefault(kind, {})
        if key not in slot:
            slot[key] = (f"/{prefix}{len(slot)}", make())
        name, obj = slot[key]
        self.res[kind][name] = obj
        return name

    def _paint(self, p: Paint, stroke: bool) -> str:
        cs, sc = ("CS", "SCN") if stroke else ("cs", "scn")
        if p.spot:
            return f"{self._use('ColorSpace', 'CS', p.spot, lambda: self._plate(p))} {cs} {_n(p.tint)} {sc}"
        if p.space == "cmyk":
            return " ".join(_n(v * p.tint) for v in p.values) + (" K" if stroke else " k")
        if p.space == "lab":
            L, a, b = p.values
            name = self._use("ColorSpace", "CS", "Lab", lambda: self.pdf.make_indirect(_LAB))
            return f"{name} {cs} {_n(100 - (100 - L) * p.tint)} {_n(a * p.tint)} {_n(b * p.tint)} {sc}"
        return " ".join(_n(1 - (1 - v) * p.tint) for v in p.values) + (" RG" if stroke else " rg")

    def _plate(self, p: Paint):
        if p.space == "cmyk":
            alt, c0, c1, rng = Name.DeviceCMYK, [0, 0, 0, 0], p.values, [0, 1] * 4
        elif p.space == "lab":
            alt, c0, c1, rng = _LAB, [100, 0, 0], p.values, [0, 100, -128, 127, -128, 127]
        else:
            alt, c0, c1, rng = Name.DeviceRGB, [1, 1, 1], p.values, [0, 1] * 3
        fn = Dictionary(FunctionType=2, Domain=Array([0, 1]), Range=Array(rng), N=1,
                        C0=Array(c0), C1=Array([round(v, 5) for v in c1]))
        # Name objects escape their own special characters, so build it from the raw spot name
        return self.pdf.make_indirect(Array([Name.Separation, Name("/" + p.spot), alt, fn]))

    def _gstate(self, opacity: float, blend: str) -> str:
        def make():
            d = Dictionary(ca=round(opacity, 4), CA=round(opacity, 4))
            if blend in _BLENDS:
                d.BM = Name("/" + blend)
            return self.pdf.make_indirect(d)

        return self._use("ExtGState", "GS", (round(opacity, 4), blend), make) + " gs"

    # ── items ──
    def write(self) -> bytes:
        self.ops += ["q", _cm((1, 0, 0, -1, 0, self.page.height))]     # y down from here on
        for it in self.page.items:
            self.item(it)
        self.ops.append("Q")
        return "\n".join(self.ops).encode("latin-1", "replace")

    def _path(self, contours) -> list[str]:
        out = []
        m = self.page.matrix
        for c in contours:
            pts = [tuple(apply(m, *q) for q in p) for p in c.points]
            out.append(f"{_n(pts[0][0][0])} {_n(pts[0][0][1])} m")
            for a, b in list(zip(pts, pts[1:])) + ([(pts[-1], pts[0])] if c.closed else []):
                if _near(a[2], a[0]) and _near(b[1], b[0]):
                    out.append(f"{_n(b[0][0])} {_n(b[0][1])} l")
                else:
                    out.append(" ".join(_n(v) for q in (a[2], b[1], b[0]) for v in q) + " c")
            if c.closed:
                out.append("h")
        return out

    def item(self, it) -> None:
        path = self._path(it.contours)
        self.ops.append("q")
        if it.opacity < 1 or it.blend in _BLENDS:
            self.ops.append(self._gstate(it.opacity, it.blend))
        if it.fill is not None:
            self.ops += [self._paint(it.fill, False), *path, "f*"]
        if it.picture is not None or it.inside:
            self.ops += ["q", *path, "W* n"]
            if it.picture is not None:
                self._picture(it)
            for sub in it.inside:
                self.item(sub)
            self.ops.append("Q")
        if it.stroke is not None and it.weight > 0:
            closed = all(c.closed for c in it.contours)
            inside = closed and it.stroke_side == "InsideAlignment"
            outside = closed and it.stroke_side == "OutsideAlignment"
            self.ops.append("q")
            if inside:
                self.ops += [*path, "W* n"]
            elif outside:                       # everything but the shape itself
                w, h = _n(self.page.width + 200), _n(self.page.height + 200)
                self.ops += [f"-100 -100 {w} {h} re", *path, "W* n"]
            weight = it.weight * (2 if inside or outside else 1)
            self.ops += [self._paint(it.stroke, True), f"{_n(weight)} w", *path, "S", "Q"]
        if it.frame is not None:
            for ln in self.lines:
                if ln.frame == it.frame:
                    self._line(ln)
        self.ops.append("Q")

    def _picture(self, it) -> None:
        pic = it.picture
        if pic.data is None:
            if self.markers:
                self._marker(it)
            return
        x0, y0, x1, y1 = pic.box
        key = (pic.name, len(pic.data), zlib.crc32(pic.data), pic.pdf_page)
        try:
            name = self._use("XObject", "Im", key, lambda: self._load(pic))
        except Exception:  # noqa: BLE001  (it opened during reading, but its content is broken)
            log.warning("picture %s could not be drawn", pic.name, exc_info=True)
            if self.markers:
                self._marker(it)
            return
        obj = self.res["XObject"][name]
        m = compose(self.page.matrix, pic.matrix)
        if obj.get(Name.Subtype) == Name.Form:
            fx0, fy0, fx1, fy1 = _form_box(obj)
            sx, sy = (x1 - x0) / max(fx1 - fx0, 1e-6), (y1 - y0) / max(fy1 - fy0, 1e-6)
            place = (sx, 0, 0, -sy, x0 - fx0 * sx, y1 + fy0 * sy)
        else:
            place = (x1 - x0, 0, 0, y0 - y1, x0, y1)
        self.ops += ["q", _cm(compose(m, place)), f"{name} Do", "Q"]

    def _load(self, pic):
        if _is_pdf(pic.data):
            with pikepdf.open(io.BytesIO(pic.data)) as src:
                form = src.pages[pic.pdf_page].as_form_xobject()
                return self.pdf.copy_foreign(src.make_indirect(form))
        im = _open_image(pic.data)
        mask = None
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            mask = im.getchannel("A")
            im = im.convert("RGB")
        elif im.mode not in ("L", "RGB", "CMYK"):
            im = im.convert("L" if im.mode in ("1", "I;16") else "RGB")
        space = {"L": Name.DeviceGray, "RGB": Name.DeviceRGB, "CMYK": Name.DeviceCMYK}
        obj = self._raster(im, space[im.mode])
        if mask is not None:
            obj.SMask = self._raster(mask, Name.DeviceGray)
        return obj

    def _raster(self, im, space):
        return self.pdf.make_stream(
            zlib.compress(im.tobytes()), Type=Name.XObject, Subtype=Name.Image, Width=im.width,
            Height=im.height, ColorSpace=space, BitsPerComponent=8, Filter=Name.FlateDecode)

    def _helvetica(self, bold: bool) -> str:
        base = Name("/Helvetica-Bold" if bold else "/Helvetica")
        return self._use("Font", "F", str(base), lambda: self.pdf.make_indirect(Dictionary(
            Type=Name.Font, Subtype=Name.Type1, BaseFont=base, Encoding=Name.WinAnsiEncoding)))

    def _marker(self, it) -> None:
        pts = [apply(self.page.matrix, *p[0]) for c in it.contours for p in c.points]
        x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
        w, h = max(p[0] for p in pts) - x0, max(p[1] for p in pts) - y0
        label = f"Missing: {it.picture.name}"
        size = max(1.0, min(7.0, h * 0.4, w * 0.92 / max(len(label) * 0.52, 1)))
        font = self._helvetica(False)
        self.ops += [
            "0.95 0.95 0.96 rg", f"{_n(x0)} {_n(y0)} {_n(w)} {_n(h)} re f",
            "0.82 0.23 0.23 RG 0.5 w [2 1.5] 0 d",
            f"{_n(x0 + .5)} {_n(y0 + .5)} {_n(max(w - 1, 0))} {_n(max(h - 1, 0))} re S [] 0 d",
            f"0.82 0.23 0.23 rg BT {font} {_n(size)} Tf 1 0 0 -1 {_n(x0 + w * 0.04)} {_n(y0 + h / 2 + size * .35)} Tm "
            f"{_literal(label)} Tj ET",
        ]

    # ── text ──
    def _glyph(self, style, face, ch: str) -> str:
        cache = self.cache.setdefault("glyphs", {})
        key = (style.font, ch)
        if key not in cache:
            pen = _GlyphPen(face.glyphs)
            name = face.cmap.get(ord(ch))
            if name is not None:
                face.glyphs[name].draw(pen)
            cache[key] = "\n".join(pen.ops)
        return cache[key]

    def _line(self, ln) -> None:
        m = self.layout.line_matrix(self.page, ln)
        extra = 0.0                            # justified text: the space added so far
        for text, s, x in ln.runs:
            if s.paint is None:
                continue
            face = self.layout.fonts.face(s)
            self.ops.append(self._paint(s.paint, False))
            pos = ln.x + x + extra
            for ch in text:
                if not ch.isspace():
                    at = compose(m, (1, 0, 0, 1, pos, ln.y - s.shift))
                    if face.font is not None:
                        k = s.size / face.upm
                        outline = self._glyph(s, face, ch)
                        if outline:
                            self.ops += ["q", _cm(compose(at, (k * s.hscale, 0, 0, -k, 0, 0))), outline, "f", "Q"]
                    else:
                        tm = compose(at, (s.hscale, 0, 0, -1, 0, 0))
                        self.ops.append(f"BT {self._helvetica(face._bold)} {_n(s.size)} Tf "
                                        f"{' '.join(_n(v) for v in tm)} Tm {_literal(ch)} Tj ET")
                elif ch == " ":
                    pos += ln.word_space
                    extra += ln.word_space
                pos += (face.advance(ch) * s.hscale + s.tracking / 1000) * s.size


def _near(a, b) -> bool:
    return abs(a[0] - b[0]) < 1e-4 and abs(a[1] - b[1]) < 1e-4


def _literal(text: str) -> str:
    raw = text.encode("cp1252", "replace")
    return "<" + raw.hex() + ">"


def _form_box(form) -> tuple:
    """The form's bounding box after its own /Matrix (a rotated page has one)."""
    b = [float(v) for v in form.BBox]
    m = tuple(float(v) for v in form.get(Name.Matrix, [1, 0, 0, 1, 0, 0]))
    pts = [apply(m, x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def draw(layout, kept_lines: list, markers: bool) -> bytes:
    pdf = pikepdf.new()
    cache: dict = {}
    try:
        for page, lines in zip(layout.pages, kept_lines):
            w = _PageWriter(pdf, layout, page, lines, markers, cache)
            content = w.write()
            left, top, right, bottom = page.trim
            full = Array([0, 0, round(page.width, 4), round(page.height, 4)])
            res = Dictionary({f"/{k}": Dictionary(v) for k, v in w.res.items() if v})
            pdf.pages.append(pikepdf.Page(pdf.make_indirect(Dictionary(
                Type=Name.Page, MediaBox=full, BleedBox=full,
                TrimBox=Array([round(v, 4) for v in (left, page.height - bottom, right, page.height - top)]),
                Resources=res, Contents=pdf.make_stream(content)))))
        pdf.docinfo[Name.Producer] = String("GraphX PDF Block Builder")
        out = io.BytesIO()
        pdf.save(out)
        return out.getvalue()
    finally:
        pdf.close()
