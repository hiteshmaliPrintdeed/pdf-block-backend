"""Low-level IDML access: safe zip/XML reading, style inheritance, swatches, and matrices.

Everything here treats the file as untrusted: sizes are capped before unpacking, and XML is parsed with
entities, DTDs and network access off.
"""

from __future__ import annotations

import io
import logging
import math
import zipfile
from dataclasses import dataclass, replace

from lxml import etree

from .contracts import Color

log = logging.getLogger(__name__)

_MAX_PART_BYTES = 64 * 1024 * 1024      # one XML part (placed graphics can be embedded in a spread)
_MAX_TOTAL_BYTES = 256 * 1024 * 1024


class InvalidIdml(ValueError):
    """The file is not a readable IDML document."""


# ── matrices: (a b c d e f), applied as x' = a·x + c·y + e, y' = b·x + d·y + f ──
IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def matrix(s: str | None) -> tuple:
    try:
        m = tuple(float(v) for v in (s or "").split())
    except ValueError:
        return IDENTITY
    return m if len(m) == 6 and all(math.isfinite(v) for v in m) else IDENTITY


def apply(m: tuple, x: float, y: float) -> tuple[float, float]:
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


def compose(outer: tuple, inner: tuple) -> tuple:
    """The matrix applying ``inner`` first, then ``outer``."""
    a, b, c, d, e, f = inner
    A, B, C, D, E, F = outer
    return (A * a + C * b, B * a + D * b, A * c + C * d, B * c + D * d,
            A * e + C * f + E, B * e + D * f + F)


def invert(m: tuple) -> tuple:
    a, b, c, d, e, f = m
    det = a * d - b * c
    if abs(det) < 1e-9:
        return 1.0, 0.0, 0.0, 1.0, -e, -f
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    return ia, ib, ic, id_, -(ia * e + ic * f), -(ib * e + id_ * f)


def scale_of(m: tuple) -> float:
    return math.sqrt(abs(m[0] * m[3] - m[1] * m[2]))


def angle_of(m: tuple) -> float:
    return math.degrees(math.atan2(m[1], m[0]))


# ── XML ─────────────────────────────────────────────────────────────────────
def tag(el) -> str:
    """Local tag name; "" for a comment or processing instruction."""
    return etree.QName(el.tag).localname if isinstance(el.tag, str) else ""


def child(el, name: str):
    return next((c for c in el if tag(c) == name), None) if el is not None else None


def prop(el, name: str) -> str | None:
    """A property stored as an attribute or as ``Properties/<name>`` text."""
    if el is None:
        return None
    v = el.get(name)
    if v is not None:
        return v
    p = child(child(el, "Properties"), name)
    return p.text if p is not None and p.text is not None else None


def number(v: str | None, default: float = 0.0) -> float:
    try:
        f = float(v) if v is not None else default
    except ValueError:
        return default
    return f if math.isfinite(f) else default


class Archive:
    """The IDML zip: capped reads and parsed parts. ``warnings`` collects unreadable parts."""

    def __init__(self, data: bytes):
        try:
            self._zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise InvalidIdml("the file is not a readable IDML document") from e
        self._names = set(self._zf.namelist())
        if "designmap.xml" not in self._names:
            raise InvalidIdml("the file is not an IDML document (designmap.xml is missing)")
        self._left = _MAX_TOTAL_BYTES
        self.warnings: list[str] = []

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self._names if n.startswith(prefix) and n.endswith(".xml"))

    def xml(self, name: str):
        """The part's root element, or None (with a warning) when it is missing or broken."""
        if name not in self._names:
            self.warnings.append(f"IDML part {name} is missing")
            return None
        cap = min(_MAX_PART_BYTES, self._left)
        if self._zf.getinfo(name).file_size > cap:
            raise InvalidIdml(f"IDML part {name} is too large")
        try:
            with self._zf.open(name) as f:
                raw = f.read(cap + 1)
        except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError):
            self.warnings.append(f"IDML part {name} could not be read")
            return None
        if len(raw) > cap:
            raise InvalidIdml(f"IDML part {name} is too large")
        self._left -= len(raw)
        parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=True)
        try:
            return etree.fromstring(raw, parser)
        except etree.XMLSyntaxError:
            self.warnings.append(f"IDML part {name} could not be read")
            return None


# ── styles ──────────────────────────────────────────────────────────────────
_STYLE_TAGS = ("ParagraphStyle", "CharacterStyle", "ObjectStyle")
_MAX_STYLE_DEPTH = 32


class Styles:
    """Named styles with their ``BasedOn`` chains."""

    def __init__(self, root):
        self._by_id = {}
        for el in root.iter(*_STYLE_TAGS) if root is not None else ():
            if el.get("Self"):
                self._by_id[el.get("Self")] = el

    def chain(self, style_id: str | None) -> list:
        """The style followed by everything it is based on, nearest first."""
        out: list = []
        el = self._by_id.get(style_id or "")
        while el is not None and el not in out and len(out) < _MAX_STYLE_DEPTH:
            out.append(el)
            base = prop(el, "BasedOn")
            el = self._by_id.get(base, self._by_id.get(f"{tag(el)}/{base}")) if base else None
        return out


def first_prop(chain: list, name: str, default: str | None = None) -> str | None:
    """The value of ``name`` on the first element of ``chain`` that sets it."""
    for el in chain:
        v = prop(el, name)
        if v is not None:
            return v
    return default


# ── colour ──────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Paint:
    """A resolved swatch. ``values`` are 0..1 for cmyk/rgb and L, a, b for lab. ``tint`` is 0..1."""

    space: str
    values: tuple
    spot: str | None = None
    tint: float = 1.0
    paper: bool = False

    def rgb(self) -> list[float]:
        if self.space == "cmyk":
            c, m, y, k = self.values
            base = [(1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k)]
        elif self.space == "lab":
            base = lab_to_rgb(*self.values)
        else:
            base = list(self.values)
        return [round(1 - (1 - v) * self.tint, 4) for v in base]

    def color(self) -> Color:
        return Color(space="spot" if self.spot else "rgb", values=self.rgb(), spot_name=self.spot)


BLACK = Paint("cmyk", (0.0, 0.0, 0.0, 1.0))
WHITE = Paint("cmyk", (0.0, 0.0, 0.0, 0.0), paper=True)


def lab_to_rgb(L: float, a: float, b: float) -> list[float]:
    """CIELAB (D50, InDesign) → sRGB 0..1."""
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200

    def inv(t: float) -> float:
        return t ** 3 if t ** 3 > 0.008856 else (t - 16 / 116) / 7.787

    X, Y, Z = 0.9642 * inv(fx), inv(fy), 0.8249 * inv(fz)

    def gam(c: float) -> float:
        c = max(0.0, min(1.0, c))
        return 1.055 * c ** (1 / 2.4) - 0.055 if c > 0.0031308 else 12.92 * c

    return [round(gam(v), 4) for v in (
        3.1338 * X - 1.6168 * Y - 0.4906 * Z,
        -0.9787 * X + 1.9161 * Y + 0.0334 * Z,
        0.0719 * X - 0.2289 * Y + 1.4052 * Z)]


class Swatches:
    def __init__(self, root):
        self._paints: dict[str, Paint] = {}
        self.gradients: set[str] = set()
        els = list(root.iter()) if root is not None else []
        for el in els:
            if tag(el) == "Color":
                p = self._color(el)
                if p is not None:
                    self._paints[el.get("Self")] = p
        self._paints.setdefault("Color/Black", BLACK)
        self._paints["Color/Paper"] = WHITE
        for el in els:
            if tag(el) == "Tint":
                base = self._paints.get(el.get("BaseColor") or "")
                if base is not None and el.get("Self"):
                    self._paints[el.get("Self")] = replace(
                        base, tint=max(0.0, min(1.0, number(el.get("TintValue"), 100) / 100)))
            elif tag(el) == "Gradient" and el.get("Self"):
                stop = next((s for s in el if tag(s) == "GradientStop"), None)
                p = self._paints.get(stop.get("StopColor") or "") if stop is not None else None
                if p is not None:
                    self._paints[el.get("Self")] = p
                    self.gradients.add(el.get("Self"))

    @staticmethod
    def _color(el) -> Paint | None:
        try:
            vals = [float(v) for v in (el.get("ColorValue") or "").split()]
        except ValueError:
            return None
        ident, space = el.get("Self") or "", (el.get("Space") or "").upper()
        spot = None
        if (el.get("Model") or "").lower() == "spot":
            name = el.get("Name") or ident.split("/", 1)[-1]
            spot = name.replace("$ID/", "").replace("%3a", ":").replace("%3A", ":")
        if space == "CMYK" and len(vals) == 4:
            return Paint("cmyk", tuple(max(0.0, min(1.0, v / 100)) for v in vals), spot)
        if space == "RGB" and len(vals) == 3:
            return Paint("rgb", tuple(max(0.0, min(1.0, v / 255)) for v in vals), spot)
        if space == "LAB" and len(vals) == 3:
            return Paint("lab", tuple(vals), spot)
        return None

    def paint(self, ref: str | None, tint: str | None = None) -> Paint | None:
        """The swatch ``ref`` at ``tint`` percent (-1/None = the swatch's own); None for no paint."""
        p = self._paints.get(ref or "")
        t = number(tint, -1)
        if p is None or p.paper or t < 0:
            return p  # a tint of paper is still paper
        return replace(p, tint=min(1.0, t / 100))
