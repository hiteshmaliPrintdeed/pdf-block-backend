"""Native IDML (InDesign Markup Language) parsing.

IDML is a zip of XML that already carries exactly what we need — so for IDML we do NOT render to a
PDF and re-detect (lossy). Instead we read the editable text frames straight from the XML:

- ``Spreads/Spread_*.xml`` — each ``Page`` (GeometricBounds, ItemTransform) and the ``TextFrame``
  items on it (ItemTransform + a ``PathGeometry`` polygon → the frame rectangle, ParentStory).
- ``Stories/Story_*.xml`` — the frame's text plus per-run ``AppliedFont`` / ``PointSize`` /
  ``FillColor`` / paragraph ``Justification``.
- ``Resources/Graphic.xml`` — swatch definitions (CMYK / RGB / LAB) for the fill colours.
- ``designmap.xml`` — the canonical spread (page) order.

One text frame maps to one editable block (the InDesign editable unit ≈ an OnPrintShop text block),
with accurate font, size, colour, rectangle and default text. A faithful multi-page preview PDF is
rendered separately (``render_pdf``) only for preview + as the substrate the OPS blocks inject into.
"""

from __future__ import annotations

import io
import logging
import re
import uuid
import zipfile

from lxml import etree

from .contracts import Color, DetectedBlock, Rect

log = logging.getLogger(__name__)

_JUSTIFY = {
    "LeftAlign": "left", "RightAlign": "right", "CenterAlign": "center",
    "LeftJustified": "justify", "RightJustified": "justify", "CenterJustified": "justify",
    "FullyJustified": "justify",
}


def _lt(tag) -> str:
    if not isinstance(tag, str):
        return ""
    return etree.QName(tag).localname


# ── colour resolution ──────────────────────────────────────────────────────
def _lab_to_rgb(L: float, a: float, b: float) -> list[float]:
    """CIELAB (D50, InDesign) → sRGB 0..1 (approximate, for preview + block fill)."""
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200

    def inv(t: float) -> float:
        return t ** 3 if t ** 3 > 0.008856 else (t - 16 / 116) / 7.787

    Xn, Yn, Zn = 0.9642, 1.0, 0.8249  # D50 white
    X, Y, Z = Xn * inv(fx), Yn * inv(fy), Zn * inv(fz)
    r = 3.1338 * X - 1.6168 * Y - 0.4906 * Z
    g = -0.9787 * X + 1.9161 * Y + 0.0334 * Z
    bb = 0.0719 * X - 0.2289 * Y + 1.4052 * Z

    def gam(c: float) -> float:
        c = max(0.0, min(1.0, c))
        return 1.055 * c ** (1 / 2.4) - 0.055 if c > 0.0031308 else 12.92 * c

    return [round(gam(r), 4), round(gam(g), 4), round(gam(bb), 4)]


def _cmyk_to_rgb(c: float, m: float, y: float, k: float) -> list[float]:
    return [round((1 - c) * (1 - k), 4), round((1 - m) * (1 - k), 4), round((1 - y) * (1 - k), 4)]


def _parse_swatches(zf: zipfile.ZipFile) -> dict[str, Color]:
    """Self ref (e.g. 'Color/PANTONE 321 C') → Color in rgb, carrying spot_name for named spots."""
    out: dict[str, Color] = {}
    try:
        root = etree.fromstring(zf.read("Resources/Graphic.xml"))
    except Exception:
        root = None
    if root is not None:
        for el in root.iter():
            if _lt(el.tag) != "Color":
                continue
            self = el.get("Self")
            if not self:
                continue
            space = (el.get("Space") or "").upper()
            model = (el.get("Model") or "").lower()  # process / spot / registration
            vals = [float(v) for v in (el.get("ColorValue") or "").split()] if el.get("ColorValue") else []
            name = self.split("/", 1)[-1]
            spot = name if model == "spot" else None
            try:
                if space == "CMYK" and len(vals) == 4:
                    rgb = _cmyk_to_rgb(*[v / 100 for v in vals])
                elif space == "RGB" and len(vals) == 3:
                    rgb = [round(v / 255, 4) for v in vals]
                elif space == "LAB" and len(vals) == 3:
                    rgb = _lab_to_rgb(*vals)
                else:
                    continue
            except Exception:
                continue
            out[self] = Color(space="spot" if spot else "rgb", values=rgb, spot_name=spot)
    out.setdefault("Color/Black", Color(space="rgb", values=[0.0, 0.0, 0.0]))
    out.setdefault("Color/Paper", Color(space="rgb", values=[1.0, 1.0, 1.0]))
    return out


# ── geometry ───────────────────────────────────────────────────────────────
def _mat(s: str | None):
    try:
        a, b, c, d, e, f = (float(v) for v in (s or "1 0 0 1 0 0").split()[:6])
        return a, b, c, d, e, f
    except Exception:
        return 1.0, 0.0, 0.0, 1.0, 0.0, 0.0


def _apply(m, x: float, y: float):
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def _inv(m):
    a, b, c, d, e, f = m
    det = a * d - b * c
    if abs(det) < 1e-9:
        return 1.0, 0.0, 0.0, 1.0, -e, -f
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    return ia, ib, ic, id_, -(ia * e + ic * f), -(ib * e + id_ * f)


def _frame_points(tf):
    pts = []
    for pp in tf.iter():
        if _lt(pp.tag) == "PathPointType":
            a = pp.get("Anchor")
            if a:
                try:
                    x, y = (float(v) for v in a.split()[:2])
                    pts.append((x, y))
                except Exception:
                    pass
    return pts


# ── story text / style ─────────────────────────────────────────────────────
def _story_style(zf: zipfile.ZipFile, story_id: str, swatches: dict[str, Color]):
    """Return (text, font, size, color, align) for a story."""
    try:
        root = etree.fromstring(zf.read(f"Stories/Story_{story_id}.xml"))
    except Exception:
        return "", None, None, None, None
    lines: list[str] = []
    font = size = color = align = None
    for para in root.iter():
        if _lt(para.tag) == "ParagraphStyleRange" and align is None:
            j = para.get("Justification")
            if j:
                align = _JUSTIFY.get(j)
        if _lt(para.tag) != "CharacterStyleRange":
            continue
        if size is None and para.get("PointSize"):
            try:
                size = float(para.get("PointSize"))
            except Exception:
                pass
        if color is None and para.get("FillColor"):
            color = swatches.get(para.get("FillColor"))
        for ch in para.iter():
            if _lt(ch.tag) == "AppliedFont" and font is None and (ch.text or "").strip():
                font = (ch.text or "").strip()
            elif _lt(ch.tag) == "Content" and (ch.text or "").strip():
                lines.append(ch.text.strip())
    return " ".join(lines).strip(), lines, font, size, color, align


# ── spread order + frames ──────────────────────────────────────────────────
def _spread_order(zf: zipfile.ZipFile) -> list[str]:
    order: list[str] = []
    try:
        root = etree.fromstring(zf.read("designmap.xml"))
        for el in root.iter():
            if _lt(el.tag) == "Spread":
                src = el.get("src")
                if src:
                    order.append(src)
    except Exception:
        pass
    if not order:
        order = sorted(n for n in zf.namelist() if n.startswith("Spreads/") and n.endswith(".xml"))
    return order


def _pages(data: bytes):
    """Yield (page_w, page_h, [frame dicts]) per page, in spread order. frame: rect(top-left pt),
    text, font, size, color, align."""
    zf = zipfile.ZipFile(io.BytesIO(data))
    swatches = _parse_swatches(zf)
    out = []
    for src in _spread_order(zf):
        try:
            root = etree.fromstring(zf.read(src))
        except Exception:
            continue
        page = next((e for e in root.iter() if _lt(e.tag) == "Page"), None)
        if page is None:
            continue
        gb = [float(v) for v in (page.get("GeometricBounds") or "0 0 0 0").split()[:4]]
        pw, ph = gb[3] - gb[1], gb[2] - gb[0]
        page_inv = _inv(_mat(page.get("ItemTransform")))
        frames = []
        for tf in (e for e in root.iter() if _lt(e.tag) == "TextFrame"):
            pts = _frame_points(tf)
            if not pts:
                continue
            fm = _mat(tf.get("ItemTransform"))
            xs, ys = [], []
            for x, y in pts:
                sx, sy = _apply(fm, x, y)           # frame → spread
                px, py = _apply(page_inv, sx, sy)   # spread → page (top-left origin, y down)
                xs.append(px); ys.append(py)
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            text, lines, font, size, color, align = _story_style(
                zf, tf.get("ParentStory", ""), swatches)
            frames.append(dict(
                x=round(x0, 2), y=round(y0, 2), w=round(x1 - x0, 2), h=round(y1 - y0, 2),
                text=text, lines=lines, font=font, size=size, color=color, align=align,
            ))
        out.append((round(pw, 2), round(ph, 2), frames))
    return out


# ── public: blocks + preview PDF ───────────────────────────────────────────
def _slug(text: str, used: set[str], i: int) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    base = re.sub(r"_+", "_", base)[:40] or f"field_{i}"
    name = base
    k = 2
    while name in used:
        name = f"{base}_{k}"; k += 1
    used.add(name)
    return name


def detect_blocks(data: bytes) -> tuple[list[DetectedBlock], list[str]]:
    """Editable blocks straight from the IDML XML — one per text frame, accurate metadata."""
    blocks: list[DetectedBlock] = []
    warnings: list[str] = []
    used: set[str] = set()
    for pidx, (_pw, _ph, frames) in enumerate(_pages(data)):
        for i, fr in enumerate(frames):
            if fr["w"] <= 1 or fr["h"] <= 1:
                continue
            text = fr["text"]
            blocks.append(DetectedBlock(
                id=uuid.uuid4().hex[:12],
                name=_slug(text or "text", used, i),
                kind="text", page=pidx,
                rect=Rect(x=fr["x"], y=fr["y"], w=fr["w"], h=fr["h"]),
                text=text or None, font=fr["font"], size=fr["size"], color=fr["color"],
                align=fr["align"] or "left", confidence=0.95,
                issues=[] if fr["font"] else ["no_font_file"],
            ))
    if not blocks:
        warnings.append("no editable text frames found in the IDML")
    return blocks, warnings


def _frame_key(pidx: int, x: float, y: float) -> tuple:
    return (pidx, round(x, 1), round(y, 1))


def render_pdf(data: bytes, exclude: set | None = None) -> bytes:
    """Faithful multi-page preview PDF: real page size, frame position, size and colour. Fonts map to
    a reportlab core family by style (the real font name is preserved on the block, not embedded).

    ``exclude`` is a set of ``_frame_key(page, x, y)`` for the editable frames that became OPS blocks;
    on export we re-render with those frames omitted, so the background carries no placeholder text to
    mask (the clean-background rung of the cleanup ladder for IDML)."""
    from reportlab.pdfgen import canvas

    exclude = exclude or set()
    pages = _pages(data)
    if not pages:
        pages = [(612.0, 792.0, [])]
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(pages[0][0], pages[0][1]))
    for pidx, (pw, ph, frames) in enumerate(pages):
        c.setPageSize((pw, ph))
        for fr in frames:
            text = fr["text"]
            if not text:
                continue
            if _frame_key(pidx, fr["x"], fr["y"]) in exclude:
                continue  # editable frame → omitted so the clean background has no placeholder text
            size = fr["size"] or 10.0
            col = fr["color"]
            rgb = col.values if (col and len(col.values) == 3) else [0, 0, 0]
            c.setFillColorRGB(*rgb)
            style = (fr["font"] or "").lower()
            font = "Helvetica-Bold" if any(w in style for w in ("bold", "semibold", "heavy", "black")) else "Helvetica"
            c.setFont(font, size)
            # IDML y is top-left/down; reportlab is bottom-left/up. Draw each original line in place.
            lines = fr.get("lines") or [text]
            ty = ph - fr["y"] - size
            for ln in lines:
                c.drawString(max(fr["x"], 0.0), ty, ln[:200])
                ty -= size * 1.3
        c.showPage()
    c.save()
    return buf.getvalue()
