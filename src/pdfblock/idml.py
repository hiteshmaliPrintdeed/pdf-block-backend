"""Native IDML (InDesign Markup Language) import.

IDML is a zip of XML that describes a layout rather than a finished page, so it is laid out here:

- ``Spreads/`` and ``MasterSpreads/`` — pages, and the frames, shapes, groups and pictures on them;
- ``Stories/`` + ``Resources/Styles.xml`` — the text and its inherited styles (see ``idmltext``);
- ``Resources/Graphic.xml`` — swatches; ``Resources/Preferences.xml`` — bleed and baseline grid.

:func:`read_layout` builds the model, :func:`detect_blocks` turns every text line into an editable field
(as for PDF/AI), and :func:`render_pdf` draws the artwork (see ``idmldraw``). Pictures and fonts are not in
an IDML file, only links to them: ``Assets`` supplies them, and ``Layout.missing_links`` names the pictures
nobody supplied. When the PDF exported from InDesign is available it is the artwork instead, and the exact
styles are copied onto its fields (:func:`match_pdf`, :func:`apply_to_pdf_blocks`).

Coordinates are PDF points, top-left origin, y down, on a page that includes the bleed.
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
import statistics
import uuid
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import unquote

from . import idmldraw
from .contracts import DetectedBlock, PageBox, Rect
from .idmltext import Column, FontBook, FontLookup, Grid, Line, StoryReader, flow
from .idmlxml import (IDENTITY, Archive, InvalidIdml, Paint, Styles, Swatches, angle_of, apply, child, compose,
                      first_prop, invert, matrix, number, scale_of, tag)

__all__ = ["Assets", "InvalidIdml", "Layout", "apply_to_pdf_blocks", "detect_blocks", "match_pdf",
           "read_layout", "render_pdf", "reposition"]

log = logging.getLogger(__name__)

WRAPPED_REASON = "wrapped_text"      # a paragraph over several lines: an OPS text line holds only one
ROTATED_REASON = "rotated_text"
# prefix of the warning shown while text is placed with an estimate because its font is missing
APPROXIMATE = "text position is approximate until this font is uploaded: "
_MAX_BLEED_PT = 72.0
_MAX_DEPTH = 40                      # nested groups / masters
_PDF_SIZE_TOL_PT = 1.0
_PDF_MIN_TEXT_MATCH = 0.6            # share of the IDML's lines the PDF must contain


# ── model ───────────────────────────────────────────────────────────────────
@dataclass
class Assets:
    """What an IDML only links to: pictures by lower-case file name, and a font finder."""

    links: dict[str, bytes] = field(default_factory=dict)
    font: Optional[FontLookup] = None


@dataclass
class Contour:
    points: list[tuple]                # (anchor, left handle, right handle), each (x, y)
    closed: bool


@dataclass
class Picture:
    name: str
    data: Optional[bytes]              # None when it was not supplied or can't be placed
    box: tuple                         # left, top, right, bottom in the picture's own coordinates
    matrix: tuple                      # picture → spread
    pdf_page: int = 0


@dataclass
class Item:
    """One drawn object, in spread coordinates."""

    contours: list[Contour]
    fill: Optional[Paint] = None
    stroke: Optional[Paint] = None
    weight: float = 0.0
    stroke_side: str = "CenterAlignment"
    opacity: float = 1.0
    blend: str = "Normal"
    picture: Optional[Picture] = None
    inside: list["Item"] = field(default_factory=list)   # pasted into this frame, clipped by it
    frame: Optional[int] = None        # index of the text frame whose lines are drawn here

    def bounds(self) -> tuple | None:
        pts = [q for c in self.contours for p in c.points for q in p]
        if not pts:
            return None
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass
class Frame:
    story: str
    ident: str
    next: str
    prev: str
    matrix: tuple                      # frame → spread
    box: tuple                         # x0, y0, x1, y1 in frame coordinates
    el: object
    page: int = -1                     # index into Layout.pages; -1 = on the pasteboard


@dataclass
class Page:
    name: str
    width: float                       # with bleed
    height: float
    trim: tuple                        # left, top, right, bottom on the page
    matrix: tuple                      # spread → page
    items: list[Item] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)
    grid: Optional[Grid] = None        # baseline grid in page coordinates


@dataclass
class Layout:
    pages: list[Page]
    frames: list[Frame]
    fonts: FontBook
    warnings: list[str]
    missing_links: list[str]

    def line_matrix(self, page: Page, ln: Line) -> tuple:
        """Line coordinates → page."""
        return compose(page.matrix, self.frames[ln.frame].matrix)

    def line_box(self, page: Page, ln: Line) -> Rect:
        """The room the line has: the frame's width, and cap height to baseline. An OPS text line is
        centred on its cap height, so this box puts the customer's text on the original baseline."""
        m = self.line_matrix(page, ln)
        s = ln.style
        top = ln.y - s.shift - self.fonts.face(s).cap * s.size
        right = max(ln.right, ln.x + ln.width)
        pts = [apply(m, x, y) for x in (min(ln.left, ln.x), right) for y in (top, ln.y - s.shift)]
        x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
        x1, y1 = max(p[0] for p in pts), max(p[1] for p in pts)
        x0, y0 = max(0.0, x0), max(0.0, y0)
        return Rect(x=round(x0, 2), y=round(y0, 2), w=round(min(x1, page.width) - x0, 2),
                    h=round(min(y1, page.height) - y0, 2))


# ── reading ─────────────────────────────────────────────────────────────────
_SHAPES = {"Rectangle", "Oval", "Polygon", "GraphicLine", "TextFrame"}
_PICTURES = {"Image", "EPS", "PDF", "WMF", "PICT", "ImportedPage", "SVG"}
_CORNER_K = 0.5522847498               # Bézier handle length of a quarter circle


class _Reader:
    def __init__(self, data: bytes, assets: Assets):
        self.zf = Archive(data)
        self.assets = assets
        self.warnings = self.zf.warnings
        self.styles = Styles(self.zf.xml("Resources/Styles.xml"))
        self.swatches = Swatches(self.zf.xml("Resources/Graphic.xml"))
        self.fonts = FontBook(self.zf.xml("Resources/Fonts.xml"), assets.font)
        self.prefs = self.zf.xml("Resources/Preferences.xml")
        self.frames: list[Frame] = []
        self.pages: list[Page] = []
        self.hidden_layers: set[str] = set()
        self.layers = 0
        self.spreads: list[str] = []
        self.stories: dict[str, str] = {}
        self._masters: dict[str, object] = {}
        self._designmap()

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def _designmap(self) -> None:
        root = self.zf.xml("designmap.xml")
        masters = []
        for el in root.iter() if root is not None else ():
            t, src = tag(el), el.get("src") if isinstance(el.tag, str) else None
            if t == "Spread" and src:
                self.spreads.append(src)
            elif t == "MasterSpread" and src:
                masters.append(src)
            elif t == "Story" and src:
                self.stories[re.sub(r"^.*Story_|\.xml$", "", src)] = src
            elif t == "Layer":
                self.layers += 1
                if el.get("Visible") == "false" or el.get("Printable") == "false":
                    self.hidden_layers.add(el.get("Self") or "")
        self.spreads = self.spreads or self.zf.names("Spreads/")
        for src in masters or self.zf.names("MasterSpreads/"):
            r = self.zf.xml(src)
            el = next((e for e in r.iter("MasterSpread")), None) if r is not None else None
            if el is not None:
                self._masters[el.get("Self") or ""] = el

    def _pref(self, name: str):
        return next((e for e in self.prefs.iter(name)), None) if self.prefs is not None else None

    # ── pages ──
    def read(self) -> Layout:
        for src in self.spreads:
            root = self.zf.xml(src)
            spread = next((e for e in root.iter("Spread")), None) if root is not None else None
            if spread is not None:
                self._spread(spread)
        if not self.pages:
            raise InvalidIdml("the IDML has no pages")
        self._place_text()
        missing = []
        for p in self.pages:
            for it in _walk_items(p.items):
                if it.picture is not None and it.picture.data is None and it.picture.name not in missing:
                    missing.append(it.picture.name)
        return Layout(self.pages, self.frames, self.fonts, self.warnings, missing)

    def _spread(self, spread) -> None:
        pages = [e for e in spread if tag(e) == "Page"]
        items, frames = self._items(spread, IDENTITY)
        new = [self._page(p) for p in pages]
        first = len(self.pages)
        for pg, el in zip(new, pages):
            if spread.get("ShowMasterItems") != "false":
                self._add_master(pg, el, first + new.index(pg))
            for it in items:
                if it.frame is None and _touches(it, pg):
                    pg.items.append(it)
                elif it.frame is not None and _frame_page(self.frames[it.frame], new) is pg:
                    pg.items.append(it)
        for i in frames:
            pg = _frame_page(self.frames[i], new)
            self.frames[i].page = first + new.index(pg) if pg is not None else -1
        self.pages += new
        used = {e.get("ItemLayer") for e in spread.iter() if isinstance(e.tag, str) and e.get("ItemLayer")}
        if len(used - self.hidden_layers) > 1:
            self.warn("the design uses several layers; check that nothing covers something it should not")

    def _page(self, el) -> Page:
        y0, x0, y1, x1 = ([number(v) for v in (el.get("GeometricBounds") or "").split()] + [0.0] * 4)[:4]
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            raise InvalidIdml("an IDML page has no size")
        doc = self._pref("DocumentPreference")

        def bleed(side: str) -> float:
            v = number(doc.get(f"DocumentBleed{side}Offset")) if doc is not None else 0.0
            return max(0.0, min(_MAX_BLEED_PT, v))

        top, bottom, inner, outer = (bleed(s) for s in ("Top", "Bottom", "InsideOrLeft", "OutsideOrRight"))
        m = matrix(el.get("ItemTransform"))
        facing = doc is not None and doc.get("FacingPages") == "true"
        left, right = (outer, inner) if facing and m[4] < -1e-6 else (inner, outer)
        w, h = x1 - x0, y1 - y0
        page = Page(name=el.get("Name") or "", width=round(w + left + right, 4), height=round(h + top + bottom, 4),
                    trim=(left, top, left + w, top + h),
                    matrix=compose((1, 0, 0, 1, left - x0, top - y0), invert(m)))
        gp = self._pref("GridPreference")
        if gp is not None and number(gp.get("BaselineDivision")) > 0:
            start = top + number(gp.get("BaselineStart"))
            if "Margin" in (gp.get("BaselineGridRelativeOption") or ""):
                margin = child(el, "MarginPreference")
                start += number(margin.get("Top")) if margin is not None else 0.0
            page.grid = Grid(start, number(gp.get("BaselineDivision")))
        return page

    def _add_master(self, page: Page, el, page_no: int, depth: int = 0) -> None:
        """Draw the page's master items beneath its own, except the ones the page overrides."""
        master = self._masters.get(el.get("AppliedMaster") or "")
        if master is None or depth > 8:
            return
        mps = [e for e in master if tag(e) == "Page"]
        if not mps:
            return
        x = matrix(el.get("ItemTransform"))[4]
        mp = next((e for e in mps if abs(matrix(e.get("ItemTransform"))[4] - x) < 0.5), mps[-1])
        self._add_master(page, mp, page_no, depth + 1)
        # master spread → page: put the master page's corner on this page's corner
        to_page = compose(matrix(el.get("ItemTransform")),
                          compose(matrix(el.get("MasterPageTransform")), invert(matrix(mp.get("ItemTransform")))))
        items, frames = self._items(master, to_page, skip=set((el.get("OverrideList") or "").split()))
        for it in items:
            if it.frame is None and _touches(it, page):
                page.items.append(it)
            elif it.frame is not None and _frame_page(self.frames[it.frame], [page]) is page:
                page.items.append(it)
        for i in frames:
            if _frame_page(self.frames[i], [page]) is page:
                self.frames[i].page = page_no

    # ── page items ──
    def _items(self, root, m: tuple, skip: set[str] = frozenset()) -> tuple[list[Item], list[int]]:
        out: list[Item] = []
        first = len(self.frames)
        for el in root:
            self._item(el, m, 1.0, "Normal", skip, out, 0)
        return out, list(range(first, len(self.frames)))

    def _item(self, el, parent: tuple, opacity: float, blend: str, skip, out: list[Item], depth: int) -> None:
        t = tag(el)
        if t not in _SHAPES and t != "Group":
            if t in ("MultiStateObject", "Button", "FormField", "CheckBox", "ComboBox", "ListBox", "RadioButton",
                     "SignatureField", "TextBox", "EPSText", "HtmlItem", "Movie", "Sound"):
                self.warn("an interactive or special object was skipped; attach the exported PDF to include it")
            return
        if (el.get("Self") in skip or el.get("Visible") == "false" or el.get("Nonprinting") == "true"
                or el.get("ItemLayer") in self.hidden_layers or depth > _MAX_DEPTH):
            return
        m = compose(parent, matrix(el.get("ItemTransform")))
        chain = [el] + self.styles.chain(el.get("AppliedObjectStyle"))
        op, bl = self._transparency(el, chain)
        opacity, blend = opacity * op, bl if bl != "Normal" else blend
        if t == "Group":
            for c in el:
                self._item(c, m, opacity, blend, skip, out, depth + 1)
            return
        contours = self._contours(el, t, chain, m)
        if not contours:
            return
        fill_ref, stroke_ref = first_prop(chain, "FillColor"), first_prop(chain, "StrokeColor")
        if {fill_ref, stroke_ref} & self.swatches.gradients:
            self.warn("a gradient is drawn as a plain colour; attach the exported PDF for the exact look")
        item = Item(
            contours=contours,
            fill=self.swatches.paint(fill_ref, first_prop(chain, "FillTint")) if t != "GraphicLine" else None,
            stroke=self.swatches.paint(stroke_ref, first_prop(chain, "StrokeTint")),
            weight=number(first_prop(chain, "StrokeWeight")) * scale_of(m),
            stroke_side=first_prop(chain, "StrokeAlignment", "CenterAlignment"),
            opacity=opacity, blend=blend,
        )
        if item.stroke is not None and item.weight > 0:
            kind = first_prop(chain, "StrokeType", "StrokeStyle/$ID/Solid")
            if kind != "n" and not kind.endswith("Solid"):
                self.warn("a dashed or patterned line is drawn solid; attach the exported PDF for the exact look")
        if t == "TextFrame":
            local = _local_bounds(el)
            item.frame = len(self.frames)
            self.frames.append(Frame(
                story=el.get("ParentStory") or "", ident=el.get("Self") or "", next=el.get("NextTextFrame") or "n",
                prev=el.get("PreviousTextFrame") or "n", matrix=m, box=local, el=el))
        for c in el:
            ct = tag(c)
            if ct in _PICTURES:
                item.picture = self._picture(c, m)
            elif ct in _SHAPES or ct == "Group":
                self._item(c, m, opacity, blend, skip, item.inside, depth + 1)
            elif ct == "TextPath":
                self.warn("text on a path was skipped; attach the exported PDF to include it")
        out.append(item)

    def _transparency(self, el, chain) -> tuple[float, str]:
        opacity, blend = 1.0, "Normal"
        for src in chain:
            ts = child(src, "TransparencySetting")
            if ts is None:
                continue
            b = child(ts, "BlendingSetting")
            if b is not None:
                opacity = max(0.0, min(1.0, number(b.get("Opacity"), 100) / 100))
                blend = b.get("BlendMode") or "Normal"
            for fx in ts:
                if (fx.get("Mode") if isinstance(fx.tag, str) else None) not in (None, "None") \
                        or (fx.get("Applied") if isinstance(fx.tag, str) else None) == "true":
                    self.warn("a shadow, glow or other effect was skipped; attach the exported PDF to include it")
            break
        return opacity, blend

    def _contours(self, el, kind: str, chain, m: tuple) -> list[Contour]:
        out = []
        for g in _paths(el):
            pts = [tuple(_pair(p.get(k), p.get("Anchor")) for k in ("Anchor", "LeftDirection", "RightDirection"))
                   for p in g.iter("PathPointType") if p.get("Anchor")]
            closed = g.get("PathOpen") != "true"
            if kind in ("Rectangle", "TextFrame") and closed and len(pts) == 4:
                pts = self._round_corners(chain, pts)
            out.append(Contour([tuple(apply(m, *q) for q in p) for p in pts], closed))
        return [c for c in out if len(c.points) >= 2]

    def _round_corners(self, chain, pts: list) -> list:
        """Rounded corners of a plain rectangle (points run top-left, bottom-left, bottom-right, top-right)."""
        radii = []
        for side in ("TopLeft", "BottomLeft", "BottomRight", "TopRight"):
            opt = first_prop(chain, f"{side}CornerOption", "None")
            if opt not in ("None", "RoundedCorner"):
                self.warn("a fancy corner is drawn square; attach the exported PDF for the exact look")
            radii.append(number(first_prop(chain, f"{side}CornerRadius")) if opt == "RoundedCorner" else 0.0)
        a = [p[0] for p in pts]
        if not any(r > 0 for r in radii) or any(p[0] != p[1] or p[0] != p[2] for p in pts):
            return pts
        out = []
        for i, r in enumerate(radii):
            c, before, after = a[i], a[i - 1], a[(i + 1) % 4]
            la = ((before[0] - c[0]) ** 2 + (before[1] - c[1]) ** 2) ** 0.5
            lb = ((after[0] - c[0]) ** 2 + (after[1] - c[1]) ** 2) ** 0.5
            r = min(r, la / 2, lb / 2)
            if r <= 0:
                out.append(pts[i])
                continue

            def toward(q, length, d):
                return c[0] + (q[0] - c[0]) * d / length, c[1] + (q[1] - c[1]) * d / length

            s, e = toward(before, la, r), toward(after, lb, r)
            out.append((s, s, toward(before, la, r * (1 - _CORNER_K))))
            out.append((e, toward(after, lb, r * (1 - _CORNER_K)), e))
        return out

    def _picture(self, el, parent: tuple) -> Picture:
        link = child(el, "Link")
        uri = (link.get("LinkResourceURI") if link is not None else None) or ""
        name = unquote(re.split(r"[/\\:]", uri)[-1]) or "embedded picture"
        gb = child(child(el, "Properties"), "GraphicBounds")
        box = tuple(number(gb.get(k)) for k in ("Left", "Top", "Right", "Bottom")) if gb is not None else (0,) * 4
        attr = child(el, "PDFAttribute")
        page = max(0, int(number(attr.get("PageNumber"), 1)) - 1) if attr is not None else 0
        data = self.assets.links.get(name.lower())
        if data is None:
            contents = child(child(el, "Properties"), "Contents")
            if contents is not None and (contents.text or "").strip():
                try:
                    data = base64.b64decode(re.sub(r"\s+", "", contents.text), validate=True)
                except (binascii.Error, ValueError):
                    data = None
        if box[2] <= box[0] or box[3] <= box[1] or not idmldraw.placeable(data, page):
            data = None
        return Picture(name, data, box, compose(parent, matrix(el.get("ItemTransform"))), page)

    # ── text ──
    def _place_text(self) -> None:
        reader = StoryReader(self.styles, self.swatches, self.fonts, self.warnings)
        seen = set()
        for i, fr in enumerate(self.frames):
            if fr.prev != "n" and any(o.ident == fr.prev for o in self.frames):
                continue                      # laid out with the first frame of its thread
            key = (fr.story, i)
            if key in seen or not fr.story:
                continue
            seen.add(key)
            thread, j = [], i
            while j is not None and j not in thread:
                thread.append(j)
                nxt = self.frames[j].next
                j = next((k for k, o in enumerate(self.frames) if o.ident == nxt), None) if nxt != "n" else None
            src = self.stories.get(fr.story, f"Stories/Story_{fr.story}.xml")
            root = self.zf.xml(src)
            if root is None:
                continue
            columns = [c for k in thread for c in self._columns(k)]
            lines, overset = flow(reader.read(root), columns, self.fonts)
            if overset:
                self.warn("some text does not fit its frame and is hidden, as in InDesign")
            for ln in lines:
                page = self.frames[ln.frame].page
                if page >= 0:
                    self.pages[page].lines.append(ln)

    def _columns(self, index: int) -> list[Column]:
        fr = self.frames[index]
        tfp = child(fr.el, "TextFramePreference")
        chain = [tfp] if tfp is not None else []
        for st in self.styles.chain(fr.el.get("AppliedObjectStyle")):
            p = child(st, "TextFramePreference")
            if p is not None:
                chain.append(p)
        pref = self._pref("TextFramePreference")
        if pref is not None:
            chain.append(pref)
        inset = [0.0] * 4
        for el in chain:
            sp = child(child(el, "Properties"), "InsetSpacing")
            if sp is not None:
                vals = [number(c.text) for c in sp if isinstance(c.tag, str)] or [number(sp.text)]
                inset = (vals * 4)[:4] if len(vals) in (1, 4) else inset
                break
        top, left, bottom, right = inset
        x0, y0, x1, y1 = fr.box
        x0, y0, x1, y1 = x0 + left, y0 + top, x1 - right, y1 - bottom
        n = max(1, min(40, int(number(first_prop(chain, "TextColumnCount"), 1))))
        gutter = number(first_prop(chain, "TextColumnGutter"), 12.0) if n > 1 else 0.0
        width = (x1 - x0 - gutter * (n - 1)) / n
        if width <= 0:
            n, gutter, width = 1, 0.0, x1 - x0
        grid, name = None, ""
        if fr.page >= 0:
            page = self.pages[fr.page]
            name = page.name
            m = compose(page.matrix, fr.matrix)
            if page.grid is not None and abs(m[1]) < 1e-6 and abs(m[2]) < 1e-6 and m[3] > 0:
                grid = Grid((page.grid.start - m[5]) / m[3], page.grid.step / m[3])
        return [Column(
            frame=index, x0=x0 + i * (width + gutter), y0=y0, x1=x0 + i * (width + gutter) + width, y1=y1,
            first_baseline=first_prop(chain, "FirstBaselineOffset", "AscentOffset"),
            first_min=number(first_prop(chain, "MinimumFirstBaselineOffset")),
            valign=first_prop(chain, "VerticalJustification", "TopAlign"), grid=grid, page_name=name,
        ) for i in range(n)]


def _paths(el):
    geo = child(child(el, "Properties"), "PathGeometry")
    return [g for g in geo if tag(g) == "GeometryPathType"] if geo is not None else []


def _pair(s: str | None, default: str | None) -> tuple[float, float]:
    vals = (s or default or "").split()
    return (number(vals[0]), number(vals[1])) if len(vals) >= 2 else (0.0, 0.0)


def _local_bounds(el) -> tuple:
    pts = [_pair(p.get("Anchor"), None) for g in _paths(el) for p in g.iter("PathPointType")]
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def _page_bounds(b: tuple, page: Page) -> tuple:
    pts = [apply(page.matrix, x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def _touches(item: Item, page: Page) -> bool:
    b = item.bounds()
    if b is None:
        return False
    x0, y0, x1, y1 = _page_bounds(b, page)
    half = item.weight / 2 + 0.01
    return x0 < page.width + half and x1 > -half and y0 < page.height + half and y1 > -half


def _frame_page(fr: Frame, pages: list[Page]) -> Page | None:
    """The page a text frame belongs to: the one it covers most (its trim area)."""
    best, area = None, 0.0
    x0, y0, x1, y1 = fr.box
    pts = [apply(fr.matrix, x, y) for x in (x0, x1) for y in (y0, y1)]
    b = min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)
    for pg in pages:
        px0, py0, px1, py1 = _page_bounds(b, pg)
        l, t, r, bt = pg.trim
        a = max(0.0, min(px1, r) - max(px0, l)) * max(0.0, min(py1, bt) - max(py0, t))
        if a > area:
            best, area = pg, a
    return best


def _walk_items(items: list[Item]):
    for it in items:
        yield it
        yield from _walk_items(it.inside)


def read_layout(data: bytes, assets: Assets | None = None) -> Layout:
    """Lay the document out. Raises :class:`InvalidIdml` when it is not a usable IDML file; anything
    smaller (a missing story, an unsupported effect) is a warning on the layout."""
    return _Reader(data, assets or Assets()).read()


# ── fields ──────────────────────────────────────────────────────────────────
def _slug(text: str, used: set[str], i: int) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    base = re.sub(r"_+", "_", base)[:40] or f"field_{i}"
    name, k = base, 2
    while name in used:
        name, k = f"{base}_{k}", k + 1
    used.add(name)
    return name


def _fields(page: Page) -> list[list[Line]]:
    """The page's lines grouped into fields (a wrapped paragraph is one field), in reading order."""
    groups: dict[tuple, list[Line]] = {}
    for ln in page.lines:
        groups.setdefault((ln.frame, ln.field), []).append(ln)
    return list(groups.values())


def _ref(layout: Layout, page: int, ln: Line) -> str:
    """Names the line's field (``DetectedBlock.source_ref``). It doesn't depend on positions, which shift
    when a missing font arrives."""
    return f"{page}:{layout.frames[ln.frame].story}:{ln.field}"


def _union(rects: list[Rect]) -> Rect:
    x0, y0 = min(r.x for r in rects), min(r.y for r in rects)
    return Rect(x=x0, y=y0, w=round(max(r.x + r.w for r in rects) - x0, 2),
                h=round(max(r.y + r.h for r in rects) - y0, 2))


def _field_rect(layout: Layout, page: Page, lines: list[Line]) -> Rect:
    return _union([layout.line_box(page, ln) for ln in lines])


def _estimated_fonts(layout: Layout) -> list[str]:
    styles = {s.font: s for p in layout.pages for ln in p.lines for _t, s, _x in ln.runs if s.font}
    return [name for name, s in styles.items() if layout.fonts.face(s).font is None]


def reposition(layout: Layout, blocks: list[DetectedBlock]) -> bool:
    """Put every field nobody moved where the layout now has it (its font may have arrived since). Returns
    whether something changed."""
    rects = {_ref(layout, pi, g[0]): _field_rect(layout, page, g)
             for pi, page in enumerate(layout.pages) for g in _fields(page)}
    changed = False
    for b in blocks:
        new = rects.get(b.source_ref or "")
        if new is None or b.origin_rect is None or new == b.origin_rect:
            continue
        if b.rect == b.origin_rect:
            b.rect = new
        b.origin_rect = new
        changed = True
    return changed


def detect_blocks(layout: Layout) -> tuple[list[DetectedBlock], list[str]]:
    """One editable field per text line, with the exact font, size, colour and alignment."""
    blocks: list[DetectedBlock] = []
    used: set[str] = set()
    for pi, page in enumerate(layout.pages):
        for i, lines in enumerate(_fields(page)):
            rect = _field_rect(layout, page, lines)
            if rect.w <= 1 or rect.h <= 0.5:
                continue
            text = " ".join(re.sub(r"\s+", " ", ln.text).strip() for ln in lines)
            s = max(lines, key=lambda ln: len(ln.text)).style
            m = layout.line_matrix(page, lines[0])
            angle = angle_of(m)
            reasons = [WRAPPED_REASON] if len(lines) > 1 else []
            if abs(angle) > 0.5:
                reasons.append(ROTATED_REASON)
            blocks.append(DetectedBlock(
                id=uuid.uuid4().hex[:12], name=_slug(text, used, i), kind="text", page=pi, rect=rect,
                origin_rect=rect, source_ref=_ref(layout, pi, lines[0]), text=text, font=s.font or None, size=round(s.size * scale_of(m), 2),
                color=s.paint.color() if s.paint is not None else None, align=lines[0].align,
                rotation=round(angle, 2), confidence=0.95, text_class="idml_frame",
                content_role="dynamic_text", detected_role="dynamic_text", role_confidence=0.95,
                issues=[] if s.font else ["no_font_file"],
                requires_review=bool(reasons), review_reasons=reasons,
            ))
    warnings = layout.warnings + [APPROXIMATE + f for f in _estimated_fonts(layout)]
    if not blocks:
        warnings.append("no editable text found in the IDML")
    return blocks, warnings


def render_pdf(layout: Layout, exclude: set | None = None, markers: bool = False) -> bytes:
    """The artwork as a PDF with bleed and trim boxes. ``exclude`` holds the ``source_ref`` of every
    field whose text must stay out. ``markers`` draws a labelled box where a linked picture is missing;
    leave it off for anything that is printed."""
    exclude = exclude or set()
    kept = [[ln for ln in page.lines if _ref(layout, pi, ln) not in exclude]
            for pi, page in enumerate(layout.pages)]
    return idmldraw.draw(layout, kept, markers)


def fonts_missing_for_fixed_text(layout: Layout, exclude: set) -> list[str]:
    """Fonts of the text that stays in the artwork but whose font file nobody supplied."""
    out: list[str] = []
    for pi, page in enumerate(layout.pages):
        for ln in page.lines:
            if _ref(layout, pi, ln) in exclude:
                continue
            for _t, s, _x in ln.runs:
                if layout.fonts.face(s).font is None and s.font not in out:
                    out.append(s.font)
    return out


# ── the exported PDF as artwork ─────────────────────────────────────────────
def _norm(text: str | None) -> str:
    return re.sub(r"\s+", "", text or "").casefold()


def _trim_origin(box: PageBox, page: Page) -> tuple[float, float] | None:
    """Where the PDF page's trim corner is (top-left points), or None when the page size differs."""
    w, h = page.trim[2] - page.trim[0], page.trim[3] - page.trim[1]
    media = box.media or [0, 0, box.width_pt, box.height_pt]
    for b in (box.trim, media):
        if b and abs(b[2] - b[0] - w) <= _PDF_SIZE_TOL_PT and abs(b[3] - b[1] - h) <= _PDF_SIZE_TOL_PT:
            return b[0] - media[0], media[3] - b[3]
    if abs(box.width_pt - page.width) <= _PDF_SIZE_TOL_PT and abs(box.height_pt - page.height) <= _PDF_SIZE_TOL_PT:
        return page.trim[0], page.trim[1]      # exported with bleed but without a trim box
    return None


def _pairs(layout: Layout, blocks: list[DetectedBlock], pages: list[PageBox]):
    """(line, its box on the PDF page, matching PDF block) for every line whose words the PDF has."""
    out, taken = [], set()
    for pi, page in enumerate(layout.pages):
        origin = _trim_origin(pages[pi], page)
        if origin is None:
            continue
        dx, dy = origin[0] - page.trim[0], origin[1] - page.trim[1]
        for ln in page.lines:
            r = layout.line_box(page, ln)
            r = Rect(x=round(max(0.0, r.x + dx), 2), y=round(max(0.0, r.y + dy), 2), w=r.w, h=r.h)
            same = [b for b in blocks if b.page == pi and b.kind == "text" and b.id not in taken
                    and _norm(b.text) == _norm(ln.text)]
            if same:
                best = min(same, key=lambda b: abs(b.rect.y - r.y) + abs(b.rect.x - r.x))
                taken.add(best.id)
                out.append((ln, r, best))
    return out


def match_pdf(layout: Layout, blocks: list[DetectedBlock], pages: list[PageBox]) -> str | None:
    """Why the PDF can't be this document's artwork, or None when it can."""
    if len(pages) != len(layout.pages):
        return f"the PDF has {len(pages)} page(s) but the IDML has {len(layout.pages)}"
    if any(_trim_origin(b, p) is None for b, p in zip(pages, layout.pages)):
        return "the PDF's page size differs from the IDML's"
    lines = [ln for p in layout.pages for ln in p.lines]
    if lines and len(_pairs(layout, blocks, pages)) < _PDF_MIN_TEXT_MATCH * len(lines):
        return "the PDF's text differs from the IDML's (it may be another version, or have outlined text)"
    return None


def apply_to_pdf_blocks(layout: Layout, blocks: list[DetectedBlock], pages: list[PageBox]) -> int:
    """Copy the exact font, size, colour, alignment and room onto the PDF's matching fields; cleanup keeps
    using the PDF's own geometry (``origin_rect``). Returns how many fields matched."""
    pairs = _pairs(layout, blocks, pages)
    offsets = [b.rect.y + b.rect.h - (r.y + r.h) for _ln, r, b in pairs]
    if offsets and abs(statistics.median(offsets)) > 6:
        log.warning("IDML and PDF text differ by %.1f pt", statistics.median(offsets))
    for ln, r, b in pairs:
        page = layout.pages[b.page]
        m, s = layout.line_matrix(page, ln), ln.style
        b.origin_rect = b.origin_rect or b.rect
        if abs(angle_of(m)) <= 0.5:
            b.rect = r
        b.text = re.sub(r"\s+", " ", ln.text).strip()
        b.font, b.size, b.align = s.font or b.font, round(s.size * scale_of(m), 2), ln.align
        b.color = s.paint.color() if s.paint is not None else b.color
        b.issues = [i for i in b.issues if not i.startswith(("font_", "no_font_file"))]
        b.confidence = max(b.confidence, 0.95)
    return len(pairs)
