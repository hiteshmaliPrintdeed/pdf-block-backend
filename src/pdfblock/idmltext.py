"""IDML text: read a story's paragraphs with inherited styles, and lay them out as InDesign does.

Placement follows InDesign's rules: the first baseline sits one font ascent below the frame's inset,
each next one a line's leading further down (plus paragraph spacing), snapped to the baseline grid when
the paragraph asks for it. Without the font file, widths and ascent are estimated.
"""

from __future__ import annotations

import io
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

from .idmlxml import (BLACK, Paint, Styles, Swatches, first_prop, number, child, prop, tag)

log = logging.getLogger(__name__)

FontLookup = Callable[[str, str, str], Optional[bytes]]  # (postscript name, family, style) → font bytes

_EST_ASCENT = 0.75        # × size, when the font file is not available
_EST_CAP = 0.70
_EST_WRAP_SLACK = 1.12    # estimated widths wrap only when they overflow by more than this
_DEFAULT_TAB_PT = 36.0
_FIT_TOL_PT = 0.5
PAGE_NUMBER = "\ue018"    # stands for InDesign's automatic page number until the page is known
_RIGHT_TAB = "\ue008"
# InDesign's marker codes inside <Content>; every other one (nested-style end, indent-to-here …) is invisible
_MARKERS = {"18": PAGE_NUMBER, "8": _RIGHT_TAB}
_INVISIBLE = dict.fromkeys(map(ord, "\ufeff\ufffc\u00ad\u200b"))
_LINE_ALIGN = {
    "RightAlign": "right", "RightJustified": "right", "CenterAlign": "center", "CenterJustified": "center",
    "FullyJustified": "justify",
}


# ── fonts ───────────────────────────────────────────────────────────────────
class Face:
    """Metrics (and outlines) of one font; an estimate when ``data`` is None or unreadable."""

    def __init__(self, data: bytes | None, bold: bool):
        self.font = None
        self._bold = bold
        self.ascent, self.cap, self.xheight, self.descent = _EST_ASCENT, _EST_CAP, 0.5, 0.25
        if data is None:
            return
        try:
            font = TTFont(io.BytesIO(data), fontNumber=0)
            self.upm = float(font["head"].unitsPerEm)
            self.cmap = font.getBestCmap() or {}
            self._hmtx = font["hmtx"]
            self.glyphs = font.getGlyphSet()
            self.font = font
        except Exception:  # noqa: BLE001  (fontTools raises many types on a broken font)
            log.warning("unreadable font; using estimated metrics", exc_info=True)
            return
        self.cap = self._height("H") or _EST_CAP
        self.xheight = self._height("x") or 0.5
        os2 = font.get("OS/2")
        asc = (os2.sTypoAscender / self.upm) if os2 is not None else 0.0
        self.ascent = asc if 0.5 <= asc <= 1.1 else (self._height("d") or _EST_ASCENT)
        if os2 is not None:
            self.descent = min(0.5, abs(os2.sTypoDescender / self.upm))

    def _height(self, ch: str) -> float | None:
        g = self.cmap.get(ord(ch))
        if g is None:
            return None
        pen = BoundsPen(self.glyphs)
        self.glyphs[g].draw(pen)
        return pen.bounds[3] / self.upm if pen.bounds else None

    def advance(self, ch: str) -> float:
        """Width of ``ch`` in ems."""
        if self.font is not None:
            g = self.cmap.get(ord(ch)) or ".notdef"
            try:
                return self._hmtx[g][0] / self.upm
            except KeyError:
                return 0.5
        from reportlab.pdfbase.pdfmetrics import stringWidth

        return stringWidth(ch, "Helvetica-Bold" if self._bold else "Helvetica", 1.0)


def is_bold(style: str) -> bool:
    return bool(re.search(r"bold|heavy|black|demi", style, re.I))


class FontBook:
    """The document's fonts: exact PostScript names from ``Resources/Fonts.xml`` and their faces."""

    def __init__(self, fonts_root, lookup: FontLookup | None):
        self._ps: dict[tuple[str, str], str] = {}
        for el in fonts_root.iter() if fonts_root is not None else ():
            if tag(el) == "Font" and el.get("PostScriptName"):
                key = (_fold(el.get("FontFamily")), _fold(el.get("FontStyleName")))
                self._ps.setdefault(key, el.get("PostScriptName"))
        self._lookup = lookup
        self._faces: dict[str, Face] = {}

    def postscript_name(self, family: str, style: str) -> str:
        """The font's PostScript name, else "Family-Style" so its identity still carries the style."""
        ps = self._ps.get((_fold(family), _fold(style)))
        if ps and "$ID" not in ps:
            return ps
        fam, sty = re.sub(r"\s+", "", family or ""), re.sub(r"\s+", "", style or "")
        return f"{fam}-{sty or 'Regular'}" if fam else ""

    def face(self, s: "TextStyle") -> Face:
        if s.font not in self._faces:
            data = None
            if self._lookup is not None and s.font:
                try:
                    data = self._lookup(s.font, s.family, s.font_style)
                except Exception:  # noqa: BLE001  (storage error: fall back to estimated metrics)
                    log.warning("font lookup failed for %s", s.font, exc_info=True)
            self._faces[s.font] = Face(data, is_bold(s.font_style))
        return self._faces[s.font]


def _fold(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).casefold()


# ── story → paragraphs ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class TextStyle:
    font: str                 # exact PostScript name
    family: str
    font_style: str
    size: float
    leading: float
    paint: Optional[Paint]
    tracking: float = 0.0     # 1/1000 em
    all_caps: bool = False
    hscale: float = 1.0
    shift: float = 0.0        # baseline shift, + = up


@dataclass
class Paragraph:
    style_id: str
    align: str
    space_before: float
    space_after: float
    same_style_gap: Optional[float]   # replaces the spacing between paragraphs of one style
    grid: bool
    grid_first_only: bool
    left: float
    right: float
    first: float
    tabs: list[tuple[float, str]]
    base: TextStyle                   # style of an empty line
    runs: list[tuple[str, TextStyle]] = field(default_factory=list)


_SKIP_TAGS = {"Properties", "Note", "Footnote", "Endnote", "InCopyExportOption", "StoryPreference"}


class StoryReader:
    def __init__(self, styles: Styles, swatches: Swatches, fonts: FontBook, warnings: list[str]):
        self.styles, self.swatches, self.fonts, self.warnings = styles, swatches, fonts, warnings

    def _warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)

    def text_style(self, csr, psr) -> TextStyle:
        chain = [csr] if csr is not None else []
        chain += self.styles.chain(csr.get("AppliedCharacterStyle")) if csr is not None else []
        chain += [psr] if psr is not None else []
        chain += self.styles.chain(psr.get("AppliedParagraphStyle")) if psr is not None else []

        def get(name, default=None):
            return first_prop(chain, name, default)

        family = (get("AppliedFont") or "").strip()
        font_style = (get("FontStyle") or "Regular").strip()
        size = max(0.1, number(get("PointSize"), 12.0))
        leading = get("Leading") or "Auto"
        auto = number(get("AutoLeading"), 120.0) / 100 * size
        ref = get("FillColor", "Color/Black")
        paint = self.swatches.paint(ref, get("FillTint"))
        if paint is None and ref not in ("Swatch/None", "n"):
            paint = BLACK
        if get("Capitalization") in ("SmallCaps", "CapToSmallCap"):
            self._warn("small caps are shown as normal letters")
        return TextStyle(
            font=self.fonts.postscript_name(family, font_style), family=family, font_style=font_style,
            size=size, leading=number(leading, auto), paint=paint, tracking=number(get("Tracking")),
            all_caps=get("Capitalization") == "AllCaps",
            hscale=max(0.01, number(get("HorizontalScale"), 100.0) / 100),
            shift=number(get("BaselineShift")),
        )

    def _paragraph(self, psr, base: TextStyle) -> Paragraph:
        chain = ([psr] + self.styles.chain(psr.get("AppliedParagraphStyle"))) if psr is not None else []

        def get(name, default=None):
            return first_prop(chain, name, default)

        gap = get("SameParaStyleSpacing", "SetIgnore")
        try:
            same = float(gap)
        except ValueError:
            same = None
        tabs = []
        for el in chain:
            lst = child(child(el, "Properties"), "TabList")
            if lst is not None:
                for it in lst:
                    if tag(it) == "ListItem":
                        tabs.append((number(prop(it, "Position")), prop(it, "Alignment") or "LeftAlign"))
                break
        return Paragraph(
            style_id=(psr.get("AppliedParagraphStyle") or "") if psr is not None else "",
            align=get("Justification", "LeftAlign"),
            space_before=number(get("SpaceBefore")), space_after=number(get("SpaceAfter")),
            same_style_gap=same if same is not None and same >= 0 else None,
            grid=get("GridAlignment", "None") != "None",
            grid_first_only=get("GridAlignFirstLineOnly") == "true",
            left=number(get("LeftIndent")), right=number(get("RightIndent")),
            first=number(get("FirstLineIndent")), tabs=sorted(tabs), base=base,
        )

    def read(self, root) -> list[Paragraph]:
        """The story's paragraphs. A forced line break is kept as "\\n" inside a run."""
        out: list[Paragraph] = []
        open_para: list[Paragraph] = []   # the paragraph being filled (0 or 1)

        def current(psr, csr) -> Paragraph:
            if not open_para:
                open_para.append(self._paragraph(psr, self.text_style(csr, psr)))
                out.append(open_para[0])
            return open_para[0]

        def add(text: str, psr, csr) -> None:
            text = text.replace("\u2028", "\n").translate(_INVISIBLE)
            if text:
                style = self.text_style(csr, psr)
                current(psr, csr).runs.append((text.upper() if style.all_caps else text, style))

        def walk(el, psr, csr) -> None:
            for ch in el:
                t = tag(ch)
                if t == "ParagraphStyleRange":
                    walk(ch, ch, None)
                elif t == "CharacterStyleRange":
                    walk(ch, psr, ch)
                elif t == "Content":
                    add(content_text(ch), psr, csr)
                elif t == "Br":
                    current(psr, csr)
                    open_para.clear()
                elif t == "TextVariableInstance":
                    add(ch.get("ResultText") or "", psr, csr)
                elif t == "Change":
                    if ch.get("ChangeType") != "DeletedText":
                        walk(ch, psr, csr)
                elif t == "Table":
                    self._warn("a table was skipped; attach the exported PDF to include it")
                elif t in ("Rectangle", "Oval", "Polygon", "Group", "TextFrame", "GraphicLine"):
                    self._warn("an object anchored inside text was skipped; attach the exported PDF to include it")
                elif t and t not in _SKIP_TAGS:
                    walk(ch, psr, csr)

        story = next((e for e in root.iter() if tag(e) == "Story"), root)
        walk(story, None, None)
        return out


def content_text(el) -> str:
    """All text of a <Content>, including what follows an InDesign marker (``<?ACE 3?>``)."""
    parts = [el.text or ""]
    for c in el:
        if not isinstance(c.tag, str) and getattr(c, "target", None) == "ACE":
            parts.append(_MARKERS.get((c.text or "").strip(), ""))
        parts.append(c.tail or "")
    return "".join(parts)


# ── paragraphs → placed lines ───────────────────────────────────────────────
@dataclass
class Grid:
    start: float
    step: float


@dataclass
class Column:
    """One text column of a frame, in the frame's own coordinates (y down)."""

    frame: int                         # index of the frame it belongs to
    x0: float
    y0: float
    x1: float
    y1: float
    first_baseline: str = "AscentOffset"
    first_min: float = 0.0
    valign: str = "TopAlign"
    grid: Optional[Grid] = None        # baseline grid in frame coordinates
    page_name: str = ""


@dataclass
class Line:
    """One visual line. Coordinates are the frame's own; ``x``/``y`` is the start of the baseline."""

    frame: int
    x: float
    y: float
    width: float
    left: float                        # room the text has: the column, or its tab stop's cell
    right: float
    align: str
    field: int                         # visual lines of one wrapped paragraph share a field number
    runs: list[tuple[str, TextStyle, float]]   # (text, style, x offset from the line's start)
    word_space: float = 0.0            # extra space at each blank (justified text)

    @property
    def text(self) -> str:
        return "".join(t for t, _s, _x in self.runs)

    @property
    def style(self) -> TextStyle:
        """The style most of the line's letters have."""
        weight: dict[TextStyle, int] = {}
        for t, s, _x in self.runs:
            weight[s] = weight.get(s, 0) + len(t.strip())
        return max(weight, key=lambda s: weight[s])


def _measure(ch: str, s: TextStyle, face: Face) -> float:
    return (face.advance(ch) * s.hscale + s.tracking / 1000) * s.size


def _wrap(chars: list, width: float, first_width: float, slack: float) -> list[list]:
    """Break ``[(char, style, advance)]`` at spaces so each line fits."""
    lines, cur, used = [], [], 0.0
    limit = first_width * slack
    for c in chars:
        cur.append(c)
        used += c[2]
        if used > limit and not c[0].isspace():
            cut = next((i for i in range(len(cur) - 1, 0, -1) if cur[i - 1][0].isspace()), 0)
            if cut and any(not x[0].isspace() for x in cur[:cut]):
                lines.append(cur[:cut])
                cur = cur[cut:]
                used = sum(x[2] for x in cur)
                limit = width * slack
    lines.append(cur)
    return lines


def _runs(chars: list) -> list[tuple[str, TextStyle, float]]:
    out: list[tuple[str, TextStyle, float]] = []
    x = 0.0
    for ch, s, adv in chars:
        if out and out[-1][1] is s:
            out[-1] = (out[-1][0] + ch, s, out[-1][2])
        else:
            out.append((ch, s, x))
        x += adv
    return out


def _cells(chars: list, p: Paragraph, x0: float, x1: float, lead: float) -> list[tuple[list, float, float, str]]:
    """Split a line at its tabs → [(chars, left, right, align)]. One cell when there is no tab."""
    parts, cur, kinds = [], [], []
    for c in chars:
        if c[0] in ("\t", _RIGHT_TAB):
            parts.append(cur)
            kinds.append(c[0])
            cur = []
        else:
            cur.append(c)
    parts.append(cur)
    align = _LINE_ALIGN.get(p.align, "left")
    if len(parts) == 1:
        return [(parts[0], x0 + lead, x1, align)]
    out, x = [], x0 + lead
    for i, part in enumerate(parts):
        w = sum(c[2] for c in part)
        if i == 0:
            out.append((part, x, x + w, "left"))
            x += w
            continue
        if kinds[i - 1] == _RIGHT_TAB:
            pos, kind = x1 - x0, "RightAlign"
        else:
            pos, kind = next(((q, k) for q, k in p.tabs if x0 + q > x + 0.01),
                             ((math.floor((x - x0) / _DEFAULT_TAB_PT + 1e-6) + 1) * _DEFAULT_TAB_PT, "LeftAlign"))
        stop = x0 + pos
        if kind == "RightAlign":
            left, right, al = max(x, stop - w), stop, "right"
        elif kind == "CenterAlign":
            left, right, al = max(x, stop - w / 2), stop + w / 2, "center"
        else:
            left, right, al = stop, stop + w, "left"
        out.append((part, left, max(right, left + w), al))
        x = max(right, left + w)
    # a left-aligned cell may use the room up to the next one
    for i, (part, left, right, al) in enumerate(out):
        if al == "left":
            nxt = out[i + 1][1] if i + 1 < len(out) else x1
            out[i] = (part, left, max(right, nxt), al)
    return out


def flow(paragraphs: list[Paragraph], columns: list[Column], fonts: FontBook) -> tuple[list[Line], bool]:
    """Place the paragraphs in the columns. Returns the lines and whether some text did not fit."""
    lines: list[Line] = []
    col_i, y, prev, overset, field_no = 0, None, None, False, 0
    if not columns:
        return lines, bool(paragraphs)
    for p in paragraphs:
        pieces: list[list] = [[]]        # forced line breaks split the paragraph
        for text, s in p.runs:
            face = fonts.face(s)
            for ch in text:
                if ch == "\n":
                    pieces.append([])
                elif ch == PAGE_NUMBER:
                    pieces[-1] += [(d, s, _measure(d, s, face)) for d in columns[col_i].page_name]
                else:
                    adv = 0.0 if ch in ("\t", _RIGHT_TAB) else _measure(ch, s, face)
                    pieces[-1].append((ch, s, adv))
        first_of_par = True
        for piece in pieces:
            field_no += 1
            estimated = any(fonts.face(c[1]).font is None for c in piece)
            col = columns[col_i]
            width = col.x1 - col.x0 - p.left - p.right
            has_tab = any(c[0] in ("\t", _RIGHT_TAB) for c in piece)
            visual = [piece] if has_tab or width <= 0 else _wrap(
                piece, width, width - (p.first if first_of_par else 0.0),
                _EST_WRAP_SLACK if estimated else 1.0 + 1e-4)
            for li, chars in enumerate(visual):
                used = [c[1] for c in chars] or [p.base]
                leading = max(s.leading for s in used)
                gap = 0.0
                if first_of_par and prev is not None and prev is not p:
                    same = prev.style_id == p.style_id and p.same_style_gap is not None
                    gap = p.same_style_gap if same else prev.space_after + p.space_before
                while True:
                    col = columns[col_i]
                    base = _first_baseline(col, used, fonts) if y is None else y + leading + gap
                    if p.grid and col.grid is not None and (first_of_par or not p.grid_first_only):
                        k = max(0, math.ceil((base - col.grid.start) / col.grid.step - 1e-6))
                        base = col.grid.start + k * col.grid.step
                    if base <= col.y1 + _FIT_TOL_PT or col_i + 1 >= len(columns):
                        break
                    col_i, y = col_i + 1, None
                if base > col.y1 + _FIT_TOL_PT:
                    overset = overset or any(not c[0].isspace() for c in chars)
                    continue
                y = base
                lead_in = p.left + (p.first if first_of_par else 0.0)
                cells = _cells(chars, p, col.x0, col.x1 - p.right, lead_in)
                for ci, (cell, left, right, align) in enumerate(cells):
                    line = _place(cell, left, right, align, base, col.frame,
                                  field_no if len(cells) == 1 else field_no + ci,
                                  p.align.endswith("Justified") and (li + 1 < len(visual) or align == "justify"))
                    if line is not None:
                        lines.append(line)
                field_no += len(cells) - 1
                first_of_par = False
        prev = p
    _align_vertically(lines, columns, fonts)
    return lines, overset


def _place(chars, left, right, align, y, frame, field_no, justify) -> Line | None:
    while chars and chars[0][0].isspace():      # leading blanks move the text, they are not part of it
        left += chars[0][2] if align == "left" else 0.0
        chars = chars[1:]
    while chars and chars[-1][0].isspace():
        chars = chars[:-1]
    if not chars:
        return None
    width = sum(c[2] for c in chars) - chars[-1][1].tracking / 1000 * chars[-1][1].size
    blanks = sum(1 for c in chars if c[0] == " ")
    space = (right - left - width) / blanks if justify and blanks and right - left > width else 0.0
    if align == "justify":
        align = "left"
    x = left
    if not space and align != "left":
        x = right - width if align == "right" else left + (right - left - width) / 2
    return Line(frame, x, y, width + space * blanks, left, right, align, field_no, _runs(chars), space)


def _first_baseline(col: Column, styles: list[TextStyle], fonts: FontBook) -> float:
    kind = col.first_baseline
    if kind == "LeadingOffset":
        off = max(s.leading for s in styles)
    elif kind == "FixedHeight":
        off = col.first_min
    elif kind == "EmboxHeight":
        off = max(s.size for s in styles)
    else:
        attr = {"CapHeight": "cap", "XHeight": "xheight"}.get(kind, "ascent")
        off = max(getattr(fonts.face(s), attr) * s.size for s in styles)
    return col.y0 + max(off, col.first_min)


def _align_vertically(lines: list[Line], columns: list[Column], fonts: FontBook) -> None:
    for col in columns:
        if col.valign not in ("CenterAlign", "BottomAlign"):
            continue
        mine = [ln for ln in lines if ln.frame == col.frame and col.x0 - 0.01 <= ln.left <= col.x1 + 0.01]
        if not mine:
            continue
        bottom = max(ln.y + fonts.face(ln.style).descent * ln.style.size for ln in mine)
        room = col.y1 - bottom
        if room > 0:
            for ln in mine:
                ln.y += room / 2 if col.valign == "CenterAlign" else room
