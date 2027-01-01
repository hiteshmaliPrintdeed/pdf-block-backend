"""Name a font whose PDF name says nothing, by the widths of its letters.

Some PDF writers embed fonts under a made-up name ("OTS-derived-font", "F1"), so nobody can tell which
font to supply. Letter widths are as good as a fingerprint: they are compared with the font library first,
then with the widths of the common typefaces every PDF reader knows (published by Adobe, in reportlab).
Only a clear match counts; otherwise the font keeps its own name and staff choose the font.
"""

from __future__ import annotations

import io
import logging
import re
from typing import Callable, Optional

log = logging.getLogger(__name__)

Widths = dict[str, float]        # character → advance in 1/1000 of the text size

_MADE_UP = re.compile(r"(?:ots-?derived-?font|cidfont\+?f?\d+|(?:tt|t|f|c|g|font|fnt)[_\-]?\d+|untitled\w*"
                      r"|unnamed\w*|noname|unknown)?", re.I)
_MIN_CHARS = 5          # fewer different letters than this can fit several fonts
_FEW_CHARS = 8          # with fewer than this the widths must agree exactly
_MAX_ERROR = 1.5        # mean width difference of a match …
_MAX_ERROR_FEW = 0.5
_CLEARLY_WORSE = 5.0    # … while every other font is at least this much further off

# Standard faces by the name their widely installed version has. Courier is left out (every typewriter
# font has its widths), as are Helvetica's slanted faces (same widths as the upright ones).
_STANDARD = {"Times-Roman": "TimesNewRomanPSMT", "Times-Bold": "TimesNewRomanPS-BoldMT",
             "Times-Italic": "TimesNewRomanPS-ItalicMT", "Times-BoldItalic": "TimesNewRomanPS-BoldItalicMT",
             "Helvetica": "ArialMT", "Helvetica-Bold": "Arial-BoldMT"}
_DISPLAY = {"TimesNewRomanPSMT": "Times New Roman", "TimesNewRomanPS-BoldMT": "Times New Roman Bold",
            "TimesNewRomanPS-ItalicMT": "Times New Roman Italic",
            "TimesNewRomanPS-BoldItalicMT": "Times New Roman Bold Italic",
            "ArialMT": "Arial", "Arial-BoldMT": "Arial Bold"}


def is_made_up(name: Optional[str]) -> bool:
    """A font name that doesn't say which font it is."""
    family = re.split(r"[,\-](?=(?:bold|italic|regular|oblique)\w*$)", name or "", flags=re.I)[0]
    return _MADE_UP.fullmatch(family.strip()) is not None


def display_name(name: str) -> str:
    """The everyday name of a standard face ("Times New Roman Bold"); other names are returned as they are."""
    return _DISPLAY.get(name, name)


def file_widths(font_file: bytes) -> Widths:
    """Widths of the printable ASCII characters of a font file; empty when it can't be read."""
    from fontTools.ttLib import TTFont

    try:
        font = TTFont(io.BytesIO(font_file), fontNumber=0, lazy=True)
        cmap, hmtx, upm = font.getBestCmap() or {}, font["hmtx"], font["head"].unitsPerEm
        return {chr(c): hmtx[cmap[c]][0] * 1000 / upm for c in range(33, 127) if c in cmap}
    except Exception:  # noqa: BLE001  (fontTools raises many types on a broken font)
        log.warning("font widths not readable", exc_info=True)
        return {}


def code_widths(basefont: str, encoding: str) -> dict[int, float]:
    """Widths by character code of a font every PDF reader has built in (Helvetica, Times, Courier and the
    usual names for them). A PDF may use these without saying how wide their letters are."""
    from reportlab.pdfbase import _fontdata

    name = re.sub(r"[\s,\-]|(?:PS)?MT|PS(?=Bold|Italic|$)", "", basefont.lstrip("/"))
    bold, slanted = "Bold" in name, "Italic" in name or "Oblique" in name
    family = re.sub(r"Bold|Italic|Oblique|Roman$|Regular", "", name)
    if family in ("Helvetica", "Arial"):
        real = "Helvetica-Bold" if bold else "Helvetica"
    elif family in ("Times", "TimesNew", "TimesNewRoman"):
        real = "Times-" + (("Bold" if bold else "") + ("Italic" if slanted else "") or "Roman")
    elif family in ("Courier", "CourierNew"):
        real = "Courier"
    else:
        return {}
    widths = _fontdata.widthsByFontGlyph[real]
    names = _fontdata.encodings.get(encoding.lstrip("/"), _fontdata.encodings["StandardEncoding"])
    return {code: float(widths[glyph]) for code, glyph in enumerate(names) if glyph in widths}


def _standard_widths() -> dict[str, Widths]:
    from reportlab.pdfbase import _fontdata

    names = _fontdata.encodings["WinAnsiEncoding"]
    return {ours: {chr(c): float(widths[names[c]]) for c in range(33, 127) if names[c] in widths}
            for theirs, ours in _STANDARD.items()
            for widths in (_fontdata.widthsByFontGlyph[theirs],)}


def _closest(widths: Widths, fonts: dict[str, Widths]) -> Optional[str]:
    scored = []
    for name, known in fonts.items():
        common = widths.keys() & known.keys()
        if len(common) >= _MIN_CHARS and len(common) >= 0.9 * len(widths):
            scored.append((sum(abs(widths[c] - known[c]) for c in common) / len(common), name))
    scored.sort()
    if not scored or scored[0][0] > (_MAX_ERROR if len(widths) >= _FEW_CHARS else _MAX_ERROR_FEW):
        return None
    if len(scored) > 1 and scored[1][0] - scored[0][0] < _CLEARLY_WORSE:
        return None
    return scored[0][1]


def identify(widths: Widths, library: Optional[Callable[[], dict[str, Widths]]] = None) -> Optional[str]:
    """The PostScript name of the font with these letter widths, or None when none clearly fits."""
    widths = {c: w for c, w in widths.items() if 33 <= ord(c) < 127}
    if len(widths) < _MIN_CHARS:
        return None
    try:
        found = _closest(widths, library()) if library is not None else None
    except Exception:  # noqa: BLE001  (a storage problem must not stop the detection)
        log.warning("font library widths unavailable", exc_info=True)
        found = None
    return found or _closest(widths, _standard_widths())
