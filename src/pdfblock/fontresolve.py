"""Font-requirement resolution: decide, per editable-text group, whether the server can supply a full,
usable, glyph-covering font — from the PDF's own embedded fonts or the S3 font library — and report the
rest as MISSING so staff upload a full font.

Kept import-light (no ``storage``/``jobstore`` import): the library and a byte-fetch callable are injected
so the module is unit-testable and participates in no import cycle (``jobstore`` imports *this*).
"""

from __future__ import annotations

import io
import re
import string
from dataclasses import dataclass
from typing import Callable, Optional

import pikepdf
from pikepdf import Name

from . import fontmatch
from . import fonts as fonts_mod
from .contracts import Document, FontAsset, FontRequirement

# A subset-embedded font carries a 6-uppercase-letter tag then '+': "ABCDEF+Helvetica".
_SUBSET_RE = re.compile(r"^[A-Z]{6}\+")
_ENC_SUFFIX = re.compile(r"-(Identity-H|Identity-V|UniGB[\w-]*|UniCNS[\w-]*|UniJIS[\w-]*|UniKS[\w-]*)$")
# the requirement of exported fields whose font nobody knows; staff pick one
NO_FONT_KEY = "no__font"
# A font with fewer glyphs than this is treated as a subset even without a prefix / CIDSet.
_SUBSET_GLYPH_FLOOR = 32
# Baseline personalization characters every editable field must be able to render.
BASELINE_CHARS = (
    " " + string.ascii_uppercase + string.ascii_lowercase + string.digits + ".,:;!?'\"-()&@#%/+*=_"
)

# Style tokens recognised at the tail of a BaseFont name (longest first so "BoldItalic" wins over "Bold").
_STYLE_TOKENS = [
    "bolditalic", "boldoblique", "semibold", "extrabold", "demibold",
    "bold", "italic", "oblique", "light", "medium", "regular", "book", "thin", "black",
]


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def clean_font_name(basefont: str) -> str:
    """A BaseFont name without its subset prefix ("ABCDEF+") and CID encoding suffix ("-Identity-H")."""
    return _ENC_SUFFIX.sub("", _SUBSET_RE.sub("", (basefont or "").lstrip("/"))).strip()


def font_identity(basefont: str) -> tuple[str, str]:
    """Strip a subset prefix and a trailing style token from a BaseFont name → (family, style).

    e.g. ``ABCDEF+Helvetica-BoldOblique`` → ``("helvetica", "boldoblique")``; a bare family → style
    ``"regular"``. Both parts are lowercased and punctuation-free for matching.
    """
    name = (basefont or "").lstrip("/")
    name = _SUBSET_RE.sub("", name)
    # Split on an explicit style separator first ("Family-Bold", "Family,Bold").
    m = re.match(r"^(.*?)[-,](.+)$", name)
    family_raw, style_raw = (m.group(1), m.group(2)) if m else (name, "")
    fam = _slug(family_raw)
    sty = _slug(style_raw)
    if not sty:
        # No explicit separator: peel a known style token off the family tail (e.g. "ArialBold").
        for tok in _STYLE_TOKENS:
            if fam.endswith(tok) and fam != tok:
                sty = tok
                fam = fam[: -len(tok)]
                break
    if not fam:
        fam = _slug(name) or "unknown"
    return fam, (sty or "regular")


def identity_key(family: str, style: str) -> str:
    """Stable URL-safe key for a normalized (family, style) identity — the ``FontRequirement.key``."""
    fam, sty = font_identity(f"{family}-{style}") if style else font_identity(family)
    return f"{fam}__{sty}"


@dataclass
class EmbeddedInfo:
    has_truetype: bool
    has_cff: bool
    glyph_count: int
    subset: bool
    ttf_bytes: Optional[bytes]

    @property
    def embedded_full(self) -> bool:
        return self.has_truetype and not self.subset and self.glyph_count > 0


def _ttf_glyph_count(data: bytes) -> int:
    try:
        from fontTools.ttLib import TTFont

        font = TTFont(io.BytesIO(data), fontNumber=0)
        return int(font["maxp"].numGlyphs) if "maxp" in font else 0
    except Exception:  # noqa: BLE001
        return 0


def embedded_font_table(pdf_bytes: bytes) -> dict[str, EmbeddedInfo]:
    """Walk ``/Resources/Font`` (including CID ``/DescendantFonts``) → {BaseFont name: EmbeddedInfo}.

    The key is the clean name (:func:`clean_font_name`), like ``DetectedBlock.font``. When a font is
    embedded several times, a full copy wins over a subset.
    ``subset`` is true when the name is prefixed, a ``/CIDSet`` is present, or the TrueType file carries
    fewer than ``_SUBSET_GLYPH_FLOOR`` glyphs.
    """
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    table: dict[str, EmbeddedInfo] = {}
    try:
        for page in pdf.pages:
            res = page.obj.get(Name.Resources)
            if res is None or Name.Font not in res:
                continue
            for _k, font in dict(res.Font).items():
                desc = font.get(Name.FontDescriptor)
                has_cidset = False
                if desc is None:
                    sub = font.get(Name.DescendantFonts)
                    if sub is not None and len(sub) > 0:
                        desc = sub[0].get(Name.FontDescriptor)
                if desc is None:
                    continue
                name = str(font.get(Name.BaseFont, "font")).lstrip("/")
                key = clean_font_name(name)
                if key in table and table[key].embedded_full:
                    continue
                has_cidset = desc.get(Name.CIDSet) is not None
                ff2 = desc.get(Name.FontFile2)
                ff3 = desc.get(Name.FontFile3)
                ttf_bytes: Optional[bytes] = None
                glyph_count = 0
                if ff2 is not None:
                    try:
                        ttf_bytes = bytes(ff2.read_bytes())
                        glyph_count = _ttf_glyph_count(ttf_bytes)
                    except Exception:  # noqa: BLE001
                        ttf_bytes = None
                subset = bool(_SUBSET_RE.match(name)) or has_cidset or (
                    ff2 is not None and 0 < glyph_count < _SUBSET_GLYPH_FLOOR
                )
                info = EmbeddedInfo(
                    has_truetype=ff2 is not None,
                    has_cff=ff3 is not None,
                    glyph_count=glyph_count,
                    subset=subset,
                    ttf_bytes=ttf_bytes,
                )
                if key not in table or info.embedded_full:
                    table[key] = info
        return table
    finally:
        pdf.close()


FetchBytes = Callable[[FontAsset], bytes]


def _required_chars(texts: list[str]) -> str:
    chars = set(BASELINE_CHARS)
    for t in texts:
        chars.update(t or "")
    return "".join(sorted(chars))


def _ps_slug(name: str) -> str:
    """Normalized PostScript-name key: subset prefix stripped, punctuation and case removed."""
    return _slug(_SUBSET_RE.sub("", (name or "").lstrip("/")))


def _match_library(
    family: str, style: str, ps_name: str, library: list[FontAsset]
) -> Optional[FontAsset]:
    """Find a library font for a requirement.

    Primary signal is the normalized (family, style) identity. But a PDF BaseFont often abbreviates
    the style (``HelveticaLTStd-BoldCond``) while the font's own name table spells it out
    (``Helvetica LT Std`` / ``Bold Condensed``), so those identities disagree even for the same font.
    A PostScript-name match (``HelveticaLTStd-BoldCond`` on both sides, punctuation/case-folded) is
    therefore accepted as an equivalent signal. Valid fonts win over invalid ones.
    """
    # a standard face also goes by its everyday name ("TimesNewRomanPS-BoldMT" is Times New Roman Bold)
    everyday = fontmatch.display_name(clean_font_name(ps_name))
    want = {identity_key(family, style), "__".join(font_identity(everyday))}
    want_ps = _ps_slug(ps_name)
    cands: list[FontAsset] = []
    for f in library:
        if identity_key(f.family, f.style) in want:
            cands.append(f)
        elif want_ps and _ps_slug(getattr(f, "postscript_name", "") or "") == want_ps:
            cands.append(f)
    valid = [f for f in cands if f.valid]
    if valid:
        return valid[0]
    return cands[0] if cands else None


def find_in_library(font_name: str, library: list[FontAsset]) -> Optional[FontAsset]:
    """The library font for a BaseFont/PostScript name, by the same rules as :func:`resolve_requirements`."""
    return _match_library(*font_identity(font_name), font_name, library)


def _unusable(font: FontAsset, chars: str, fetch_font_bytes: FetchBytes) -> list[str]:
    """Why a font can't be used for these characters; empty when it can."""
    try:
        return fonts_mod.validate_stored_font(fetch_font_bytes(font), chars)[1]
    except Exception:  # noqa: BLE001  (storage)
        return ["missing_in_s3"]


def resolve_requirements(
    doc: Document,
    pdf_bytes: bytes,
    library: list[FontAsset],
    fetch_font_bytes: FetchBytes,
) -> list[FontRequirement]:
    """Group editable text blocks by normalized font identity and decide each group's status.

    Order per group: (1) an embedded *full* TrueType that covers ``required_chars`` → satisfied/
    embedded_full; (2) a valid library font of the same identity that covers → satisfied/library;
    else missing, with a reason (``subset_only`` / ``cff_not_extractable`` / ``no_font_file`` /
    ``no_library_match`` / ``library_font_invalid`` / ``library_coverage_gap``). A font staff assigned to
    a group stays assigned for as long as the library has it. Fields without a font form a group of their
    own (``NO_FONT_KEY``) that stays missing until one is assigned.
    """
    table = embedded_font_table(pdf_bytes)
    assigned = {r.key: r for r in doc.font_requirements if r.assigned and r.font_id}
    groups: dict[str, dict] = {}
    for b in doc.blocks:
        if b.kind != "text" or not b.editable or not b.exported:
            continue
        fam, sty = font_identity(b.font) if b.font else ("", "")
        key = f"{fam}__{sty}" if b.font else NO_FONT_KEY
        g = groups.setdefault(key, {"family": fam, "style": sty, "basefonts": [], "block_ids": [],
                                    "texts": []})
        g["block_ids"].append(b.id)
        g["texts"].append(b.text or "")
        if b.font and b.font not in g["basefonts"]:
            g["basefonts"].append(b.font)

    reqs: list[FontRequirement] = []
    for key, g in groups.items():
        chars = _required_chars(g["texts"])
        display = (g["basefonts"][0] if g["basefonts"] else g["family"])
        display = clean_font_name(display)
        if key == NO_FONT_KEY:
            reqs.append(FontRequirement(key=key, display_name="No font chosen", block_ids=g["block_ids"],
                                        required_chars=chars, reasons=["pick the font these fields should use"]))
            continue
        chosen = next((f for f in library if key in assigned and f.id == assigned[key].font_id), None)
        if chosen is not None:
            problems = _unusable(chosen, chars, fetch_font_bytes)
            reqs.append(FontRequirement(
                key=key, display_name=fontmatch.display_name(display), block_ids=g["block_ids"],
                required_chars=chars, status="invalid" if problems else "satisfied",
                source=assigned[key].source, font_id=chosen.id, assigned=True, reasons=problems))
            continue
        reasons: list[str] = []
        status = "missing"
        source = "none"
        font_id: Optional[str] = None

        # (1) embedded full font covering the needed glyphs
        embedded_full_bytes: Optional[bytes] = None
        saw_truetype_subset = False
        saw_cff_only = False
        for bf in g["basefonts"]:
            info = table.get(clean_font_name(bf))
            if info is None:
                continue
            if info.embedded_full and info.ttf_bytes:
                ok, _missing = fonts_mod.font_coverage(info.ttf_bytes, chars)
                if ok:
                    embedded_full_bytes = info.ttf_bytes
                    break
            if info.has_truetype and info.subset:
                saw_truetype_subset = True
            if info.has_cff and not info.has_truetype:
                saw_cff_only = True

        if embedded_full_bytes is not None:
            status, source = "satisfied", "embedded_full"
        else:
            # (2) library auto-match (identity, or PostScript-name equivalence)
            match = _match_library(g["family"], g["style"], display, library)
            if match is not None:
                if not match.valid:
                    reasons.append("library_font_invalid")
                else:
                    try:
                        data = fetch_font_bytes(match)
                        ok, _missing = fonts_mod.font_coverage(data, chars)
                    except Exception:  # noqa: BLE001
                        ok = False
                    if ok:
                        status, source, font_id = "satisfied", "library", match.id
                    else:
                        reasons.append("library_coverage_gap")
            if status != "satisfied":
                if saw_truetype_subset:
                    reasons.append("subset_only")
                elif saw_cff_only:
                    reasons.append("cff_not_extractable")
                elif not any(clean_font_name(bf) in table for bf in g["basefonts"]):
                    reasons.append("no_font_file")
                if match is None:
                    reasons.append("no_library_match")

        reqs.append(FontRequirement(
            key=key, display_name=fontmatch.display_name(display), block_ids=g["block_ids"],
            required_chars=chars, status=status, source=source, font_id=font_id, reasons=reasons,
        ))
    reqs.sort(key=lambda r: r.key)
    return reqs


def build_font_set(
    doc: Document,
    pdf_bytes: bytes,
    library: list[FontAsset],
    fetch_font_bytes: FetchBytes,
) -> dict[str, bytes]:
    """{exact ``/fontname`` string → full font bytes} for every SATISFIED requirement.

    Keyed by ``DetectedBlock.font`` (what ``_block_dict`` writes as ``/fontname``), so OPS resolves a
    full font for every editable block. Supersedes the subset-stripped ``extract_embedded_fonts`` set.
    """
    table = embedded_font_table(pdf_bytes)
    reqs = {r.key: r for r in (doc.font_requirements or [])}
    if not reqs:
        reqs = {r.key: r for r in resolve_requirements(doc, pdf_bytes, library, fetch_font_bytes)}
    block_by_id = {b.id: b for b in doc.blocks}
    out: dict[str, bytes] = {}
    for req in reqs.values():
        if req.status != "satisfied":
            continue
        data: Optional[bytes] = None
        if req.source == "embedded_full":
            for bid in req.block_ids:
                b = block_by_id.get(bid)
                info = table.get(clean_font_name(b.font)) if b and b.font else None
                if info and info.embedded_full and info.ttf_bytes:
                    data = info.ttf_bytes
                    break
        elif req.font_id:
            match = next((f for f in library if f.id == req.font_id), None)
            if match is not None:
                try:
                    data = fetch_font_bytes(match)
                except Exception:  # noqa: BLE001
                    data = None
        if data is None:
            continue
        for bid in req.block_ids:
            b = block_by_id.get(bid)
            if b and b.font:
                out[b.font] = data
    return out
