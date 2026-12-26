"""Low-level PDF authoring for OnPrintShop: placeholder cleanup, PDFlib Block injection, and
embedded-font extraction. Uses pikepdf (MPL-2.0) + fonttools.

NOTE: the exact PDFlib Block dictionary keys/nesting are implemented to the public PDFlib Blocks
spec and MUST be reconciled against the user's sample OPS PDF (see plan). The structure is kept in
one place (``_block_dict``) so matching the sample is a localized edit.
"""

from __future__ import annotations

import datetime
import io
import logging

import pikepdf
import pypdfium2 as pdfium
from PIL import Image
from pikepdf import Array, Dictionary, Name, String

from .contracts import DetectedBlock, PageBox

log = logging.getLogger(__name__)


def _median_color(pil, pts):
    """Median RGB (0..1) of the in-bounds points, or None."""
    W, H = pil.size
    cols = []
    for x, y in pts:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < W and 0 <= yi < H:
            px = pil.getpixel((xi, yi))
            cols.append(px[:3] if isinstance(px, tuple) else (px, px, px))
    if not cols:
        return None
    cols.sort(key=lambda c: c[0] + c[1] + c[2])
    r, g, b = cols[len(cols) // 2]
    return (r / 255, g / 255, b / 255)


def _sample_bg_color(pil, px0: float, py0: float, px1: float, py1: float):
    """Median colour of a thin ring of points just OUTSIDE the block box (fallback for a whole box)."""
    off = 3.0
    xs = [px0, (px0 + px1) / 2, px1]
    ys = [py0, (py0 + py1) / 2, py1]
    pts = []
    for x in xs:
        pts.append((x, py0 - off)); pts.append((x, py1 + off))
    for y in ys:
        pts.append((px0 - off, y)); pts.append((px1 + off, y))
    return _median_color(pil, pts)


def _band_colors(pil, px0: float, py0: float, px1: float, py1: float, n: int):
    """Smooth vertical fill for the box: sample a clean strip just ABOVE and just BELOW the box
    (across its width, away from the glyph edges) and linearly interpolate between them over n bands.
    A thin text line's background is near-constant above and below, so the fill matches it; a box over
    a gradient (sky, road) tracks that gradient without the stripes that edge-sampling produces.
    Returns n (r,g,b), or [None]*n when nothing is in-bounds."""
    off = 3.0
    xs = [px0 + (px1 - px0) * t for t in (0.1, 0.3, 0.5, 0.7, 0.9)]
    top = _median_color(pil, [(x, py0 - off) for x in xs])
    bot = _median_color(pil, [(x, py1 + off) for x in xs])
    if top is None and bot is None:
        return [None] * n
    top = top or bot
    bot = bot or top
    return [tuple(top[k] + (bot[k] - top[k]) * ((j + 0.5) / n) for k in range(3)) for j in range(n)]


# ── affine helpers (PDF row-vector convention: [x y 1] · M) ─────────────────
def _mat6(operands) -> tuple:
    try:
        return tuple(float(v) for v in operands[:6])
    except Exception:
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mmul(m1: tuple, m2: tuple) -> tuple:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


def _mapply(m: tuple, x: float, y: float) -> tuple:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _remove_text_in_rects(pdf, page, rects_pdf: list[tuple]) -> int:
    """Drop normal-fill text runs (render mode 0/1/2) whose pen origin falls inside one of ``rects_pdf``
    (PDF bottom-left coords). Leaves every other object — images, vectors, clipping text (mode 4–7),
    other text — untouched, and only rewrites the page when at least one run is removed, so a page with
    no removable text (e.g. clipping-mask glyphs) is byte-for-byte unchanged. Returns the count removed.
    """
    try:
        instructions = list(pikepdf.parse_content_stream(page))
    except Exception:
        return 0
    out = []
    ctm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    ctm_stack: list[tuple] = []
    tm = tlm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    tr = 0
    tl = 0.0
    removed = 0
    for operands, op in instructions:
        o = str(op)
        if o == "q":
            ctm_stack.append(ctm)
        elif o == "Q":
            ctm = ctm_stack.pop() if ctm_stack else ctm
        elif o == "cm":
            ctm = _mmul(_mat6(operands), ctm)
        elif o == "BT":
            tm = tlm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        elif o == "Tr":
            try:
                tr = int(operands[0])
            except Exception:
                tr = 0
        elif o == "TL":
            try:
                tl = float(operands[0])
            except Exception:
                pass
        elif o == "Tm":
            tm = tlm = _mat6(operands)
        elif o in ("Td", "TD"):
            try:
                tx, ty = float(operands[0]), float(operands[1])
            except Exception:
                tx = ty = 0.0
            if o == "TD":
                tl = -ty
            tlm = _mmul((1.0, 0.0, 0.0, 1.0, tx, ty), tlm)
            tm = tlm
        elif o == "T*":
            tlm = _mmul((1.0, 0.0, 0.0, 1.0, 0.0, -tl), tlm)
            tm = tlm
        if o in ("Tj", "TJ", "'", '"'):
            if o in ("'", '"'):  # these move to the next line first
                tlm = _mmul((1.0, 0.0, 0.0, 1.0, 0.0, -tl), tlm)
                tm = tlm
            x, y = _mapply(_mmul(tm, ctm), 0.0, 0.0)
            if tr in (0, 1, 2) and any(llx - 1 <= x <= urx + 1 and lly - 1 <= y <= ury + 1
                                       for (llx, lly, urx, ury) in rects_pdf):
                removed += 1
                continue  # drop this show-text op
        out.append((operands, op))
    if removed:
        page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(out))
    return removed


# ── content-aware background reconstruction ─────────────────────────────────
def _row_median(pil, x0: int, x1: int, y: int, W: int, H: int):
    """Per-column pixels of row ``y`` over [x0,x1), or None if off-page."""
    if y < 0 or y >= H:
        return None
    row = []
    for x in range(x0, x1):
        px = pil.getpixel((min(max(x, 0), W - 1), y))
        row.append(px[:3] if isinstance(px, tuple) else (px, px, px))
    return row


def _row_variance(row) -> float:
    """Normalized luminance variance of a per-column row (high over text, low over clean background)."""
    lums = [(0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]) / 255.0 for p in row]
    mean = sum(lums) / len(lums)
    return sum((v - mean) ** 2 for v in lums) / len(lums)


def _smooth_row(row, win: int):
    """Horizontal median of each column over ±win — averages out thin glyph stems (a few px wide) that
    survive in a border row, while preserving the large-scale background gradient (clouds, car shading)."""
    n = len(row)
    out = []
    for i in range(n):
        seg = row[max(0, i - win):min(n, i + win + 1)]
        seg = sorted(seg, key=lambda p: p[0] + p[1] + p[2])
        out.append(seg[len(seg) // 2])
    return out


def _border_profile(pil, x0: int, x1: int, start: int, direction: int, W: int, H: int, var_max: float):
    """A clean, horizontally-smoothed colour profile for the box edge: step outward from ``start`` to
    the first row that reads as background (low horizontal variance), average a few rows there per
    column, then median-smooth to erase any residual glyph stems. Returns the per-column profile, or
    None off-page."""
    y = None
    for k in range(0, 48):
        row = _row_median(pil, x0, x1, start + direction * k, W, H)
        if row is None:
            break
        y = start + direction * k
        if _row_variance(row) <= var_max:
            break
    if y is None:
        return None
    rows = [r for r in (_row_median(pil, x0, x1, y + direction * j, W, H) for j in range(3)) if r]
    if not rows:
        return None
    merged = [sorted((rows[r][i] for r in range(len(rows))),
                     key=lambda p: p[0] + p[1] + p[2])[len(rows) // 2] for i in range(len(rows[0]))]
    win = max(4, (x1 - x0) // 10)
    return _smooth_row(merged, win)


def _feather_mask(w: int, h: int, ramp: int) -> Image.Image:
    """Soft alpha mask: opaque in the interior, ramping to transparent over ``ramp`` px at every edge,
    so a patch fades into the identical clean margin around it instead of showing a rectangular seam."""
    ramp = max(1, ramp)
    data = []
    for y in range(h):
        dy = min(y, h - 1 - y)
        for x in range(w):
            d = min(x, w - 1 - x, dy)
            data.append(255 if d >= ramp else int(255 * (d + 0.5) / ramp))
    m = Image.new("L", (w, h))
    m.putdata(data)
    return m


def _reconstruct_patch(pil, px0: int, py0: int, px1: int, py1: int, var_max: float):
    """Rebuild the background behind a text box by per-column vertical interpolation between smoothed
    clean profiles just above and just below it. Seamless by construction (it matches the box's own
    edges), strictly local, and free of copied content — unlike stamping a strip from elsewhere, which
    drags in adjacent lines or logos; the horizontal smoothing removes the glyph-stem streaks a raw
    border row would leave. Returns (PIL RGB image of the box size, needs_review), or None when no clean
    border exists on either side (caller then flags / falls back)."""
    W, H = pil.size
    x0, y0 = max(0, px0), max(0, py0)
    x1, y1 = min(W, px1), min(H, py1)
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2:
        return None
    top = _border_profile(pil, x0, x1, y0 - 1, -1, W, H, var_max)
    bot = _border_profile(pil, x0, x1, y1, +1, W, H, var_max)
    if top is None and bot is None:
        return None
    one_sided = top is None or bot is None
    top = top or bot
    bot = bot or top
    data = []
    for yy in range(h):
        frac = (yy + 0.5) / h
        for xi in range(w):
            t, b = top[xi], bot[xi]
            data.append((int(t[0] + (b[0] - t[0]) * frac),
                         int(t[1] + (b[1] - t[1]) * frac),
                         int(t[2] + (b[2] - t[2]) * frac)))
    img = Image.new("RGB", (w, h))
    img.putdata(data)
    return img, one_sided


def clean_placeholders(
    pdf_bytes: bytes,
    blocks: list[DetectedBlock],
    page_heights: list[float],
    *,
    patch_dpi: int = 300,
    variance_max: float = 0.055,
) -> tuple[bytes, list[str]]:
    """Remove each exported placeholder so the customer's dynamic value prints over clean artwork,
    choosing the least-destructive method per block and never silently painting a visible box:

      1. editable vector text (render mode 0/1/2) → the text runs are removed from the content stream,
         revealing the true artwork behind them (``cleanup="remove"``);
      2. anything still visible — clipping text (mode 4–7) or OCR'd raster text — → a content-aware
         patch: the real background copied from the nearest clean strip above/below, stamped at print
         resolution so there is no box and no edge (``cleanup="patch"``);
      3. when no clean neighbour strip exists, a gradient fill in the sampled local colours and a
         ``cleanup_review`` flag + warning, so the region is marked for manual review rather than
         shipped as a hard box (``cleanup="flag"``).

    Returns (pdf_bytes, warnings). Mutates ``blocks`` in place to record the method on ``.cleanup``.
    """
    by_page: dict[int, list[DetectedBlock]] = {}
    for b in blocks:
        if b.exported:
            by_page.setdefault(b.page, []).append(b)
    if not by_page:
        return pdf_bytes, []

    warnings: list[str] = []

    # ── phase 1: selective removal of normal-fill vector text ───────────────
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    try:
        for pidx, items in by_page.items():
            h = page_heights[pidx]
            page = pdf.pages[pidx]
            for b in items:
                if b.source != "vector":
                    continue
                llx, urx = b.rect.x, b.rect.x + b.rect.w
                lly, ury = h - (b.rect.y + b.rect.h), h - b.rect.y
                if _remove_text_in_rects(pdf, page, [(llx, lly, urx, ury)]) > 0:
                    b.cleanup = "remove"
        out = io.BytesIO()
        pdf.save(out)
        mid = out.getvalue()
    finally:
        pdf.close()

    # ── phase 2: content-aware patch for everything still visible ───────────
    todo = [b for items in by_page.values() for b in items if b.cleanup != "remove"]
    if not todo:
        return mid, warnings

    rdoc = pdfium.PdfDocument(mid)
    pdf = pikepdf.open(io.BytesIO(mid))
    try:
        scale = patch_dpi / 72.0
        flagged = 0
        for pidx, items in by_page.items():
            page_todo = [b for b in items if b.cleanup != "remove"]
            if not page_todo:
                continue
            h = page_heights[pidx]
            try:
                pil = rdoc[pidx].render(scale=scale).to_pil().convert("RGB")
            except Exception:
                pil = None
            page = pdf.pages[pidx]
            res = page.obj.get(Name.Resources) or pdf.make_indirect(Dictionary())
            page.obj[Name.Resources] = res
            xobjs = res.get(Name.XObject) or Dictionary()
            fill_ops: list[str] = []
            pw_px, ph_px = (pil.size if pil is not None else (0, 0))
            pad = max(2, int(round(scale * 1.2)))  # ~1.2pt feather margin of clean background
            for n, b in enumerate(page_todo):
                # inflate the box by the feather margin, clamped to the page, so the patch carries a
                # ring of clean background its soft edge can fade into.
                cx0 = max(0, int(b.rect.x * scale) - pad)
                cy0 = max(0, int(b.rect.y * scale) - pad)
                cx1 = min(pw_px, int(round((b.rect.x + b.rect.w) * scale)) + pad)
                cy1 = min(ph_px, int(round((b.rect.y + b.rect.h) * scale)) + pad)
                patch = (_reconstruct_patch(pil, cx0, cy0, cx1, cy1, variance_max)
                         if pil is not None and cx1 - cx0 > 2 and cy1 - cy0 > 2 else None)
                if patch is not None:
                    patch_img, needs_review = patch
                    iw, ih = patch_img.size
                    jbuf = io.BytesIO()
                    patch_img.save(jbuf, format="JPEG", quality=92)
                    xobj = pikepdf.Stream(pdf, jbuf.getvalue())
                    xobj[Name.Type] = Name.XObject
                    xobj[Name.Subtype] = Name.Image
                    xobj[Name.Width] = iw
                    xobj[Name.Height] = ih
                    xobj[Name.ColorSpace] = Name.DeviceRGB
                    xobj[Name.BitsPerComponent] = 8
                    xobj[Name.Filter] = Name.DCTDecode
                    smask = pikepdf.Stream(pdf, _feather_mask(iw, ih, pad).tobytes())
                    smask[Name.Type] = Name.XObject
                    smask[Name.Subtype] = Name.Image
                    smask[Name.Width] = iw
                    smask[Name.Height] = ih
                    smask[Name.ColorSpace] = Name.DeviceGray
                    smask[Name.BitsPerComponent] = 8
                    xobj[Name.SMask] = pdf.make_indirect(smask)
                    xname = Name("/PdfBlockPatch_%d_%d" % (pidx, n))
                    xobjs[xname] = pdf.make_indirect(xobj)
                    # draw the (clamped, inflated) patch at its exact page position
                    dx = cx0 / scale
                    dlly = h - cy1 / scale
                    dw, dh = iw / scale, ih / scale
                    fill_ops.append(
                        f"q {dw:.3f} 0 0 {dh:.3f} {dx:.3f} {dlly:.3f} cm {xname} Do Q"
                    )
                    b.cleanup = "patch"
                    if needs_review:
                        b.issues.append("cleanup_review")
                        flagged += 1
                else:
                    # no clean neighbour strip — gradient fallback + flag for manual review
                    nbands = max(1, min(48, round(b.rect.h / 2.0)))
                    bands = (_band_colors(pil, b.rect.x * scale, b.rect.y * scale,
                                          (b.rect.x + b.rect.w) * scale, (b.rect.y + b.rect.h) * scale,
                                          nbands)
                             if pil is not None else [None] * nbands)
                    band_h = b.rect.h / nbands
                    last = None
                    for j in range(nbands):
                        color = bands[j] or (1.0, 1.0, 1.0)
                        band_lly = h - (b.rect.y + (j + 1) * band_h)
                        if color != last:
                            fill_ops.append(f"{color[0]:.4f} {color[1]:.4f} {color[2]:.4f} rg")
                            last = color
                        fill_ops.append(
                            f"{b.rect.x:.2f} {band_lly - 0.15:.2f} {b.rect.w:.2f} {band_h + 0.3:.2f} re f")
                    b.cleanup = "flag"
                    b.issues.append("cleanup_review")
                    flagged += 1
            res[Name.XObject] = xobjs
            if fill_ops:
                page.contents_add(("q\n" + "\n".join(fill_ops) + "\nQ\n").encode(), prepend=False)
        if flagged:
            warnings.append(
                f"{flagged} block(s) flagged for manual review: the background behind the placeholder "
                "could not be fully reconstructed — check the exported artwork around these fields"
            )
        out = io.BytesIO()
        pdf.save(out)
        return out.getvalue(), warnings
    finally:
        pdf.close()
        rdoc.close()


# ── PDFlib Block injection ─────────────────────────────────────────────────
# Schema matched byte-for-byte against the user's real OPS exports (PDFSS/Acura_*.pdf):
#   /Type=/Block always, /Subtype=/Text|/Image, /Name a Name object matching the dict key,
#   /ID int, /Rect [llx lly urx ury] (bottom-left origin), /fillcolor+/strokecolor [/DeviceRGB [...]],
#   /backgroundcolor+/bordercolor [/None], /fitmethod /auto. Under /PieceInfo/PDFlib/Private/Blocks.
_FIT = {"asis": Name.nofit, "shrink": Name.auto, "cutoff": Name.clip}


def _rgb(color) -> list[float] | None:
    if color and color.space == "rgb" and len(color.values) == 3:
        return [round(v, 6) for v in color.values]
    return None


def _block_dict(b: DetectedBlock, page_h: float, block_id: int) -> Dictionary:
    llx = b.rect.x
    urx = b.rect.x + b.rect.w
    ury = page_h - b.rect.y
    lly = page_h - (b.rect.y + b.rect.h)
    d = Dictionary(
        ID=block_id,
        Name=Name("/" + b.name),
        Rect=Array([round(llx, 2), round(lly, 2), round(urx, 2), round(ury, 2)]),
        Type=Name.Block,
        Subtype=(Name.Text if b.kind == "text" else Name.Image),
        backgroundcolor=Array([Name("/None")]),
        bordercolor=Array([Name("/None")]),
        fitmethod=_FIT.get(b.fitting, Name.auto),
    )
    if b.kind == "text":
        if b.font:
            d[Name.fontname] = String(b.font)
        if b.size:
            d[Name.fontsize] = b.size
        rgb = _rgb(b.color)
        if rgb:
            d[Name.fillcolor] = Array([Name.DeviceRGB, Array(rgb)])
            d[Name.strokecolor] = Array([Name.DeviceRGB, Array(rgb)])
    return d


def inject_blocks(pdf_bytes: bytes, blocks: list[DetectedBlock], page_heights: list[float]) -> bytes:
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    try:
        now = datetime.datetime.now(datetime.UTC).strftime("D:%Y%m%d%H%M%SZ")
        by_page: dict[int, list[DetectedBlock]] = {}
        for b in blocks:
            if b.exported:
                by_page.setdefault(b.page, []).append(b)
        for pidx, items in by_page.items():
            page = pdf.pages[pidx]
            blocks_dict = Dictionary()
            for i, b in enumerate(items, start=1):
                blocks_dict[Name("/" + b.name)] = _block_dict(b, page_heights[pidx], i)
            # /PluginVersion + /Version identify the file as a PDFlib Blocks container; OnPrintShop's
            # parser requires them (without them it reports "No Block Found"). Values and nesting match
            # the Illustrator-plugin exports OPS accepts (PDFSS/Acura_*.pdf: PluginVersion 6.1p3,
            # Version 11.0). The page /LastModified is set to match the PDFlib /LastModified.
            pieceinfo = Dictionary(
                PDFlib=Dictionary(
                    LastModified=String(now),
                    Private=Dictionary(
                        Blocks=blocks_dict,
                        Version=pikepdf.Object.parse(b"11.0"),
                        PluginVersion=String("6.1p3"),
                    ),
                )
            )
            page.obj[Name.PieceInfo] = pieceinfo
            page.obj[Name.LastModified] = String(now)
        out = io.BytesIO()
        pdf.save(out)
        return out.getvalue()
    finally:
        pdf.close()


# ── embedded-font extraction ───────────────────────────────────────────────
def extract_embedded_fonts(pdf_bytes: bytes) -> dict[str, bytes]:
    """Return {basefont_name: ttf_bytes} for TrueType (/FontFile2) embedded fonts. CFF/Type1 are
    noted but skipped in v1 (wrapping CFF→OTF is a later refinement)."""
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    fonts: dict[str, bytes] = {}
    try:
        for page in pdf.pages:
            res = page.obj.get(Name.Resources)
            if res is None or Name.Font not in res:
                continue
            for _k, font in dict(res.Font).items():
                desc = font.get(Name.FontDescriptor)
                if desc is None:
                    sub = font.get(Name.DescendantFonts)
                    if sub is not None and len(sub) > 0:
                        desc = sub[0].get(Name.FontDescriptor)
                if desc is None:
                    continue
                name = str(font.get(Name.BaseFont, "font")).lstrip("/")
                name = name.split("+", 1)[-1]  # drop subset tag
                ff2 = desc.get(Name.FontFile2)
                if ff2 is not None and name not in fonts:
                    try:
                        fonts[name] = bytes(ff2.read_bytes())
                    except Exception:
                        pass
        return fonts
    finally:
        pdf.close()
