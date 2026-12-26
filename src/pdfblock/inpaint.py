"""Glyph-level inpainting of baked raster text, in the covering image's own colour space.

After structural removal (``blocks._apply_removal``) clip/vector text is gone, but some placeholders are
*also* baked into the background raster (hybrid) or are purely rasterized (OCR-found). This module
repairs only those glyph pixels, never a bounding rectangle and never the whole page (external review,
Improvement 3/5):

1. **Precise glyph mask from the original PDF text** (mask-source tier 1): the page's own text — of any
   render mode, including the clip glyphs that coincide with the baked copy — is rendered in isolation
   (white glyphs on black, all paint/clip suppressed) with pypdfium2, giving exact letter shapes at the
   image's resolution. Where no vector glyphs exist (pure raster_text) we fall back to colour-distance
   segmentation of the baked ink against its local background (tier 3). Never the OCR rectangle itself.
2. The mask is mapped into the covering image's pixels through the inverse placement matrix, then grown
   only into the connected low-contrast anti-aliasing / drop-shadow ring around each stroke — bounded,
   so it never balloons into the background gradient (D-1) — and clipped out of any protected region.
3. One decode / encode **per covering image**, but each block's hole is reconstructed and gated
   independently. The fill is chosen by local background type (D-2): a harmonic (Laplace) solve for
   smooth / gradient backgrounds (sky) so a gradient passes straight through with no isotropic blob, and
   an edge-aware Navier–Stokes fill for textured / strong-edge backgrounds (road markings, car edges).
   One consistent algorithm runs across all CMYK channels, so no colour is invented.
4. A quality gate (D-3) accepts a region only if no residual ink survives, no straight patch seam was
   introduced, and surrounding structure continues through the hole (a blurred edge or flattened
   gradient is rejected even when the result has low variance). Rejected regions keep their original
   pixels and are routed to manual review instead of shipping a smudge.
5. The edited image is written back losslessly via :mod:`imageio`; a shared image object is cloned so
   only this placement changes (Improvement 8).

Returns, per block, whether it was repaired and a confidence, so the orchestrator can flag low-quality
regions for manual review instead of shipping them.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pypdfium2 as pdfium

from . import analysis, imageio
from .analysis import ImagePaint, Structure, mapply, minv

log = logging.getLogger(__name__)

try:
    import cv2
    _HAVE_CV2 = True
except Exception:  # pragma: no cover
    _HAVE_CV2 = False


# ── page text mask (tier-1 source) ──────────────────────────────────────────
_KEEP_OPS = {
    "q", "Q", "cm", "BT", "ET", "Tf", "Tm", "Td", "TD", "T*", "TL", "Tc", "Tw", "Tz", "Ts",
}
_SHOW_OPS = {"Tj", "TJ", "'", '"'}
_SUPPRESS_OPS = {
    "Do", "f", "F", "f*", "B", "B*", "b", "b*", "S", "s", "sh", "W", "W*", "n",
    "rg", "RG", "g", "G", "k", "K", "cs", "CS", "sc", "scn", "SC", "SCN",
}


def render_text_mask(pdf_bytes: bytes, page_index: int, page_w: float, page_h: float, dpi: float):
    """Render only the page's text (every render mode) as white glyphs on black, with all images,
    fills, strokes, shading and clipping suppressed, so the result is the exact footprint of the live
    glyphs. Returns a float32 array in [0,1] at ``dpi`` (page raster, row 0 = top), or None."""
    import pikepdf

    try:
        src = pikepdf.open(io.BytesIO(pdf_bytes))
        page = src.pages[page_index]
        instr = list(pikepdf.parse_content_stream(page))
    except Exception:
        log.debug("text-mask parse failed", exc_info=True)
        return None
    try:
        out = []
        out.append(([0, 0, float(page_w), float(page_h)], pikepdf.Operator("re")))
        out.append(([], pikepdf.Operator("f")))  # black page (default fill 0)
        white = pikepdf.Operator("rg")
        tr0 = pikepdf.Operator("Tr")
        for operands, op in instr:
            o = str(op)
            if o in _SHOW_OPS:
                out.append(([1, 1, 1], white))
                out.append(([0], tr0))
                out.append((operands, op))
            elif o in _KEEP_OPS:
                out.append((operands, op))
            elif o in _SUPPRESS_OPS:
                continue
            else:
                continue
        page.Contents = src.make_stream(pikepdf.unparse_content_stream(out))
        if "/Annots" in page.obj:
            del page.obj["/Annots"]
        buf = io.BytesIO()
        src.save(buf)
    except Exception:
        log.debug("text-mask build failed", exc_info=True)
        return None
    finally:
        src.close()
    try:
        doc = pdfium.PdfDocument(buf.getvalue())
        pil = doc[page_index].render(scale=dpi / 72.0).to_pil().convert("L")
        doc.close()
        return np.asarray(pil, dtype=np.float32) / 255.0
    except Exception:
        log.debug("text-mask render failed", exc_info=True)
        return None


# ── mask mapping + segmentation ─────────────────────────────────────────────
@dataclass
class BlockRepair:
    block_id: str
    repaired: bool
    confidence: float
    reason: str = ""
    mask_px: int = 0


def _image_px_bbox(ip: ImagePaint, rect_dev: tuple) -> tuple:
    """Device rect → integer pixel bbox in the image (row 0 = top), clamped, slightly padded."""
    inv = minv(ip.ctm)
    corners = [(rect_dev[0], rect_dev[1]), (rect_dev[2], rect_dev[1]),
               (rect_dev[0], rect_dev[3]), (rect_dev[2], rect_dev[3])]
    us = []
    vs = []
    for dx, dy in corners:
        u, v = mapply(inv, dx, dy)
        us.append(u); vs.append(v)
    x0 = int(np.floor(min(us) * ip.width)); x1 = int(np.ceil(max(us) * ip.width))
    # v is bottom-up in unit square; image row 0 is the top (v=1)
    y0 = int(np.floor((1.0 - max(vs)) * ip.height)); y1 = int(np.ceil((1.0 - min(vs)) * ip.height))
    x0 = max(0, x0 - 2); y0 = max(0, y0 - 2)
    x1 = min(ip.width, x1 + 2); y1 = min(ip.height, y1 + 2)
    return x0, y0, x1, y1


def _mask_from_text(ip: ImagePaint, text_mask, page_h: float, dpi: float, bbox: tuple) -> np.ndarray:
    """Project the page text raster into image pixels over ``bbox``: for each image pixel, map its centre
    to device→page-raster and sample the text mask. Small region, so the per-pixel loop is cheap."""
    x0, y0, x1, y1 = bbox
    mask = np.zeros((ip.height, ip.width), dtype=np.uint8)
    if text_mask is None:
        return mask
    mh, mw = text_mask.shape
    sx = dpi / 72.0
    ctm = ip.ctm
    ys, xs = np.mgrid[y0:y1, x0:x1]
    u = (xs + 0.5) / ip.width
    v = 1.0 - (ys + 0.5) / ip.height
    a, b, c, d, e, f = ctm
    devx = a * u + c * v + e
    devy = b * u + d * v + f
    # page raster: column = devx*sx, row = (page_h - devy)*sx
    cc = np.clip((devx * sx).astype(np.int32), 0, mw - 1)
    rr = np.clip(((page_h - devy) * sx).astype(np.int32), 0, mh - 1)
    sampled = text_mask[rr, cc]
    region = (sampled > 0.5).astype(np.uint8) * 255
    mask[y0:y1, x0:x1] = region
    return mask


def _lum_plane(arr: np.ndarray) -> np.ndarray:
    """Perceived luminance (0=black..255=white) for Gray/RGB/CMYK, via a proper CMYK→RGB conversion so
    a saturated background (e.g. a blue sky, high in cyan) is NOT confused with dark ink."""
    a = arr.astype(np.float32)
    if a.ndim == 2:
        return a
    if a.shape[2] == 1:
        return a[..., 0]
    if a.shape[2] == 4:
        c, m, y_, k = a[..., 0] / 255.0, a[..., 1] / 255.0, a[..., 2] / 255.0, a[..., 3] / 255.0
        r = (1 - c) * (1 - k); g = (1 - m) * (1 - k); b = (1 - y_) * (1 - k)
        return (0.299 * r + 0.587 * g + 0.114 * b) * 255.0
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _ink_distance(region: np.ndarray) -> np.ndarray:
    """Per-pixel ink strength inside a region: the max over channels of |channel − channel median|.

    This is polarity-independent and, unlike a CMYK→luminance collapse, never loses a channel. White
    paper stored as Adobe-inverted CMYK has C=M=Y saturated and only K carrying the text; a luminance
    model zeroes out there, but the per-channel deviation still sees the K contrast."""
    r = region.astype(np.float32)
    if r.ndim == 2:
        return np.abs(r - float(np.median(r)))
    dist = np.zeros(r.shape[:2], dtype=np.float32)
    for c in range(r.shape[2]):
        med = float(np.median(r[..., c]))
        dist = np.maximum(dist, np.abs(r[..., c] - med))
    return dist


def _mask_from_segmentation(arr: np.ndarray, bbox: tuple) -> np.ndarray:
    """Tier-3: segment baked ink inside ``bbox`` by per-channel distance from the local background.
    Used only when no vector glyphs exist (pure raster_text). Still a glyph-shaped mask, never the box."""
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = bbox
    mask = np.zeros((H, W), dtype=np.uint8)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return mask
    dist = np.clip(_ink_distance(arr[y0:y1, x0:x1]), 0, 255).astype(np.uint8)
    if float(dist.max()) < 20.0:
        return mask  # no ink contrast here — nothing to segment
    if _HAVE_CV2:
        # Otsu adaptively splits the background (low distance) from baked ink (high distance), capturing
        # whole strokes incl. anti-aliasing — not just the brightest cores. Close small gaps in glyphs.
        thr, seg = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if thr < 14.0:  # degenerate split on near-uniform region
            seg = (dist >= 20).astype(np.uint8) * 255
        if float((seg > 0).mean()) > 0.45:
            # text should be the minority; a larger share means the region is textured artwork, not
            # text-on-uniform-bg — raise the bar to the stronger half so gradients aren't flagged
            seg = (dist >= max(thr, 0.6 * float(dist.max()))).astype(np.uint8) * 255
            if float((seg > 0).mean()) > 0.45:
                return mask
        seg = cv2.morphologyEx(seg, cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    else:
        seg = (dist >= max(26, int(0.45 * dist.max()))).astype(np.uint8) * 255
    mask[y0:y1, x0:x1] = seg
    return mask


def _has_residual(arr: np.ndarray, mask: np.ndarray, min_contrast: float = 16.0) -> bool:
    """True when the covering image actually has ink under ``mask`` (a baked copy survived removal), by
    contrast between the masked pixels and a surrounding ring. False ⇒ pure clip text, already clean."""
    if not _HAVE_CV2:
        return True
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return False
    # compare mean colour under the mask to the surrounding ring, per channel (polarity-independent):
    # a baked copy makes the masked pixels differ from the ring in at least one channel.
    a = arr.astype(np.float32)
    if a.ndim == 2:
        a = a[..., None]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ring = (cv2.dilate(mask, k) > 0) & (mask == 0)
    if ring.sum() == 0:
        return True
    msel = mask > 0
    diff = 0.0
    for c in range(a.shape[2]):
        diff = max(diff, abs(float(a[..., c][msel].mean()) - float(a[..., c][ring].mean())))
    return diff >= min_contrast


def _ellipse(px: int):
    px = max(0, int(px))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0 or not _HAVE_CV2:
        return mask
    return cv2.dilate(mask, _ellipse(px))


# ── halo/shadow-aware mask growth (improvement D-1) ─────────────────────────
# Rather than one large fixed dilation (which balloons a thin stroke's mask into the surrounding
# gradient), grow the glyph mask only into the *connected* low-contrast ring of anti-aliasing /
# drop-shadow pixels around each stroke, bounded to a few pixels so it never crosses into real artwork.
_HALO_SAFETY_DILATE = 1    # px of unconditional dilation for sub-pixel anti-aliasing before ring growth
_HALO_MAX_GROW = 6         # max px the connected halo ring may extend beyond the glyph mask (hard bound)
_HALO_REL_THRESH = 0.22    # a neighbour joins the halo when its ink-distance ≥ this fraction of the stroke's


def _crop_bounds(mask: np.ndarray, pad: int) -> tuple:
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return 0, 0, 0, 0
    H, W = mask.shape[:2]
    y0 = max(0, int(ys.min()) - pad); y1 = min(H, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad); x1 = min(W, int(xs.max()) + 1 + pad)
    return y0, y1, x0, x1


def _grow_halo(arr: np.ndarray, mask: np.ndarray, max_grow: int = _HALO_MAX_GROW) -> np.ndarray:
    """Grow ``mask`` into the connected anti-aliasing / drop-shadow ring around each stroke.

    A geodesic (reconstruction) dilation bounded to ``max_grow`` steps: a background pixel is swallowed
    only if it is (a) within ``max_grow`` px of the stroke AND (b) still carries ink contrast ≥
    ``_HALO_REL_THRESH`` of the stroke's own contrast, measured against the *outer* background median. So
    the mask hugs the halo but stops at the gradient — it cannot balloon the way a flat dilation does."""
    if not _HAVE_CV2 or max_grow <= 0:
        return mask
    y0, y1, x0, x1 = _crop_bounds(mask, max_grow + _RING_PX + 2)
    if y1 - y0 < 2 or x1 - x0 < 2:
        return mask
    sub = arr[y0:y1, x0:x1].astype(np.float32)
    if sub.ndim == 2:
        sub = sub[..., None]
    msub = mask[y0:y1, x0:x1]
    outer = cv2.dilate(msub, _ellipse(max_grow + _RING_PX))
    bg_band = (outer > 0) & (msub == 0)
    if int(bg_band.sum()) < 8 or not (msub > 0).any():
        return mask
    dist = np.zeros(sub.shape[:2], np.float32)
    for c in range(sub.shape[2]):
        med = float(np.median(sub[..., c][bg_band]))
        dist = np.maximum(dist, np.abs(sub[..., c] - med))
    stroke_mean = float(dist[msub > 0].mean())
    if stroke_mean < 1.0:
        return mask
    halo_cand = (dist >= _HALO_REL_THRESH * stroke_mean).astype(np.uint8)
    grown = (msub > 0).astype(np.uint8)
    k = _ellipse(1)
    for _ in range(max_grow):
        nxt = grown | (cv2.dilate(grown, k) & halo_cand)
        if np.array_equal(nxt, grown):
            break
        grown = nxt
    out = mask.copy()
    out[y0:y1, x0:x1] = np.maximum(msub, (grown > 0).astype(np.uint8) * 255)
    return out


# ── background typing + reconstruction (improvement D-2) ────────────────────
_RING_PX = 4                 # width (px) of the real-pixel border ring sampled to seed/type a hole
_STRONG_EDGE_GRAD = 36.0     # luma step (0..255 per px) that counts as a strong edge in the border ring
_TEXTURED_EDGE_FRAC = 0.06   # border-ring strong-edge fraction above which a hole is treated as textured
_TEXTURED_MAX_GRAD = 60.0    # a single sharp edge this strong in the ring also forces textured handling
_LAPLACE_ITERS = 500         # max Jacobi iterations of the harmonic (Laplace) fill
_LAPLACE_TOL = 0.05          # stop the solver when the largest hole change (0..255) drops below this
_NS_RADIUS = 3               # cv2 Navier–Stokes inpaint radius for edge-aware (textured) fills


def _grad_mag(lum: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude normalised to approximate luma units per pixel (÷4 = sum of one axis'
    positive kernel weights), so a hard black/white edge reads ≈255 and a gentle sky gradient reads a
    few units — letting one threshold separate 'strong edge' from 'smooth gradient'."""
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3) / 4.0
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3) / 4.0
    return cv2.magnitude(gx, gy)


def _background_kind(crop: np.ndarray, mask_crop: np.ndarray) -> tuple:
    """Decide 'textured' (strong edges cross the border ring — road marking, car boundary) vs 'smooth'
    (flat or a clean gradient — sky) from the ring of real pixels just outside the mask."""
    lum = _lum_plane(crop)
    mag = _grad_mag(lum)
    ring = (cv2.dilate(mask_crop, _ellipse(_RING_PX)) > 0) & (mask_crop == 0)
    if int(ring.sum()) < 8:
        return "smooth", 0.0
    rmag = mag[ring]
    edge_frac = float((rmag >= _STRONG_EDGE_GRAD).mean())
    # textured if strong edges are common in the ring OR a single sharp edge (road marking, car boundary)
    # borders the hole — a gentle sky gradient trips neither, so it still gets the harmonic fill.
    textured = edge_frac >= _TEXTURED_EDGE_FRAC or float(np.percentile(rmag, 98)) >= _TEXTURED_MAX_GRAD
    return ("textured" if textured else "smooth"), edge_frac


def _harmonic_fill(crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    """Harmonic (Laplace) inpainting of the hole: solve ∇²=0 inside the mask with the surrounding real
    pixels as a fixed Dirichlet boundary. A linear gradient is harmonic, so a sky gradient is reproduced
    straight through the hole with NO isotropic blob (the defect isotropic TELEA leaves). The identical
    iterative solve runs on every CMYK channel, so no channel is filled differently and no colour is
    invented."""
    hole = mask_crop > 0
    a = crop.astype(np.float32)
    single = a.ndim == 2
    if single:
        a = a[..., None]
    res = a.copy()
    k = np.array([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]], np.float32)
    ring = (cv2.dilate(mask_crop, _ellipse(2)) > 0) & (~hole)
    for c in range(a.shape[2]):
        ch = res[..., c]
        ch[hole] = float(ch[ring].mean()) if ring.any() else float(ch.mean())
        for _ in range(_LAPLACE_ITERS):
            blur = cv2.filter2D(ch, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)
            delta = np.abs(blur[hole] - ch[hole])
            ch[hole] = blur[hole]
            if delta.size == 0 or float(delta.max()) < _LAPLACE_TOL:
                break
        res[..., c] = ch
    out = np.clip(res, 0, 255).astype(np.uint8)
    return out[..., 0] if single else out


def _edge_aware_fill(crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    """Edge-aware fill for textured / strong-edge backgrounds: cv2 Navier–Stokes, which continues
    isophotes (edges) into the hole instead of averaging across them, so a white road line or a car
    boundary is propagated rather than smeared flat. The SAME method runs on every channel. The quality
    gate still rejects the result if an edge was in fact bridged or flattened."""
    single = crop.ndim == 2
    ch = 1 if single else crop.shape[2]
    res = crop.copy()
    m = np.ascontiguousarray(mask_crop)
    for c in range(ch):
        plane = np.ascontiguousarray(crop if single else crop[..., c])
        filled = cv2.inpaint(plane, m, _NS_RADIUS, cv2.INPAINT_NS)
        if single:
            res = filled
        else:
            res[..., c] = filled
    return res


# ── quality gate: accept, else route to review (improvement D-3) ────────────
_GATE_RESIDUAL_CONTRAST = 14.0   # ink still under the mask after the fill (ring contrast) ⇒ reject
_GATE_SEAM_GRAD = 18.0           # mean boundary gradient added by the fill that signals a patch seam
_GATE_SEAM_STRONG = 30.0         # per-px added gradient counted as seam ink for the straight-line test
_GATE_SURROUND_STRUCT = 12.0     # ring edge-energy above which structure is "present" and must continue
_GATE_FLATTEN_RATIO = 0.45       # hole mean edge-energy below this fraction of the ring's ⇒ flattened
_GATE_EDGE_CONTINUITY = 0.45     # a sharp edge bordering the hole must keep ≥ this share of its strength
                                 # inside the fill, else it was bridged/blurred (road marking, car edge)


def _has_straight_seam(gmag_after: np.ndarray, gmag_before: np.ndarray, boundary: np.ndarray) -> bool:
    """True if the fill added a long, straight, high-contrast contour along the mask border — the
    signature of a rectangle/patch edge (a real glyph silhouette is curved, not a straight run)."""
    d = np.clip(gmag_after - gmag_before, 0, None)
    band = cv2.dilate(boundary.astype(np.uint8), _ellipse(2)) > 0
    strong = ((d > _GATE_SEAM_STRONG) & band).astype(np.uint8) * 255
    if int((strong > 0).sum()) < 10:
        return False
    minlen = max(12, int(0.5 * max(strong.shape)))
    lines = cv2.HoughLinesP(strong, 1, np.pi / 180.0, threshold=minlen,
                            minLineLength=minlen, maxLineGap=2)
    return lines is not None and len(lines) > 0


def _repair_acceptable(before: np.ndarray, after: np.ndarray, mask_crop: np.ndarray) -> tuple:
    """Accept the repaired crop only if ALL gate conditions hold; else (False, reason) → route to review.

    1. no residual placeholder ink survives under the mask (ring-contrast, via ``_has_residual``),
    2. no straight high-contrast patch/rectangle seam was introduced along the mask border,
    3. structure present around the hole continues through it — a fill that blurred a sharp edge or
       flattened a gradient is rejected EVEN WHEN its result has low variance (low variance is compared
       against the surrounding real pixels, never treated as 'good' on its own)."""
    hole = mask_crop > 0
    if int(hole.sum()) < 1:
        return False, "nothing to repair in region"
    if _has_residual(after, mask_crop, min_contrast=_GATE_RESIDUAL_CONTRAST):
        return False, "baked ink still visible after repair"
    gmag_b = _grad_mag(_lum_plane(before))
    gmag_a = _grad_mag(_lum_plane(after))
    boundary = (cv2.dilate(mask_crop, _ellipse(1)) > 0) ^ (cv2.erode(mask_crop, _ellipse(1)) > 0)
    if int(boundary.sum()) >= 8:
        seam_mean = float(gmag_a[boundary].mean() - gmag_b[boundary].mean())
        if seam_mean > _GATE_SEAM_GRAD and _has_straight_seam(gmag_a, gmag_b, boundary):
            return False, "repair introduced a straight patch seam"
    ring = (cv2.dilate(mask_crop, _ellipse(_RING_PX)) > 0) & (~hole)
    if int(ring.sum()) >= 8 and int(hole.sum()) >= 4:
        rmag = gmag_a[ring]       # == before outside the mask (those pixels are unchanged)
        hmag = gmag_a[hole]
        # (a) a SHARP edge bordering the hole (road marking, car boundary) must continue through it; if
        # the fill bridged/blurred it the hole goes smooth while the ring stays sharp. High percentiles
        # (not means) are used so a thin bright line that only partly borders the hole is not diluted.
        ring_edge = float(np.percentile(rmag, 98))
        hole_edge = float(np.percentile(hmag, 98))
        if ring_edge >= _STRONG_EDGE_GRAD and hole_edge < _GATE_EDGE_CONTINUITY * ring_edge:
            return False, "repair blurred a sharp edge through the hole (needs manual review)"
        # (b) broad structure (texture) flattened: the ring carries energy but the fill went flat.
        surround = float(rmag.mean())
        inside = float(hmag.mean())
        if surround >= _GATE_SURROUND_STRUCT and inside < _GATE_FLATTEN_RATIO * surround:
            return False, "repair flattened structured background (needs manual review)"
    return True, ""


def _repair_region(arr: np.ndarray, out: np.ndarray, mask: np.ndarray, radius: int) -> tuple:
    """Fill ``mask`` by background type, run the quality gate, and on acceptance composite ONLY the hole
    pixels of the filled crop into ``out`` (in place). Returns (accepted, kind, reason)."""
    pad = _RING_PX + max(radius, 2) + 3
    y0, y1, x0, x1 = _crop_bounds(mask, pad)
    if y1 - y0 < 2 or x1 - x0 < 2:
        return False, "smooth", "region too small to repair"
    before = arr[y0:y1, x0:x1]
    mcrop = mask[y0:y1, x0:x1]
    kind, _frac = _background_kind(before, mcrop)
    filled = _edge_aware_fill(before, mcrop) if kind == "textured" else _harmonic_fill(before, mcrop)
    ok, reason = _repair_acceptable(before, filled, mcrop)
    if not ok:
        return False, kind, reason
    hole = mcrop > 0
    sub = out[y0:y1, x0:x1]
    sub[hole] = filled[hole]
    return True, kind, ""


def _render_page_small(pdf_bytes: bytes, page_index: int, dpi: float = 48.0):
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        pil = doc[page_index].render(scale=dpi / 72.0).to_pil().convert("RGB")
        return np.asarray(pil, dtype=np.float32)
    finally:
        doc.close()


def _calibrate_invert(current_bytes: bytes, page_index: int, ip: ImagePaint, data) -> tuple:
    """Pick the sample polarity (plain vs /Decode-inverted) under which a *no-edit* re-encode of the
    covering image renders identically to the current page — the real-renderer gate for the Adobe CMYK
    inversion trap. Returns (invert, err): err is the residual of the best polarity (near 0 = safe)."""
    try:
        ref = _render_page_small(current_bytes, page_index)
    except Exception:
        return False, 1e9
    best, best_err = False, 1e9
    for inv in (False, True):
        try:
            t = __import__("pikepdf").open(io.BytesIO(current_bytes))
        except Exception:
            continue
        try:
            xt = _resolve_image(t, ip)
            if xt is None:
                continue
            imageio.write_back(xt, data.array, invert_decode=inv)
            b = io.BytesIO()
            t.save(b)
        finally:
            t.close()
        try:
            got = _render_page_small(b.getvalue(), page_index)
        except Exception:
            continue
        if got.shape != ref.shape and _HAVE_CV2:
            got = cv2.resize(got, (ref.shape[1], ref.shape[0]))
        if got.shape != ref.shape:
            continue
        err = float(np.abs(got - ref).mean())
        if err < best_err:
            best, best_err = inv, err
    return best, best_err


def inpaint_covering_image(
    pdf, structure: Structure, page_index: int, page_w: float, page_h: float,
    ip: ImagePaint, targets: list, pdf_bytes_for_mask: bytes,
    protected_rects_dev: list, current_pdf_bytes: bytes, *, dpi: float = 300.0,
    dilate_px: Optional[int] = None, min_mask_px: int = 6, calibrate_tol: float = 8.0,
) -> tuple[list[BlockRepair], bool]:
    """Repair every block in ``targets`` on the single covering image ``ip`` (one decode/encode).

    ``targets`` is a list of (block, text_class) that map onto this image. Returns (repairs, edited)."""
    repairs: list[BlockRepair] = []
    if not _HAVE_CV2:
        for b, _cls in targets:
            repairs.append(BlockRepair(b.id, False, 0.0, "opencv unavailable"))
        return repairs, False

    # resolve the image object for this placement and decode once
    xobj = _resolve_image(pdf, ip)
    if xobj is None or imageio.support_reason(xobj) is not None or not imageio.roundtrip_ok(pdf, xobj):
        reason = "image unsupported for safe editing" if xobj is not None else "image not found"
        for b, _cls in targets:
            repairs.append(BlockRepair(b.id, False, 0.0, reason))
        return repairs, False
    data = imageio.load_image(xobj)
    if data is None:
        for b, _cls in targets:
            repairs.append(BlockRepair(b.id, False, 0.0, "decode failed"))
        return repairs, False

    # real-renderer polarity gate: an image whose no-op re-encode cannot match the current page under
    # either polarity is not safely editable (colour would shift) → route to review.
    invert_decode, cal_err = _calibrate_invert(current_pdf_bytes, page_index, ip, data)
    if cal_err > calibrate_tol:
        for b, _cls in targets:
            repairs.append(BlockRepair(b.id, False, 0.0, f"image colour not reproducible (err {cal_err:.1f})"))
        return repairs, False

    text_mask = render_text_mask(pdf_bytes_for_mask, page_index, page_w, page_h, dpi)
    ppi = ip.width / max((ip.device_rect[2] - ip.device_rect[0]) / 72.0, 1e-6)  # image px per inch
    if dilate_px is None:
        dilate_px = _HALO_SAFETY_DILATE                # sub-pixel AA seed; the halo ring grows the rest
    radius = max(3, int(round(ppi / 110.0)))           # crop padding / NS fill radius

    # protected regions in image pixels
    prot = np.zeros((data.height, data.width), dtype=np.uint8)
    for rdev in protected_rects_dev:
        px0, py0, px1, py1 = _image_px_bbox(ip, rdev)
        prot[py0:py1, px0:px1] = 1

    # build each block's halo-aware glyph mask (improvement D-1); defer the fill so the quality gate
    # (D-3) can accept or reject each region independently, keeping original pixels where it refuses.
    pending: list[tuple] = []
    for b, cls in targets:
        rect_dev = analysis.block_rect_dev(b, page_h)
        bbox = _image_px_bbox(ip, rect_dev)
        mg = _mask_from_text(ip, text_mask, page_h, dpi, bbox)   # vector-glyph footprint (tier 1)
        ms = _mask_from_segmentation(data.array, bbox)           # baked ink in the bbox (tier 3)
        ms_has = int((ms > 0).sum()) >= min_mask_px and _has_residual(data.array, ms)
        if int((mg > 0).sum()) >= min_mask_px and _has_residual(data.array, mg):
            # glyphs align with a baked copy: union in segmented ink *near* the glyphs so a small
            # baked-vs-clip offset (ghosting) is fully covered, without grabbing far-off artwork.
            near = _dilate(mg, _HALO_MAX_GROW + 2)
            m = mg | (ms & near)
            src = "glyph"
        elif ms_has:
            # no residual under the glyphs (clip glyphs absent or misaligned) but baked ink is present
            # in the bbox → segment it (pure raster_text, or a hybrid whose clip glyphs don't line up).
            m = ms
            src = "segmentation"
        else:
            # no residual under glyphs and no baked ink → structural removal already cleaned this block
            repairs.append(BlockRepair(b.id, False, 1.0, "clean after removal (no baked copy)", 0))
            continue
        # seed sub-pixel AA, then grow only into the connected halo/drop-shadow ring (bounded, D-1)
        m = _dilate(m, dilate_px)
        m = _grow_halo(data.array, m, _HALO_MAX_GROW)
        mpx = int((m > 0).sum())
        if mpx < min_mask_px:
            repairs.append(BlockRepair(b.id, False, 0.0, "no ink found to clean", 0))
            continue
        if int(((m > 0) & (prot > 0)).sum()) > 0:
            # never touch protected artwork — route the block to review instead of smudging it
            repairs.append(BlockRepair(b.id, False, 0.3, "overlaps protected artwork", mpx))
            continue
        pending.append((b, m, src, mpx))

    if not pending:
        return repairs, False

    # fill + gate each region; accepted holes are composited into edited_arr, rejected ones left as-is
    edited_arr = data.array.copy()
    any_edit = False
    for b, m, src, mpx in pending:
        accepted, kind, reason = _repair_region(data.array, edited_arr, m, radius)
        if accepted:
            any_edit = True
            conf = 0.9 if src == "glyph" else 0.6
            repairs.append(BlockRepair(b.id, True, conf, f"inpainted ({src}, {kind})", mpx))
        else:
            # the repair would be visibly bad (residual ink, patch seam, blurred/flattened structure):
            # refuse it and flag for manual review rather than ship a smudge (improvement D-3).
            repairs.append(BlockRepair(b.id, False, 0.3, f"repair not shippable: {reason}", mpx))

    if not any_edit:
        return repairs, False

    # write back (clone if the image is painted in more than one placement)
    shared = sum(1 for p in structure.image_paints if p.objgen == ip.objgen) > 1
    if shared:
        clone = imageio.clone_image(pdf, xobj)
        imageio.write_back(clone, edited_arr, invert_decode=invert_decode)
        _repoint_do(pdf, ip, clone)
    else:
        imageio.write_back(xobj, edited_arr, invert_decode=invert_decode)

    return repairs, True


# ── object resolution for a placement ───────────────────────────────────────
def _container_xobjects(pdf, ip: ImagePaint):
    """The /XObject dict of the container that invoked this image (page or a form on the path)."""
    page = pdf.pages[ip.page]
    res = page.obj.get("/Resources")
    owner_res = res
    for step in ip.path[1:]:
        if step[0] == "form":
            objgen = step[1]
            try:
                form = pdf.get_object(objgen)
                owner_res = form.get("/Resources") or owner_res
            except Exception:
                pass
    try:
        return owner_res.get("/XObject") if owner_res is not None else None
    except Exception:
        return None


def _resolve_image(pdf, ip: ImagePaint):
    xobjs = _container_xobjects(pdf, ip)
    if xobjs is None:
        return None
    try:
        return xobjs.get(ip.name)
    except Exception:
        return None


def _repoint_do(pdf, ip: ImagePaint, clone) -> None:
    """Give the clone a fresh resource name in the invoking container and rewrite that one Do operand,
    so only this placement uses the edited copy."""
    import pikepdf

    xobjs = _container_xobjects(pdf, ip)
    if xobjs is None:
        return
    base = ip.name.lstrip("/")
    newname = f"/{base}_pb"
    i = 0
    while pikepdf.Name(newname) in xobjs:
        i += 1
        newname = f"/{base}_pb{i}"
    xobjs[pikepdf.Name(newname)] = clone
    # rewrite the specific Do in the owning container
    owner, _res = _resolve_owner(pdf, ip)
    if owner is None:
        return
    try:
        instr = list(pikepdf.parse_content_stream(owner))
        if 0 <= ip.op_index < len(instr):
            operands, op = instr[ip.op_index]
            if str(op) == "Do":
                instr[ip.op_index] = ([pikepdf.Name(newname)], op)
                _write_container(pdf, owner, instr)
    except Exception:
        log.debug("repoint Do failed", exc_info=True)


def _resolve_owner(pdf, ip: ImagePaint):
    """Return (owner_stream_object, resources) for the container that holds this image's Do."""
    page = pdf.pages[ip.page]
    if len(ip.path) == 1:
        return page, page.obj.get("/Resources")
    owner = page
    res = page.obj.get("/Resources")
    for step in ip.path[1:]:
        if step[0] == "form":
            try:
                owner = pdf.get_object(step[1])
                res = owner.get("/Resources") or res
            except Exception:
                return None, None
    return owner, res


def _write_container(pdf, owner, instr) -> None:
    import pikepdf

    data = pikepdf.unparse_content_stream(instr)
    if hasattr(owner, "Contents"):  # a page
        owner.Contents = pdf.make_stream(data)
    else:  # a form stream
        owner.write(data)
