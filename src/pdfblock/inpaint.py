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
2. The mask is mapped into the covering image's pixels through the inverse placement matrix, dilated
   resolution-awarely for anti-aliasing, and clipped out of any protected region (Improvement 4).
3. One decode / inpaint / encode **per covering image**, accumulating every block's mask (Improvement 5),
   with per-channel ``cv2.INPAINT_TELEA`` and ``cv2.INPAINT_NS`` and the lower-residual result kept.
4. The edited image is written back losslessly via :mod:`imageio`; a shared image object is cloned so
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


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0 or not _HAVE_CV2:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.dilate(mask, k)


def _inpaint_channels(arr: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    """Inpaint every channel with ONE algorithm (TELEA or NS), chosen once for the whole region.

    The algorithm must be the same across channels: picking TELEA for one CMYK channel and NS for another
    fills them inconsistently and invents colour (a white region filled from blue sky can turn red). So
    build both full results, score each by total edge energy inside the repaired bbox, and keep one."""
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return arr.copy()
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    ch = 1 if arr.ndim == 2 else arr.shape[2]

    def run(method):
        res = arr.copy()
        for c in range(ch):
            plane = arr[..., c] if arr.ndim == 3 else arr
            filled = cv2.inpaint(plane, mask, radius, method)
            if arr.ndim == 3:
                res[..., c] = filled
            else:
                res = filled
        return res

    def energy(img):
        sub = img[y0:y1, x0:x1].astype(np.float32)
        if sub.ndim == 3:
            sub = sub.mean(axis=2)
        return float(cv2.Laplacian(sub, cv2.CV_32F).var())

    telea = run(cv2.INPAINT_TELEA)
    ns = run(cv2.INPAINT_NS)
    return telea if energy(telea) <= energy(ns) else ns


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
        dilate_px = max(2, int(round(ppi / 100.0)))   # cover anti-aliasing / small baked-vs-clip offset
    radius = max(3, int(round(ppi / 110.0)))          # tight fill — a large radius over-blurs gradients

    # protected regions in image pixels
    prot = np.zeros((data.height, data.width), dtype=np.uint8)
    for rdev in protected_rects_dev:
        px0, py0, px1, py1 = _image_px_bbox(ip, rdev)
        prot[py0:py1, px0:px1] = 1

    combined = np.zeros((data.height, data.width), dtype=np.uint8)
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
            near = _dilate(mg, dilate_px + 2)
            m = mg | (ms & near)
            src, conf = "glyph", 0.9
        elif ms_has:
            # no residual under the glyphs (clip glyphs absent or misaligned) but baked ink is present
            # in the bbox → segment it (pure raster_text, or a hybrid whose clip glyphs don't line up).
            m = ms
            src, conf = "segmentation", 0.6
        else:
            # no residual under glyphs and no baked ink → structural removal already cleaned this block
            repairs.append(BlockRepair(b.id, False, 1.0, "clean after removal (no baked copy)", 0))
            continue
        # dilate to swallow anti-aliased halo (segmentation harder, since it catches only stroke cores)
        m = _dilate(m, dilate_px + (4 if src == "segmentation" else 0))
        mpx = int((m > 0).sum())
        if mpx < min_mask_px:
            repairs.append(BlockRepair(b.id, False, 0.0, "no ink found to clean", 0))
            continue
        if int(((m > 0) & (prot > 0)).sum()) > 0:
            repairs.append(BlockRepair(b.id, False, 0.3, "overlaps protected artwork", mpx))
            continue
        conf = 0.9 if src == "glyph" else 0.6
        pending.append((b, m, conf, src, mpx))
        combined |= m

    if not pending or int((combined > 0).sum()) == 0:
        return repairs, False

    edited_arr = _inpaint_channels(data.array, combined, radius)

    # write back (clone if the image is painted in more than one placement)
    shared = sum(1 for p in structure.image_paints if p.objgen == ip.objgen) > 1
    if shared:
        clone = imageio.clone_image(pdf, xobj)
        imageio.write_back(clone, edited_arr, invert_decode=invert_decode)
        _repoint_do(pdf, ip, clone)
    else:
        imageio.write_back(xobj, edited_arr, invert_decode=invert_decode)

    for b, _m, conf, src, mpx in pending:
        repairs.append(BlockRepair(b.id, True, conf, f"inpainted ({src})", mpx))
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
