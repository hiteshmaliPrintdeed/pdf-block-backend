"""Optional OCR fallback for text that is rasterized into the artwork.

Used ONLY on pages the detector flags as rasterized (near-full-page image + little live text).
The engine (RapidOCR / onnxruntime, Apache-2.0) is imported lazily, so the core service has no hard
dependency on it: when the ``ocr`` extra is not installed, ``available()`` is False and detection
simply falls back to live-text-only + a review flag.

Install:  pip install "pdfblock-backend[ocr]"   (or:  pip install rapidocr-onnxruntime)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)

_engine = None
_tried = False


def _get_engine():
    global _engine, _tried
    if _tried:
        return _engine
    _tried = True
    try:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
        log.info("OCR fallback enabled (RapidOCR)")
    except Exception as e:  # noqa: BLE001
        _engine = None
        log.info("OCR fallback unavailable (%s); rasterized text will be flagged only", type(e).__name__)
    return _engine


def available() -> bool:
    return _get_engine() is not None


@dataclass
class OcrLine:
    text: str
    x: float          # top-left origin, PDF points
    y: float
    w: float
    h: float
    size: float       # approximate font size in points
    confidence: float  # OCR score 0..1


def recover_page_text(pil_image, page_w_pt: float, page_h_pt: float, min_conf: float = 0.3) -> list[OcrLine]:
    """Run OCR on a rendered page image; return recovered text lines in PDF-point, top-left coords."""
    engine = _get_engine()
    if engine is None:
        return []
    try:
        import numpy as np

        arr = np.asarray(pil_image.convert("RGB"))
    except Exception:
        log.warning("OCR: could not prepare image array")
        return []
    try:
        result, _elapse = engine(arr)
    except Exception:
        log.exception("OCR engine failed")
        return []
    if not result:
        return []

    px_w, px_h = pil_image.size
    sx = page_w_pt / max(px_w, 1)
    sy = page_h_pt / max(px_h, 1)
    lines: list[OcrLine] = []
    for item in result:
        try:
            box, text, score = item[0], item[1], float(item[2])
        except Exception:
            continue
        text = (text or "").strip()
        if not text or score < min_conf:
            continue
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        lines.append(
            OcrLine(
                text=text,
                x=round(x0 * sx, 2),
                y=round(y0 * sy, 2),
                w=round((x1 - x0) * sx, 2),
                h=round((y1 - y0) * sy, 2),
                size=round((y1 - y0) * sy, 1),
                confidence=round(score, 2),
            )
        )
    return lines
