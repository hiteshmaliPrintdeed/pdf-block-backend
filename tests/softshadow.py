"""Synthetic soft (rasterized, blurred) drop shadows, built the way Illustrator bakes one.

The shadow is the text's own glyph coverage — rendered by pdfium from the same page — shifted by a known
offset, Gaussian-blurred by a known σ and stored as an Indexed image with that coverage × opacity as its
/SMask, alone in its own form and painted beneath the text. Offsets are applied in whole raster pixels,
so pass multiples of ``1 / SCALE`` pt to know the exact truth. Optionally the page carries an
Illustrator ``/PieceInfo`` with the given private-data parts. Shared by the shadow tests.
"""

from __future__ import annotations

import io
import zlib

import numpy as np
import pikepdf
import pypdfium2 as pdfium
from pikepdf import Array, Dictionary, Name
from PIL import Image, ImageFilter

PAGE_W, PAGE_H = 300.0, 200.0
TEXT = b"0 g BT /F1 24 Tf 50 100 Td (Name Here) Tj ET\n"  # 24 pt "Name Here", baseline (50, 100)
SIZE = 24.0
SCALE = 4.0                            # shadow raster pixels per pt
REGION = (44.0, 76.0, 176.0, 112.0)    # the raster's box, top-left pt (x0, y0, x1, y1)


def page_pdf(content: bytes, xobjects: dict | None = None, private_parts: list | None = None,
             numblock: int | None = None, part_numbers: list | None = None,
             part_key: str = "AIPrivateData") -> bytes:
    """A one-page PDF with Helvetica as /F1. ``private_parts`` become ``/{part_key}{n}`` streams
    (numbered 1..N, or by ``part_numbers``) under ``/PieceInfo /Illustrator /Private``."""
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(PAGE_W, PAGE_H))
    font = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
    res = Dictionary(Font=Dictionary(F1=font))
    if xobjects:
        res[Name.XObject] = Dictionary({"/" + k: v(pdf) for k, v in xobjects.items()})
    page.obj.Resources = res
    page.obj.Contents = pdf.make_stream(content)
    if private_parts is not None:
        numbers = part_numbers or list(range(1, len(private_parts) + 1))
        private = Dictionary({f"/{part_key}{n}": pdf.make_stream(part)
                              for n, part in zip(numbers, private_parts)})
        if numblock is not None:
            private[Name.NumBlock] = numblock
        page.obj.PieceInfo = Dictionary(Illustrator=Dictionary(Private=private))
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


def text_coverage() -> Image.Image:
    """The text's coverage (0 = none, 255 = full) on the whole page at ``SCALE`` px/pt."""
    doc = pdfium.PdfDocument(page_pdf(TEXT))
    try:
        grey = np.asarray(doc[0].render(scale=SCALE).to_pil().convert("L"))
    finally:
        doc.close()
    return Image.fromarray((255 - grey).astype(np.uint8))


def soft_shadow_pdf(dx: float, dy: float, sigma: float, *, cmyk=(0.0, 0.0, 0.0, 1.0),
                    opacity: float = 0.8, uniform: bool = False, **page_kwargs) -> bytes:
    """``TEXT`` over its soft shadow: offset (dx right, dy down) pt, blur σ pt, an Indexed/CMYK
    palette colour and the given opacity. ``uniform`` replaces the shadow's mask with a flat 50 % box
    (a soft raster that is not the text's shape)."""
    x0, y0, x1, y1 = REGION
    w, h = int((x1 - x0) * SCALE), int((y1 - y0) * SCALE)
    left, top = int(round((x0 - dx) * SCALE)), int(round((y0 - dy) * SCALE))
    shadow = text_coverage().crop((left, top, left + w, top + h))
    if sigma > 0:
        shadow = shadow.filter(ImageFilter.GaussianBlur(sigma * SCALE))
    alpha = (np.asarray(shadow, dtype=np.float32) * opacity).round().astype(np.uint8)
    if uniform:
        alpha = np.full_like(alpha, 128)
    lookup = bytes(int(round(v * 255)) for v in cmyk) + bytes(4)  # entry 0 = shadow, 1 = no ink

    def image(pdf):
        smask = pdf.make_stream(zlib.compress(alpha.tobytes()), Type=Name.XObject, Subtype=Name.Image,
                                Width=w, Height=h, ColorSpace=Name.DeviceGray, BitsPerComponent=8,
                                Filter=Name.FlateDecode)
        return pdf.make_stream(zlib.compress(bytes(w * h)), Type=Name.XObject, Subtype=Name.Image,
                               Width=w, Height=h, BitsPerComponent=8,
                               ColorSpace=Array([Name.Indexed, Name.DeviceCMYK, 1,
                                                 pikepdf.String(lookup)]),
                               Filter=Name.FlateDecode, SMask=smask)

    def form(pdf):
        return pdf.make_stream(
            f"q {x1 - x0} 0 0 {y1 - y0} {x0} {PAGE_H - y1} cm /Im1 Do Q".encode(),
            Type=Name.XObject, Subtype=Name.Form, BBox=[0, 0, PAGE_W, PAGE_H],
            Resources=Dictionary(XObject=Dictionary(Im1=image(pdf))))

    return page_pdf(b"q /Fm1 Do Q\n" + TEXT, {"Fm1": form}, **page_kwargs)
