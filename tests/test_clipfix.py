"""clipfix: drop paint drawn under a provably empty clip (pdfium paints it anyway).

Every fixture is a synthetic PDF built here. The core guarantee: the pass removes only paint that is
invisible by the PDF spec, so a correct renderer's output never changes; anything it can't prove empty
is kept.
"""
from __future__ import annotations

import io
import random

import pikepdf
import pypdfium2 as pdfium
from pikepdf import Dictionary, Name

from pdfblock import clipfix, processing
from pdfblock.contracts import DetectedBlock, Rect

W, H = 200.0, 100.0


def _white_image(pdf: pikepdf.Pdf) -> pikepdf.Stream:
    """A 4×4 all-white DeviceGray image, the stand-in for a flattened full-page raster."""
    return pdf.make_stream(b"\xff" * 16, Type=Name.XObject, Subtype=Name.Image, Width=4, Height=4,
                           ColorSpace=Name.DeviceGray, BitsPerComponent=8)


def _pdf(content: bytes, form: bytes | None = None, form_bbox=(0, 0, W, H)) -> bytes:
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(W, H))
    img = _white_image(pdf)
    xobjs = Dictionary(Im0=img)
    if form is not None:
        xobjs.Fm0 = pdf.make_stream(
            form, Type=Name.XObject, Subtype=Name.Form, BBox=list(form_bbox),
            Resources=Dictionary(XObject=Dictionary(Im0=img)))
    page.obj.Resources = Dictionary(XObject=xobjs)
    page.obj.Contents = pdf.make_stream(content)
    out = io.BytesIO()
    pdf.save(out)
    return out.getvalue()


# black square on the left, then a full-page white image
_LOGO = b"0 g 10 10 60 80 re f\n"
_DRAW_WHITE = b"q 200 0 0 100 0 0 cm /Im0 Do Q\n"


def _render(pdf_bytes: bytes):
    return pdfium.PdfDocument(pdf_bytes)[0].render(scale=1).to_pil().convert("L")


def _dark(img, box=(0, 0, 80, 100)) -> int:
    return sum(1 for v in img.crop(box).getdata() if v < 128)


def _ops(pdf_bytes: bytes) -> list[str]:
    with pikepdf.open(io.BytesIO(pdf_bytes)) as p:
        return [str(op) for _, op in pikepdf.parse_content_stream(p.pages[0])]


def test_disjoint_rect_and_path_clip_drops_the_paint_and_reveals_the_logo():
    # left-column rect ∩ a path on the right: empty, so the white image must paint nothing
    content = _LOGO + b"q 0 0 80 100 re W n q 120 10 m 190 10 l 190 90 l h W n " + _DRAW_WHITE + b"Q Q\n"
    out, removed = clipfix.drop_invisible_paints(_pdf(content))
    assert removed == 1
    assert "Do" not in _ops(out)
    assert _dark(_render(out)) > 3000  # the black square shows


def test_overlapping_clips_are_kept():
    content = _LOGO + b"q 0 0 80 100 re W n q 50 0 m 150 0 l 150 100 l h W n " + _DRAW_WHITE + b"Q Q\n"
    src = _pdf(content)
    assert clipfix.drop_invisible_paints(src) == (src, 0)


def test_even_odd_clip_counts_too():
    content = _LOGO + b"q 0 0 80 100 re W* n q 120 10 50 50 re W* n " + _DRAW_WHITE + b"Q Q\n"
    assert clipfix.drop_invisible_paints(_pdf(content))[1] == 1


def test_curve_control_points_keep_the_clip_conservative():
    # the curve's end points sit right of x=80 but its control points reach into the column: the
    # bounding box overlaps, so the paint is kept
    content = _LOGO + b"q 0 0 80 100 re W n q 120 10 m 60 10 60 90 120 90 c h W n " + _DRAW_WHITE + b"Q Q\n"
    assert clipfix.drop_invisible_paints(_pdf(content))[1] == 0


def test_q_Q_restores_the_clip():
    # the empty clip ends at Q; the image drawn after it is visible and kept
    content = b"q 0 0 80 100 re W n q 120 10 m 190 10 l 190 90 l h W n Q Q\n" + _DRAW_WHITE
    assert clipfix.drop_invisible_paints(_pdf(content))[1] == 0


def test_text_clip_never_narrows():
    content = b"q BT /F1 12 Tf 7 Tr 150 50 Td (x) Tj ET 0 0 80 100 re W n " + _DRAW_WHITE + b"Q\n"
    assert clipfix.drop_invisible_paints(_pdf(content))[1] == 0


def test_path_paint_under_empty_clip_is_dropped_but_text_is_not():
    content = (b"q 0 0 80 100 re W n 120 0 50 50 re W n 0 g 0 0 200 100 re f "
               b"BT /F1 12 Tf 10 10 Td (a) Tj ET Q\n")
    out, removed = clipfix.drop_invisible_paints(_pdf(content))
    assert removed == 1
    ops = _ops(out)
    assert "f" not in ops and "Tj" in ops


def test_form_drawn_under_an_empty_clip_is_dropped_at_its_Do():
    content = _LOGO + b"q 0 0 80 100 re W n 120 0 50 50 re W n /Fm0 Do Q\n"
    out, removed = clipfix.drop_invisible_paints(_pdf(content, form=_DRAW_WHITE))
    assert removed == 1
    assert _dark(_render(out)) > 3000


def test_form_bbox_outside_the_clip_empties_the_paint_inside_it():
    # the form's BBox (right part) ∩ the page clip (left column) is empty: the image Do inside the form
    # is invisible, while the form's own Do on the page (non-empty clip) is kept
    content = _LOGO + b"q 0 0 80 100 re W n /Fm0 Do Q\n"
    out, removed = clipfix.drop_invisible_paints(_pdf(content, form=_DRAW_WHITE, form_bbox=(120, 0, 200, 100)))
    assert removed == 1
    assert "Do" in _ops(out)
    assert _dark(_render(out)) > 3000


def test_non_pdf_and_broken_streams_come_back_unchanged():
    junk = b"not a pdf at all"
    assert clipfix.drop_invisible_paints(junk) == (junk, 0)
    broken = _pdf(b"q 0 0 80 100 re W n (unterminated")
    assert clipfix.drop_invisible_paints(broken) == (broken, 0)


def test_nothing_to_remove_returns_the_same_bytes():
    src = _pdf(_LOGO + _DRAW_WHITE)
    assert clipfix.drop_invisible_paints(src) == (src, 0)


# ── brand block growth ───────────────────────────────────────────────────────
def _brand_pdf(photo: bool) -> bytes:
    """An emblem above a wordmark bar, on white or on a noisy 'photo'. Top-left coordinates: emblem
    y 20..45, wordmark y 50..60 (PDF y is bottom-up)."""
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(W, H))
    res = Dictionary()
    content = b""
    if photo:
        rnd = random.Random(7)
        n = 64
        noise = bytes(rnd.randrange(256) for _ in range(n * n))
        res.XObject = Dictionary(Bg=pdf.make_stream(
            noise, Type=Name.XObject, Subtype=Name.Image, Width=n, Height=n,
            ColorSpace=Name.DeviceGray, BitsPerComponent=8))
        content += b"q 200 0 0 100 0 0 cm /Bg Do Q\n"
    content += b"0 g 30 55 20 25 re f 15 40 50 10 re f\n"
    page.obj.Resources = res
    page.obj.Contents = pdf.make_stream(content)
    out = io.BytesIO()
    pdf.save(out)
    return out.getvalue()


def _brand_block() -> DetectedBlock:
    return DetectedBlock(id="b1", name="acura", kind="text", page=0, rect=Rect(x=15, y=50, w=50, h=10),
                         content_role="brand_wordmark", source="ocr", protected=True, exported=False)


def test_brand_wordmark_grows_to_its_emblem_on_a_plain_background():
    b = _brand_block()
    processing._grow_brand_blocks(pdfium.PdfDocument(_brand_pdf(photo=False)), [b])
    assert b.rect.y < 25 and b.rect.y + b.rect.h >= 59  # emblem top to wordmark bottom
    assert b.origin_rect == b.rect


def test_brand_wordmark_keeps_its_rect_on_a_photo():
    b = _brand_block()
    processing._grow_brand_blocks(pdfium.PdfDocument(_brand_pdf(photo=True)), [b])
    assert (b.rect.x, b.rect.y, b.rect.w, b.rect.h) == (15, 50, 50, 10)


def test_brand_growth_stops_at_another_block():
    b = _brand_block()
    other = DetectedBlock(id="t1", name="title", kind="text", page=0, rect=Rect(x=28, y=18, w=24, h=8))
    processing._grow_brand_blocks(pdfium.PdfDocument(_brand_pdf(photo=False)), [b, other])
    assert (b.rect.x, b.rect.y, b.rect.w, b.rect.h) == (15, 50, 50, 10)
