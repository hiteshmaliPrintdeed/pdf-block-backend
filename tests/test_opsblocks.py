"""Tests for reading authoritative OnPrintShop/PDFlib blocks embedded in a PDF (Track B).

Covers :mod:`pdfblock.opsblocks` (read count/names/deterministic ids/coordinate round-trip) and the
per-page embedded-block preference in :func:`pdfblock.processing.detect_blocks` (including a mixed
document where one page carries embedded blocks and another is detected heuristically).

Run by the user (manual-test mode). The real-file assertions use the sample PDFSS export and are
skipped when it is not present on the machine.
"""

from __future__ import annotations

import io
import pathlib

import pikepdf
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from pdfblock import blocks as blocks_mod
from pdfblock import opsblocks, processing
from pdfblock.contracts import Color, DetectedBlock, PageBox, Rect

ACURA_1 = pathlib.Path(r"C:\Users\ASUS\Downloads\PDFSS\PDFSS\Acura_1.pdf")

# The 10 field names the real Acura_1 export carries (verified against the file).
_ACURA_1_NAMES = {
    "Cell No.", "City street", "FCC ", "Fax No.", "Name Here",
    "Phone No.", "Title Here", "Website", "city, Pin", "email",
}


def _read_rects_by_name(pdf_bytes: bytes) -> dict[tuple[int, str], list[float]]:
    """Map (page_index, field name) -> rounded ``/Rect`` straight from the PDF's PDFlib Blocks."""
    out: dict[tuple[int, str], list[float]] = {}
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    try:
        for pidx, page in enumerate(pdf.pages):
            for _key, bdict in opsblocks._iter_block_dict(page.obj):
                name = str(bdict.get(pikepdf.Name.Name)).lstrip("/")
                out[(pidx, name)] = [round(float(v), 2) for v in bdict.get(pikepdf.Name.Rect)]
    finally:
        pdf.close()
    return out


def _one_text_page_pdf(text: str = "Heuristic Line Here") -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(72, 700, text)
    c.save()
    return buf.getvalue()


def _two_text_page_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica", 12)
    c.drawString(72, 700, "Page One Field")
    c.showPage()
    c.setFont("Helvetica", 12)
    c.drawString(72, 700, "Page Two Field")
    c.save()
    return buf.getvalue()


# ── coordinate helper ───────────────────────────────────────────────────────
def test_pdf_rect_to_editor_rect_is_inverse_of_block_dict():
    """The one coordinate helper is the exact inverse of blocks._block_dict for an origin-0 page."""
    page_box = PageBox(media=[0.0, 0.0, 261.0, 153.0], width_pt=261.0, height_pt=153.0)
    rect_array = [185.76, 54.36, 246.96, 60.12]  # a real Acura_1 /Rect
    rect = opsblocks.pdf_rect_to_editor_rect(page_box, rect_array)

    # inject that editor rect back and confirm /Rect matches the original
    db = DetectedBlock(id="x", name="F", kind="text", page=0, rect=rect)
    d = blocks_mod._block_dict(db, page_box.height_pt, 1)
    assert [round(float(v), 2) for v in d[pikepdf.Name.Rect]] == rect_array


def test_pdf_rect_to_editor_rect_handles_nonzero_media_origin():
    page_box = PageBox(media=[10.0, 20.0, 271.0, 173.0], width_pt=261.0, height_pt=153.0)
    rect = opsblocks.pdf_rect_to_editor_rect(page_box, [110.0, 120.0, 160.0, 150.0])
    assert rect.x == pytest.approx(100.0)   # llx - media_llx
    assert rect.y == pytest.approx(23.0)    # media_ury - ury
    assert rect.w == pytest.approx(50.0)
    assert rect.h == pytest.approx(30.0)


# ── reading embedded blocks from the real file ──────────────────────────────
@pytest.mark.skipif(not ACURA_1.exists(), reason="sample Acura_1.pdf not present")
def test_read_pdflib_blocks_count_and_names():
    data = ACURA_1.read_bytes()
    _, page_boxes = processing.analyze(data)
    read = opsblocks.read_pdflib_blocks(data, page_boxes)

    assert len(read) == 10
    assert {b.name for b in read} == _ACURA_1_NAMES
    for b in read:
        assert b.kind == "text"
        assert b.content_role == "dynamic_text"
        assert b.detected_role == "dynamic_text"
        assert b.editable is True
        assert b.protected is False
        assert b.exported is True
        assert b.source == "vector"
        assert b.confidence == pytest.approx(0.98)
        assert b.origin_rect == b.rect


@pytest.mark.skipif(not ACURA_1.exists(), reason="sample Acura_1.pdf not present")
def test_read_pdflib_blocks_fonts_and_colors():
    data = ACURA_1.read_bytes()
    _, page_boxes = processing.analyze(data)
    by_name = {b.name: b for b in opsblocks.read_pdflib_blocks(data, page_boxes)}

    cell = by_name["Cell No."]
    assert cell.font == "HelveticaLTStd-BoldCond"
    assert cell.size == pytest.approx(8.0)
    assert cell.color == Color(space="rgb", values=[0.121994, 0.136993, 0.125])
    assert cell.fitting == "shrink"   # /auto
    assert cell.align == "left"       # no /position

    assert by_name["Name Here"].size == pytest.approx(10.0)


@pytest.mark.skipif(not ACURA_1.exists(), reason="sample Acura_1.pdf not present")
def test_has_pdflib_blocks_marks_the_page():
    assert opsblocks.has_pdflib_blocks(ACURA_1.read_bytes()) == {0}


@pytest.mark.skipif(not ACURA_1.exists(), reason="sample Acura_1.pdf not present")
def test_read_pdflib_blocks_deterministic_ids():
    data = ACURA_1.read_bytes()
    _, page_boxes = processing.analyze(data)
    ids1 = [b.id for b in opsblocks.read_pdflib_blocks(data, page_boxes)]
    ids2 = [b.id for b in opsblocks.read_pdflib_blocks(data, page_boxes)]
    assert ids1 == ids2
    assert len(set(ids1)) == len(ids1)  # ids are unique across the page's blocks


@pytest.mark.skipif(not ACURA_1.exists(), reason="sample Acura_1.pdf not present")
def test_coordinate_round_trip_read_inject_read():
    """read -> inject_blocks -> read reproduces every original /Rect (proves the helper inverts)."""
    data = ACURA_1.read_bytes()
    _, page_boxes = processing.analyze(data)
    read = opsblocks.read_pdflib_blocks(data, page_boxes)
    page_heights = [p.height_pt for p in page_boxes]

    injected = blocks_mod.inject_blocks(data, read, page_heights)
    reread = opsblocks.read_pdflib_blocks(injected, page_boxes)

    assert len(reread) == len(read)
    assert _read_rects_by_name(injected) == _read_rects_by_name(data)


def test_deterministic_ids_survive_reinjection_synthetic():
    """A synthetic blocked page: ids are stable across a read -> inject -> read cycle."""
    base = _one_text_page_pdf()
    _, page_boxes = processing.analyze(base)
    page_heights = [p.height_pt for p in page_boxes]
    seed = DetectedBlock(
        id="seed", name="Greeting", kind="text", page=0,
        rect=Rect(x=72.0, y=72.0, w=120.0, h=14.0),
        font="Helvetica", size=12.0, color=Color(space="rgb", values=[0.1, 0.2, 0.3]),
    )
    blocked = blocks_mod.inject_blocks(base, [seed], page_heights)

    first = opsblocks.read_pdflib_blocks(blocked, page_boxes)
    assert len(first) == 1 and first[0].name == "Greeting"
    reinjected = blocks_mod.inject_blocks(blocked, first, page_heights)
    second = opsblocks.read_pdflib_blocks(reinjected, page_boxes)
    assert [b.id for b in first] == [b.id for b in second]


# ── per-page preference in detect_blocks ────────────────────────────────────
@pytest.mark.skipif(not ACURA_1.exists(), reason="sample Acura_1.pdf not present")
def test_detect_blocks_uses_embedded_blocks():
    data = ACURA_1.read_bytes()
    detected, warnings = processing.detect_blocks(data)
    assert len(detected) == 10
    assert all(b.content_role == "dynamic_text" and b.editable for b in detected)
    assert {b.name for b in detected} == _ACURA_1_NAMES


def test_detect_blocks_mixed_document():
    """One page carries embedded OPS blocks, the other has none: embedded on page 0, heuristic on
    page 1, with no duplicate detection over the authoritative page."""
    base = _two_text_page_pdf()
    _, page_boxes = processing.analyze(base)
    page_heights = [p.height_pt for p in page_boxes]

    # inject two authoritative blocks onto page 0 only
    seeds = [
        DetectedBlock(id="a", name="FieldA", kind="text", page=0,
                      rect=Rect(x=72.0, y=72.0, w=140.0, h=14.0), font="Helvetica", size=12.0),
        DetectedBlock(id="b", name="FieldB", kind="text", page=0,
                      rect=Rect(x=72.0, y=100.0, w=140.0, h=14.0), font="Helvetica", size=12.0),
    ]
    mixed = blocks_mod.inject_blocks(base, seeds, page_heights)

    assert opsblocks.has_pdflib_blocks(mixed) == {0}

    detected, _warnings = processing.detect_blocks(mixed)
    page0 = [b for b in detected if b.page == 0]
    page1 = [b for b in detected if b.page == 1]

    # page 0 is authoritative: exactly the two embedded fields, nothing heuristic
    assert {b.name for b in page0} == {"FieldA", "FieldB"}
    assert all(b.content_role == "dynamic_text" and b.confidence == pytest.approx(0.98)
               for b in page0)

    # page 1 is detected heuristically: at least one block, none carrying the embedded 0.98 confidence
    assert page1, "heuristic detection should still run on the non-embedded page"
    assert all(b.confidence != pytest.approx(0.98) for b in page1)

    # no field id appears twice (no duplicate detection over the authoritative page)
    ids = [b.id for b in detected]
    assert len(ids) == len(set(ids))


def test_detect_blocks_normal_document_unaffected():
    """A document with no embedded blocks keeps pure heuristic detection (no regression)."""
    data = _one_text_page_pdf("Heuristic Only Line")
    assert opsblocks.has_pdflib_blocks(data) == set()
    detected, _warnings = processing.detect_blocks(data)
    assert detected, "heuristic detection should find the live text line"
    assert all(b.confidence != pytest.approx(0.98) for b in detected)
