"""Tests for blank ("start from scratch") documents (Track A).

Covers :func:`pdfblock.blank.build_blank_pdf` page boxes, ``POST /documents/blank`` (validation and the
stored/enqueued document), :func:`pdfblock.processing.analyze` reporting the trim/bleed boxes, and a block
placed on the trim corner injecting at the expected ``/Rect``.

Only the external boundaries are replaced: object storage (``storage.put_bytes``/``presigned_get``), the
Redis jobstore (``jobstore.save_document``) and the Celery enqueue (``process_document.delay``).

Run by the user (manual-test mode).
"""

from __future__ import annotations

import io

import pikepdf
import pytest
from pydantic import ValidationError

from pdfblock import api, blank, blocks, processing
from pdfblock.contracts import DetectedBlock, Rect

try:
    from fastapi.testclient import TestClient
except Exception:  # noqa: BLE001  (starlette raises RuntimeError when its HTTP client extra is absent)
    TestClient = None

needs_client = pytest.mark.skipif(TestClient is None, reason="starlette TestClient dependency not installed")

_VALID = {"name": "Business card", "width_pt": 252, "height_pt": 144, "pages": 1, "bleed_pt": 9}


def _boxes(pdf_bytes: bytes) -> list[dict[str, list[float]]]:
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    try:
        return [
            {name: [float(v) for v in page.obj[name]] for name in ("/MediaBox", "/TrimBox", "/BleedBox")}
            for page in pdf.pages
        ]
    finally:
        pdf.close()


# ── build_blank_pdf ─────────────────────────────────────────────────────────
def test_worked_example_boxes():
    boxes = _boxes(blank.build_blank_pdf(252, 144, 1, 9))
    assert boxes == [{
        "/MediaBox": [0, 0, 270, 162],
        "/TrimBox": [9, 9, 261, 153],
        "/BleedBox": [0, 0, 270, 162],
    }]


def test_zero_bleed_trim_equals_media():
    boxes = _boxes(blank.build_blank_pdf(612, 792, 1, 0))
    assert boxes[0]["/MediaBox"] == [0, 0, 612, 792]
    assert boxes[0]["/TrimBox"] == [0, 0, 612, 792]
    assert boxes[0]["/BleedBox"] == [0, 0, 612, 792]


def test_page_count_and_every_page_has_the_same_boxes():
    boxes = _boxes(blank.build_blank_pdf(252, 144, 3, 9))
    assert len(boxes) == 3
    assert all(b == boxes[0] for b in boxes)


def test_pages_are_empty():
    pdf = pikepdf.open(io.BytesIO(blank.build_blank_pdf(252, 144, 2, 9)))
    try:
        for page in pdf.pages:
            assert page.obj.Contents.read_bytes() == b""
    finally:
        pdf.close()


@pytest.mark.parametrize("args", [(0, 144, 1, 9), (252, -1, 1, 9), (252, 144, 0, 9), (252, 144, 1, -1)])
def test_build_rejects_invalid_geometry(args):
    with pytest.raises(ValueError):
        blank.build_blank_pdf(*args)


# ── analyze ─────────────────────────────────────────────────────────────────
def test_analyze_reports_trim_and_bleed():
    count, pages = processing.analyze(blank.build_blank_pdf(252, 144, 2, 9))
    assert count == 2
    for p in pages:
        assert p.media == [0, 0, 270, 162]
        assert p.trim == [9, 9, 261, 153]
        assert p.bleed == [0, 0, 270, 162]
        assert (p.width_pt, p.height_pt) == (270, 162)


def test_blank_page_detects_no_blocks():
    blocks_found, warnings = processing.detect_blocks(blank.build_blank_pdf(252, 144, 1, 9))
    assert blocks_found == []
    assert warnings == []


# ── block on the trim corner ────────────────────────────────────────────────
def test_block_at_trim_corner_injects_at_trim_corner():
    pdf_bytes = blank.build_blank_pdf(252, 144, 1, 9)
    _, pages = processing.analyze(pdf_bytes)
    block = DetectedBlock(id="b1", name="FullName", kind="text", page=0,
                          rect=Rect(x=9, y=9, w=100, h=20), text="Jane Doe", font="Helvetica", size=12)

    substrate, warnings = blocks.clean_placeholders(pdf_bytes, [block], pages)
    assert warnings == []
    assert block.requires_review is False

    out = blocks.inject_blocks(substrate, [block], [p.height_pt for p in pages])
    pdf = pikepdf.open(io.BytesIO(out))
    try:
        rect = [float(v) for v in pdf.pages[0].obj.PieceInfo.PDFlib.Private.Blocks.FullName.Rect]
    finally:
        pdf.close()
    # llx/ury sit on the TrimBox's left/top edges [9 9 261 153].
    assert rect == [9, 133, 109, 153]


# ── POST /documents/blank ───────────────────────────────────────────────────
@pytest.fixture
def boundaries(monkeypatch):
    """Replace only storage, the jobstore and the Celery enqueue; record what they receive."""
    rec = {"put": {}, "saved": [], "enqueued": []}
    monkeypatch.setattr(api.storage, "put_bytes",
                        lambda key, data, content_type="": rec["put"].__setitem__(key, (data, content_type)))
    monkeypatch.setattr(api.storage, "presigned_get", lambda key: f"https://example.test/{key}")
    monkeypatch.setattr(api.jobstore, "save_document", lambda doc: rec["saved"].append(doc))
    monkeypatch.setattr(api.process_document, "delay", lambda doc_id: rec["enqueued"].append(doc_id))
    return rec


def _assert_created(view: dict, rec: dict) -> None:
    assert view["origin"] == "scratch"
    assert view["kind"] == "pdf"
    assert view["status"] == "uploaded"
    assert view["filename"] == "Business_card.pdf"
    assert view["preview_urls"] == []
    doc_id = view["id"]
    assert view["input_key"] == f"documents/{doc_id}/input/Business_card.pdf"
    data, content_type = rec["put"][view["input_key"]]
    assert content_type == "application/pdf"
    assert _boxes(data)[0]["/TrimBox"] == [9, 9, 261, 153]
    assert [d.id for d in rec["saved"]] == [doc_id]
    assert rec["saved"][0].origin == "scratch"
    assert rec["enqueued"] == [doc_id]


def test_create_blank_document_handler(boundaries):
    view = api.create_blank_document(api.CreateBlankDocumentReq(**_VALID))
    _assert_created(view, boundaries)


@pytest.mark.parametrize("raw, expected", [
    ("Business card", "Business_card.pdf"),
    ("  flyer.PDF ", "flyer.pdf"),
    ("../../etc/passwd", "etc_passwd.pdf"),
    ("Q3 promo: 50%!", "Q3_promo_50.pdf"),
])
def test_name_is_sanitised(raw, expected):
    assert api.CreateBlankDocumentReq(**{**_VALID, "name": raw}).name == expected


_INVALID = [
    {"width_pt": 35}, {"width_pt": 3601}, {"height_pt": 35}, {"height_pt": 3601},
    {"pages": 0}, {"pages": 21}, {"bleed_pt": -1}, {"bleed_pt": 37},
    {"name": ""}, {"name": "x" * 81}, {"name": "!!!"}, {"extra": 1},
]


@pytest.mark.parametrize("override", _INVALID)
def test_request_model_rejects(override):
    with pytest.raises(ValidationError):
        api.CreateBlankDocumentReq(**{**_VALID, **override})


@needs_client
def test_endpoint_creates_scratch_document(boundaries):
    resp = TestClient(api.app).post("/documents/blank", json=_VALID)
    assert resp.status_code == 200
    _assert_created(resp.json(), boundaries)


@needs_client
@pytest.mark.parametrize("override", _INVALID)
def test_endpoint_rejects_with_422(boundaries, override):
    resp = TestClient(api.app).post("/documents/blank", json={**_VALID, **override})
    assert resp.status_code == 422
    assert boundaries["put"] == {}
    assert boundaries["saved"] == []
    assert boundaries["enqueued"] == []
