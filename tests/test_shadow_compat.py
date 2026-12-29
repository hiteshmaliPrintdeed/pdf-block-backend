"""Old stored documents keep working after ``TextShadow`` gained ``blur`` and ``source_detail``.

JSON fixtures shaped like documents stored before the change — one from before shadows existed, one with
a shadow lacking the two new fields — load, default to ``blur=0`` / ``source_detail=None``, re-save and
reload unchanged, and export the same ``/shadow`` bytes as before (blur is never written: a PDFlib
Block shadow is sharp). A save from an old client that omits the new fields keeps the stored values;
the OPS read-back marks its shadows ``blur=0`` / ``source_detail="ops"``.

Run by the user (manual-test mode).
"""

from __future__ import annotations

import io
import json
import logging

import pikepdf
import pytest
from pikepdf import Name

from pdfblock import api, opsblocks
from pdfblock import blocks as blocks_mod
from pdfblock.contracts import Document, PageBox

PAGE_W, PAGE_H = 300.0, 200.0
BEFORE_SHADOW_EXPORT = b"<< /fillcolor [ /DeviceRGB [ 0.2 0.2 0.2 ] ] /offset [ 1.5 -2 ] >>"


def _block(**extra) -> dict:
    return {"id": "name", "name": "Name", "kind": "text", "page": 0,
            "rect": {"x": 50, "y": 80, "w": 150, "h": 24}, "font": "Helvetica", "size": 18,
            "color": {"space": "rgb", "values": [0, 0, 0]}, **extra}


def _doc_json(*blocks: dict) -> str:
    return json.dumps({"id": "old1", "filename": "old.pdf", "kind": "pdf", "input_key": "k",
                       "status": "ready", "page_count": 1,
                       "pages": [{"media": [0, 0, PAGE_W, PAGE_H], "width_pt": PAGE_W,
                                  "height_pt": PAGE_H}],
                       "blocks": list(blocks)})


# stored before shadows existed: no "shadow" / "shadow_of" keys at all
PRE_SHADOW = _doc_json(_block())
# stored by the first shadow release: a shadow without "blur" / "source_detail"
OLD_SHADOW = {"enabled": True, "color": {"space": "rgb", "values": [0.2, 0.2, 0.2]},
              "offset_x": 1.5, "offset_y": 2.0, "opacity": 1.0, "source": "detected",
              "confidence": 0.93}
PRE_BLUR = _doc_json(_block(shadow=OLD_SHADOW),
                     {"id": "copy", "name": "Name_shadow", "kind": "text", "page": 0,
                      "rect": {"x": 51.5, "y": 82, "w": 150, "h": 24}, "exported": False,
                      "editable": False, "content_role": "text_shadow", "shadow_of": "name"})


def _blank_page() -> bytes:
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(PAGE_W, PAGE_H))
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


def _shadow_bytes(pdf_bytes: bytes) -> bytes | None:
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        for _key, bdict in opsblocks._iter_block_dict(pdf.pages[0].obj):
            sh = bdict.get(Name("/shadow"))
            return None if sh is None else bytes(sh.unparse())
    raise AssertionError("no block written")


# ── loading ────────────────────────────────────────────────────────────────
def test_a_document_from_before_shadows_loads_without_one():
    doc = Document.model_validate_json(PRE_SHADOW)
    assert doc.blocks[0].shadow is None and doc.blocks[0].shadow_of is None


def test_a_shadow_without_the_new_fields_gets_their_defaults():
    doc = Document.model_validate_json(PRE_BLUR)
    s = doc.blocks[0].shadow
    assert s.blur == 0.0 and s.source_detail is None
    assert (s.offset_x, s.offset_y, s.opacity, s.confidence) == (1.5, 2.0, 1.0, 0.93)
    assert doc.blocks[1].shadow_of == "name"


@pytest.mark.parametrize("raw", [PRE_SHADOW, PRE_BLUR], ids=["pre_shadow", "pre_blur"])
def test_old_documents_resave_and_reload_unchanged(raw):
    doc = Document.model_validate_json(raw)
    again = Document.model_validate_json(doc.model_dump_json())
    assert again == doc
    assert again.model_dump_json() == doc.model_dump_json()


def test_a_negative_blur_is_rejected():
    bad = json.loads(PRE_BLUR)
    bad["blocks"][0]["shadow"]["blur"] = -1
    with pytest.raises(ValueError):
        Document.model_validate_json(json.dumps(bad))


# ── export ─────────────────────────────────────────────────────────────────
def test_an_old_document_exports_the_same_shadow_bytes():
    doc = Document.model_validate_json(PRE_BLUR)
    out = blocks_mod.inject_blocks(_blank_page(), doc.blocks, [PAGE_H])
    assert _shadow_bytes(out) == BEFORE_SHADOW_EXPORT


def test_blur_is_not_exported_and_is_logged(caplog):
    doc = Document.model_validate_json(PRE_BLUR)
    doc.blocks[0].shadow = doc.blocks[0].shadow.model_copy(
        update={"blur": 0.36, "source_detail": "illustrator"})
    with caplog.at_level(logging.INFO, logger="pdfblock.blocks"):
        out = blocks_mod.inject_blocks(_blank_page(), doc.blocks, [PAGE_H])
    assert _shadow_bytes(out) == BEFORE_SHADOW_EXPORT
    logged = [r.getMessage() for r in caplog.records if r.name == "pdfblock.blocks"
              and "blur" in r.getMessage()]
    assert len(logged) == 1 and "Name" in logged[0]


def test_a_sharp_shadow_logs_nothing_about_blur(caplog):
    doc = Document.model_validate_json(PRE_BLUR)
    with caplog.at_level(logging.INFO, logger="pdfblock.blocks"):
        blocks_mod.inject_blocks(_blank_page(), doc.blocks, [PAGE_H])
    assert not [r for r in caplog.records if r.name == "pdfblock.blocks" and "blur" in r.getMessage()]


def test_ops_read_back_is_sharp_and_marked_ops():
    doc = Document.model_validate_json(PRE_BLUR)
    doc.blocks[0].shadow = doc.blocks[0].shadow.model_copy(update={"blur": 2.0})
    out = blocks_mod.inject_blocks(_blank_page(), doc.blocks, [PAGE_H])
    page_box = PageBox(media=[0.0, 0.0, PAGE_W, PAGE_H], width_pt=PAGE_W, height_pt=PAGE_H)
    (back,) = opsblocks.read_pdflib_blocks(out, [page_box])
    assert back.shadow.blur == 0.0 and back.shadow.source_detail == "ops"
    assert (back.shadow.offset_x, back.shadow.offset_y) == pytest.approx((1.5, 2.0))


# ── saving from an old client ──────────────────────────────────────────────
@pytest.fixture()
def store(monkeypatch):
    docs: dict = {}
    monkeypatch.setattr(api.jobstore, "get_document", lambda doc_id: docs.get(doc_id))
    monkeypatch.setattr(api.jobstore, "save_document", lambda doc: docs.__setitem__(doc.id, doc))
    monkeypatch.setattr(api.rebuild_substrate, "delay", lambda doc_id: None)
    return docs


def _stored_with_blur(docs) -> Document:
    doc = Document.model_validate_json(PRE_BLUR)
    doc.blocks[0].shadow = doc.blocks[0].shadow.model_copy(
        update={"blur": 0.36, "source_detail": "illustrator"})
    docs[doc.id] = doc
    return doc


def test_an_old_client_save_keeps_the_stored_blur_and_source(store):
    _stored_with_blur(store)
    body = json.loads(PRE_BLUR)  # an old client sends the shadow without blur/source_detail
    body["blocks"][0]["shadow"]["offset_x"] = 3.0  # … while editing something else on it
    api.save_blocks("old1", api.SaveBlocksReq.model_validate({"blocks": body["blocks"]}))
    s = store["old1"].blocks[0].shadow
    assert s.blur == 0.36 and s.source_detail == "illustrator" and s.offset_x == 3.0


def test_a_new_client_save_can_clear_the_blur(store):
    _stored_with_blur(store)
    body = json.loads(PRE_BLUR)
    body["blocks"][0]["shadow"].update({"blur": 0.0, "source_detail": None})
    api.save_blocks("old1", api.SaveBlocksReq.model_validate({"blocks": body["blocks"]}))
    s = store["old1"].blocks[0].shadow
    assert s.blur == 0.0 and s.source_detail is None


def test_an_old_documents_shadow_layer_heals_to_its_origin_on_save(store):
    # a stored layer that an older editor let staff drag off its text, with no origin_rect yet
    doc = Document.model_validate_json(PRE_BLUR)
    store[doc.id] = doc
    body = json.loads(PRE_BLUR)
    body["blocks"][1]["rect"] = {"x": 90, "y": 40, "w": 150, "h": 24}
    api.save_blocks(doc.id, api.SaveBlocksReq.model_validate({"blocks": body["blocks"]}))
    layer = store[doc.id].blocks[1]
    assert (layer.rect.x, layer.rect.y) == (51.5, 82.0)
    assert layer.origin_rect == layer.rect
