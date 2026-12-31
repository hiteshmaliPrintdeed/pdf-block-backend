"""The InDesign package .zip, and an IDML's way through the API and the worker."""

from __future__ import annotations

import io
import zipfile

import idmlkit as kit
import pytest
from fastapi import HTTPException
from pdfblock import api, idml, idmlpackage, jobstore, processing, storage, tasks
from test_idml import _text_pdf, layout


# ── reading ─────────────────────────────────────────────────────────────────
def test_a_plain_idml_is_its_own_package():
    data = kit.card()
    pkg = idmlpackage.read_upload(data)
    assert pkg.idml == data and not (pkg.links or pkg.fonts or pkg.pdfs)


def test_package_parts_are_found_and_clutter_is_ignored():
    pkg = idmlpackage.read_upload(kit.zipped({
        "Card/Card.idml": b"I", "Card/Other.pdf": b"P2", "Card/card.pdf": b"P1", "Card/Card.indd": b"D",
        "Card/Links/Logo.PDF": b"L", "Card/Links/Pic.JPG": b"J", "Card/Document fonts/A.ttf": b"F",
        "__MACOSX/Card/._Card.idml": b"x", "Card/._Card.idml": b"x", "../evil.ttf": b"x", "/abs.ttf": b"x",
    }))
    assert pkg.idml == b"I"
    assert pkg.links == {"logo.pdf": b"L", "pic.jpg": b"J"}
    assert pkg.fonts == {"A.ttf": b"F"}
    assert pkg.pdfs == [("card.pdf", b"P1"), ("Other.pdf", b"P2")]      # the one named like the IDML first


@pytest.mark.parametrize("files, message", [
    ({"a.txt": b""}, "no .idml"),
    ({"Card.indd": b""}, "Include IDML"),
    ({"a/A.idml": b"", "a/B.idml": b""}, "more than one"),
])
def test_unusable_packages_say_why(files, message):
    with pytest.raises(idmlpackage.InvalidPackage, match=message):
        idmlpackage.read_upload(kit.zipped(files))


def test_a_package_too_large_unpacked_is_refused(monkeypatch):
    monkeypatch.setattr(idmlpackage, "_MAX_FILE_BYTES", 10)
    with pytest.raises(idmlpackage.InvalidPackage, match="too large"):
        idmlpackage.read_upload(kit.zipped({"A.idml": b"x" * 11}))
    with pytest.raises(idmlpackage.InvalidPackage):
        idmlpackage.read_upload(b"not a zip")


# ── through the API and worker ──────────────────────────────────────────────
class _Now:
    """Stands in for a Celery task: ``delay`` runs it at once."""

    def __init__(self, fn):
        self.delay = fn


@pytest.fixture
def app(monkeypatch):
    files, docs, fonts, exports = {}, {}, {}, {}
    monkeypatch.setattr(storage, "put_bytes", lambda k, d, *_a: files.__setitem__(k, d))
    monkeypatch.setattr(storage, "get_bytes", files.__getitem__)
    monkeypatch.setattr(storage, "exists", files.__contains__)
    for name in ("presigned_put", "presigned_get"):
        monkeypatch.setattr(storage, name, lambda k, *_a, **_k: k)
    monkeypatch.setattr(jobstore, "save_document", lambda d: docs.__setitem__(d.id, d.model_dump_json()))
    monkeypatch.setattr(jobstore, "get_document",
                        lambda i: api.Document.model_validate_json(docs[i]) if i in docs else None)
    monkeypatch.setattr(jobstore, "save_font", lambda f: fonts.__setitem__(f.id, f))
    monkeypatch.setattr(jobstore, "list_fonts", lambda: list(fonts.values()))
    monkeypatch.setattr(jobstore, "save_export", lambda j: exports.__setitem__(j.id, j))
    monkeypatch.setattr(jobstore, "get_export", exports.get)
    for name in ("process_document", "export_document", "rebuild_substrate"):
        monkeypatch.setattr(api, name, _Now(getattr(tasks, name)))

    class App:
        pass

    def upload(name, data):
        r = api.create_document(api.CreateDocumentReq(filename=name))
        files[r["upload"]["url"]] = data
        api.document_ingested(r["document_id"])
        return jobstore.get_document(r["document_id"])

    def attach(doc_id, data):
        files[api.create_artwork_pdf(doc_id)["upload"]["url"]] = data
        return api.register_artwork_pdf(doc_id)

    App.files, App.fonts, App.exports = files, fonts, exports
    App.upload, App.attach = staticmethod(upload), staticmethod(attach)
    return App


FONT = {"Card/Document fonts/Vera.ttf": (kit.FONT_DIR / "Vera.ttf").read_bytes()}


def _pdf() -> bytes:
    return _text_pdf(layout(kit.card()))


def test_a_missing_picture_blocks_generate_until_the_pdf_is_attached(app):
    doc = app.upload("card.zip", kit.zipped({"Card/Card.idml": kit.card(), **FONT}))
    assert (doc.kind, doc.status, doc.missing_links) == ("idml", "ready", ["Logo A.eps"])
    with pytest.raises(HTTPException) as e:
        api.start_export(doc.id)
    assert e.value.status_code == 409
    assert [b["name"] for b in e.value.detail["blocked"]] == ["Logo A.eps"]

    app.attach(doc.id, _pdf())
    doc = jobstore.get_document(doc.id)
    assert doc.status == "ready" and doc.artwork_pdf_key and doc.missing_links == []
    assert {b.font for b in doc.blocks if b.exported} == {kit.PS}
    job = app.exports[api.start_export(doc.id)["job_id"]]
    assert job.status == "ready", job.error


def test_a_pdf_that_does_not_match_leaves_the_document_alone(app):
    doc = app.upload("card.idml", kit.card())
    before = jobstore.get_document(doc.id)
    other = _text_pdf(layout(kit.build([kit.page(y=0)] * 2)))
    for data in (other, b"%PDF-broken"):
        with pytest.raises(HTTPException) as e:
            app.attach(doc.id, data)
        assert e.value.status_code == 422 and "PDF not used" in e.value.detail
    assert jobstore.get_document(doc.id) == before


def test_the_packages_pdf_is_used_and_its_fonts_are_added_once(app):
    data = kit.zipped({"Card/Card.idml": kit.card(), "Card/Card.pdf": _pdf(), **FONT})
    doc = app.upload("card.zip", data)
    assert doc.artwork_pdf_key and doc.missing_links == [] and doc.fonts_ready
    app.upload("card.zip", data)
    assert len(app.fonts) == 1


def test_a_package_pdf_that_does_not_match_is_ignored_with_a_warning(app):
    other = _text_pdf(layout(kit.build([kit.page(y=0)] * 2)))
    doc = app.upload("card.zip", kit.zipped({"Card.idml": kit.card(), "Card.pdf": other, **FONT}))
    assert doc.artwork_pdf_key is None and doc.missing_links == ["Logo A.eps"]
    assert any("Card.pdf was not used" in w for w in doc.warnings)


def test_an_exported_card_has_no_marker_and_no_old_text(app):
    doc = app.upload("card.zip", kit.zipped({"Card.idml": kit.card(logo=False), **FONT}))
    doc.blocks[0].rect.x += 30
    api.save_blocks(doc.id, api.SaveBlocksReq(blocks=doc.blocks))
    job = app.exports[api.start_export(doc.id)["job_id"]]
    assert job.status == "ready", job.error
    with zipfile.ZipFile(io.BytesIO(app.files[job.result_key])) as z:
        out = z.read(next(n for n in z.namelist() if n.endswith("_block.pdf")))
    bare = idml.render_pdf(layout(kit.card(logo=False, text="")))
    assert processing.render_page_png(out, 0, 72)[0] == processing.render_page_png(bare, 0, 72)[0]


def test_fixed_text_without_its_font_blocks_the_export(app):
    doc = app.upload("card.idml", kit.card(logo=False))
    for b in doc.blocks:
        b.exported = b.editable = False
    api.save_blocks(doc.id, api.SaveBlocksReq(blocks=doc.blocks))
    job = app.exports[api.start_export(doc.id)["job_id"]]
    assert job.status == "blocked"
    assert [b.name for b in job.blocked] == [kit.PS]


def test_a_document_from_before_source_refs_asks_for_a_new_upload(app):
    doc = app.upload("card.zip", kit.zipped({"Card.idml": kit.card(logo=False), **FONT}))
    for b in doc.blocks:
        b.source_ref = None
    jobstore.save_document(doc)
    job = app.exports[api.start_export(doc.id)["job_id"]]
    assert job.status == "failed" and "upload it again" in job.error


def test_unreadable_uploads_fail_with_the_reason(app):
    doc = app.upload("card.zip", kit.zipped({"Card.indd": b""}))
    assert doc.status == "failed" and "Include IDML" in doc.error


def test_only_an_idml_takes_an_artwork_pdf(app):
    doc = app.upload("card.pdf", _pdf())
    with pytest.raises(HTTPException) as e:
        api.create_artwork_pdf(doc.id)
    assert e.value.status_code == 422
