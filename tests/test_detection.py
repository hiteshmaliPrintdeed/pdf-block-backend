"""Detection on ordinary PDFs: one field per piece of information, its font and alignment, and pictures that
stay artwork until staff say otherwise. Every PDF is drawn here; fonts are reportlab's built-in ones."""

from __future__ import annotations

import io

import numpy as np
import pikepdf
import pypdfium2 as pdfium
import pytest
from fastapi import HTTPException
from PIL import Image
from pdfblock import api, blocks, contacts, fontmatch, fontresolve, jobstore, ocr, processing, storage, tasks
from pdfblock.contracts import DetectedBlock, Document, FontAsset, Rect
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

W, H = 252.0, 144.0
MAIL, WEB = "jane@example.com", "www.example.com"


def pdf(*texts, pictures=(), extra=None) -> bytes:
    """One card. A text is (x, baseline from the top, words[, font[, size[, render mode]]])."""
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(W, H), pageCompression=0)
    for img, x, y, w, h in pictures:
        c.drawImage(ImageReader(img), x, H - y - h, w, h)
    for x, y, words, *rest in texts:
        font, size, mode = (*rest, *("Times-Roman", 8, 0)[len(rest):])
        t = c.beginText(x, H - y)
        t.setFont(font, size)
        t.setTextRenderMode(mode)
        t.textOut(words)
        c.drawText(t)
    if extra:
        extra(c)
    c.save()
    return buf.getvalue()


def width(words: str, font="Times-Roman", size=8) -> float:
    return pdfmetrics.stringWidth(words, font, size)


def fields(data: bytes, **kw) -> list[DetectedBlock]:
    return [b for b in processing.detect_blocks(data, **kw)[0] if b.exported]


def texts(data: bytes) -> list[str]:
    return [b.text for b in fields(data)]


def picture(colour=(200, 30, 30), size=(120, 60)) -> Image.Image:
    return Image.new("RGB", size, colour)


def pixels(data: bytes, page=0) -> np.ndarray:
    return np.asarray(pdfium.PdfDocument(data)[page].render(scale=2).to_pil().convert("RGB")).astype(int)


def page_text(data: bytes) -> str:
    return pdfium.PdfDocument(data)[0].get_textpage().get_text_bounded()


def clean(data: bytes, found: list[DetectedBlock]) -> bytes:
    return blocks.clean_placeholders(data, found, processing.analyze(data)[1])[0]


# ── one field per piece of information ──────────────────────────────────────
@pytest.mark.parametrize("line, parts", [
    (f"{MAIL} {WEB}", [MAIL, WEB]),
    (f"{WEB} | {MAIL}", [WEB, MAIL]),
    ("Phone: 740-555-0191 Fax: 740-555-0923", ["Phone: 740-555-0191", "Fax: 740-555-0923"]),
    ("740.555.0191 / 740.555.0192", ["740.555.0191", "740.555.0192"]),
    (f"1 Main St | 740-555-0191 | {MAIL}", ["1 Main St", "740-555-0191", MAIL]),
    (f"Write to {MAIL} or see {WEB} for more", None),
    ("100 Main Street | Columbia, KY 42728", None),
    ("Toll Free: 800-555-6643", None),
    ("Jane Q. Example, Ph.D.", None),
])
def test_a_line_is_split_between_contact_details_only(line, parts):
    assert [line[a:b] for a, b in contacts.split_spans(line)] == (parts or [])
    assert texts(pdf((20, 100, line))) == (parts or [line])


def test_split_fields_lie_where_their_letters_are_and_each_removes_only_its_own():
    data = pdf((20, 100, f"{MAIL} {WEB}"))
    mail, web = fields(data)
    assert mail.rect.x == pytest.approx(20, abs=1)
    assert web.rect.x == pytest.approx(20 + width(f"{MAIL} "), abs=1)
    assert mail.rect.x + mail.rect.w < web.rect.x
    web.exported = False
    assert page_text(clean(data, [mail, web])).strip() == WEB


def test_the_mark_between_two_fields_stays_printed():
    data = pdf((20, 100, f"{MAIL} | {WEB}"))
    assert page_text(clean(data, fields(data))).strip() == "|"


def test_a_gap_starts_a_new_field_but_spaced_letters_stay_one_word():
    gap = 8 * 1.9
    assert texts(pdf((20, 50, MAIL), (20 + width(MAIL) + gap, 50, "Ashland, KY 41101"))) == [MAIL, "Ashland, KY 41101"]
    spaced = [(20 + i * 20, 50, ch) for i, ch in enumerate("JOHNSON")]
    assert len(texts(pdf(*spaced))) == 1


def test_an_address_broken_onto_the_next_line_is_one_field_and_removed_whole():
    data = pdf((20, 60, "jane.example@example.co"), (20, 69, "m"), (20, 90, "Service Manager"))
    mail, title = fields(data)
    assert mail.text == "jane.example@example.com"
    assert len(mail.extra_origin_rects) == 1
    assert page_text(clean(data, [mail, title])).strip() == ""
    title.exported = False
    assert page_text(clean(data, [mail, title])).strip() == "Service Manager"


@pytest.mark.parametrize("below", ["Mobile", "M", "sales"])
def test_a_line_below_an_address_is_not_taken_for_its_end(below):
    assert MAIL in texts(pdf((20, 60, MAIL), (20, 69, below)))


def test_invisible_text_is_no_field():
    assert texts(pdf((20, 60, "Jane Example"), (20, 130, "Powered by something", "Helvetica", 1, 3))) == ["Jane Example"]


@pytest.mark.parametrize("font", ["Times-Roman", "Times-BoldItalic", "Helvetica", "Helvetica-BoldOblique", "Courier-Bold"])
def test_letters_of_a_built_in_font_are_found_although_the_pdf_gives_no_widths(font):
    """Such a PDF is how reportlab writes one. With guessed widths the cleanup missed letters."""
    data = pdf((20, 40, "Wilhelmina Millimeter", font), (20 + width("Wilhelmina Millimeter", font) + 14, 40, "lilt", font))
    found = fields(data)
    found[1].exported = False
    assert page_text(clean(data, found)).strip() == "lilt"


# ── alignment ───────────────────────────────────────────────────────────────
def test_every_field_gets_its_own_alignment():
    right = W - 15
    data = pdf((W / 2 - width("Jane Example") / 2, 30, "Jane Example"),
               (15, 60, "Phone: 740-555-0191"), (15, 70, "Fax: 740-555-0923"),
               (right - width("100 Main Street"), 60, "100 Main Street"),
               (right - width("Columbia, KY 42728"), 70, "Columbia, KY 42728"))
    assert {b.text: b.align for b in fields(data)} == {
        "Jane Example": "center", "Phone: 740-555-0191": "left", "Fax: 740-555-0923": "left",
        "100 Main Street": "right", "Columbia, KY 42728": "right"}


def test_a_lone_field_keeps_to_its_side_of_the_page():
    assert [b.align for b in fields(pdf((12, 60, "Jane")))] == ["left"]
    assert [b.align for b in fields(pdf((W - 12 - width("Jane"), 60, "Jane")))] == ["right"]


def test_the_halves_of_a_split_line_grow_away_from_each_other():
    assert [b.align for b in fields(pdf((20, 100, f"{MAIL} {WEB}")))] == ["right", "left"]


# ── fonts ───────────────────────────────────────────────────────────────────
def renamed(data: bytes, name: str) -> bytes:
    """The PDF with its (only) used font under another name, its letter widths written out."""
    out = pikepdf.open(io.BytesIO(data))
    for font in out.pages[0].Resources.Font.values():
        real = str(font.BaseFont).lstrip("/")
        if real == "Helvetica" and len(out.pages[0].Resources.Font) > 1:
            continue        # reportlab always lists it
        font.Widths = pikepdf.Array([int(pdfmetrics.getFont(real).widths[c]) for c in range(32, 127)])
        font.FirstChar, font.LastChar, font.BaseFont = 32, 126, pikepdf.Name("/" + name)
    buf = io.BytesIO()
    out.save(buf)
    return buf.getvalue()


def test_each_field_names_its_own_font_on_a_page_with_several():
    data = pdf((20, 40, "Jane Example", "Times-Bold", 12), (20, 60, "Service Manager", "Courier"))
    assert {b.text: b.font for b in fields(data)} == {"Jane Example": "Times-Bold", "Service Manager": "Courier"}


@pytest.mark.parametrize("font, expected", [("Times-Bold", "TimesNewRomanPS-BoldMT"), ("Times-Roman", "TimesNewRomanPSMT"),
                                            ("Helvetica-Bold", "Arial-BoldMT")])
def test_a_made_up_font_name_is_replaced_by_the_font_with_the_same_letter_widths(font, expected):
    (b,) = fields(renamed(pdf((20, 40, "Jane Example, Manager", font, 12)), "AAAAAC+OTS-derived-font"))
    assert b.font == expected


def test_a_font_that_fits_nothing_keeps_its_name_and_the_library_is_asked_first():
    widths = {c: 300.0 + 7 * i for i, c in enumerate("JaneExmplMgr")}
    assert fontmatch.identify(widths) is None
    assert fontmatch.identify(widths, lambda: {"House-Font": dict(widths), "Other": {c: 900.0 for c in widths}}) == "House-Font"
    assert fontmatch.identify(widths, lambda: {"A": dict(widths), "B": dict(widths)}) is None   # two fit: no guess
    assert fontmatch.identify(dict(list(widths.items())[:3])) is None
    (b,) = fields(renamed(pdf((20, 40, "Jane Example", "Courier", 12)), "AAAAAC+OTS-derived-font"))
    assert b.font == "OTS-derived-font"


def test_a_real_font_name_is_never_second_guessed():
    (b,) = fields(renamed(pdf((20, 40, "Jane Example, Manager", "Times-Bold", 12)), "HouseSerif-Bold"))
    assert b.font == "HouseSerif-Bold"


def _doc(found: list[DetectedBlock], **kw) -> Document:
    return Document(id="d", filename="card.pdf", kind="pdf", input_key="in", normalized_key="norm", blocks=found, **kw)


def _font(**kw) -> FontAsset:
    return FontAsset(**{"id": "f1", "family": "Times New Roman", "style": "Bold", "key": "font", "source": "upload", **kw})


@pytest.fixture
def any_font_covers(monkeypatch):
    monkeypatch.setattr(fontresolve.fonts_mod, "validate_stored_font", lambda data, chars=None: (True, []))
    monkeypatch.setattr(api, "validate_stored_font", lambda data, chars=None: (True, []))
    monkeypatch.setattr(fontresolve.fonts_mod, "font_coverage", lambda data, chars: (True, []))


def test_a_recognised_font_is_asked_for_by_its_everyday_name_and_found_under_it(any_font_covers):
    data = renamed(pdf((20, 40, "Jane Example, Manager", "Times-Bold", 12)), "OTS-derived-font")
    doc = _doc(fields(data))
    (req,) = fontresolve.resolve_requirements(doc, data, [], lambda f: b"")
    assert (req.display_name, req.status) == ("Times New Roman Bold", "missing")
    (req,) = fontresolve.resolve_requirements(doc, data, [_font()], lambda f: b"")
    assert (req.status, req.font_id) == ("satisfied", "f1")
    (req,) = fontresolve.resolve_requirements(doc, data, [_font(style="Regular")], lambda f: b"")
    assert req.status == "missing"


def test_a_font_assigned_by_hand_survives_checking_the_fonts_again(any_font_covers):
    data = renamed(pdf((20, 40, "Jane Example", "Courier", 12)), "HouseMono")
    doc, library = _doc(fields(data)), [_font(family="Other", style="Regular")]
    doc.font_requirements = fontresolve.resolve_requirements(doc, data, library, lambda f: b"x")
    assert doc.font_requirements[0].status == "missing"
    doc.font_requirements[0].font_id, doc.font_requirements[0].assigned = "f1", True
    for _ in range(2):
        doc.font_requirements = fontresolve.resolve_requirements(doc, data, library, lambda f: b"x")
    assert (doc.font_requirements[0].status, doc.font_requirements[0].font_id) == ("satisfied", "f1")
    assert fontresolve.build_font_set(doc, data, library, lambda f: b"x") == {"HouseMono": b"x"}
    (req,) = fontresolve.resolve_requirements(doc, data, [], lambda f: b"x")        # deleted from the library
    assert req.status == "missing"


def test_an_exported_field_without_a_font_blocks_until_one_is_picked():
    data = pdf((20, 40, "Jane"))
    found = fields(data)
    found[0].font = None
    (req,) = fontresolve.resolve_requirements(_doc(found), data, [], lambda f: b"")
    assert (req.key, req.status, req.block_ids) == (fontresolve.NO_FONT_KEY, "missing", [found[0].id])


# ── pictures ────────────────────────────────────────────────────────────────
def _picture_card():
    data = pdf((70, 50, "Jane Example"), (20, 120, MAIL), pictures=[(picture(), 60, 20, 100, 50)])
    return data, processing.detect_blocks(data)[0]


def test_a_picture_is_listed_but_stays_in_the_artwork():
    data, found = _picture_card()
    (pic,) = [b for b in found if b.kind == "image"]
    assert (pic.exported, pic.editable) == (False, True)
    assert tuple(pixels(clean(data, found))[60, 300]) == (200, 30, 30)


def test_a_picture_switched_on_leaves_the_artwork_and_the_text_over_it_stays():
    data, found = _picture_card()
    for b in found:
        b.exported = b.kind == "image"
    out = clean(data, found)
    assert page_text(out) == page_text(data)
    assert tuple(pixels(out)[60, 300]) == (255, 255, 255)
    (pic,) = [b for b in found if b.exported]
    assert not pic.requires_review and blocks.ARTWORK_BENEATH not in pic.issues


def test_artwork_hidden_behind_a_picture_is_pointed_out():
    stripes = Image.fromarray(np.tile(np.array([[0, 255]], dtype=np.uint8).repeat(10, 1), (80, 6)))
    data = pdf((20, 120, MAIL), pictures=[(stripes, 0, 0, W, H), (picture(), 60, 20, 100, 50)])
    found = processing.detect_blocks(data)[0]
    (pic,) = [b for b in found if b.kind == "image"]
    pic.exported = True
    clean(data, found)
    assert blocks.ARTWORK_BENEATH in pic.issues and not pic.requires_review
    pic.exported = False
    clean(data, found)
    assert blocks.ARTWORK_BENEATH not in pic.issues


def test_a_picture_that_cannot_be_taken_out_is_flagged_until_switched_off():
    def twice(c):
        c.beginForm("logo")
        c.drawImage(ImageReader(picture()), 0, 0, 60, 40)
        c.endForm()
        for x in (20, 120):
            c.saveState()
            c.translate(x, 60)
            c.doForm("logo")
            c.restoreState()
    data = pdf((20, 130, MAIL), extra=twice)
    found = processing.detect_blocks(data)[0]
    pics = [b for b in found if b.kind == "image"]
    assert pics
    pics[0].exported = True
    clean(data, found)
    assert pics[0].requires_review and pics[0].review_reasons
    pics[0].exported = False
    clean(data, found)
    assert not pics[0].requires_review and not pics[0].review_reasons


def test_an_ops_image_block_is_read_back():
    data, found = _picture_card()
    for b in found:
        b.exported = True
    again = processing.detect_blocks(blocks.inject_blocks(clean(data, found), found, [H]))[0]
    assert sorted((b.kind, b.name, b.exported) for b in again) == sorted((b.kind, b.name, True) for b in found)
    only = [b for b in found if b.kind == "image"]
    again = processing.detect_blocks(blocks.inject_blocks(data, only, [H]))[0]
    assert [b.exported for b in again if b.kind == "image"] == [True]       # and not listed a second time
    assert {b.text for b in again if b.kind == "text"} == {"Jane Example", MAIL}


# ── text inside pictures ────────────────────────────────────────────────────
def _baked(words="DEALER", cmyk_inverted=False) -> bytes:
    """A card whose full-page picture shows words."""
    c = io.BytesIO()
    canvas = Canvas(c, pagesize=(W, H))
    canvas.setFont("Helvetica-Bold", 20)
    canvas.drawString(60, H - 50, words)
    canvas.save()
    img = pdfium.PdfDocument(c.getvalue())[0].render(scale=4).to_pil().convert("RGB")
    data = pdf((20, 120, MAIL), pictures=[(img, 0, 0, W, H)])
    if not cmyk_inverted:
        return data
    jpg = io.BytesIO()
    img.convert("CMYK").save(jpg, "JPEG", quality=95)
    out = pikepdf.open(io.BytesIO(data))
    (xo,) = [x for x in out.pages[0].Resources.XObject.values()]
    xo.write(jpg.getvalue(), filter=pikepdf.Name.DCTDecode)
    xo.ColorSpace, xo.Decode = pikepdf.Name.DeviceCMYK, pikepdf.Array([1, 0] * 4)
    buf = io.BytesIO()
    out.save(buf)
    return buf.getvalue()


@pytest.fixture
def reader(monkeypatch):
    """Stands in for the OCR engine: it reads the word and, as it would, the live text too."""
    r = Rect(x=60, y=34, w=86, h=18)
    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "recover_page_text", lambda *a: [
        ocr.OcrLine("DEALER", r.x, r.y, r.w, r.h, 18, 0.9), ocr.OcrLine(MAIL, 20, 113, 60, 9, 8, 0.9)])
    return r


def test_text_in_a_picture_is_not_read_on_its_own(reader):
    assert texts(_baked()) == [MAIL]
    assert processing.picture_pages(_baked()) == [0]
    assert processing.picture_pages(pdf((20, 40, "Jane"))) == []


def test_text_found_on_request_is_added_switched_off(reader):
    data = _baked()
    found = processing.detect_blocks(data)[0]
    (new,) = processing.find_picture_text(data, found, 150, 0.4)
    assert (new.text, new.source, new.exported, new.requires_review) == ("DEALER", "ocr", False, False)
    assert processing.find_picture_text(data, [*found, new], 150, 0.4) == []        # asking twice adds nothing


@pytest.mark.parametrize("inverted", [False, True])
def test_switched_on_picture_text_is_erased_from_the_picture(reader, inverted):
    data = _baked(cmyk_inverted=inverted)
    found = processing.detect_blocks(data)[0]
    (new,) = processing.find_picture_text(data, found, 150, 0.4)
    assert pixels(data)[72:100, 120:280].min() < 60
    new.exported, new.content_role, new.protected = True, "dynamic_text", False
    after = pixels(clean(data, [new]))
    assert not new.requires_review
    assert after[72:100, 120:280].min() > 200
    assert np.abs(after - pixels(data))[120:].max() < 12        # nothing else changed


def test_picture_text_that_cannot_be_erased_blocks_generate(reader, monkeypatch):
    data = _baked()
    (new,) = processing.find_picture_text(data, [], 150, 0.4)[:1]
    new.exported, new.protected = True, False
    monkeypatch.setattr(blocks.imageio, "support_reason", lambda xo: "unsupported")
    clean(data, [new])
    assert new.requires_review


# ── through the API ─────────────────────────────────────────────────────────
class _Now:
    def __init__(self, fn):
        self.delay = fn


@pytest.fixture
def server(monkeypatch):
    docs, files = {}, {}
    monkeypatch.setattr(storage, "get_bytes", files.__getitem__)
    monkeypatch.setattr(storage, "put_bytes", lambda key, data, *_a: files.__setitem__(key, data))
    monkeypatch.setattr(storage, "presigned_get", lambda key: key)
    monkeypatch.setattr(jobstore, "get_document", lambda i: docs[i].model_copy(deep=True) if i in docs else None)
    monkeypatch.setattr(jobstore, "save_document", lambda d: docs.__setitem__(d.id, d.model_copy(deep=True)))
    library = []
    monkeypatch.setattr(jobstore, "list_fonts", lambda: library)
    monkeypatch.setattr(jobstore, "get_font", lambda i: next((f for f in library if f.id == i), None))
    monkeypatch.setattr(api, "rebuild_substrate", _Now(tasks.rebuild_substrate))

    def upload(data: bytes) -> Document:
        files["in"] = data
        docs["d"] = Document(id="d", filename="card.pdf", kind="pdf", input_key="in")
        tasks.process_document("d")
        assert docs["d"].status == "ready", docs["d"].error
        return docs["d"]
    upload.docs, upload.library, upload.files = docs, library, files
    return upload


def test_find_text_keeps_the_edits_and_exports_nothing(server, reader):
    doc = server(_baked())
    edited = doc.blocks[0].model_copy(update={"text": "changed", "rect": Rect(x=1, y=2, w=60, h=9)})
    api.save_blocks("d", api.SaveBlocksReq(blocks=[edited]))
    view = api.find_text("d")
    assert view["text_found"] == 1
    assert [(b["text"], b["exported"]) for b in view["blocks"]] == [("changed", True), ("DEALER", False)]


def test_find_text_says_why_it_cannot_run(server, monkeypatch):
    with pytest.raises(HTTPException) as e:
        api.find_text("nope")
    assert e.value.status_code == 404
    server(_baked())
    monkeypatch.setattr(ocr, "available", lambda: False)
    with pytest.raises(HTTPException) as e:
        api.find_text("d")
    assert e.value.status_code == 503


def test_saving_keeps_where_a_broken_address_was_printed(server):
    doc = server(pdf((20, 60, "jane.example@example.co"), (20, 69, "m")))
    sent = doc.blocks[0].model_copy(update={"extra_origin_rects": []})
    api.save_blocks("d", api.SaveBlocksReq(blocks=[sent]))
    assert len(server.docs["d"].blocks[0].extra_origin_rects) == 1


def test_resetting_a_picture_switches_it_off_again(server):
    doc = server(_picture_card()[0])
    (pic,) = [b for b in doc.blocks if b.kind == "image"]
    api.reclassify_block("d", pic.id, api.ReclassifyReq(content_role="dynamic_image"))
    assert [b.exported for b in server.docs["d"].blocks if b.id == pic.id] == [True]
    api.reset_block("d", pic.id)
    assert [b.exported for b in server.docs["d"].blocks if b.id == pic.id] == [False]


def test_picking_a_font_for_fields_without_one(server, any_font_covers):
    doc = server(pdf((20, 40, "Jane Example")))
    server.library.append(_font(postscript_name="House-Bold"))
    server.files["font"] = b"x"
    api.save_blocks("d", api.SaveBlocksReq(blocks=[doc.blocks[0].model_copy(update={"font": None})]))
    assert not api.resolve_document_fonts("d")["fonts_ready"]
    view = api.assign_document_font("d", fontresolve.NO_FONT_KEY, api.AssignFontReq(font_id="f1"))
    assert view["fonts_ready"] and view["blocks"][0]["font"] == "House-Bold"


def test_an_edit_made_while_the_artwork_is_cleaned_is_not_lost(server, monkeypatch):
    doc = server(_picture_card()[0])
    real = tasks._build_substrate

    def slow(d, cfg):
        out = real(d, cfg)
        now = jobstore.get_document("d")
        now.blocks[0].text = "typed meanwhile"
        jobstore.save_document(now)
        return out
    monkeypatch.setattr(tasks, "_build_substrate", slow)
    tasks.rebuild_substrate("d")
    assert server.docs["d"].blocks[0].text == "typed meanwhile"
    assert doc.blocks[0].id == server.docs["d"].blocks[0].id
