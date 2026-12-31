"""IDML layout, fields and artwork (pdfblock.idml and its helpers)."""

from __future__ import annotations

import io

import idmlkit as kit
import pikepdf
import pytest
from idmlkit import content, frame, page, para, run, shape
from pdfblock import idml, processing

BASE = "ParagraphStyle/Base"
BOX = (10, 10, 190, 90)


def layout(data: bytes, **links) -> idml.Layout:
    return idml.read_layout(data, idml.Assets(links=links, font=kit.vera))


def one_story(story: str, box=BOX, **kw) -> idml.Layout:
    return layout(kit.build([page(y=0) + frame("t", "a", box)], {"a": story}, **kw))


def texts(lay: idml.Layout) -> list[str]:
    return [b.text for b in idml.detect_blocks(lay)[0]]


def baselines(lay: idml.Layout) -> list[float]:
    return [round(lay.line_matrix(p, ln)[5] + ln.y, 3) for p in lay.pages for ln in p.lines]


def pixel(pdf: bytes, page_no: int, x: float, y: float) -> tuple:
    from PIL import Image

    png, _w, _h = processing.render_page_png(pdf, page_no, 72)
    return Image.open(io.BytesIO(png)).convert("RGB").getpixel((int(x), int(y)))


def is_red(p) -> bool:
    return p[0] > 180 and p[1] < 90 and p[2] < 90


def is_white(p) -> bool:
    return min(p) > 245


# ── styles and text ─────────────────────────────────────────────────────────
def test_values_come_from_run_then_character_style_then_paragraph_style_chain():
    lay = one_story(para(run(content("Jane") + "<Br/>"), AppliedParagraphStyle="ParagraphStyle/Caps")
                    + para(run(content("red"), AppliedCharacterStyle="CharacterStyle/Red", PointSize=7),
                           AppliedParagraphStyle=BASE))
    (a, b), _ = idml.detect_blocks(lay)
    assert (a.text, a.font, a.size, a.align) == ("JANE", kit.PS, 10, "center")   # caps/centre own, rest inherited
    assert (b.text, b.size, b.align) == ("red", 7, "left")
    assert b.color.values != a.color.values


def test_each_line_of_a_frame_is_its_own_field_with_its_own_style():
    blocks, _ = idml.detect_blocks(layout(kit.card()))
    assert [(b.text, b.size) for b in blocks] == [("Jane Doe", 10), ("555-0100", 8)]
    assert all(b.origin_rect == b.rect and b.rect.w == 180 and b.source_ref for b in blocks)
    assert blocks[0].source_ref != blocks[1].source_ref


def test_text_after_an_indesign_marker_is_kept():
    lay = one_story(para(run(content("12 Main St<?ACE 3?> | Springfield")), AppliedParagraphStyle=BASE))
    assert texts(lay) == ["12 Main St | Springfield"]


def test_a_wrapped_paragraph_is_one_field_that_needs_review():
    lay = one_story(para(run(content("one two three four five six seven eight nine ten")),
                         AppliedParagraphStyle=BASE), box=(10, 10, 110, 90))
    assert len(lay.pages[0].lines) > 1
    (b,), _ = idml.detect_blocks(lay)
    assert b.text == "one two three four five six seven eight nine ten"
    assert b.requires_review and b.review_reasons == [idml.WRAPPED_REASON]


def test_baselines_follow_the_leading_and_then_the_baseline_grid():
    story = para(run(content("a") + "<Br/>" + content("b")), AppliedParagraphStyle=BASE)
    first, second = baselines(one_story(story))
    assert second - first == pytest.approx(12)
    grid = '<GridPreference BaselineStart="0" BaselineDivision="15" BaselineGridRelativeOption="TopOfPageOfBaselineGridRelativeOption"/>'
    snapped = para(run(content("a") + "<Br/>" + content("b")), AppliedParagraphStyle=BASE,
                   GridAlignment="AlignBaseline")
    assert baselines(one_story(snapped, grid=grid)) == [30, 45]


def test_a_threaded_story_is_laid_out_once():
    story = para(run(content("a") + "<Br/>" + content("b") + "<Br/>" + content("c")), AppliedParagraphStyle=BASE)
    data = kit.build([page(y=0) + frame("t1", "a", (10, 10, 90, 25), NextTextFrame="t2")
                      + frame("t2", "a", (100, 10, 190, 60), PreviousTextFrame="t1")], {"a": story})
    lay = layout(data)
    assert texts(lay) == ["a", "b", "c"]
    assert [ln.frame for ln in lay.pages[0].lines] == [0, 1, 1]


# ── pages and items ─────────────────────────────────────────────────────────
def test_bleed_is_added_around_the_trim():
    lay = layout(kit.card(bleed=9))
    with pikepdf.open(io.BytesIO(idml.render_pdf(lay))) as pdf:
        p = pdf.pages[0]
        assert [float(v) for v in p.MediaBox] == [0, 0, 218, 118]
        assert [float(v) for v in p.TrimBox] == [9, 9, 209, 109]


def test_group_children_carry_the_groups_transform():
    data = kit.build([page(y=0) + '<Group Self="g" ItemTransform="1 0 0 1 100 50">'
                      + shape("r", (0, 0, 20, 20), move=(10, 10)) + "</Group>"])
    pdf = idml.render_pdf(layout(data))
    assert is_red(pixel(pdf, 0, 120, 70)) and is_white(pixel(pdf, 0, 20, 20)) and is_white(pixel(pdf, 0, 105, 55))


def test_master_items_are_drawn_unless_overridden():
    master = {"m": page("mp") + shape("mr", (0, -50, 20, -30))}
    two = [page("p1", master="m") + "", page("p2", master="m", OverrideList="mr")]
    pdf = idml.render_pdf(layout(kit.build(two, masters=master)))
    assert is_red(pixel(pdf, 0, 10, 10)) and is_white(pixel(pdf, 1, 10, 10))


def test_hidden_layers_and_hidden_items_are_skipped():
    layers = [{"Self": "L1"}, {"Self": "L2", "Visible": "false"}]
    data = kit.build([page(y=0) + shape("a", (0, 0, 20, 20), ItemLayer="L2")
                      + shape("b", (30, 0, 50, 20), Visible="false") + shape("c", (60, 0, 80, 20), ItemLayer="L1")],
                     layers=layers)
    pdf = idml.render_pdf(layout(data))
    assert [is_red(pixel(pdf, 0, x, 10)) for x in (10, 40, 70)] == [False, False, True]


def test_both_pages_of_a_spread_get_their_own_items():
    story = para(run(content("right")), AppliedParagraphStyle=BASE)
    data = kit.build([page("l", x=-200) + page("r", x=0) + shape("a", (-200, -50, -180, -30))
                      + frame("t", "a", (10, -40, 190, 0))], {"a": story})
    lay = layout(data)
    (b,), _ = idml.detect_blocks(lay)
    assert len(lay.pages) == 2 and b.page == 1 and b.rect.x == 10
    pdf = idml.render_pdf(lay)
    assert is_red(pixel(pdf, 0, 10, 10)) and is_white(pixel(pdf, 1, 5, 5))


def test_a_spot_colour_stays_a_separation():
    pdf = idml.render_pdf(layout(kit.build([page(y=0) + shape("a", (0, 0, 20, 20), fill="Color/Brand")])))
    with pikepdf.open(io.BytesIO(pdf)) as doc:
        (space,) = doc.pages[0].Resources.ColorSpace.values()
        assert space[0] == "/Separation" and str(space[1]) == "/PANTONE 321 C"


def test_a_missing_story_does_not_stop_the_import():
    lay = layout(kit.card(drop=("Stories/Story_a.xml",)))
    blocks, warnings = idml.detect_blocks(lay)
    assert blocks == [] and warnings
    assert is_red(pixel(idml.render_pdf(lay), 0, 4, 50))


def test_a_file_that_is_not_idml_is_refused():
    for data in (b"nope", kit.zipped({"a.txt": b"x"})):
        with pytest.raises(idml.InvalidIdml):
            idml.read_layout(data)


# ── pictures ────────────────────────────────────────────────────────────────
def _png(color) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (10, 4), color).save(out, "PNG")
    return out.getvalue()


def test_a_missing_picture_is_named_and_marked_only_for_the_editor():
    lay = layout(kit.card())
    assert lay.missing_links == ["Logo A.eps"]
    assert not is_white(pixel(idml.render_pdf(lay, markers=True), 0, 35, 72))
    assert is_white(pixel(idml.render_pdf(lay), 0, 35, 72))


@pytest.mark.parametrize("kind", ["png", "pdf"])
def test_a_supplied_picture_is_placed_in_its_frame(kind):
    data = _png((255, 0, 0))
    if kind == "pdf":
        data = idml.render_pdf(layout(kit.build([page(y=0) + shape("a", (0, 0, 200, 100))])))
    lay = layout(kit.card(), **{"logo a.eps": data})
    assert lay.missing_links == []
    pdf = idml.render_pdf(lay)
    assert is_red(pixel(pdf, 0, 12, 72)) and is_red(pixel(pdf, 0, 57, 87)) and is_white(pixel(pdf, 0, 70, 80))


def test_an_eps_can_not_be_placed():
    lay = layout(kit.card(), **{"logo a.eps": b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 9 9\n"})
    assert lay.missing_links == ["Logo A.eps"]


# ── background without the fields ───────────────────────────────────────────
def test_excluded_fields_leave_nothing_behind_even_after_a_move():
    lay = layout(kit.card(logo=False))
    blocks, _ = idml.detect_blocks(lay)
    blocks[0].rect.x += 40
    left = idml.render_pdf(lay, exclude={b.source_ref for b in blocks})
    bare = idml.render_pdf(layout(kit.card(logo=False, text="")))
    assert processing.render_page_png(left, 0, 72)[0] == processing.render_page_png(bare, 0, 72)[0]


def test_reposition_moves_only_fields_nobody_moved():
    data = kit.card()
    guess = idml.read_layout(data)                      # without the font, the ascent is an estimate
    blocks, warnings = idml.detect_blocks(guess)
    assert any(w.startswith(idml.APPROXIMATE) for w in warnings)
    blocks[1].rect = blocks[1].rect.model_copy(update={"x": 50})
    exact = layout(data)
    want = [b.rect for b in idml.detect_blocks(exact)[0]]
    assert idml.reposition(exact, blocks)
    assert blocks[0].rect == want[0] and blocks[1].rect.x == 50
    assert [b.origin_rect for b in blocks] == want
    assert not idml.reposition(exact, blocks)


# ── the exported PDF ────────────────────────────────────────────────────────
def _exported(data: bytes):
    pdf = _text_pdf(layout(data))
    return processing.analyze(pdf)[1], processing.detect_blocks(pdf)[0]


def _text_pdf(lay: idml.Layout) -> bytes:
    """The layout with real text (render_pdf draws outlines), as InDesign would export it."""
    from reportlab.pdfgen import canvas

    out = io.BytesIO()
    p = lay.pages[0]
    c = canvas.Canvas(out, pagesize=(p.width, p.height))
    for pg in lay.pages:
        for ln in pg.lines:
            c.setFont("Helvetica", ln.style.size)
            c.drawString(ln.x, p.height - ln.y, ln.text)
        c.showPage()
    c.save()
    return out.getvalue()


def test_the_exported_pdf_matches_and_gets_the_exact_styles():
    lay = layout(kit.card())
    pages, blocks = _exported(kit.card())
    assert idml.match_pdf(lay, blocks, pages) is None
    assert idml.apply_to_pdf_blocks(lay, blocks, pages) == 2
    want = {b.text: b for b in idml.detect_blocks(lay)[0]}
    for b in blocks:
        assert (b.font, b.size, b.rect) == (kit.PS, want[b.text].size, want[b.text].rect)
        assert b.origin_rect.w < b.rect.w               # cleanup keeps to the PDF's own ink


def test_a_pdf_of_another_document_is_refused():
    lay = layout(kit.card())
    pages, blocks = _exported(kit.card())
    assert "page(s)" in idml.match_pdf(lay, blocks, pages * 2)
    big = [pages[0].model_copy(update={"width_pt": 300, "media": [0, 0, 300, 100], "trim": None})]
    assert "size" in idml.match_pdf(lay, blocks, big)
    pages2, blocks2 = _exported(kit.card(text=para(run(content("Somebody Else")), AppliedParagraphStyle=BASE)))
    assert "text differs" in idml.match_pdf(lay, blocks2, pages2)
