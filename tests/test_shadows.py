"""Shadow detection and cleanup (Track B): pairing a baked drop shadow with the text it shadows.

Synthetic one-page PDFs are built in-test with pikepdf content streams (soft rasters by
``softshadow``). Covers the High path (vector copy, translucent copy, ImageMask stencil, soft raster
measured by shape: offset, blur, palette colour, straight-down and glow), the Medium path (nothing
erased, copy flagged ``possible_shadow``, disabled suggestion on the parent) with the attach/dismiss
action and its endpoint, Illustrator effect values refining but never promoting a pair, ``save_blocks``
pinning absorbed shadow layers, and every negative that must stay separate artwork.

Run by the user (manual-test mode).
"""

from __future__ import annotations

import io
import zlib

import numpy as np
import pikepdf
import pytest
from fastapi import HTTPException
from pikepdf import Dictionary, Name
from pydantic import ValidationError

from pdfblock import analysis, api, processing, shadows
from pdfblock import blocks as blocks_mod
from pdfblock.aieffects import AiDropShadow
from pdfblock.contracts import DetectedBlock, Document, Rect, TextShadow
from softshadow import SIZE, soft_shadow_pdf

PAGE_W, PAGE_H = 300.0, 200.0


# ── synthetic PDFs ──────────────────────────────────────────────────────────
def _pdf(content: bytes, xobjects: dict | None = None) -> bytes:
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(PAGE_W, PAGE_H))
    regular = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
    bold = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1,
                                        BaseFont=Name("/Helvetica-Bold")))
    res = Dictionary(Font=Dictionary(F1=regular, F2=bold),
                     ExtGState=Dictionary(GS1=Dictionary(ca=0.5)))
    if xobjects:
        res[Name.XObject] = Dictionary({"/" + k: v(pdf) for k, v in xobjects.items()})
    page.obj.Resources = res
    page.obj.Contents = pdf.make_stream(content)
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


def _text(fill: bytes, x: float, y: float, words: bytes = b"Name Here", font: bytes = b"F1",
          size: float = 24) -> bytes:
    return (fill + b" BT /" + font + b" " + str(size).encode() + b" Tf "
            + f"{x} {y}".encode() + b" Td (" + words + b") Tj ET\n")


BLACK = _text(b"0 g", 50, 100)  # the field: black "Name Here", 24 pt, baseline (50, 100)


def _detect(data: bytes):
    blocks, _ = processing.detect_blocks(data, enable_ocr=False)
    return blocks


def _parent_and_copy(blocks):
    texts = [b for b in blocks if b.kind == "text"]
    parent = next(b for b in texts if b.shadow is not None) if any(b.shadow for b in texts) else None
    copy = next((b for b in blocks if b.shadow_of is not None), None)
    return parent, copy


def _substrate(data: bytes, blocks) -> bytes:
    _, pages = processing.analyze(data)
    out, _ = blocks_mod.clean_placeholders(data, blocks, pages)
    return out


def _fills_left(pdf_bytes: bytes) -> set:
    return {g.fill_rgb for g in analysis.analyze_structure(pdf_bytes).glyph_runs}


def _assert_untouched_pair(blocks):
    """Negative: both layers stay as detection produced them — no shadow, no text_shadow, no flag."""
    texts = [b for b in blocks if b.kind == "text"]
    assert all(b.shadow is None for b in texts)
    assert all(b.content_role != "text_shadow" and b.shadow_of is None for b in blocks)
    assert all(shadows.REVIEW_REASON not in b.review_reasons for b in blocks)


# ── B1: paint state on the structure ────────────────────────────────────────
def test_glyph_runs_record_fill_alpha_and_paint_order():
    data = _pdf(b"q /GS1 gs " + _text(b"0.6 g", 52, 98, b"Ab") + b"Q " + _text(b"0 0 1 rg", 50, 100, b"Ab"))
    runs = analysis.analyze_structure(data).glyph_runs
    assert [g.fill_rgb for g in runs] == [(0.6, 0.6, 0.6)] * 2 + [(0.0, 0.0, 1.0)] * 2
    assert [g.fill_alpha for g in runs] == [0.5, 0.5, 1.0, 1.0]
    assert [g.paint_order for g in runs] == sorted(g.paint_order for g in runs)
    assert runs[0].font_size == pytest.approx(24.0)


def test_cmyk_fill_is_recorded_as_rgb():
    runs = analysis.analyze_structure(_pdf(_text(b"0 0 0 1 k", 50, 100, b"A"))).glyph_runs
    assert runs[0].fill_rgb == (0.0, 0.0, 0.0)


# ── positive: High absorbs ──────────────────────────────────────────────────
def test_grey_offset_copy_painted_first_is_absorbed():
    data = _pdf(_text(b"0.6 g", 52, 98) + BLACK)
    blocks = _detect(data)
    parent, copy = _parent_and_copy(blocks)

    assert parent.text == "Name Here" and copy.text == "Name Here"
    assert parent.content_role == "dynamic_text" and parent.exported
    s = parent.shadow
    assert s.enabled and s.source == "detected" and s.confidence >= shadows.HIGH
    assert (s.offset_x, s.offset_y) == pytest.approx((2.0, 2.0), abs=0.05)  # right 2, down 2
    assert s.color.values == pytest.approx([0.6, 0.6, 0.6], abs=0.01)
    assert s.opacity == pytest.approx(1.0)

    assert copy.content_role == "text_shadow" and copy.shadow_of == parent.id
    assert not copy.editable and not copy.exported and not copy.requires_review
    assert copy.origin_rect is not None


def test_absorbed_copy_is_absent_from_the_substrate():
    data = _pdf(_text(b"0.6 g", 52, 98) + BLACK)
    blocks = _detect(data)
    _, copy = _parent_and_copy(blocks)
    sub = _substrate(data, blocks)
    assert _fills_left(sub) == set()
    assert copy.cleanup == "remove"
    # raster: nothing but white inside the copy's own rect
    png, _w, _h = processing.render_page_png(sub, 0, 72)
    from PIL import Image

    img = Image.open(io.BytesIO(png)).convert("L")
    r = copy.origin_rect
    crop = img.crop((int(r.x), int(r.y), int(r.x + r.w), int(r.y + r.h)))
    assert min(crop.getdata()) > 250


def test_translucent_copy_carries_its_alpha():
    data = _pdf(b"q /GS1 gs " + _text(b"0 g", 52, 98) + b"Q " + _text(b"0 0 1 rg", 50, 100))
    parent, copy = _parent_and_copy(_detect(data))
    assert parent.shadow.enabled
    assert parent.shadow.opacity == pytest.approx(0.5, abs=0.01)
    assert parent.shadow.color.values == pytest.approx([0.0, 0.0, 0.0], abs=0.01)
    assert copy.content_role == "text_shadow"


def test_two_fields_with_the_same_shadow_are_both_absorbed():
    data = _pdf(_text(b"0.6 g", 52, 98) + BLACK
                + _text(b"0.6 g", 52, 48, b"Title Here") + _text(b"0 g", 50, 50, b"Title Here"))
    blocks = _detect(data)
    parents = [b for b in blocks if b.shadow is not None]
    assert len(parents) == 2 and all(p.shadow.enabled for p in parents)
    assert sum(1 for b in blocks if b.content_role == "text_shadow") == 2


def _text_rect():
    return _detect(_pdf(BLACK))[0].rect


def _stencil_pdf(dx: float, dy: float, *, after: bool = False) -> bytes:
    """A solo-form (hard) ImageMask stencil the size of the text's box, offset by (dx right, dy down)
    points."""
    r = _text_rect()
    w, h = 16, 4

    def image(pdf):
        return pdf.make_stream(zlib.compress(bytes(2 * h)), Type=Name.XObject, Subtype=Name.Image,
                               Width=w, Height=h, ImageMask=True, BitsPerComponent=1,
                               Filter=Name.FlateDecode)

    x, y = r.x + dx, PAGE_H - (r.y + r.h) - dy

    def form(pdf):
        return pdf.make_stream(f"q {r.w} 0 0 {r.h} {x} {y} cm /Im1 Do Q".encode(), Type=Name.XObject,
                               Subtype=Name.Form, BBox=[0, 0, PAGE_W, PAGE_H],
                               Resources=Dictionary(XObject=Dictionary(Im1=image(pdf))))

    stencil = b"q 0.4 g /Fm1 Do Q\n"
    return _pdf(BLACK + stencil if after else stencil + BLACK, {"Fm1": form})


def test_imagemask_stencil_shadow_is_absorbed_and_erased():
    data = _stencil_pdf(2, 2)
    blocks = _detect(data)
    parent, copy = _parent_and_copy(blocks)
    assert copy.kind == "image" and copy.content_role == "text_shadow"
    assert copy.shadow_of == parent.id and not copy.exported and not copy.editable
    assert parent.shadow.enabled and parent.shadow.confidence >= shadows.HIGH
    assert parent.shadow.color.values == pytest.approx([0.4, 0.4, 0.4], abs=0.01)  # the stencil's fill
    assert (parent.shadow.offset_x, parent.shadow.offset_y) == pytest.approx((2.0, 2.0), abs=0.05)
    sub = _substrate(data, blocks)
    st = analysis.analyze_structure(sub)
    assert st.image_paints == [] and st.glyph_runs == []


def test_soft_mask_stencil_shadow_takes_its_mask_opacity():
    data = soft_shadow_pdf(1.0, 1.0, 0.0, opacity=0.5)
    parent, copy = _parent_and_copy(_detect(data))
    assert copy.content_role == "text_shadow"
    assert parent.shadow.enabled
    assert parent.shadow.opacity == pytest.approx(128 / 255, abs=0.01)


def test_zero_offset_stencil_is_the_texts_own_rendering_and_dropped_as_before():
    blocks = _detect(_stencil_pdf(0, 0))
    assert [b.kind for b in blocks] == ["text"]
    assert blocks[0].shadow is None


# ── medium: suggested, nothing erased ──────────────────────────────────────
MEDIUM_PDF = _text(b"0.6 g", 56, 94) + BLACK  # offset 6 pt = 0.25 × size: plausible, not certain


def test_medium_copy_is_flagged_and_the_parent_holds_a_disabled_suggestion():
    blocks = _detect(_pdf(MEDIUM_PDF))
    parent, copy = _parent_and_copy(blocks)
    s = parent.shadow
    assert not s.enabled and s.source == "detected"
    assert shadows.MEDIUM <= s.confidence < shadows.HIGH
    assert (s.offset_x, s.offset_y) == pytest.approx((6.0, 6.0), abs=0.05)
    assert copy.shadow_of == parent.id
    assert copy.requires_review and shadows.REVIEW_REASON in copy.review_reasons
    assert copy.content_role == "dynamic_text"   # keeps its role …
    assert not copy.exported                    # … but stays artwork (never erased while open)


def test_medium_copy_is_not_erased_by_its_parents_cleanup():
    data = _pdf(MEDIUM_PDF)
    blocks = _detect(data)
    assert _fills_left(_substrate(data, blocks)) == {(0.6, 0.6, 0.6)}


def test_medium_copy_blocks_export_only_while_it_overlaps_an_exported_field():
    blocks = _detect(_pdf(MEDIUM_PDF))
    parent, copy = _parent_and_copy(blocks)
    assert shadows.review_blocks_export(copy, blocks)
    parent.exported = False
    assert not shadows.review_blocks_export(copy, blocks)


def _medium_doc():
    data = _pdf(MEDIUM_PDF)
    blocks = _detect(data)
    _, pages = processing.analyze(data)
    return data, Document(id="doc1", filename="m.pdf", kind="pdf", input_key="k", blocks=blocks,
                          pages=pages)


def test_attach_promotes_the_suggestion_to_the_high_path():
    data, doc = _medium_doc()
    parent, copy = _parent_and_copy(doc.blocks)
    assert shadows.apply_shadow_action(doc, parent.id, "attach") is True
    assert parent.shadow.enabled and parent.shadow.source == "detected"
    assert parent.shadow.confidence >= shadows.HIGH
    assert copy.content_role == "text_shadow" and copy.shadow_of == parent.id
    assert not copy.editable and not copy.exported
    assert not copy.requires_review and shadows.REVIEW_REASON not in copy.review_reasons
    assert parent.id in {b.shadow_of for b in doc.blocks if b.id in shadows.shadow_cleanup_ids(doc.blocks)}
    assert _fills_left(_substrate(data, doc.blocks)) == set()


def test_attach_accepts_the_copy_id():
    _, doc = _medium_doc()
    parent, copy = _parent_and_copy(doc.blocks)
    assert shadows.apply_shadow_action(doc, copy.id, "attach") is True
    assert parent.shadow.enabled


def test_dismiss_keeps_the_copy_as_artwork_and_drops_the_suggestion():
    data, doc = _medium_doc()
    parent, copy = _parent_and_copy(doc.blocks)
    assert shadows.apply_shadow_action(doc, parent.id, "dismiss") is False  # nothing erased either way
    assert parent.shadow is None
    assert copy.shadow_of is None
    assert not copy.requires_review and shadows.REVIEW_REASON not in copy.review_reasons
    assert not copy.exported
    assert _fills_left(_substrate(data, doc.blocks)) == {(0.6, 0.6, 0.6)}


def test_dismiss_keeps_other_review_reasons():
    _, doc = _medium_doc()
    parent, copy = _parent_and_copy(doc.blocks)
    copy.review_reasons.append("outlined_text_review")
    shadows.apply_shadow_action(doc, parent.id, "dismiss")
    assert copy.requires_review and copy.review_reasons == ["outlined_text_review"]


def test_actions_reject_unknown_block_action_and_nothing_to_resolve():
    _, doc = _medium_doc()
    parent, _copy = _parent_and_copy(doc.blocks)
    with pytest.raises(KeyError):
        shadows.apply_shadow_action(doc, "nope", "attach")
    with pytest.raises(ValueError):
        shadows.apply_shadow_action(doc, parent.id, "explode")
    shadows.apply_shadow_action(doc, parent.id, "dismiss")
    with pytest.raises(LookupError):
        shadows.apply_shadow_action(doc, parent.id, "attach")


# ── the endpoint ───────────────────────────────────────────────────────────
@pytest.fixture()
def store(monkeypatch):
    docs: dict = {}
    rebuilds: list = []
    monkeypatch.setattr(api.jobstore, "get_document", lambda doc_id: docs.get(doc_id))
    monkeypatch.setattr(api.jobstore, "save_document", lambda doc: docs.__setitem__(doc.id, doc))
    monkeypatch.setattr(api.storage, "presigned_get", lambda key: f"http://x/{key}")
    monkeypatch.setattr(api.rebuild_substrate, "delay", lambda doc_id: rebuilds.append(doc_id))
    return docs, rebuilds


def test_shadow_endpoint_attach_rebuilds_the_substrate(store):
    docs, rebuilds = store
    _, doc = _medium_doc()
    doc.substrate_key = "documents/doc1/substrate.pdf"
    docs[doc.id] = doc
    parent, copy = _parent_and_copy(doc.blocks)
    view = api.resolve_block_shadow(doc.id, parent.id, api.ShadowActionReq(action="attach"))
    by_id = {b["id"]: b for b in view["blocks"]}
    assert by_id[parent.id]["shadow"]["enabled"] is True
    assert by_id[copy.id]["content_role"] == "text_shadow"
    assert by_id[copy.id]["requires_review"] is False
    assert "possible_shadow" not in by_id[copy.id]["review_reasons"]
    assert rebuilds == [doc.id] and docs[doc.id].substrate_key is None


def test_shadow_endpoint_dismiss_does_not_rebuild(store):
    docs, rebuilds = store
    _, doc = _medium_doc()
    doc.substrate_key = "documents/doc1/substrate.pdf"
    docs[doc.id] = doc
    parent, copy = _parent_and_copy(doc.blocks)
    view = api.resolve_block_shadow(doc.id, parent.id, api.ShadowActionReq(action="dismiss"))
    by_id = {b["id"]: b for b in view["blocks"]}
    assert by_id[parent.id]["shadow"] is None
    assert by_id[copy.id]["shadow_of"] is None and by_id[copy.id]["requires_review"] is False
    assert rebuilds == [] and docs[doc.id].substrate_key == "documents/doc1/substrate.pdf"


def test_shadow_endpoint_errors(store):
    docs, _ = store
    _, doc = _medium_doc()
    docs[doc.id] = doc
    parent, _copy = _parent_and_copy(doc.blocks)
    with pytest.raises(HTTPException) as e404:
        api.resolve_block_shadow(doc.id, "missing", api.ShadowActionReq(action="attach"))
    assert e404.value.status_code == 404
    with pytest.raises(HTTPException) as edoc:
        api.resolve_block_shadow("nodoc", parent.id, api.ShadowActionReq(action="attach"))
    assert edoc.value.status_code == 404
    with pytest.raises(ValidationError):  # FastAPI answers 422 for this body
        api.ShadowActionReq(action="explode")
    api.resolve_block_shadow(doc.id, parent.id, api.ShadowActionReq(action="dismiss"))
    with pytest.raises(HTTPException) as e409:
        api.resolve_block_shadow(doc.id, parent.id, api.ShadowActionReq(action="attach"))
    assert e409.value.status_code == 409


def test_cleanup_signature_changes_when_a_shadows_parent_export_toggles():
    blocks = _detect(_pdf(_text(b"0.6 g", 52, 98) + BLACK))
    parent, _copy = _parent_and_copy(blocks)
    before = api._cleanup_signature(blocks)
    parent.exported = False
    assert api._cleanup_signature(blocks) != before


# ── negatives: separate artwork, nothing absorbed ──────────────────────────
@pytest.mark.parametrize("content", [
    _text(b"0.6 g", 60, 90) + BLACK,                     # large offset (> 0.35 × size)
    _text(b"0.6 g", 53, 100) + BLACK,                    # offset on one axis only
    _text(b"0.6 g", 52, 98, size=20) + BLACK,            # different size
    _text(b"0.6 g", 52, 98, font=b"F2") + BLACK,         # different weight/font
    _text(b"1 0 0 rg", 52, 98) + BLACK,                  # saturated, different hue (echo effect)
    _text(b"0.95 g", 52, 98) + BLACK,                    # brighter near-white copy (highlight)
], ids=["large_offset", "one_axis", "different_size", "different_font", "other_hue", "brighter"])
def test_design_like_copies_stay_separate(content):
    blocks = _detect(_pdf(content))
    _assert_untouched_pair(blocks)
    assert sum(1 for b in blocks if b.kind == "text" and b.exported) == 2


def test_stencil_painted_on_top_of_the_text_is_not_a_shadow():
    blocks = _detect(_stencil_pdf(2, 2, after=True))
    _assert_untouched_pair(blocks)


def test_same_words_repeated_as_a_pattern_are_not_a_shadow():
    words = b"SALE"
    content = (_text(b"0.6 g", 52, 98, words) + _text(b"0.6 g", 180, 100, words)
               + _text(b"0.6 g", 50, 40, words) + _text(b"0.6 g", 180, 40, words)
               + _text(b"0 g", 50, 100, words))
    _assert_untouched_pair(_detect(_pdf(content)))


def test_two_copies_where_neither_is_an_exported_field_are_not_paired():
    data = _pdf(_text(b"0.6 g", 52, 98) + BLACK)
    blocks = _detect(data)
    for b in blocks:  # rewind detection's decision, then make both static artwork
        b.shadow = None
        b.shadow_of = None
        b.content_role = "static_text"
        b.exported = False
        b.editable = False
    structure = analysis.analyze_structure(data)
    assert shadows.attach_shadows(blocks, structure, [PAGE_H]) == set()
    _assert_untouched_pair(blocks)


def test_a_document_without_copies_is_unchanged():
    blocks = _detect(_pdf(BLACK))
    assert len(blocks) == 1 and blocks[0].shadow is None and blocks[0].shadow_of is None


# ── soft raster shadows: measured by shape (Illustrator's rasterized Drop Shadow) ───────────────
def _soft(data: bytes):
    blocks = _detect(data)
    parent, copy = _parent_and_copy(blocks)
    return blocks, parent, copy


def test_soft_shadow_offset_is_measured_within_a_tenth_of_a_point():
    _, parent, copy = _soft(soft_shadow_pdf(0.75, 1.25, 0.5))
    s = parent.shadow
    assert s.enabled and s.confidence >= shadows.HIGH and s.source_detail == "measured"
    assert (s.offset_x, s.offset_y) == pytest.approx((0.75, 1.25), abs=0.1)
    assert copy.kind == "image" and copy.content_role == "text_shadow" and copy.shadow_of == parent.id


@pytest.mark.parametrize("sigma", [0.5, 1.0, 1.5])
def test_soft_shadow_blur_is_fitted_within_a_quarter(sigma):
    _, parent, _copy = _soft(soft_shadow_pdf(1.0, 1.0, sigma))
    assert parent.shadow.blur == pytest.approx(sigma * shadows._BLUR_PER_SIGMA, rel=0.25)


def test_soft_shadow_colour_comes_from_its_indexed_palette():
    _, parent, _copy = _soft(soft_shadow_pdf(1.0, 1.0, 0.5, cmyk=(0.0, 1.0, 1.0, 0.5)))
    assert parent.shadow.color.values == pytest.approx([0.5, 0.0, 0.0], abs=0.01)


def test_straight_down_soft_shadow_is_high():
    _, parent, copy = _soft(soft_shadow_pdf(0.0, 1.5, 0.5))
    s = parent.shadow
    assert s.enabled and s.confidence >= shadows.HIGH
    assert (s.offset_x, s.offset_y) == pytest.approx((0.0, 1.5), abs=0.1)
    assert copy.content_role == "text_shadow"


def test_zero_offset_soft_glow_is_high():
    _, parent, copy = _soft(soft_shadow_pdf(0.0, 0.0, 1.5))
    s = parent.shadow
    assert s.enabled and s.confidence >= shadows.HIGH
    assert (s.offset_x, s.offset_y) == pytest.approx((0.0, 0.0), abs=0.1)
    assert s.blur >= shadows._GLOW_MIN_BLUR * SIZE
    assert copy.content_role == "text_shadow"


def test_sharp_zero_offset_soft_raster_is_the_texts_own_rendering():
    blocks = _detect(soft_shadow_pdf(0.0, 0.0, 0.0))
    assert [b.kind for b in blocks] == ["text"] and blocks[0].shadow is None


def test_hard_stencil_offset_on_one_axis_is_still_vetoed():
    blocks = _detect(_stencil_pdf(0, 2))
    assert [b.kind for b in blocks] == ["text"] and blocks[0].shadow is None


def test_soft_raster_that_is_not_the_texts_shape_is_low():
    blocks = _detect(soft_shadow_pdf(1.0, 1.0, 0.5, uniform=True))
    assert [b.kind for b in blocks] == ["text"] and blocks[0].shadow is None


# ── Illustrator effect values: refine, never promote ───────────────────────
def _with_effects(monkeypatch, effects):
    monkeypatch.setattr(processing.aieffects, "read_drop_shadows", lambda _data: list(effects))


def test_a_matching_illustrator_effect_sets_exact_values_without_changing_the_score(monkeypatch):
    data = soft_shadow_pdf(1.0, 1.0, 0.5)
    _with_effects(monkeypatch, [])
    _, measured, _ = _soft(data)
    effect = AiDropShadow(horz=0.9, vert=1.05, opacity=0.7, blur=0.45, rgb=(0.1, 0.1, 0.1))
    _with_effects(monkeypatch, [AiDropShadow(horz=9.0, vert=9.0, opacity=0.5, blur=8.0), effect])
    _, parent, copy = _soft(data)
    s = parent.shadow
    assert s.source_detail == "illustrator" and s.enabled
    assert (s.offset_x, s.offset_y, s.blur, s.opacity) == (0.9, 1.05, 0.45, 0.7)
    assert s.color.values == pytest.approx([0.1, 0.1, 0.1])
    assert s.confidence == measured.shadow.confidence
    assert copy.content_role == "text_shadow"


def test_an_illustrator_effect_that_does_not_fit_is_ignored(monkeypatch):
    _with_effects(monkeypatch, [AiDropShadow(horz=8.0, vert=-8.0, opacity=0.5, blur=0.5)])
    _, parent, _copy = _soft(soft_shadow_pdf(1.0, 1.0, 0.5))
    assert parent.shadow.source_detail == "measured"
    assert (parent.shadow.offset_x, parent.shadow.offset_y) == pytest.approx((1.0, 1.0), abs=0.1)


def test_an_illustrator_effect_never_promotes_a_medium_pair(monkeypatch):
    # a plausible but imperfect soft raster: moderate offset (0.25 × size) and a middling shape match
    monkeypatch.setattr(shadows, "_measure_soft",
                        lambda *_args: shadows._Measure(offset=(6.0, 6.0), corr=0.6, blur=0.5))
    _with_effects(monkeypatch, [AiDropShadow(horz=6.0, vert=6.0, opacity=0.8, blur=0.5)])
    data = soft_shadow_pdf(6.0, 6.0, 0.5)
    blocks, parent, copy = _soft(data)
    s = parent.shadow
    assert not s.enabled and shadows.MEDIUM <= s.confidence < shadows.HIGH
    assert s.source_detail == "illustrator" and (s.offset_x, s.offset_y) == (6.0, 6.0)
    assert copy.content_role == "decoration" and copy.shadow_of == parent.id
    assert shadows.REVIEW_REASON in copy.review_reasons
    assert copy.id not in shadows.shadow_cleanup_ids(blocks)


# ── a Medium candidate is never erased or hidden ───────────────────────────
def test_medium_candidate_stays_visible_and_unerased():
    data = _pdf(MEDIUM_PDF)
    blocks = _detect(data)
    parent, copy = _parent_and_copy(blocks)
    assert copy.content_role != "text_shadow" and copy.shadow_of == parent.id
    assert shadows.REVIEW_REASON in copy.review_reasons
    assert copy.id not in shadows.shadow_cleanup_ids(blocks)
    assert _fills_left(_substrate(data, blocks)) == {(0.6, 0.6, 0.6)}


def test_a_flagged_candidate_stored_as_text_shadow_is_still_not_erased():
    data = _pdf(MEDIUM_PDF)
    blocks = _detect(data)
    _parent, copy = _parent_and_copy(blocks)
    copy.content_role = "text_shadow"  # e.g. written by an older client, still flagged for review
    assert copy.id not in shadows.shadow_cleanup_ids(blocks)
    assert _fills_left(_substrate(data, blocks)) == {(0.6, 0.6, 0.6)}


# ── save_blocks pins absorbed shadow layers ────────────────────────────────
def _doc_of(data: bytes, doc_id: str) -> Document:
    blocks = _detect(data)
    _, pages = processing.analyze(data)
    return Document(id=doc_id, filename="s.pdf", kind="pdf", input_key="k", blocks=blocks, pages=pages)


def _moved(b, dx: float = 40.0, dy: float = 30.0):
    r = b.rect
    out = b.model_copy(deep=True)
    out.rect = Rect(x=r.x + dx, y=r.y + dy, w=r.w, h=r.h)
    out.origin_rect = Rect(x=r.x + dx, y=r.y + dy, w=r.w, h=r.h)
    return out


def test_save_blocks_keeps_an_absorbed_shadow_layer_at_its_origin(store):
    docs, _ = store
    doc = _doc_of(soft_shadow_pdf(1.0, 1.0, 0.5), "soft1")
    docs[doc.id] = doc
    parent, copy = _parent_and_copy(doc.blocks)
    origin = copy.origin_rect
    sent = [_moved(b) if b.id in (copy.id, parent.id) else b for b in doc.blocks]
    api.save_blocks(doc.id, api.SaveBlocksReq(blocks=sent))
    saved = {b.id: b for b in docs[doc.id].blocks}
    assert saved[copy.id].rect == origin and saved[copy.id].origin_rect == origin
    assert saved[parent.id].rect.x == pytest.approx(parent.rect.x + 40.0)  # the field itself moves


def test_save_blocks_lets_a_possible_shadow_move(store):
    docs, _ = store
    doc = _doc_of(_pdf(MEDIUM_PDF), "med1")
    docs[doc.id] = doc
    _parent, copy = _parent_and_copy(doc.blocks)
    sent = [_moved(b) if b.id == copy.id else b for b in doc.blocks]
    api.save_blocks(doc.id, api.SaveBlocksReq(blocks=sent))
    saved = next(b for b in docs[doc.id].blocks if b.id == copy.id)
    assert saved.rect.x == pytest.approx(copy.rect.x + 40.0)


# ── offsets measured by shape, not by centre of ink ─────────────────────────
def test_uneven_ink_along_the_line_does_not_move_the_offset():
    """The raster fades from left to right: its centre of ink moves, its shape's place doesn't."""
    data = soft_shadow_pdf(0.5, 0.5, 0.5)
    blocks = _detect(data)
    parent, _ = _parent_and_copy(blocks)
    structure = analysis.analyze_structure(data)
    ip = next(p for p in structure.image_paints if p.has_smask)
    ip.smask = ip.smask * np.linspace(1.0, 0.8, ip.smask.shape[1], dtype=np.float32)
    pages = shadows._TextOnlyPages(data)
    try:
        m = shadows._measure_soft(ip, structure.glyphs_for_page(0), analysis.block_rect_dev(parent, PAGE_H),
                                  SIZE, pages)
    finally:
        pages.close()
    assert m.offset == pytest.approx((0.5, 0.5), abs=0.1) and m.corr >= shadows._CORR_HIGH


def _measured(*offsets, blur=0.36, pixel=0.24, rgb=(0.0, 0.0, 0.0)) -> list:
    """Soft pairs of separate fields on one page, measured at ``offsets``."""
    pairs = []
    for i, offset in enumerate(offsets):
        parent = DetectedBlock(id=f"p{i}", name=f"p{i}", kind="text", page=0, rect=Rect(x=0, y=30 * i, w=90, h=9))
        layer = shadows._Layer(rect=(0, 30 * i, 90, 30 * i + 9), size=9.0, font=None, rgb=rgb, soft=True)
        pairs.append(shadows._Pair(kind="stencil", parent=parent, copy=None, p=layer, c=layer,
                                   measure=shadows._Measure(offset=offset, corr=0.97, blur=blur, pixel=pixel)))
    return pairs


def test_one_effect_baked_a_pixel_apart_shares_its_median_offset():
    pairs = _measured((0.34, 0.26), (0.29, 0.10), (0.32, 0.27), (0.36, 0.12))
    shadows._agree_on_offsets(pairs)
    assert {p.offset for p in pairs} == {(0.33, 0.19)}


def test_different_shadows_on_a_page_keep_their_own_offsets():
    pairs = _measured((0.3, 0.3), (0.4, 0.4), (1.5, 1.5)) + _measured((0.3, 0.3), rgb=(0.8, 0.0, 0.0))
    shadows._agree_on_offsets(pairs)
    assert [p.offset for p in pairs] == [(0.35, 0.35), (0.35, 0.35), (1.5, 1.5), (0.3, 0.3)]


# ── OPS pages: the artwork tells what the block doesn't ─────────────────────
def _ops_soft(offset) -> tuple:
    """The soft-shadowed text under an embedded OPS field whose stored shadow has ``offset`` (None: none)."""
    data = soft_shadow_pdf(1.0, 1.25, 0.5)
    field = next(b for b in _detect(data) if b.kind == "text")
    field.shadow = None if offset is None else TextShadow(offset_x=offset[0], offset_y=offset[1], opacity=1.0)
    data = blocks_mod.inject_blocks(data, [field], [PAGE_H])
    return data, _detect(data)


@pytest.mark.parametrize("stored", [None, (0.0, 0.0)])
def test_an_ops_field_without_an_offset_takes_it_from_the_artwork(stored):
    data, blocks = _ops_soft(stored)
    parent, copy = _parent_and_copy(blocks)
    assert parent.shadow.source_detail == "measured" and parent.shadow.enabled
    assert (parent.shadow.offset_x, parent.shadow.offset_y) == pytest.approx((1.0, 1.25), abs=0.1)
    assert copy.kind == "image" and copy.content_role == "text_shadow"
    left = analysis.analyze_structure(_substrate(data, blocks))
    assert not left.image_paints  # the baked shadow is erased with its text


def test_an_ops_shadow_with_an_offset_is_kept_as_stored():
    _, blocks = _ops_soft((2.0, 3.0))
    assert [b.kind for b in blocks] == ["text"]
    s = blocks[0].shadow
    assert (s.offset_x, s.offset_y, s.source_detail) == (2.0, 3.0, "ops")


def test_a_zero_ops_offset_stays_when_the_artwork_has_no_shadow():
    data = _pdf(BLACK)
    field = _detect(data)[0]
    field.shadow = TextShadow(offset_x=0.0, offset_y=0.0, opacity=1.0)
    blocks = _detect(blocks_mod.inject_blocks(data, [field], [PAGE_H]))
    s = blocks[0].shadow
    assert len(blocks) == 1 and (s.offset_x, s.offset_y, s.source_detail) == (0.0, 0.0, "ops")


# ── shadows from the matching .ai file ──────────────────────────────────────
def _source_doc(store, monkeypatch, source: bytes, shadow=None):
    """A stripped PDF (no text left) with one OPS field where the .ai has its text; ``source`` uploaded."""
    docs, _ = store
    placed = next(b for b in _detect(soft_shadow_pdf(1.0, 1.25, 0.5)) if b.kind == "text")
    field = DetectedBlock(id="f1", name="Name", kind="text", page=0, rect=Rect(x=0, y=0, w=50, h=10),
                          origin_rect=placed.rect, exported=True, shadow=shadow)  # moved by staff since
    _, pages = processing.analyze(_pdf(b""))
    doc = Document(id="d1", filename="s.pdf", kind="pdf", input_key="k", status="ready", blocks=[field],
                   pages=pages, block_pdf_key="old.pdf")
    docs[doc.id] = doc
    monkeypatch.setattr(api.storage, "presigned_put", lambda key: f"http://put/{key}")
    monkeypatch.setattr(api.storage, "get_bytes", lambda key: source)
    return doc


def _attach(name: str = "My card (1).ai"):
    created = api.create_shadow_source("d1", api.ShadowSourceReq(filename=name))
    return created["upload"]["url"], api.register_shadow_source("d1")


def test_the_ai_files_shadow_lands_on_the_field_over_its_text(store, monkeypatch):
    zero = TextShadow(offset_x=0, offset_y=0, opacity=1.0, source="detected", source_detail="ops")
    doc = _source_doc(store, monkeypatch, soft_shadow_pdf(1.0, 1.25, 0.5), zero)
    url, view = _attach()
    assert url == "http://put/documents/d1/shadow_source/My_card_1_.ai"
    assert view["shadow_match"] == {"matched": 1, "updated": 1}
    s = store[0]["d1"].blocks[0].shadow
    assert (s.offset_x, s.offset_y) == pytest.approx((1.0, 1.25), abs=0.1) and s.enabled
    assert store[0]["d1"].block_pdf_key is None and doc.blocks[0].rect.x == 0


def test_a_staff_shadow_survives_the_ai_file(store, monkeypatch):
    mine = TextShadow(offset_x=5, offset_y=6)
    _source_doc(store, monkeypatch, soft_shadow_pdf(1.0, 1.25, 0.5), mine)
    _, view = _attach()
    assert view["shadow_match"] == {"matched": 1, "updated": 0}
    assert store[0]["d1"].blocks[0].shadow == mine


def test_a_switched_off_shadow_gets_the_values_but_stays_off(store, monkeypatch):
    off = TextShadow(enabled=False, offset_x=0, offset_y=0, source="detected", source_detail="ops")
    _source_doc(store, monkeypatch, soft_shadow_pdf(1.0, 1.25, 0.5), off)
    _attach()
    s = store[0]["d1"].blocks[0].shadow
    assert s.offset_x == pytest.approx(1.0, abs=0.1) and not s.enabled


def test_an_ai_file_without_shadows_or_with_text_elsewhere_changes_nothing(store, monkeypatch):
    for source, matched in ((_pdf(BLACK), 1), (_pdf(_text(b"0 g", 50, 30)), 0)):
        _source_doc(store, monkeypatch, source)
        _, view = _attach()
        assert view["shadow_match"] == {"matched": matched, "updated": 0}
        assert store[0]["d1"].blocks[0].shadow is None and store[0]["d1"].block_pdf_key == "old.pdf"


def test_an_ai_file_that_does_not_fit_is_refused(store, monkeypatch):
    other = pikepdf.new()
    other.add_blank_page(page_size=(PAGE_W + 20, PAGE_H))
    buf = io.BytesIO()
    other.save(buf)
    for source in (buf.getvalue(), b"%!PS-Adobe legacy ai", b"%PDF-1.6 broken"):
        _source_doc(store, monkeypatch, source)
        with pytest.raises(HTTPException) as e:
            _attach()
        assert e.value.status_code == 422 and store[0]["d1"].blocks[0].shadow is None


def test_only_a_pdf_takes_an_ai_file(store, monkeypatch):
    doc = _source_doc(store, monkeypatch, b"")
    with pytest.raises(HTTPException) as not_ai:
        api.create_shadow_source("d1", api.ShadowSourceReq(filename="card.pdf"))
    with pytest.raises(HTTPException) as none_yet:
        api.register_shadow_source("d1")
    doc.kind = "ai"
    with pytest.raises(HTTPException) as not_pdf:
        api.create_shadow_source("d1", api.ShadowSourceReq(filename="card.ai"))
    assert [e.value.status_code for e in (not_ai, none_yet, not_pdf)] == [422, 404, 422]
