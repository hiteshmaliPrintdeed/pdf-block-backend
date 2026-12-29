"""Shadow export (Track B4): the PDFlib ``/shadow`` written into a text block, its opacity pre-blended
toward the cleaned substrate under the shadow's footprint, and the ``read_pdflib_blocks`` round trip.

Synthetic substrates are built in-test with pikepdf content streams. Run by the user (manual-test mode).
"""

from __future__ import annotations

import io
import json

import pikepdf
import pytest
from pikepdf import Name

from pdfblock import blocks as blocks_mod
from pdfblock import opsblocks, processing, shadows
from pdfblock.contracts import Color, DetectedBlock, Document, PageBox, Rect, TextShadow

PAGE_W, PAGE_H = 300.0, 200.0
DPI = 150
WARNING = 'Shadow opacity on "{}" is approximate over a non-uniform background'


def _page(content: bytes) -> bytes:
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(PAGE_W, PAGE_H))
    page.obj.Contents = pdf.make_stream(content)
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


WHITE_PAGE = _page(b"")
RED_PAGE = _page(b"1 0 0 rg 0 0 300 200 re f")
# a horizontal black → red gradient (one 1-pt strip per step): non-uniform under any wide footprint
GRADIENT_PAGE = _page(b"".join(f"{i / 300:.3f} 0 0 rg {i} 0 1 200 re f\n".encode() for i in range(300)))


def _block(shadow: TextShadow | None, *, name: str = "Name", rect: Rect | None = None,
           kind: str = "text", exported: bool = True) -> DetectedBlock:
    return DetectedBlock(id=name.lower(), name=name, kind=kind, page=0,
                         rect=rect or Rect(x=50, y=80, w=150, h=24), font="Helvetica", size=18,
                         color=Color(space="rgb", values=[0, 0, 0]), exported=exported, shadow=shadow)


def _shadow(opacity: float = 0.5, dx: float = 3.0, dy: float = 3.0, rgb=(0.0, 0.0, 0.0),
            enabled: bool = True) -> TextShadow:
    return TextShadow(enabled=enabled, color=Color(space="rgb", values=list(rgb)),
                      offset_x=dx, offset_y=dy, opacity=opacity)


def _shadow_bytes(pdf_bytes: bytes, name: str) -> bytes | None:
    pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    try:
        for key, bdict in opsblocks._iter_block_dict(pdf.pages[0].obj):
            if str(key).lstrip("/") == name:
                sh = bdict.get(Name("/shadow"))
                return None if sh is None else bytes(sh.unparse())
        raise AssertionError(f"block {name} not written")
    finally:
        pdf.close()


# ── the /shadow property ────────────────────────────────────────────────────
def test_shadow_is_written_with_y_flipped_to_pdflib_up():
    b = _block(_shadow(opacity=1.0, dx=2.0, dy=3.0, rgb=(0.6, 0.6, 0.6)))
    out = blocks_mod.inject_blocks(WHITE_PAGE, [b], [PAGE_H])
    assert _shadow_bytes(out, "Name") == b"<< /fillcolor [ /DeviceRGB [ 0.6 0.6 0.6 ] ] /offset [ 2 -3 ] >>"


def test_export_colour_mapping_overrides_the_shadow_colour():
    b = _block(_shadow(opacity=0.5))
    out = blocks_mod.inject_blocks(WHITE_PAGE, [b], [PAGE_H], shadow_colors={b.id: (0.5, 0.5, 0.5)})
    assert _shadow_bytes(out, "Name") == b"<< /fillcolor [ /DeviceRGB [ 0.5 0.5 0.5 ] ] /offset [ 3 -3 ] >>"


@pytest.mark.parametrize("shadow", [None, _shadow(enabled=False)], ids=["none", "disabled"])
def test_no_shadow_written_when_absent_or_disabled(shadow):
    out = blocks_mod.inject_blocks(WHITE_PAGE, [_block(shadow)], [PAGE_H])
    assert _shadow_bytes(out, "Name") is None


def test_image_blocks_never_get_a_shadow():
    d = blocks_mod._block_dict(_block(_shadow(), kind="image"), PAGE_H, 1)
    assert Name("/shadow") not in d


# ── opacity: blended toward the local background ────────────────────────────
def test_opacity_one_is_exact_and_skips_sampling():
    calls = []

    def render(*args):
        calls.append(args)
        raise AssertionError("must not render")

    b = _block(_shadow(opacity=1.0, rgb=(0.2, 0.3, 0.4)))
    colors, warnings = shadows.export_shadow_colors(WHITE_PAGE, [b], DPI, render=render)
    assert colors == {b.id: (0.2, 0.3, 0.4)} and warnings == [] and calls == []


def test_blend_on_a_white_substrate():
    b = _block(_shadow(opacity=0.5))
    colors, warnings = shadows.export_shadow_colors(WHITE_PAGE, [b], DPI)
    assert colors[b.id] == pytest.approx((0.5, 0.5, 0.5), abs=0.01)
    assert warnings == []


def test_blend_on_a_solid_coloured_substrate_is_exact():
    b = _block(_shadow(opacity=0.25, rgb=(0.0, 0.0, 1.0)))
    colors, warnings = shadows.export_shadow_colors(RED_PAGE, [b], DPI)
    assert colors[b.id] == pytest.approx((0.75, 0.0, 0.25), abs=0.01)
    assert warnings == []


def test_non_uniform_background_uses_the_median_and_warns():
    b = _block(_shadow(opacity=0.5), name="Grad")
    colors, warnings = shadows.export_shadow_colors(GRADIENT_PAGE, [b], DPI)
    # the footprint spans x ≈ 53..203 pt of a 0→1 red ramp over 300 pt: median red ≈ 128/300
    r, g, bl = colors[b.id]
    assert r == pytest.approx(0.5 * (128 / 300), abs=0.03) and g == 0.0 and bl == 0.0
    assert warnings == [WARNING.format("Grad")]
    assert shadows.is_shadow_warning(warnings[0])


def test_sampling_excludes_the_texts_own_rect():
    # a black box exactly over the block rect (where the new text goes) on a white page
    page = _page(b"0 g 50 96 150 24 re f")  # y = 200 − (80 + 24)
    b = _block(_shadow(opacity=0.5))
    colors, warnings = shadows.export_shadow_colors(page, [b], DPI)
    assert colors[b.id] == pytest.approx((0.5, 0.5, 0.5), abs=0.01)
    assert warnings == []


def test_tiny_footprint_widens_to_a_ring_around_the_block():
    # white inside the block, red everywhere else: a near-zero offset leaves < 20 px to sample, so the
    # ring around the block (red) is used: black at 50 % over red
    page = _page(b"1 0 0 rg 0 0 300 200 re f 1 g 50 96 150 24 re f")
    b = _block(_shadow(opacity=0.5, dx=0.01, dy=0.01))
    colors, _ = shadows.export_shadow_colors(page, [b], DPI)
    assert colors[b.id] == pytest.approx((0.5, 0.0, 0.0), abs=0.02)


def test_render_failure_blends_toward_white():
    def render(*_args):
        raise RuntimeError("boom")

    b = _block(_shadow(opacity=0.5))
    colors, warnings = shadows.export_shadow_colors(WHITE_PAGE, [b], DPI, render=render)
    assert colors[b.id] == pytest.approx((0.5, 0.5, 0.5))
    assert warnings == []


def test_one_render_per_page_and_only_exported_enabled_text_blocks():
    calls = []

    def render(pdf, page, dpi):
        calls.append(page)
        return processing.render_page_png(pdf, page, dpi)

    a = _block(_shadow(opacity=0.5), name="A")
    b = _block(_shadow(opacity=0.5), name="B", rect=Rect(x=50, y=20, w=100, h=20))
    off = _block(_shadow(opacity=0.5), name="Off", exported=False)
    disabled = _block(_shadow(opacity=0.5, enabled=False), name="Dis")
    colors, _ = shadows.export_shadow_colors(WHITE_PAGE, [a, b, off, disabled], DPI, render=render)
    assert set(colors) == {"a", "b"} and calls == [0]


def test_cmyk_and_gray_shadow_colours_convert_to_rgb():
    assert shadows.shadow_rgb(Color(space="cmyk", values=[0, 0, 0, 1])) == (0.0, 0.0, 0.0)
    assert shadows.shadow_rgb(Color(space="gray", values=[0.25])) == (0.25, 0.25, 0.25)


# ── read-back ───────────────────────────────────────────────────────────────
def test_inject_then_read_back_keeps_the_shadow():
    page_box = PageBox(media=[0.0, 0.0, PAGE_W, PAGE_H], width_pt=PAGE_W, height_pt=PAGE_H)
    b = _block(_shadow(opacity=0.5, dx=2.0, dy=1.5, rgb=(0.1, 0.2, 0.3)))
    out = blocks_mod.inject_blocks(WHITE_PAGE, [b], [PAGE_H], shadow_colors={b.id: (0.55, 0.6, 0.65)})
    back = opsblocks.read_pdflib_blocks(out, [page_box])
    assert len(back) == 1
    s = back[0].shadow
    assert s.enabled and s.source == "detected" and s.opacity == 1.0 and s.confidence == 1.0
    assert (s.offset_x, s.offset_y) == pytest.approx((2.0, 1.5))
    assert s.color.space == "rgb" and s.color.values == pytest.approx([0.55, 0.6, 0.65])
    # re-injecting the read block writes the same /shadow (opacity is already baked into the colour)
    again = blocks_mod.inject_blocks(WHITE_PAGE, back, [PAGE_H])
    assert _shadow_bytes(again, "Name") == _shadow_bytes(out, "Name")


def test_read_back_handles_percent_offsets_and_the_pdflib_default():
    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(PAGE_W, PAGE_H))

    def block(name, shadow):
        return pikepdf.Dictionary(Type=Name.Block, Subtype=Name.Text, Name=Name("/" + name),
                                  Rect=[50, 50, 200, 80], fontsize=20, shadow=shadow)

    page.obj.PieceInfo = pikepdf.Dictionary(PDFlib=pikepdf.Dictionary(Private=pikepdf.Dictionary(
        Blocks=pikepdf.Dictionary(
            Pct=block("Pct", pikepdf.Dictionary(offset=[pikepdf.String("10%"), pikepdf.String("-10%")])),
            Dflt=block("Dflt", pikepdf.Dictionary(fillcolor=[Name.DeviceGray, [0.5]])),
        ))))
    buf = io.BytesIO()
    pdf.save(buf)
    page_box = PageBox(media=[0.0, 0.0, PAGE_W, PAGE_H], width_pt=PAGE_W, height_pt=PAGE_H)
    by_name = {b.name: b.shadow for b in opsblocks.read_pdflib_blocks(buf.getvalue(), [page_box])}
    assert (by_name["Pct"].offset_x, by_name["Pct"].offset_y) == pytest.approx((2.0, 2.0))
    assert by_name["Pct"].color.values == [0.0, 0.0, 0.0]
    assert (by_name["Dflt"].offset_x, by_name["Dflt"].offset_y) == pytest.approx((1.0, 1.0))
    assert by_name["Dflt"].color.space == "gray" and by_name["Dflt"].color.values == [0.5]


def test_read_back_without_shadow_is_none():
    page_box = PageBox(media=[0.0, 0.0, PAGE_W, PAGE_H], width_pt=PAGE_W, height_pt=PAGE_H)
    out = blocks_mod.inject_blocks(WHITE_PAGE, [_block(None)], [PAGE_H])
    assert opsblocks.read_pdflib_blocks(out, [page_box])[0].shadow is None


# ── stored documents ────────────────────────────────────────────────────────
def test_a_stored_document_without_shadow_or_origin_still_loads():
    raw = {"id": "d", "filename": "a.pdf", "kind": "pdf", "input_key": "k",
           "blocks": [{"id": "b", "name": "n", "kind": "text", "page": 0,
                       "rect": {"x": 1, "y": 2, "w": 3, "h": 4}}]}
    doc = Document.model_validate_json(json.dumps(raw))
    assert doc.origin == "upload"
    assert doc.blocks[0].shadow is None and doc.blocks[0].shadow_of is None
