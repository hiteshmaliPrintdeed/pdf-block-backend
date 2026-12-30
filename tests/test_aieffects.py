"""Illustrator drop-shadow settings read from an .ai file's private data (``aieffects``).

Every fixture is synthetic, built in-test: Illustrator-syntax effect dictionaries, compressed the way
Illustrator stores them (``%AI24_ZStandard_Data`` + a Zstandard frame, or the older
``%AI12_CompressedData`` + zlib), split into ``/AIPrivateData`` parts on a generated page. Covers the
exact values, both formats, and that every malformed or hostile input returns ``[]`` without raising —
including an end-to-end upload of a corrupted .ai, which still reaches "ready" with measured shadows.

Run by the user (manual-test mode).
"""

from __future__ import annotations

import logging
import io
import os
import tracemalloc
import zlib

import pikepdf
import pytest
import zstandard

from pdfblock import aieffects, tasks
from pdfblock.aieffects import AiDropShadow
from pdfblock.contracts import Document
from softshadow import TEXT, page_pdf, soft_shadow_pdf


# ── synthetic private data ─────────────────────────────────────────────────
def _effect(horz: str, vert: str, opac: str, blur: str, extra: bytes = b"") -> bytes:
    return (b"/BasicFilter :(Adobe Drop Shadow) 1 0 /Filter ,1 /Visible ,(DropShadow.aip) "
            b"/PluginFileName ,(Drop Shadow) /Title ,/Dictionary : /NotRecorded ," + extra
            + b"1 /Bool (usePSLBlur) ," + f"{vert} /Real (vert) ,{horz} /Real (horz) ,".encode()
            + b"1 /Bool (pairOfU) ," + f"{opac} /Real (opac) ,{blur} /Real (blur) ,".encode()
            + b"1 /Int (blnd) ,; /Dict ; /Part ,")


USED = _effect("0.4", "0.45", "0.8", "0.36")
# a darkness-mode effect (csrc 1) carrying a black fixed-colour style it does not use
DARKNESS = (b"/BasicFilter :(Adobe Drop Shadow) 1 0 /Filter ,1 /Visible ,/Dictionary : /NotRecorded ,"
            b"16 /Int (Adobe Effect Expand Before Version) ,1 /Bool (usePSLBlur) ,2 /Real (vert) ,"
            b"1 /Int (csrc) ,50 /Real (dark) ,1 /Bool (pair) ,/FillStyle : 0 O0 0 0 1 k0 1 0 0 0 Xy0 J "
            b"0 j 1 w 10 M []0 d0 XR0 1 Xd/Def ;  (sclr) ,2 /Real (horz) ,0.75 /Real (opac) ,"
            b"3 /Real (blur) ,1 /Int (blnd) ,; /Dict ; /Part ,")
FILLER = b"%AI document body /Layer : (Layer 1) /Name ,; /Def ;\n" * 50
PRIVATE_TEXT = FILLER + USED * 4 + FILLER + DARKNESS + FILLER
EXPECTED = [AiDropShadow(horz=0.4, vert=0.45, opacity=0.8, blur=0.36, blend=1, rgb=(0.0, 0.0, 0.0))] * 4 \
    + [AiDropShadow(horz=2.0, vert=2.0, opacity=0.75, blur=3.0, blend=1, rgb=None)]


def _zstd(text: bytes) -> bytes:
    return b"%AI24_ZStandard_Data" + zstandard.ZstdCompressor().compress(text)


def _zlib(text: bytes) -> bytes:
    return b"%AI12_CompressedData" + zlib.compress(text)


def _split(blob: bytes, parts: int = 3) -> list[bytes]:
    step = -(-len(blob) // parts)
    return [blob[i:i + step] for i in range(0, len(blob), step)]


def _ai(blob: bytes, **kwargs) -> bytes:
    parts = _split(blob)
    kwargs.setdefault("numblock", len(parts))
    return page_pdf(TEXT, private_parts=parts, **kwargs)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records
            if r.name == "pdfblock.aieffects" and r.levelno == logging.WARNING]


# ── exact values ────────────────────────────────────────────────────────────
def test_reads_every_drop_shadow_from_zstandard_private_data():
    assert aieffects.read_drop_shadows(_ai(_zstd(PRIVATE_TEXT))) == EXPECTED


def test_reads_the_older_zlib_private_data():
    assert aieffects.read_drop_shadows(_ai(_zlib(PRIVATE_TEXT))) == EXPECTED


def test_a_fixed_shadow_colour_is_read_from_its_style():
    red = _effect("1", "1", "0.5", "0.5",
                  extra=b"/FillStyle : 0 O0 1 1 0 k0 1 0 0 0 Xy/Def ;  (sclr) ,")
    (effect,) = aieffects.read_drop_shadows(_ai(_zstd(FILLER + red)))
    assert effect.rgb == pytest.approx((1.0, 0.0, 0.0))


def test_parts_are_joined_in_numeric_order():
    blob = _zstd(PRIVATE_TEXT)
    parts = _split(blob, 11)  # AIPrivateData10/11 must follow 9, not 1
    data = page_pdf(TEXT, private_parts=parts, numblock=len(parts))
    assert aieffects.read_drop_shadows(data) == EXPECTED


# ── every failure is [] + one warning, never an exception ──────────────────
def test_truncated_zstandard_frame(caplog):
    blob = _zstd(PRIVATE_TEXT)
    assert aieffects.read_drop_shadows(_ai(blob[:-12])) == []
    assert len(_warnings(caplog)) == 1


def test_random_bytes_after_a_valid_header(caplog):
    blob = b"%AI24_ZStandard_Data" + os.urandom(4096)
    assert aieffects.read_drop_shadows(_ai(blob)) == []
    assert len(_warnings(caplog)) == 1


def test_a_frame_with_a_reserved_block_type(caplog):
    frame = bytearray(zstandard.ZstdCompressor().compress(PRIVATE_TEXT))
    frame[zstandard.frame_header_size(bytes(frame))] |= 0b110  # first block: type 3 is reserved
    assert aieffects.read_drop_shadows(_ai(b"%AI24_ZStandard_Data" + bytes(frame))) == []
    assert len(_warnings(caplog)) == 1


def test_truncated_zlib_stream(caplog):
    assert aieffects.read_drop_shadows(_ai(_zlib(PRIVATE_TEXT)[:-20])) == []
    assert len(_warnings(caplog)) == 1


def test_an_unknown_header_is_unsupported(caplog):
    assert aieffects.read_drop_shadows(_ai(b"%AI99_FutureData" + PRIVATE_TEXT)) == []
    assert aieffects.read_drop_shadows(_ai(b"%!PS-Adobe-3.0 " + PRIVATE_TEXT)) == []
    assert len(_warnings(caplog)) == 2


def test_a_decompression_bomb_stops_at_the_output_cap(monkeypatch, caplog):
    cap = 1024 * 1024
    monkeypatch.setattr(aieffects, "_MAX_OUTPUT", cap)
    monkeypatch.setattr(aieffects, "_CHUNK", 64 * 1024)
    bomb = _zstd(USED + bytes(32 * cap))  # 32× the cap once inflated, a few KB compressed
    data = _ai(bomb)
    tracemalloc.start()
    try:
        assert aieffects.read_drop_shadows(data) == []
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 4 * cap  # bounded: never inflated past the cap
    assert len(_warnings(caplog)) == 1


def test_a_zlib_bomb_stops_at_the_output_cap(monkeypatch, caplog):
    monkeypatch.setattr(aieffects, "_MAX_OUTPUT", 1024 * 1024)
    assert aieffects.read_drop_shadows(_ai(_zlib(bytes(16 * 1024 * 1024)))) == []
    assert len(_warnings(caplog)) == 1


def test_input_above_the_compressed_cap(monkeypatch, caplog):
    monkeypatch.setattr(aieffects, "_MAX_COMPRESSED", 1000)
    blob = _zstd(os.urandom(4000))  # incompressible: the compressed data is over the cap
    assert aieffects.read_drop_shadows(_ai(blob)) == []
    assert len(_warnings(caplog)) == 1


def test_a_missing_part(caplog):
    parts = _split(_zstd(PRIVATE_TEXT))
    data = page_pdf(TEXT, private_parts=[parts[0], parts[2]], part_numbers=[1, 3])
    assert aieffects.read_drop_shadows(data) == []
    assert len(_warnings(caplog)) == 1


def test_a_part_count_that_disagrees_with_numblock(caplog):
    parts = _split(_zstd(PRIVATE_TEXT))
    data = page_pdf(TEXT, private_parts=parts, numblock=len(parts) + 1)
    assert aieffects.read_drop_shadows(data) == []
    assert len(_warnings(caplog)) == 1


def test_out_of_order_parts(caplog):
    p1, p2, p3 = _split(_zstd(PRIVATE_TEXT))
    data = page_pdf(TEXT, private_parts=[p2, p1, p3], numblock=3)
    assert aieffects.read_drop_shadows(data) == []
    assert len(_warnings(caplog)) == 1


def test_no_piece_info_is_not_an_illustrator_file(caplog):
    assert aieffects.read_drop_shadows(page_pdf(TEXT)) == []
    assert _warnings(caplog) == []


def test_illustrator_piece_info_without_private_data(caplog):
    assert aieffects.read_drop_shadows(page_pdf(TEXT, private_parts=[])) == []
    assert _warnings(caplog) == []


def test_a_plain_pdf_and_non_pdf_bytes(caplog):
    assert aieffects.read_drop_shadows(soft_shadow_pdf(1.0, 1.0, 0.5)) == []
    assert aieffects.read_drop_shadows(b"not a pdf at all") == []
    assert len(_warnings(caplog)) == 1  # only the unreadable bytes warn


@pytest.mark.parametrize("bad", [
    _effect("abc", "0.45", "0.8", "0.36"),       # non-numeric
    _effect("0.4", "1.2.3", "0.8", "0.36"),      # malformed number
    _effect("0.4", "0.45", "nan", "0.36"),       # not finite
    _effect("200", "0.45", "0.8", "0.36"),       # |offset| > 144 pt
    _effect("0.4", "-145", "0.8", "0.36"),
    _effect("0.4", "0.45", "0.8", "73"),         # blur > 72 pt
    _effect("0.4", "0.45", "0.8", "-1"),         # negative blur
    _effect("0.4", "0.45", "1.5", "0.36"),       # opacity outside 0..1
    _effect("0.4", "0.45", "0.8", "0.36").replace(b"/Real (blur) ,", b""),  # parameter missing
], ids=["non_numeric", "malformed", "nan", "offset_x", "offset_y", "blur_high", "blur_negative",
        "opacity", "missing"])
def test_an_effect_with_bad_numbers_is_skipped_and_the_rest_kept(bad, caplog):
    effects = aieffects.read_drop_shadows(_ai(_zstd(FILLER + bad + USED)))
    assert effects == EXPECTED[:1]
    assert len(_warnings(caplog)) == 1


def test_an_effect_whose_dictionary_never_ends_is_skipped(caplog):
    unterminated = USED.replace(b"; /Dict", b"") + bytes(10_000)
    assert aieffects.read_drop_shadows(_ai(_zstd(unterminated))) == []
    assert len(_warnings(caplog)) == 1


# ── end to end: a corrupted .ai still processes, with measured shadows ─────
def test_corrupted_ai_upload_reaches_ready_with_measured_shadows(monkeypatch):
    corrupted = b"%AI24_ZStandard_Data" + os.urandom(2048)
    data = soft_shadow_pdf(1.0, 1.0, 0.5, private_parts=[corrupted], numblock=1)
    objects = {"documents/ai1/input.ai": data}
    docs = {"ai1": Document(id="ai1", filename="card.ai", kind="ai",
                            input_key="documents/ai1/input.ai")}
    monkeypatch.setattr(tasks.storage, "get_bytes", lambda key: objects[key])
    monkeypatch.setattr(tasks.storage, "put_bytes",
                        lambda key, body, content_type="": objects.__setitem__(key, body))
    monkeypatch.setattr(tasks.jobstore, "get_document", lambda doc_id: docs.get(doc_id))
    monkeypatch.setattr(tasks.jobstore, "save_document",
                        lambda doc: docs.__setitem__(doc.id, doc.model_copy(deep=True)))
    monkeypatch.setattr(tasks.jobstore, "list_fonts", lambda: [])

    tasks.process_document("ai1")

    doc = docs["ai1"]
    assert doc.status == "ready", doc.error
    parent = next(b for b in doc.blocks if b.shadow is not None)
    assert parent.shadow.enabled and parent.shadow.source_detail == "measured"
    assert (parent.shadow.offset_x, parent.shadow.offset_y) == pytest.approx((1.0, 1.0), abs=0.1)
    assert any(b.content_role == "text_shadow" and b.shadow_of == parent.id for b in doc.blocks)


# ── an Illustrator-editable PDF, and files re-saved by another tool ─────────
def test_an_illustrator_editable_pdf_is_read_like_an_ai_file():
    data = page_pdf(TEXT, private_parts=_split(_zstd(PRIVATE_TEXT)), numblock=3, part_key="AIPDFPrivateData")
    assert aieffects.read_drop_shadows(data) == EXPECTED


def test_the_two_part_families_are_never_mixed():
    data = page_pdf(TEXT, private_parts=_split(_zstd(PRIVATE_TEXT)))
    with pikepdf.open(io.BytesIO(data)) as pdf:
        private = pdf.pages[0].obj.PieceInfo.Illustrator.Private
        private["/AIPDFPrivateData4"] = pdf.make_stream(b"another document's part")
        out = io.BytesIO()
        pdf.save(out)
    assert aieffects.read_drop_shadows(out.getvalue()) == EXPECTED


def _refiltered(change) -> bytes:
    data = page_pdf(TEXT, private_parts=[_zstd(PRIVATE_TEXT)])
    with pikepdf.open(io.BytesIO(data)) as pdf:
        change(pdf.pages[0].obj.PieceInfo.Illustrator.Private["/AIPrivateData1"])
        out = io.BytesIO()
        pdf.save(out, compress_streams=False, stream_decode_level=pikepdf.StreamDecodeLevel.none)
    return out.getvalue()


def test_parts_deflated_by_a_re_save_are_inflated():
    flate = pikepdf.Name.FlateDecode
    data = _refiltered(lambda p: p.write(zlib.compress(_zstd(PRIVATE_TEXT)), filter=flate))
    assert aieffects.read_drop_shadows(data) == EXPECTED


def test_a_deflated_part_stops_at_the_input_cap(monkeypatch, caplog):
    monkeypatch.setattr(aieffects, "_MAX_COMPRESSED", 1024 * 1024)
    bomb = zlib.compress(bytes(64 * 1024 * 1024))
    data = _refiltered(lambda p: p.write(bomb, filter=pikepdf.Name.FlateDecode))
    tracemalloc.start()
    try:
        assert aieffects.read_drop_shadows(data) == []
        assert tracemalloc.get_traced_memory()[1] < 16 * 1024 * 1024
    finally:
        tracemalloc.stop()
    assert "larger than" in caplog.text


def test_any_other_filter_is_unsupported(caplog):
    data = _refiltered(lambda p: p.write(b"00>", filter=pikepdf.Name.ASCIIHexDecode))
    assert aieffects.read_drop_shadows(data) == []
    assert "unsupported filter" in caplog.text
