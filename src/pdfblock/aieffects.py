"""Illustrator's own drop-shadow settings, read from an .ai file's private data.

An Illustrator file saved "PDF Compatible" keeps its native document beside the PDF page, in the page's
``/PieceInfo /Illustrator /Private`` dictionary as ``/AIPrivateData1`` … ``/AIPrivateDataN`` streams; a
PDF saved from Illustrator with "Preserve Illustrator Editing Capabilities" names the same parts
``/AIPDFPrivateData1`` … ``/AIPDFPrivateDataN``. A re-save by another tool may Flate-compress them.
Joined in numeric order they start with ``%AI24_ZStandard_Data`` (a Zstandard frame, Illustrator 2020+)
or ``%AI12_CompressedData`` (zlib, older versions). Each live ``Adobe Drop Shadow`` effect in it carries
its exact parameters — ``horz``/``vert`` offset (pt, +y down), ``opac``, ``blur`` (pt), ``blnd`` and
the shadow colour — which :mod:`shadows` uses to refine the values it measured from the rasterized
shadow artwork. The data only refines values; it never decides that something is a shadow.

The input is untrusted: the header must be one of the two known ones, the compressed input and the
decompressed output are capped (the output is read in chunks and abandoned at the cap), missing or
out-of-order parts give up, and an effect whose numbers don't parse or are out of range is skipped.
Every failure logs one warning and returns ``[]``; nothing here raises, so an upload never fails on it.
"""

from __future__ import annotations

import io
import logging
import math
import re
import zlib
from dataclasses import dataclass
from typing import Optional

import pikepdf

log = logging.getLogger(__name__)

_ZSTD_HEADER = b"%AI24_ZStandard_Data"
_ZLIB_HEADER = b"%AI12_CompressedData"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_MAX_COMPRESSED = 32 * 1024 * 1024   # joined private data above this is not read
_MAX_OUTPUT = 64 * 1024 * 1024       # decompression stops (and gives up) past this many bytes
_CHUNK = 1024 * 1024                 # decompressed bytes produced per step
# the native .ai parts, then the ones of an Illustrator-editable PDF; one family is read, never a mix
_PART_KEYS = (re.compile(r"^/AIPrivateData(\d+)$"), re.compile(r"^/AIPDFPrivateData(\d+)$"))

_EFFECT = re.compile(rb"\(Adobe Drop Shadow\)")
_EFFECT_END = b"; /Dict"
_EFFECT_SPAN = 8192                  # an effect's parameter dictionary ends within this many bytes
_PARAM = re.compile(rb"([^\s,]+) /(?:Real|Int|Bool) \((\w+)\)")
_SCLR = re.compile(rb"/FillStyle :(.*?)\(sclr\)", re.S)
_CMYK = re.compile(rb"(?<![\d.])([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) k(?![A-Za-z])")
_RGB = re.compile(rb"(?<![\d.])([\d.]+) ([\d.]+) ([\d.]+) Xa")
_GRAY = re.compile(rb"(?<![\d.])([\d.]+) g(?![A-Za-z])")

_MAX_OFFSET_PT = 144.0
_MAX_BLUR_PT = 72.0
_DARKNESS_SOURCE = 1  # csrc: the shadow is a darker tone of the object's own colour (not a fixed colour)


class _Unreadable(Exception):
    """The private data can't be read safely; the message names why."""


@dataclass(frozen=True)
class AiDropShadow:
    horz: float                   # pt, +x right
    vert: float                   # pt, +y down
    opacity: float                # 0..1
    blur: float                   # pt
    blend: int = 1                # Illustrator blend mode index (1 = multiply)
    rgb: Optional[tuple] = (0.0, 0.0, 0.0)  # 0..1; None = a darkness of the object's own colour


# ── private data → text ─────────────────────────────────────────────────────
def _private_dict(pdf: pikepdf.Pdf):
    for page in pdf.pages:
        piece = page.obj.get("/PieceInfo")
        illustrator = piece.get("/Illustrator") if isinstance(piece, pikepdf.Dictionary) else None
        private = illustrator.get("/Private") if isinstance(illustrator, pikepdf.Dictionary) else None
        if isinstance(private, pikepdf.Dictionary):
            return private
    return None


def _part_bytes(part, name: str, room: int) -> bytes:
    """One part's bytes, at most ``room`` of them (raises above that): as stored, or inflated when a
    re-save put a plain /FlateDecode on it."""
    raw = part.read_raw_bytes()
    filters = part.get("/Filter")
    if isinstance(filters, pikepdf.Array):
        filters = filters[0] if len(filters) == 1 else (None if len(filters) == 0 else filters)
    if filters is not None:
        if filters != pikepdf.Name.FlateDecode or part.get("/DecodeParms") is not None:
            raise _Unreadable(f"{name} carries an unsupported filter")
        decoder = zlib.decompressobj()
        raw = decoder.decompress(raw, room + 1)
        if len(raw) <= room and not decoder.eof:
            raise _Unreadable(f"{name} is truncated")
    if len(raw) > room:
        raise _Unreadable(f"private data larger than {_MAX_COMPRESSED} bytes")
    return raw


def _joined_parts(private) -> bytes:
    """The private-data parts joined in numeric order; ``b""`` when there are none (a PDF saved
    without Illustrator editing data)."""
    parts: dict[int, object] = {}
    for pattern in _PART_KEYS:
        for key in private.keys():
            m = pattern.match(str(key))
            if m:
                parts[int(m.group(1))] = private[key]
        if parts:
            break
    numbers = sorted(parts)
    if not numbers:
        return b""
    if numbers != list(range(1, len(numbers) + 1)):
        raise _Unreadable(f"AIPrivateData parts missing or out of order: {numbers[:8]}")
    declared = private.get("/NumBlock")
    if declared is not None and int(declared) != len(numbers):
        raise _Unreadable(f"AIPrivateData has {len(numbers)} parts, NumBlock says {int(declared)}")
    total = 0
    for n in numbers:
        part = parts[n]
        if not isinstance(part, pikepdf.Stream):
            raise _Unreadable(f"AIPrivateData{n} is not a stream")
        total += int(part.get("/Length", 0))
        if total > _MAX_COMPRESSED:
            raise _Unreadable(f"private data larger than {_MAX_COMPRESSED} bytes")
    joined = bytearray()
    for n in numbers:
        joined += _part_bytes(parts[n], f"AIPrivateData{n}", _MAX_COMPRESSED - len(joined))
    return bytes(joined)


def _zstd_frame_end(buf: bytes) -> int:
    """End offset of the single Zstandard frame at the start of ``buf``, walked from its block headers
    (no decompression). Raises when the frame is malformed or truncated, which a streaming decoder
    would otherwise report as a silently short output."""
    if buf[:4] != _ZSTD_MAGIC or len(buf) < 6:
        raise _Unreadable("compressed data is not a Zstandard frame")
    fhd = buf[4]
    if fhd & 0x08:
        raise _Unreadable("Zstandard frame header has its reserved bit set")
    single_segment = (fhd >> 5) & 1
    pos = 5 + (0 if single_segment else 1) + (0, 1, 2, 4)[fhd & 3]
    pos += ((1 if single_segment else 0), 2, 4, 8)[fhd >> 6]
    while True:
        if pos + 3 > len(buf):
            raise _Unreadable("Zstandard frame is truncated")
        header = int.from_bytes(buf[pos:pos + 3], "little")
        pos += 3
        block_type = (header >> 1) & 3
        if block_type == 3:
            raise _Unreadable("Zstandard frame has a reserved block type")
        pos += 1 if block_type == 1 else header >> 3
        if pos > len(buf):
            raise _Unreadable("Zstandard frame is truncated")
        if header & 1:
            break
    if (fhd >> 2) & 1:
        pos += 4
        if pos > len(buf):
            raise _Unreadable("Zstandard frame is truncated")
    return pos


def _capped(total: int) -> None:
    if total > _MAX_OUTPUT:
        raise _Unreadable(f"decompressed private data exceeds {_MAX_OUTPUT} bytes")


def _zstd_decompress(frame: bytes) -> bytes:
    try:
        from compression import zstd as std_zstd  # Python 3.14+
    except ImportError:
        std_zstd = None
    out = bytearray()
    if std_zstd is not None:
        decoder = std_zstd.ZstdDecompressor()
        data = frame
        while not decoder.eof:
            chunk = decoder.decompress(data, max_length=_CHUNK)
            data = b""
            out += chunk
            _capped(len(out))
            if not chunk and decoder.needs_input:
                raise _Unreadable("Zstandard frame ended early")
        return bytes(out)
    import zstandard

    reader = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(frame))
    while True:
        chunk = reader.read(_CHUNK)
        if not chunk:
            return bytes(out)
        out += chunk
        _capped(len(out))


def _zlib_decompress(data: bytes) -> bytes:
    decoder = zlib.decompressobj()
    out = bytearray()
    while not decoder.eof:
        chunk = decoder.decompress(data, _CHUNK)
        data = decoder.unconsumed_tail
        out += chunk
        _capped(len(out))
        if not chunk and not data:
            raise _Unreadable("zlib stream ended early")
    return bytes(out)


def _decompress(joined: bytes) -> bytes:
    if joined.startswith(_ZSTD_HEADER):
        rest = joined[len(_ZSTD_HEADER):]
        return _zstd_decompress(rest[:_zstd_frame_end(rest)])
    if joined.startswith(_ZLIB_HEADER):
        return _zlib_decompress(joined[len(_ZLIB_HEADER):])
    raise _Unreadable(f"unsupported private data header {joined[:24]!r}")


# ── text → effects ──────────────────────────────────────────────────────────
def _number(raw: bytes) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"not a finite number: {raw!r}")
    return value


def _shadow_color(segment: bytes) -> tuple:
    """The fixed colour in the effect's ``(sclr)`` fill style; black when it names none."""
    sclr = _SCLR.search(segment)
    style = sclr.group(1) if sclr else b""
    m = _CMYK.search(style)
    if m:
        c, mg, y, k = (min(1.0, max(0.0, _number(v))) for v in m.groups())
        return ((1 - c) * (1 - k), (1 - mg) * (1 - k), (1 - y) * (1 - k))
    m = _RGB.search(style)
    if m:
        return tuple(min(1.0, max(0.0, _number(v))) for v in m.groups())
    m = _GRAY.search(style)
    if m:
        g = min(1.0, max(0.0, _number(m.group(1))))
        return (g, g, g)
    return (0.0, 0.0, 0.0)


def _effect(segment: bytes) -> AiDropShadow:
    """One effect from its parameter dictionary; raises ValueError when a number is missing, doesn't
    parse or is out of range."""
    params = {name.decode(): raw for raw, name in _PARAM.findall(segment)}
    horz, vert = _number(params["horz"]), _number(params["vert"])
    opacity, blur = _number(params["opac"]), _number(params["blur"])
    if abs(horz) > _MAX_OFFSET_PT or abs(vert) > _MAX_OFFSET_PT:
        raise ValueError(f"offset ({horz}, {vert}) out of range")
    if not 0.0 <= blur <= _MAX_BLUR_PT:
        raise ValueError(f"blur {blur} out of range")
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"opacity {opacity} out of range")
    blend = int(_number(params["blnd"])) if "blnd" in params else 1
    darkness = "csrc" in params and int(_number(params["csrc"])) == _DARKNESS_SOURCE
    return AiDropShadow(horz=horz, vert=vert, opacity=opacity, blur=blur, blend=blend,
                        rgb=None if darkness else _shadow_color(segment))


def _effects(text: bytes) -> list[AiDropShadow]:
    out: list[AiDropShadow] = []
    for m in _EFFECT.finditer(text):
        end = text.find(_EFFECT_END, m.end(), m.end() + _EFFECT_SPAN)
        if end < 0:
            log.warning("Illustrator drop shadow at %d skipped: its parameters don't end", m.start())
            continue
        try:
            out.append(_effect(text[m.end():end]))
        except (KeyError, ValueError) as exc:
            log.warning("Illustrator drop shadow at %d skipped: %s", m.start(), exc)
    return out


def read_drop_shadows(pdf_bytes: bytes) -> list[AiDropShadow]:
    """Every ``Adobe Drop Shadow`` effect in the file's Illustrator private data, in document order.

    ``[]`` for a file without Illustrator private data, and for one whose data is unreadable (unknown
    header, over a size cap, missing/out-of-order parts, corrupt compression) — the latter with one
    warning. Never raises."""
    try:
        with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
            private = _private_dict(pdf)
            joined = _joined_parts(private) if private is not None else b""
        if not joined:
            log.debug("no Illustrator private data")
            return []
        effects = _effects(_decompress(joined))
        log.info("Illustrator private data: %d drop shadow effect(s)", len(effects))
        return effects
    except _Unreadable as exc:
        log.warning("Illustrator effects not read: %s", exc)
    except Exception as exc:
        log.warning("Illustrator effects not read: %s: %s", type(exc).__name__, exc)
    return []
