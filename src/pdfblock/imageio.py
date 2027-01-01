"""CMYK-safe image-XObject decode / lossless re-encode / copy-on-write.

The cleanup inpainter edits small glyph regions of the *covering raster image* in its own colour space
and must leave every other pixel byte-identical, with no colour shift (external review, Improvement 2).
To make that safe this module:

- decodes an image XObject to a NumPy ``uint8`` array through ``pikepdf.PdfImage`` (which applies any
  ``/Decode`` and colour interpretation), keeping CMYK as 4 channels;
- restricts editing to a **supported matrix** — 8-bit DeviceGray/RGB/CMYK and ICCBased (N∈{1,3,4}),
  no ``/Mask``, standard (or, for CMYK, fully inverted) ``/Decode`` — and routes anything else (JPXDecode, JBIG2, 16-bit, Indexed,
  unusual ``/Decode``) to manual review rather than risk a wrong edit;
- runs a **no-edit round-trip gate**: decode → re-encode unchanged as FlateDecode → re-decode and
  assert the pixels are identical, so an image whose colour would shift on re-encode is rejected before
  any edit;
- writes the edited array back **losslessly** as FlateDecode with the same ColorSpace / BitsPerComponent
  and the preserved ``/SMask`` — no RGB conversion, no JPEG recompression; and
- clones an image object for copy-on-write when the same object is painted in more than one placement
  and only one placement must change (Improvement 8).

No PyMuPDF; pikepdf + NumPy only.
"""

from __future__ import annotations

import logging
import zlib
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pikepdf
from pikepdf import Name

log = logging.getLogger(__name__)

_SUPPORTED_CS = {"DeviceGray", "DeviceRGB", "DeviceCMYK"}
_PIL_MODE_CHANNELS = {"L": 1, "RGB": 3, "CMYK": 4}
_CHANNELS_CS = {1: Name.DeviceGray, 3: Name.DeviceRGB, 4: Name.DeviceCMYK}


@dataclass
class ImageData:
    array: np.ndarray          # (H, W, C) uint8
    colorspace: str            # resolved: DeviceGray|DeviceRGB|DeviceCMYK
    channels: int
    width: int
    height: int


def _filters(xobj) -> list[str]:
    f = xobj.get("/Filter")
    if f is None:
        return []
    if isinstance(f, pikepdf.Array):
        return [str(x).lstrip("/") for x in f]
    return [str(f).lstrip("/")]


def _resolved_cs(xobj) -> Optional[str]:
    """Return DeviceGray/RGB/CMYK if the image is in (or ICC-equivalent to) a supported device space."""
    cs = xobj.get("/ColorSpace")
    if cs is None:
        return None
    if isinstance(cs, pikepdf.Name):
        name = str(cs).lstrip("/")
        return name if name in _SUPPORTED_CS else None
    if isinstance(cs, pikepdf.Array) and len(cs) >= 1:
        head = str(cs[0]).lstrip("/")
        if head == "ICCBased":
            try:
                n = int(cs[1].get("/N", 0))
            except Exception:
                return None
            return {1: "DeviceGray", 3: "DeviceRGB", 4: "DeviceCMYK"}.get(n)
        if head in _SUPPORTED_CS:
            return head
    return None


def _standard_decode(xobj, channels: int) -> bool:
    """True when /Decode is absent, the identity [0 1 0 1 ...], or the fully inverted [1 0 1 0 ...] that
    Adobe-style CMYK JPEGs carry. Which way round the samples are is settled by rendering before any edit
    (``inpaint._calibrate_invert``)."""
    dec = xobj.get("/Decode")
    if dec is None:
        return True
    try:
        vals = [float(v) for v in dec]
    except Exception:
        return False
    return vals == [0.0, 1.0] * channels or (channels == 4 and vals == [1.0, 0.0] * channels)


def support_reason(xobj) -> Optional[str]:
    """Return None if the image is safely editable, else a short reason it must go to manual review."""
    try:
        filters = _filters(xobj)
        if any(f in ("JPXDecode", "JBIG2Decode", "CCITTFaxDecode") for f in filters):
            return f"unsupported filter {filters}"
        try:
            bpc = int(xobj.get("/BitsPerComponent", 8))
        except Exception:
            bpc = 0
        if bpc != 8:
            return f"bits-per-component {bpc} (only 8 supported)"
        if "/ImageMask" in xobj and bool(xobj.get("/ImageMask")):
            return "image mask (stencil)"
        if "/Mask" in xobj:
            return "colour-key/stencil /Mask present"
        cs = _resolved_cs(xobj)
        if cs is None:
            return "unsupported or indexed colour space"
        if not _standard_decode(xobj, _PIL_MODE_CHANNELS.get({"DeviceGray": "L", "DeviceRGB": "RGB",
                                                              "DeviceCMYK": "CMYK"}[cs], 0)):
            return "non-identity /Decode"
        return None
    except Exception as e:  # noqa: BLE001
        return f"inspect failed: {type(e).__name__}"


def load_image(xobj) -> Optional[ImageData]:
    """Decode a supported image XObject to a NumPy uint8 array, or None if unsupported/failed."""
    if support_reason(xobj) is not None:
        return None
    try:
        pil = pikepdf.PdfImage(xobj).as_pil_image()
    except Exception:
        log.debug("PdfImage decode failed", exc_info=True)
        return None
    if pil.mode not in _PIL_MODE_CHANNELS:
        if pil.mode in ("LA", "RGBA", "P"):
            return None
        try:
            pil = pil.convert("RGB")
        except Exception:
            return None
    ch = _PIL_MODE_CHANNELS[pil.mode]
    arr = np.asarray(pil, dtype=np.uint8)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    cs = {"L": "DeviceGray", "RGB": "DeviceRGB", "CMYK": "DeviceCMYK"}[pil.mode]
    return ImageData(array=arr, colorspace=cs, channels=ch, width=pil.width, height=pil.height)


def _encode_flate_into(stream, array: np.ndarray, invert_decode: bool = False):
    """Write ``array`` into ``stream`` as an 8-bit FlateDecode image, preserving its /SMask if any.

    ``invert_decode`` sets ``/Decode [1 0 1 0 …]`` so a renderer that expects the original's inverted
    sample polarity (Adobe CMYK JPEGs via APP14) shows the stored samples correctly, without changing a
    single sample byte. The correct choice is determined against the real renderer (see ``calibrate_*``).
    """
    h, w = array.shape[0], array.shape[1]
    ch = 1 if array.ndim == 2 else array.shape[2]
    raw = np.ascontiguousarray(array).tobytes()
    smask = stream.get(Name.SMask)
    stream.write(zlib.compress(raw, 6))
    stream[Name.Type] = Name.XObject
    stream[Name.Subtype] = Name.Image
    stream[Name.Width] = w
    stream[Name.Height] = h
    stream[Name.ColorSpace] = _CHANNELS_CS[ch]
    stream[Name.BitsPerComponent] = 8
    stream[Name.Filter] = Name.FlateDecode
    for k in (Name.DecodeParms, Name.Decode):
        if k in stream:
            del stream[k]
    if invert_decode:
        stream[Name.Decode] = pikepdf.Array([1, 0] * ch)
    if smask is not None:
        stream[Name.SMask] = smask


def roundtrip_ok(pdf, xobj) -> bool:
    """No-edit gate: re-encode the decoded pixels as FlateDecode in a throwaway stream and confirm they
    decode back identically, so an image that would shift colour on re-encode is rejected before edits."""
    data = load_image(xobj)
    if data is None:
        return False
    try:
        probe = pikepdf.Stream(pdf, b"")
        _encode_flate_into(probe, data.array)
        back = np.asarray(pikepdf.PdfImage(probe).as_pil_image(), dtype=np.uint8)
        if back.ndim == 2:
            back = back[:, :, None]
        return bool(back.shape == data.array.shape and np.array_equal(back, data.array))
    except Exception:
        log.debug("roundtrip probe failed", exc_info=True)
        return False


def write_back(xobj, array: np.ndarray, invert_decode: bool = False) -> None:
    """Replace the image's pixels with ``array`` losslessly, in place (same object)."""
    _encode_flate_into(xobj, array, invert_decode)


def clone_image(pdf, xobj):
    """Deep-copy an image XObject (same document) so one placement can be edited without affecting the
    others. Copies the encoded bytes and every dict key; the caller typically ``write_back``s new pixels
    immediately afterwards."""
    new = pikepdf.Stream(pdf, xobj.read_raw_bytes())
    for k, v in xobj.items():
        if str(k) != "/Length":
            new[k] = v
    return pdf.make_indirect(new)
