"""An InDesign upload: a plain ``.idml``, or the folder InDesign's "Package" makes, zipped.

The package holds the IDML, usually the exported PDF, the linked pictures (``Links/``) and the fonts
(``Document fonts/``). It is untrusted: nothing is written to disk, and sizes are capped before unpacking.
"""

from __future__ import annotations

import io
import logging
import zipfile
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

_MAX_ENTRIES = 2000
_MAX_FILE_BYTES = 200 * 1024 * 1024
_MAX_TOTAL_BYTES = 600 * 1024 * 1024
_FONT_EXTS = (".ttf", ".otf", ".ttc", ".otc")
_LINK_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".bmp", ".psd", ".pdf", ".ai", ".eps")


class InvalidPackage(ValueError):
    """The zip is not a usable InDesign package. The message is shown to the user."""


@dataclass
class Package:
    idml: bytes
    links: dict[str, bytes] = field(default_factory=dict)        # lower-case file name → content
    fonts: dict[str, bytes] = field(default_factory=dict)        # file name → content
    pdfs: list[tuple[str, bytes]] = field(default_factory=list)  # artwork candidates, most likely first


def _parts(name: str) -> list[str] | None:
    """The entry's path parts, or None for one to ignore (a folder, macOS clutter, an unsafe path)."""
    path = name.replace("\\", "/")
    if path.endswith("/") or path.startswith("/") or ":" in path:
        return None
    parts = path.split("/")
    if ".." in parts or "__MACOSX" in parts or parts[-1].startswith("."):
        return None
    return parts


def read_upload(data: bytes) -> Package:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise InvalidPackage("the file is not a readable IDML document or .zip package") from e
    with zf:
        infos = zf.infolist()
        if any(i.filename == "designmap.xml" for i in infos):
            return Package(idml=data)
        if len(infos) > _MAX_ENTRIES:
            raise InvalidPackage(f"the package has more than {_MAX_ENTRIES} files")
        idmls, pdfs, links, fonts, indd = [], [], [], [], False
        for info in infos:
            parts = _parts(info.filename)
            if parts is None:
                continue
            name = parts[-1]
            low = name.lower()
            in_links = any(p.lower() == "links" for p in parts[:-1])
            if low.endswith(".idml"):
                idmls.append((name, info))
            elif low.endswith(".indd"):
                indd = True
            elif low.endswith(_FONT_EXTS):
                fonts.append((name, info))
            elif low.endswith(".pdf") and not in_links:
                pdfs.append((name, info))
            elif low.endswith(_LINK_EXTS):
                links.append((low, info))
        if not idmls:
            raise InvalidPackage(
                "the .zip has an .indd but no .idml; in InDesign use File > Package with \"Include IDML\" on"
                if indd else "there is no .idml file in the .zip")
        if len(idmls) > 1:
            raise InvalidPackage("the .zip has more than one .idml: " + ", ".join(n for n, _ in idmls[:5]))
        chosen = [i for _n, i in idmls + pdfs + links + fonts]
        if any(i.file_size > _MAX_FILE_BYTES for i in chosen) or \
                sum(i.file_size for i in chosen) > _MAX_TOTAL_BYTES:
            raise InvalidPackage("the package is too large once unpacked")

        def read(info: zipfile.ZipInfo) -> bytes:
            try:
                with zf.open(info) as f:
                    out = f.read(info.file_size + 1)       # never more than the size checked above
            except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, EOFError) as e:
                raise InvalidPackage(f"{info.filename} in the .zip could not be read") from e
            if len(out) > info.file_size:
                raise InvalidPackage(f"{info.filename} in the .zip is damaged")
            return out

        stem = idmls[0][0].rsplit(".", 1)[0].lower()
        pdfs.sort(key=lambda p: (p[0].rsplit(".", 1)[0].lower() != stem, p[0].lower()))
        return Package(
            idml=read(idmls[0][1]),
            links={n: read(i) for n, i in links},
            fonts={n: read(i) for n, i in fonts},
            pdfs=[(n, read(i)) for n, i in pdfs],
        )
