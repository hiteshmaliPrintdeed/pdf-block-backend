"""Drop paint operations whose clipping region is provably empty.

Some Illustrator exports (e.g. flattened transparency) draw full-page images through a clip that is the
intersection of two regions that don't overlap — the correct result is "paint nothing". pdfium (the
renderer used for previews, OCR and cleanup) mishandles such an empty intersection and paints the whole
image, which can cover artwork painted earlier (a logo vanishing under a white raster).

This pass removes exactly those paints. It tracks the clip as a bounding box in page space; every path's
box includes its curve control points, so a box is never smaller than the area it bounds. When the boxes
of a clip's paths don't overlap, the real clip is empty too, so removing the paint cannot change the
page by the PDF spec. Anything uncertain (text clips, unknown resources, parse errors) leaves the clip
unbounded or the stream untouched, so the pass errs toward keeping paint.

Text-show operators are never removed even under an empty clip: dropping one would move the glyphs that
follow it in the same text object.
"""
from __future__ import annotations

import io
import logging
from typing import Optional

import pikepdf

from .analysis import mat6, mmul

log = logging.getLogger(__name__)

_IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_EPS = 1e-6
_MAX_DEPTH = 12
_MAX_FORM_VISITS = 64  # a form drawn more often than this is left untouched (all its paint kept)

Box = Optional[tuple]  # (x0, y0, x1, y1) in page space; None = unbounded

_PATH_PAINT = {"f", "F", "f*", "B", "B*", "b", "b*", "S", "s"}
_REMOVABLE = _PATH_PAINT | {"Do", "sh", "INLINE IMAGE"}


def _pt(m: tuple, x: float, y: float) -> tuple:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _bbox(pts: list) -> Box:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _intersect(a: Box, b: Box) -> Box:
    if a is None:
        return b
    if b is None:
        return a
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))


def _empty(box: Box) -> bool:
    return box is not None and (box[2] - box[0] <= _EPS or box[3] - box[1] <= _EPS)


def _resource(resources, category: str, name):
    try:
        cat = resources.get(category) if resources is not None else None
        return cat.get(name) if cat is not None else None
    except Exception:
        return None


class _Walker:
    """Collects, per content stream, which removable ops are painted under an empty clip."""

    def __init__(self):
        # stream key -> {op index: True if visible in at least one use}
        self.ops: dict[tuple, dict[int, bool]] = {}
        self.instructions: dict[tuple, list] = {}
        self.visits: dict[tuple, int] = {}
        self.untouchable: set[tuple] = set()

    def walk(self, key: tuple, owner, resources, ctm: tuple, clip: Box, depth: int, stack: tuple):
        if depth > _MAX_DEPTH or key in stack:
            self.untouchable.add(key)
            return
        self.visits[key] = self.visits.get(key, 0) + 1
        if self.visits[key] > _MAX_FORM_VISITS:
            self.untouchable.add(key)
            return
        if key not in self.instructions:
            try:
                self.instructions[key] = list(pikepdf.parse_content_stream(owner))
            except Exception:
                log.warning("clipfix: could not parse content stream %s; left untouched", key)
                self.untouchable.add(key)
                return
        seen = self.ops.setdefault(key, {})
        gs_stack: list = []
        path: list = []
        pending_clip = False

        def mark(idx: int, visible: bool):
            seen[idx] = seen.get(idx, False) or visible

        for idx, (operands, op) in enumerate(self.instructions[key]):
            o = str(op)
            try:
                if o == "q":
                    gs_stack.append((ctm, clip))
                elif o == "Q":
                    if gs_stack:
                        ctm, clip = gs_stack.pop()
                elif o == "cm":
                    ctm = mmul(mat6(operands), ctm)
                elif o in ("m", "l"):
                    path.append(_pt(ctm, float(operands[0]), float(operands[1])))
                elif o == "c":
                    vals = [float(v) for v in operands]
                    path.extend(_pt(ctm, vals[i], vals[i + 1]) for i in (0, 2, 4))
                elif o in ("v", "y"):
                    vals = [float(v) for v in operands]
                    path.extend(_pt(ctm, vals[i], vals[i + 1]) for i in (0, 2))
                elif o == "re":
                    x, y, w, h = (float(v) for v in operands)
                    path.extend(_pt(ctm, px, py)
                                for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)))
                elif o in ("W", "W*"):
                    pending_clip = True
                elif o in _PATH_PAINT or o == "n":
                    if o in _PATH_PAINT:
                        mark(idx, not _empty(clip))
                    if pending_clip:
                        # the new clip takes effect after the path is painted; an empty path clips all
                        clip = _intersect(clip, _bbox(path) or (0.0, 0.0, 0.0, 0.0))
                    path = []
                    pending_clip = False
                elif o in ("sh", "INLINE IMAGE"):
                    mark(idx, not _empty(clip))
                elif o == "Do":
                    visible = not _empty(clip)
                    mark(idx, visible)
                    xobj = _resource(resources, "/XObject", operands[0])
                    if visible and xobj is not None and xobj.get("/Subtype") == "/Form":
                        fctm = mmul(mat6(xobj.get("/Matrix", list(_IDENTITY))), ctm)
                        fclip = clip
                        bb = xobj.get("/BBox")
                        if bb is not None and len(bb) == 4:
                            x0, y0, x1, y1 = (float(v) for v in bb)
                            fclip = _intersect(clip, _bbox([_pt(fctm, x0, y0), _pt(fctm, x1, y0),
                                                            _pt(fctm, x0, y1), _pt(fctm, x1, y1)]))
                        fres = xobj.get("/Resources", resources)
                        self.walk(xobj.objgen, xobj, fres, fctm, fclip, depth + 1, stack + (key,))
            except Exception:
                # an operand we can't read: stop narrowing this stream's clip (keeps everything after)
                log.debug("clipfix: unreadable %s at %s[%d]", o, key, idx, exc_info=True)
                clip = None
                path = []
                pending_clip = False

    def removals(self, key: tuple) -> set[int]:
        if key in self.untouchable:
            return set()
        return {i for i, visible in self.ops.get(key, {}).items()
                if not visible and str(self.instructions[key][i][1]) in _REMOVABLE}


def _collect_forms(resources, owners: dict, seen: set, depth: int) -> None:
    if resources is None or depth > _MAX_DEPTH:
        return
    try:
        xobjs = resources.get("/XObject")
        if xobjs is None:
            return
        for _, x in xobjs.items():
            if x.get("/Subtype") != "/Form" or x.objgen in seen:
                continue
            seen.add(x.objgen)
            owners[x.objgen] = x
            _collect_forms(x.get("/Resources"), owners, seen, depth + 1)
    except Exception:
        log.debug("clipfix: could not list form XObjects", exc_info=True)


def drop_invisible_paints(pdf_bytes: bytes) -> tuple[bytes, int]:
    """Return ``(bytes, removed)``. The input bytes come back unchanged when nothing is removed or
    anything goes wrong."""
    try:
        pdf = pikepdf.open(io.BytesIO(pdf_bytes))
    except Exception:
        log.warning("clipfix: could not open PDF; left untouched", exc_info=True)
        return pdf_bytes, 0
    try:
        w = _Walker()
        owners: dict[tuple, object] = {}
        for pidx, page in enumerate(pdf.pages):
            key = ("page", pidx)
            owners[key] = page
            w.walk(key, page, page.obj.get("/Resources"), _IDENTITY, None, 0, ())
            _collect_forms(page.obj.get("/Resources"), owners, set(), 0)
        removed = 0
        for key, insts in w.instructions.items():
            drop = w.removals(key)
            if not drop or key not in owners:
                continue
            data = pikepdf.unparse_content_stream([ins for i, ins in enumerate(insts) if i not in drop])
            owner = owners[key]
            if isinstance(owner, pikepdf.Page):
                owner.obj.Contents = pdf.make_stream(data)
            else:
                owner.write(data)
            removed += len(drop)
        if not removed:
            return pdf_bytes, 0
        out = io.BytesIO()
        pdf.save(out)
        log.info("clipfix: removed %d paint op(s) drawn under an empty clip", removed)
        return out.getvalue(), removed
    except Exception:
        log.warning("clipfix: pass failed; PDF left untouched", exc_info=True)
        return pdf_bytes, 0
    finally:
        pdf.close()
