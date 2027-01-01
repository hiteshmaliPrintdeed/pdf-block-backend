"""Content-role classification: decide what each detected block is *for* (its print purpose), so the
export knows which blocks are customer-editable fields, which are protected brand artwork to preserve,
and which are a text block's own baked shadow/stencil that should never become an editable image block.

This is orthogonal to ``analysis.classify_block`` (which decides *how* a placeholder is structured, i.e.
the cleanup method). Every decision carries a ``role_confidence`` from several independent signals — no
brand name or object id is ever hardcoded (S1/S3). Thresholds are module constants, calibrated against
the real corpus during verification.

Public API: ``classify_document(blocks, structure, page_heights) -> list[DetectedBlock]`` — mutates each
block's role fields in place and returns the block list. A text block's own stencil/shadow image block is
never an editable picture: it is marked a provisional ``text_shadow`` (issue ``STENCIL_CANDIDATE``) and
resolved by :func:`shadows.attach_shadows` — paired as a drop shadow, or dropped as the text's own
rendering.
"""

from __future__ import annotations

import logging
import re

from . import analysis
from .contracts import DetectedBlock, ProtectedRegion

log = logging.getLogger(__name__)

# ── thresholds (calibrated on the corpus during verification, not guessed finally) ──
_BRAND_HIGH = 0.75     # ≥ ⇒ confidently a brand wordmark/logo → protected, not editable
_STENCIL_OVERLAP = 0.5  # image∩text / min-area for an image block to be a text block's baked rendering
_ISOLATION_FACTOR = 2.0  # a text block whose nearest-neighbour gap exceeds this × its height is "isolated"
# issue tag on an image block pass 1 found to be a text block's own stencil — resolved by
# shadows.attach_shadows (a drop shadow is kept and paired; anything else is dropped as before)
STENCIL_CANDIDATE = "stencil_over_text"
# issue tag on a picture found in the artwork: it stays there until staff switch the field on
DETECTED_PICTURE = "review_image"

# customer-field signals — presence of any means the text is a real field, not branding
_RE_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
_RE_URL = re.compile(r"(www\.|https?://|\.[a-z]{2,4}\b/?)", re.I)
_RE_PHONE = re.compile(r"\d[\d\s().\-]{5,}\d")
_RE_ZIP = re.compile(r"\b\d{4,6}\b")
_RE_ADDRESS = re.compile(
    r"\b(street|st|ave|avenue|road|rd|blvd|boulevard|lane|ln|dr|drive|suite|ste|floor|unit)\b", re.I
)
# generic placeholder field labels ("Name Here", "Title Here", "Your Name", …) — clearly a field
_RE_PLACEHOLDER = re.compile(r"\b(name|title|here|address|phone|email|company|date|price)\b", re.I)


def _matches_field(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return bool(
        _RE_EMAIL.search(t) or _RE_URL.search(t) or _RE_PHONE.search(t)
        or _RE_ZIP.search(t) or _RE_ADDRESS.search(t) or _RE_PLACEHOLDER.search(t)
        or ("," in t and any(ch.isdigit() for ch in t))
    )


def _short_caps(text: str) -> bool:
    t = (text or "").strip()
    words = t.split()
    if not words or len(words) > 2:
        return False
    letters = [c for c in t if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if c.isupper()) / len(letters) >= 0.8


def _rect_tuple(b: DetectedBlock) -> tuple:
    r = b.origin_rect or b.rect
    return (r.x, r.y, r.x + r.w, r.y + r.h)


def _nearest_text_gap(b: DetectedBlock, others: list[DetectedBlock]) -> float:
    """Smallest edge-to-edge gap from ``b`` to any other text block on its page. A brand wordmark sits
    in open space (a large gap); contact-cluster fields are packed in rows (a small gap)."""
    best = float("inf")
    ax0, ay0, ax1, ay1 = b.rect.x, b.rect.y, b.rect.x + b.rect.w, b.rect.y + b.rect.h
    for o in others:
        if o is b or o.page != b.page or o.kind != "text":
            continue
        ox0, oy0, ox1, oy1 = o.rect.x, o.rect.y, o.rect.x + o.rect.w, o.rect.y + o.rect.h
        dx = max(ox0 - ax1, ax0 - ox1, 0.0)
        dy = max(oy0 - ay1, ay0 - oy1, 0.0)
        best = min(best, (dx * dx + dy * dy) ** 0.5)
    return best


def _overlap_fraction(a: tuple, b: tuple) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(min(area_a, area_b), 1e-6)


# role → (editable, protected, requires_review) for a manual override or a reset. Mirrors the auto
# classifier's choices so overriding to a role behaves exactly like the detector choosing it.
_ROLE_DEFAULTS: dict[str, tuple] = {
    "dynamic_text": (True, False, False),
    "dynamic_image": (True, False, False),
    "static_text": (False, True, False),    # fixed text kept in the artwork, not a field
    "brand_wordmark": (False, True, False),
    "logo": (False, True, False),
    "text_shadow": (False, False, False),   # removed with its parent; not a standalone field
    "decoration": (False, True, False),
    "background": (False, True, False),
    "manual_review": (False, True, True),
}


def role_defaults(role: str) -> tuple:
    """(editable, protected, requires_review) for a role — used by manual override / reset endpoints."""
    return _ROLE_DEFAULTS.get(role, (True, False, False))


def _set_role(b: DetectedBlock, role: str, conf: float, *, editable: bool, protected: bool,
              review: bool = False, reason: str = "") -> None:
    b.content_role = role
    b.detected_role = role
    b.role_confidence = round(max(0.0, min(1.0, conf)), 3)
    b.editable = editable
    b.protected = protected
    if not editable:
        b.exported = False
    if review:
        b.requires_review = True
        if reason and reason not in b.review_reasons:
            b.review_reasons.append(reason)


def classify_document(
    blocks: list[DetectedBlock], structure: analysis.Structure, page_heights: list[float],
    preserve_authoritative_roles: bool = False,
) -> list[DetectedBlock]:
    """Assign ``content_role``/``role_confidence``/``protected``/``editable`` to every block and mark the
    image blocks that are really a text block's baked stencil/shadow as provisional ``text_shadow``
    candidates (non-editable, not exported) for :func:`shadows.attach_shadows`. Mutates in place;
    returns the blocks.

    When ``preserve_authoritative_roles`` is True, any block that already carries a ``content_role``
    (e.g. an embedded OPS ``dynamic_text`` field) is left untouched in every role pass, so an
    authoritative field can never be silently downgraded. The default (False) keeps behaviour
    identical for all existing callers (the passes already skip text blocks with a set role; the flag
    makes that guarantee intentional and extends it across passes)."""
    text_blocks = [b for b in blocks if b.kind == "text"]

    # ── pass 1: suppress a text block's own stencil/shadow image (S1 multi-signal) ──
    for b in blocks:
        if b.kind != "image":
            continue
        if preserve_authoritative_roles and b.content_role is not None:
            continue  # authoritative role already assigned — never reclassify
        ph = page_heights[b.page] if b.page < len(page_heights) else 0.0
        img_dev = analysis.block_rect_dev(b, ph)
        # structural signal: a solo-form stencil whose placement matches this image block
        stencil = None
        for ip in structure.image_paints:
            if ip.page != b.page or not (ip.is_stencil and ip.form_solo):
                continue
            if _overlap_fraction(img_dev, ip.device_rect) >= _STENCIL_OVERLAP:
                stencil = ip
                break
        if stencil is None:
            # not a stencil → a genuine picture; whether a customer may replace it is for staff to say
            _set_role(b, "dynamic_image", 0.6, editable=True, protected=False)
            b.exported = False
            continue
        # geometric signal: the stencil overlaps a real text block → it is that text's rendering
        over_text = any(
            tb.page == b.page and _overlap_fraction(_rect_tuple(b), _rect_tuple(tb)) >= _STENCIL_OVERLAP
            for tb in text_blocks
        )
        if over_text:
            # a text block's own stencil: never an editable image. Kept as a provisional text_shadow
            # candidate for shadows.attach_shadows, which scores it as a drop shadow (and drops it, as
            # before, when it is just the text's own rendering).
            _set_role(b, "text_shadow", 0.6, editable=False, protected=False)
            if STENCIL_CANDIDATE not in b.issues:
                b.issues.append(STENCIL_CANDIDATE)
        else:
            # a stencil with no text block of its own — keep but flag for review rather than guess
            _set_role(b, "manual_review", 0.4, editable=False, protected=True,
                      review=True, reason="unassociated_stencil")

    kept = list(blocks)

    # ── pass 2: brand wordmark / logo vs editable field (S3 multi-signal, confidence-scored) ──
    for b in kept:
        if b.kind != "text" or b.content_role is not None:
            continue
        text = b.text or ""
        is_ocr = getattr(b, "source", "vector") == "ocr"
        field = _matches_field(text)
        isolated = _nearest_text_gap(b, kept) > _ISOLATION_FACTOR * max(b.rect.h, 1.0)
        words = len((text or "").split())
        short = 0 < words <= 2          # a wordmark is 1–2 words (case-independent; OCR case is noisy)
        caps = _short_caps(text)

        # Only text BAKED into the artwork (OCR-recovered) that matches no customer-field pattern can be
        # branding — a live vector field ("Name Here") or anything matching a phone/email/url/address
        # pattern is always a customer field and stays editable (never silently branded; S3).
        if field or not is_ocr:
            _set_role(b, "dynamic_text", b.confidence, editable=True, protected=False)
            continue
        if not isolated:
            # baked text sitting among the contact fields (e.g. an address line OCR missed a pattern on)
            # — keep it editable rather than protect it.
            _set_role(b, "dynamic_text", 0.6, editable=True, protected=False)
            continue

        # isolated, baked, non-field text — a wordmark candidate sitting in open artwork.
        score = 0.40 + (0.35 if short else 0.0) + (0.15 if caps else 0.0) + 0.10
        if short and score >= _BRAND_HIGH:
            _set_role(b, "brand_wordmark", score, editable=False, protected=True)
        else:
            # a longer isolated baked line — could be a tagline or a dealer name; text read from a picture
            # is never exported on its own, so staff decide by switching it on
            _set_role(b, "dynamic_text", 0.5, editable=True, protected=False)

    # any remaining image block already got dynamic_image above; nothing else to do
    return kept


def protected_regions_for(blocks: list[DetectedBlock]) -> list[ProtectedRegion]:
    """Seed a :class:`ProtectedRegion` over every protected block (logo/brand/uncertain), so the cleanup
    never removes or inpaints its artwork. Recomputed whenever roles change (detection or a manual
    override), since protection is derived from the current roles — the original artwork is never
    mutated, so this can always be rebuilt from scratch."""
    out: list[ProtectedRegion] = []
    for b in blocks:
        if not b.protected:
            continue
        r = b.origin_rect or b.rect
        kind = "logo" if b.content_role in ("logo", "brand_wordmark") else "manual"
        out.append(ProtectedRegion(
            page=b.page, rect=r, kind=kind, block_id=b.id,
            reason=f"{b.content_role or 'protected'} (role_confidence={b.role_confidence})",
        ))
    return out
