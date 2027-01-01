"""Contact details inside a line of text: which parts of a line are separate fields.

A card often sets its e-mail and website (or two phone numbers) as one line of text. Customers fill them
in separately, so each becomes its own field. These are plain text rules; :mod:`processing` finds where
the characters are on the page.
"""

from __future__ import annotations

import re

_TLDS = "com|net|org|edu|gov|biz|info|us|ca|uk|au|in|io|co"
_EMAIL = r"[^\s@•·|,;<>()]+@[^\s@•·|,;<>()]+\.[A-Za-z]{2,}"
_URL = (r"(?:https?://|www\.)[^\s•·|,;<>()]+"
        rf"|(?<![\w@.\-])[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.(?:{_TLDS})(?![\w.@\-])(?:/[^\s•·|,;]*)?")
_PHONE = (r"(?<![\w.])(?:\+\d[\d\s().\-]{7,}\d|(?:1[\s.\-])?\(?\d{3}\)?[\s.\-/]{0,2}\d{3}[\s.\-]\d{4})(?!\d)"
          r"(?:\s*(?:ext\.?|x)\s*\d+)?")
_TOKEN = re.compile(f"{_EMAIL}|{_URL}|{_PHONE}", re.I)

# a mark that separates two pieces of information, or a run of spaces wide enough to do so
_SEPARATOR = re.compile(r"\s*[•·|]\s*|\s+[–—/\-]\s+|\s{3,}")
_TRIM = " \t\u00a0•·|,;–—/-"
# what may introduce a detail: a word or three ending in a colon ("Toll Free:"), or a usual short label
_LABEL = re.compile(
    r"(?:[A-Za-z][\w.\-]*(?:\s+[A-Za-z][\w.\-]*){0,2}\s*:"
    r"|(?:phone|ph|p|telephone|tel|t|fax|f|cell|c|mobile|mob|m|direct|d|office|o|main|home|h|work|w|toll[\s-]free"
    r"|e-?mail|e|website|web|url)[.:#]?)", re.I)

_CONTACT_END = re.compile(r"(?:\S+@\S*|(?:https?://|www\.)\S*)$", re.I)
_ENDS_IN_TLD = re.compile(rf"\.(?:{_TLDS})$", re.I)
_FRAGMENT = re.compile(r"[A-Za-z0-9._/\-]{1,40}")
_TLD_TAIL = 3       # a top-level domain broken across lines leaves at most this many letters


def split_spans(text: str) -> list[tuple[int, int]]:
    """The parts of ``text`` that are fields of their own, as (start, end) positions; empty when the line
    is one field. Only a line holding two or more contact details is split, and only when everything else
    in it is a label or stands apart behind a separator — a sentence that mentions two stays whole."""
    if len(_TOKEN.findall(text)) < 2:
        return []
    pieces: list[tuple[int, int, int]] = []      # start, end, details inside
    at = 0
    for sep in [*_SEPARATOR.finditer(text), None]:
        end = sep.start() if sep else len(text)
        # a separator-like mark inside a detail ("a-b@c.com", "https://x.com/a") is part of it
        if sep and any(m.start() < sep.end() and sep.start() < m.end() for m in _TOKEN.finditer(text)):
            continue
        if text[at:end].strip(_TRIM):
            pieces.append((at, end, len(_TOKEN.findall(text[at:end]))))
        at = sep.end() if sep else end
    out: list[tuple[int, int]] = []
    plain = False
    for start, end, details in pieces:
        if details == 0:
            if plain:                            # "100 Main Street • Columbia, KY" is one address
                out[-1] = (out[-1][0], end)
            else:
                out.append((start, end))
            plain = True
            continue
        plain = False
        if details == 1:
            out.append((start, end))
            continue
        inner = _split_labelled(text, start, end)
        if not inner:
            return []
        out += inner
    return [_trimmed(text, s, e) for s, e in out] if len(out) > 1 else []


def _split_labelled(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a piece at its details, each with the label before it; empty when other words are in between."""
    out = []
    at = start
    for m in _TOKEN.finditer(text, start, end):
        before = text[at:m.start()].strip(_TRIM)
        if before and not _LABEL.fullmatch(before):
            return []
        out.append((at, m.end()))
        at = m.end()
    return [] if text[at:end].strip(_TRIM) else out


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start] in _TRIM:
        start += 1
    while end > start and text[end - 1] in _TRIM:
        end -= 1
    return start, end


def continues(text: str, below: str) -> bool:
    """Whether ``below`` is the broken-off end of the e-mail or web address ``text`` ends with
    ("jane@example.co" + "m")."""
    m = _CONTACT_END.search(text)
    if m is None or not _FRAGMENT.fullmatch(below):
        return False
    head = m.group()
    domain = head.rsplit("@", 1)[-1]
    joined = re.search(r"\.([A-Za-z]{2,})(?:/\S*)?$", domain + below)
    if joined is None or joined.group(1).lower() not in _TLDS.split("|"):
        return False
    if _ENDS_IN_TLD.search(domain):
        # already complete by itself: only a longer ending ("co" → "com") says the line was broken
        return below.isalpha() and len(below) <= _TLD_TAIL and below.islower()
    return not re.search(r"\.[A-Za-z]{2,}$", domain) or below.isalpha()
