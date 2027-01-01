# Flattened-PDF detection: root cause, fixes, and results

Scope: improve auto-detection and block generation for flattened print PDFs (ZIP 3) so the output
approaches the 9–11 meaningful editable blocks in the OnPrintShop reference exports (ZIP 4), without
hardcoding Acura specifics, without PyMuPDF, and without regressing Illustrator (ZIP 1) detection.
All changes are in the standalone `pdfblock-backend` (no GraphX repo changes).

Files changed:
- `src/pdfblock/processing.py` — detection rewrite (clustering, fonts, images, confidence, flags, OCR hook)
- `src/pdfblock/blocks.py` — placeholder cleanup rewrite (background-sampled mask)
- `src/pdfblock/ocr.py` — **new** optional OCR fallback (RapidOCR, lazy import)
- `src/pdfblock/contracts.py` — `DetectedBlock.confidence`, `Document.warnings`
- `src/pdfblock/config.py` — `ocr_enabled` / `ocr_dpi` / `ocr_min_confidence`
- `src/pdfblock/tasks.py` — carry detection warnings onto the document; pass OCR settings
- `pyproject.toml` — optional `[ocr]` extra (`rapidocr-onnxruntime`)

---

## 1. Root-cause analysis

Evidence gathered by dumping raw page objects (pypdfium2) for ZIP 3 and the real PDFlib block
dictionaries for ZIP 4.

| Symptom | Cause |
|---|---|
| 22–60 blocks instead of 9–11 | Flattened text is drawn **one glyph per text object** (153 objects for ~10 lines in Acura_1). The old merge keyed on each glyph's **vertical centre**, which drifts between caps, lowercase and descenders, so a single line fragmented into many blocks. |
| Spurious image blocks | Every ZIP 3 page stacks **5–6 full-page images** (`0,0,261,153`) — the background/logo artwork. The old detector emitted them as blocks; the OPS reference has **zero** image blocks. |
| `font = None` | pdfium cannot read the base name of **subset** fonts (`ABCDEF+HelveticaLTStd-BoldCond-Identity-H`). The name is still in the page's `/Resources/Font/BaseFont`. |
| `fontsize = 1` | Flattened glyphs are drawn at nominal size 1 with the real size in the object's transformation **matrix**. |
| Small files (Acura_4–9) detect only 2–3 fields | Those cards have only **2–3 live text lines**; the other 6–7 fields are **rasterized into the background image** (0 text objects, 0 path objects for them). They are unrecoverable by text extraction — OCR territory. |

Key realisation: the OPS reference itself is **one block per physical text line**, right/left aligned
to a column edge, and the tight glyph bounding box ≈ the OPS `/Rect`. So the correct target is to
reassemble glyphs into **lines**, not words or arbitrary clusters. (Where the reference splits a
stacked logo into `/First class` + `/Motors`, our detector reproduces that split.)

## 2. Fixes implemented

1. **Baseline line-clustering** (`_cluster_text_lines`): glyphs grouped by shared **baseline**
   (bottom coordinate, tolerance ∝ font size), then each line split into blocks **only** on a large
   horizontal gap (> 2.5× size) — a genuine second column. Word spacing is reconstructed from gaps.
2. **Matrix-aware font size** (`_effective_size`): `raw_size × matrix_scale` recovers the true pt
   size (8, 10, 14.3…) from size-1 glyphs.
3. **Font resolution from resources** (`_page_font_lists` + `_clean_font_name`): reads
   `/Resources/Font/BaseFont`, strips the `ABCDEF+` subset tag and `-Identity-H` encoding suffix. A
   page with exactly one text font assigns it unambiguously; multiple fonts → left unset and tagged
   `font_ambiguous` (never a wrong guess).
4. **Image policy**: images ≥ 55 % of the page (background) or ≤ 0.4 % (decoration) are dropped;
   mid-size images survive as low-confidence (`review_image`) candidates.
5. **Alignment inference** (`_infer_align`): the most consistent edge across lines (left/right/center)
   is preserved, matching the reference's right-aligned columns.
6. **Confidence + review flags**: every block carries `confidence` (0–1); low-confidence and
   font-ambiguous blocks are tagged for manual review. Pages that are image-heavy with little live
   text raise a document **warning** (rasterized fields may be missing — OCR needed).
7. **Placeholder cleanup** (`mask_placeholders`): the mask is painted in the **sampled local
   background colour** (median of a ring just outside the block) instead of white, so it blends into
   coloured/gradient/photo backgrounds. Background images, logos and vector artwork are never
   touched. (True object removal was tested and rejected — pdfium's `GenerateContent` dropped the
   background image and logo.)

## 3. Results — ZIP 3 flattened (detected text blocks vs OPS reference)

| File | OPS ref | Detected text | Match | Notes |
|---|---|---|---|---|
| Acura_1 | 10 | 10 | yes | text labels reproduced exactly |
| Acura_2 | 11 | 11 | yes | incl. `First class`/`Motors` split (as in reference) |
| Acura_3 | 9 | 9 | yes | |
| Acura_10 | 9 | 9 | yes | |
| Acura_11 | 0 | 9 | — | reference has no blocks saved; our 9 is real text |
| Acura_12 | 9 | 8 | close | one flattened field merged |
| Acura_4 | 9 | 2 live → **10** with OCR | OCR | 8 fields recovered (incl. logo "ACURA") |
| Acura_5 | 10 | 3 live → **11** with OCR | OCR | |
| Acura_6 | 9 | 2 live → **10** with OCR | OCR | |
| Acura_7 | 9 | 2 live → **10** with OCR | OCR | |
| Acura_8 | 9 | 2 live → **9** with OCR | OCR | exact |
| Acura_9 | 10 | 3 live → **11** with OCR | OCR | |

- **Text-extractable files (6/12): exact or near-exact** match (was 22–60 blocks).
- **Rasterized files (6/12):** live text + OCR recovery brings them to 9–11 blocks (±1 for the logo),
  all OCR blocks capped at confidence 0.6 and tagged `ocr` for review. OCR text is accurate
  ("Name Here", "Ph: 000-000-0000", "Title Here"…).
- **Font identification:** 100 % match to OPS `/fontname` (`HelveticaLTStd-BoldCond`) on all files.
- **Image false-positives:** 0 (was 3–6 per file).
- **Bounding boxes:** tight glyph bbox ≈ OPS `/Rect` (e.g. "Name Here" detected `202.4–247.8`,
  OPS `202.3–247.0`).
- **Processing time:** 4–35 ms per card (detection), well within budget.
- **OPS metadata:** injected block count == detected text count on all 12; dict structure unchanged
  and already matched to the reference (`/Type /Block`, `/Subtype /Text`, `/Rect`, `/fillcolor`…).

## 4. Results — ZIP 1 Illustrator (.ai) — no regression

All 12 `.ai` files match the OPS block counts (10/11/9/9/10/9/9/9/10/9/9/9) and now resolve
`font = HelveticaLTStd-BoldCond` (previously `None`). Spurious image blocks removed. 4–11 ms each.

Before/after page previews and regenerated `_block.pdf` for all 12 flattened cards are in
`samples/compare/*_{before,after}.png` and `samples/out/*_block.pdf`.

## 4b. IDML (InDesign) — native layout

A PDF is a finished page; an IDML is the instructions for one, and it contains neither its pictures nor its
fonts, only links to them. `src/pdfblock/idml.py` therefore lays the document out itself:

- **Styles** (`idmlxml.py`, `idmltext.py`) — each value comes from the text run, then its character style, then
  the paragraph, then its paragraph style, following `BasedOn`. All Caps, tints and spot colours included.
- **Text position** (`idmltext.flow`) — InDesign's rules: first baseline = frame top + inset + font ascent,
  then leading, paragraph spacing and the baseline grid. Without the font the ascent is an estimate; a warning
  says so, and fields nobody moved are placed exactly once the font is uploaded.
- **Fields** — one per text line, like PDF/AI. A paragraph that wraps is one field and needs review.
- **Artwork** (`idmldraw.py`) — shapes, groups, master items, clipped pictures, bleed. CMYK stays CMYK, a spot
  colour stays a Separation plate, and text is drawn as outlines. Fields are left out by `source_ref`, so a
  moved field leaves no old text behind.
- **Pictures and fonts** (`idmlpackage.py`) — taken from InDesign's package folder uploaded as a `.zip`.
- **Exported PDF** (`tasks.check_artwork_pdf`) — when the package has one, or one is attached, and it matches
  (page count, trim size, most text lines), it is the artwork, and the IDML's exact styles are copied onto its
  fields.

Export is refused while a linked picture is missing. EPS can't be drawn (Ghostscript is AGPL); it comes with
the exported PDF. Gradients, effects, tables, text wrap and text on a path only get a warning.

| Template | Pages | Fields | Linked pictures |
|---|---|---|---|
| JMA BZCard | 2 | 7 | 1 |
| JMFE 100 BZCard | 2 | 8 | 6 |
| SET BZCard | 2 | 6 | 1 |

On the SET card, baselines are within 0.01 pt and shapes within 0.01 pt of the PDF exported from InDesign.

## 5. Outlined / rasterized text — OCR fallback (implemented)

> **Changed since:** OCR no longer runs during detection (it turned logos into text fields), and
> `OCR_ENABLED` is gone. `POST /documents/{id}/find-text` ("Find text in picture" in the builder) runs it on
> request (`processing.find_picture_text`); what it finds is added switched off. Likewise a picture is
> listed but not exported until staff switch it on. The rest of this section describes the first version.

6 of 12 flattened cards have most fields rasterized into the background image; their **text content**
is recoverable only by OCR. Engine chosen: **RapidOCR** (`rapidocr-onnxruntime`, Apache-2.0,
pip-only, CPU/onnxruntime — no native binary, GraphX-compatible). Tesseract was rejected (needs a
system binary); EasyOCR rejected (PyTorch, heavy).

Design (`src/pdfblock/ocr.py` + the OCR branch in `detect_blocks`):
- **Lazy import** — the core has no hard dependency; without the `[ocr]` extra, `available()` is
  False and detection falls back to live-text + a flag.
- **Flagged pages only** — OCR runs **only** when a page is rasterized (near-full-page image + ≤ 4
  live text blocks). Text-live pages never invoke it (verified: 0 OCR blocks added, ~40 ms).
- **Reviewable output** — recovered lines become blocks with position, approximate size, recovered
  text, confidence **capped at 0.6**, and an `ocr` issue tag. Lines overlapping a live block
  (IoU ≥ 0.3) are de-duplicated.
- **Config** — `OCR_ENABLED` (default on when installed), `OCR_DPI` (220), `OCR_MIN_CONFIDENCE`
  (0.4).

Results: rasterized cards recover to 9–11 blocks (Acura_8 exact 9/9), text accurate. Cost ~4–5 s per
flagged page (CPU inference; engine stays warm in the worker). The logo text ("ACURA") is sometimes
recovered as an extra low-confidence block — intentional over-recovery for manual review, not a
silent false field.

Install: `pip install "pdfblock-backend[ocr]"`.

## 6. Remaining limitations

- OCR over-recovers logo text (e.g. "ACURA") as a low-confidence block to delete; OCR adds ~4–5 s
  per flagged page.
- Acura_12: one flattened field pair merges (8 vs 9).
- Cleanup over photographic backgrounds is a best-effort colour-matched rectangle; perfect removal
  of text baked into a photo needs inpainting (out of scope). Flagged via the page warning.
- CFF/Type1 embedded fonts are not yet extracted for packaging (only TrueType `/FontFile2`).

## 7. Not yet verified

OPS import: the generated `_block.pdf` files have not been imported into a live OnPrintShop instance.
Per the plan, "complete OPS compatibility" is claimed only after a successful import + personalization
in OPS (your manual step).
