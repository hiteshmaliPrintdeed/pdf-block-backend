# pdfblock-backend

Standalone Python backend for the PDF Block Builder. Ingests `.pdf` / `.ai` / `.idml` (or an InDesign package `.zip`), auto-detects
editable blocks, cleans placeholders, injects **OnPrintShop-compatible PDFlib Block** metadata,
extracts/packages fonts, and renders previews — built graphx-shaped so it moves into
`graphx_processing` with minimal rework.

- **No PyMuPDF** (AGPL). Parsing/preview use `pypdf` + `pypdfium2`; low-level edit uses `pikepdf`
  (MPL); fonts via `fonttools`; drawing via `reportlab`.
- **Heavy work on Celery** over Redis; the worker is **DB-less** and touches only S3 (presigned) +
  the Redis jobstore, so it relocates to another host unchanged.
- **Storage is S3 from day one** (MinIO in dev) with presigned upload/download.

## Run (dev)

```bash
# 1. dev dependencies (MinIO :9100 / console :9101, Redis :6381)
docker compose up -d

# 2. python env
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -e .          # Windows
# source .venv/bin/activate && pip install -e .         # macOS/Linux

cp .env.example .env
./.venv/Scripts/python.exe scripts/ensure_bucket.py

# 3. API + worker (two terminals)
./.venv/Scripts/python.exe -m uvicorn pdfblock.api:app --port 8070 --reload
./.venv/Scripts/python.exe -m celery -A pdfblock.celery_app worker -Q ingest,detect,render,export --loglevel INFO -P solo
```
> On Windows, call the venv **python** with `-m` (Application Control may block the `*.exe` shims).
> Use `-P solo` for the Celery worker on Windows.

## Flow / API

1. `POST /documents {filename}` → `{document_id, upload:{url}}` — **PUT the file** to the presigned url.
2. `POST /documents/{id}/ingested` — enqueues ingest → analyze → detect → preview.
3. `GET /documents/{id}` — status, page boxes, `DetectedBlock[]`, `preview_urls` (presigned).
4. `PUT /documents/{id}/blocks {blocks:[...]}` — save edited blocks.
5. `POST /documents/{id}/export` → `{job_id}`; `GET /exports/{job_id}` → `download_url` (OPS zip:
   clean PDF + injected PDFlib blocks + `fonts/` + previews).
6. Fonts: `POST /fonts {filename}` → presigned PUT; `POST /fonts/{id}/registered` (validate/normalize
   to `.ttf`); `GET /fonts`; `GET /fonts/{id}`.

## Modules

```
src/pdfblock/
  config.py      env settings      storage.py   boto3 S3 + presigned     jobstore.py  Redis state
  contracts.py   pydantic boundary (DetectedBlock, Document, FontAsset, ExportJob)
  processing.py  analyze (page boxes) · detect_blocks · render_page_png   (pypdf + pypdfium2)
  ingest.py      pdf/ai passthrough · idml→pdf
  idml*.py       InDesign layout: styles, text, artwork, package .zip
  fontlib.py     add fonts to the stored library
  blocks.py      mask_placeholders · inject_blocks (PDFlib) · extract_embedded_fonts  (pikepdf+fonttools)
  fonts.py       upload validate/normalize + metadata                     (fonttools)
  celery_app.py  tasks.py          api.py (FastAPI)
```

## Status (verified)
Core pipeline checked offline on a generated sample card (no Docker needed): page-box analysis,
block detection (text + image, slugs/size/rect/color), PNG render, **PDFlib `/PieceInfo` block
injection**, embedded-font extraction (TrueType), and font normalize all pass. The live
MinIO/Redis + API + worker round-trip needs the Docker daemon running.

## Known refinements (tracked, not blockers)
- **PDFlib block dict** (`blocks._block_dict`) is to the public spec — reconcile against the user's
  sample OPS PDF; the structure is isolated for a one-spot edit.
- **Per-block font name** from pdfium is best-effort; embedded fonts are still extracted correctly.
  A block with no resolved font reports `no_font_file` (matches the UI).
- **Placeholder cleanup** is a white mask in v1; true content-stream object removal is a later step.
- **CFF/Type1 font extraction** (FontFile3/FontFile) skipped in v1 (TrueType FontFile2 supported).
- **IDML** holds only links to its pictures and fonts. Upload InDesign's package folder as a `.zip`, or attach
  the PDF exported from InDesign (`POST /documents/{id}/artwork-pdf`); that PDF then is the artwork. Without
  either, export is refused while a linked picture is missing. EPS pictures can't be drawn (Ghostscript is
  AGPL); gradients, effects, tables and text wrap get a warning. See `docs/DETECTION_IMPROVEMENTS.md`.

## Moving into graphx-backend
`processing.py`/`render` extend `src/graphx_processing/pdf`; `blocks.*` become new modules there
(+`pikepdf` dep); `celery_app`/`tasks` become `graphx_processing/jobs/handlers` operations; `api.*`
becomes routers+service under `src/app`; storage/jobstore map to `web_storage.py` + core job dispatch.
All deps already exist in graphx **except `pikepdf`**.
