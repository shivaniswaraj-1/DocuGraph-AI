# DocuGraph AI

ML-driven PDF parsing and Agentic RAG. Work in progress, built in incremental phases.

## Status

| Step | Phase | State |
|---|---|---|
| 4 | Project structure & environment | ✅ Done |
| 5 | PDF extraction & feature engineering | ✅ Done (unit-tested + validated on 4 real PDFs, 1 simulated scan) |
| 6 | Random Forest training & evaluation | 🟡 Pipeline done; baseline trained on **synthetic data only**. No real-world accuracy yet: needs human-annotated PDFs |
| 7–13 | Hierarchy, RAG, agent, API, frontend, Docker | ⏳ Not started |

## Setup (Windows, PowerShell)

Requires Python 3.12 (newer versions lack wheels for parts of the ML stack).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

## Run tests

```powershell
cd backend
python -m pytest
```

## Try the extractor on your own PDF

```powershell
cd backend
python -c "from app.pdf.extractor import extract_document; from app.features.pipeline import build_feature_frame; f = build_feature_frame(extract_document(r'path\to\file.pdf')); print(f[['page_number','text','font_size','is_bold','alignment']].head(30).to_string())"
```

## Structure classifier (Step 6)

Nine line classes: `BODY_TEXT`, `DOCUMENT_TITLE`, `HEADING_H1–H3`, `HEADER`,
`FOOTER`, `CAPTION`, `LIST_ITEM`. Label definitions and the annotation
workflow are in [backend/data/annotations/README.md](backend/data/annotations/README.md).

```powershell
cd backend
python -m app.ml.cli generate-synthetic --docs 60      # SYNTHETIC starter data (git-ignored)
python -m app.ml.cli export-template data/raw_pdfs/x.pdf --pages 1-10
python -m app.ml.cli annotation-status
python -m app.ml.cli train                              # document-level split, metrics report
python -m app.ml.cli predict data/raw_pdfs/x.pdf --pages 1
```

| Data | Folder | Tracked in git |
|---|---|---|
| Human labels for real PDFs | `backend/data/annotations/` | yes |
| Synthetic PDFs + exact generator labels | `backend/data/synthetic/` | no (reproducible from seed) |
| Model + `*.metrics.json` report | `backend/models/` | no |

**Honest status:** the current baseline is trained and tested on synthetic
documents only. Its near-perfect synthetic test score does **not** carry over:
on real papers it confuses abstracts with captions and author lines with
titles. Meaningful accuracy requires annotated real documents (aim for 30+
documents of the kinds you care about before trusting the metrics).
Hyperparameter tuning (Optuna) is deferred until then.

Model files are pickles: only load models you created.

## Backend layout

| Module | Responsibility |
|---|---|
| `app/pdf/extractor.py` | Opens/validates PDFs, extracts lines with typography (PyMuPDF), orchestrates the steps below |
| `app/pdf/scanned.py` | Detects pages without a usable text layer (`text` / `needs_ocr` / `empty`) |
| `app/pdf/ocr.py` | OCR engine interface. **No OCR engine is integrated yet.** |
| `app/pdf/tables.py` | Ruled-table region detection with pdfplumber |
| `app/pdf/layout.py` | Column-aware alignment, indentation and line spacing |
| `app/pdf/fonts.py` | Font-name normalisation and bold/italic/monospace detection |
| `app/pdf/schemas.py` | Pydantic output schema (`ExtractedDocument`, `PageInfo`, `TextLine`) |
| `app/features/pipeline.py` | `ExtractedDocument` → one feature row per line (pandas) |
| `app/features/text.py` | Textual features, section-numbering and bullet detection |
| `app/features/stats.py` | Document statistics: body font size, style frequencies, repeated text |
| `app/features/schema.py` | Ordered, versioned feature column list + validation |
| `app/ml/labels.py` | The 9-class label schema and label parsing |
| `app/ml/annotation.py` | Annotation templates, validation, stale-label detection, label↔feature join |
| `app/ml/synthetic.py` | Synthetic starter-document generator with exact labels |
| `app/ml/dataset.py` | Dataset assembly and document-level train/validation/test split |
| `app/ml/train.py` | Random Forest baseline, evaluation (macro F1, per-class, confusion matrix), report |
| `app/ml/model.py` / `inference.py` | Versioned model save/load with schema checks; line-level prediction |
| `app/ml/cli.py` | Command line for the workflow above |

## Real-world validation (Step 5)

Validated on two two-column papers (CVPR, ACL), a 48-page NIST report, a
244-page LaTeX book, and a 3-page **simulated** scan (rendered images, no text
layer). Test PDFs are kept locally in `backend/data/raw_pdfs/` (git-ignored);
the arXiv papers are under arXiv's non-exclusive distribution licence and must
not be redistributed. Defects found there are covered by synthetic regression
tests in `backend/tests/test_real_world_regressions.py`.

## Known limitations (Step 5)

- Reading order is PyMuPDF's native order. It was correct for the two tested papers; reading-order correction is planned for Step 7.
- Only ruled tables (with drawn borders) are detected. Borderless/booktabs tables are missed (e.g. none found in the NIST report), and chart gridlines can be detected as a table.
- A visual line is split when inline math is a separate PDF block, or when a justified gap is ≥ 1.5 em; such fragments can be labelled RIGHT.
- Alignment of items sharing one row (e.g. author names) is not meaningful.
- "Chapter 1," inside running text can be flagged as numbering.
- Scanned pages are detected but not OCR'd until an OCR engine is integrated.
- Rotated pages, vertical text and text drawn as vector outlines are not specifically handled.
