# Annotation guide: document-structure labels

This folder holds **human annotations of real PDFs only**. Synthetic,
programmatically generated data lives in `backend/data/synthetic/` and must
never be copied here.

## Workflow

1. Put the PDF in `backend/data/raw_pdfs/`.
2. Export a template (one row per extracted text line):
   ```powershell
   cd backend
   python -m app.ml.cli export-template data/raw_pdfs/paper.pdf --pages 1-6
   ```
   Add `--model models/structure_classifier.joblib` to pre-fill
   `suggested_label` / `suggested_confidence` from a trained model.
   Suggestions are only a starting point. **Always check every row.**
3. Open `data/annotations/<name>.csv` (Excel: *Data → From Text/CSV*, UTF-8) and
   fill the `label` column. Leave `label` empty for rows you have not reviewed;
   they are ignored. Use `notes` for doubts.
4. Check progress and label validity:
   ```powershell
   python -m app.ml.cli annotation-status
   ```
5. Train:
   ```powershell
   python -m app.ml.cli train
   ```

Do not edit `doc_id`, `line_id` or `text`. They link each label to the
extracted line. If the extractor changes, training reports the file as stale
and the template must be re-exported.

## Labels

`label` accepts the name (case-insensitive) or the id.

| id | name | Use for | Not for |
|---|---|---|---|
| 0 | `BODY_TEXT` | Running paragraph text, abstract text, author/affiliation lines, table-cell text, figure-internal text, references | |
| 1 | `DOCUMENT_TITLE` | The main title of the document (every line of a multi-line title) | Section headings, running headers that repeat the title |
| 2 | `HEADING_H1` | Top-level section headings ("1 Introduction", "Chapter 3", "Abstract", "References") | |
| 3 | `HEADING_H2` | Second-level headings ("2.1 Data") | |
| 4 | `HEADING_H3` | Third-level and deeper headings ("2.1.3 …", bold run-in headings that start a paragraph) | |
| 5 | `HEADER` | Running headers repeated in the top margin (journal name, short title, page number at top) | The document title on page 1 |
| 6 | `FOOTER` | Running footers in the bottom margin (page numbers, copyright line repeated per page) | Footnotes (use `BODY_TEXT`) |
| 7 | `CAPTION` | Figure/table captions, every line ("Figure 2: …", "Table 1. …") | Text inside the figure or table |
| 8 | `LIST_ITEM` | Every line of a bulleted or numbered list item, including continuation lines | Numbered section headings |

## Edge cases

- **Heading level** follows the document's own hierarchy, not the font size.
  If a document has no numbering, use visual hierarchy (largest heading style = H1).
- **Table of contents** entries are `LIST_ITEM`.
- **Equations** and code lines are `BODY_TEXT`.
- **Mixed lines** (a heading merged with body text on one extracted line):
  label by the dominant part and write `mixed` in `notes`.
- **Extraction errors** (garbled text): label as best you can and write
  `extraction-error` in `notes`.

## Data hygiene

- Annotate whole pages where possible; partial pages bias the class balance.
- The train/validation/test split is **by document**. Several CSVs of the same
  PDF are rejected, because they would leak between splits.
- Only add PDFs you are allowed to store; this folder is tracked in git, but
  `raw_pdfs/` is not.
