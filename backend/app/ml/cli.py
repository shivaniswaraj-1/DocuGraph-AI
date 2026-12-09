"""Command line for the structure-classification workflow.

Run from the ``backend`` folder::

    python -m app.ml.cli generate-synthetic --docs 60
    python -m app.ml.cli export-template data/raw_pdfs/paper.pdf --pages 1-5
    python -m app.ml.cli annotation-status
    python -m app.ml.cli train --origins synthetic
    python -m app.ml.cli predict data/raw_pdfs/paper.pdf --pages 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from app.ml.annotation import AnnotationError, export_template, parse_page_ranges, read_annotation_csv
from app.ml.dataset import DATA_DIR, BACKEND_DIR, InsufficientDataError, build_dataset, default_sources
from app.ml.inference import predict_document
from app.ml.labels import LABEL_NAMES
from app.ml.model import load_model
from app.ml.synthetic import build_synthetic_corpus
from app.ml.train import TrainingConfig, format_report, run_training
from app.pdf.extractor import extract_document

DEFAULT_MODEL = BACKEND_DIR / "models" / "structure_classifier.joblib"


def _generate(args: argparse.Namespace) -> int:
    manifest = build_synthetic_corpus(DATA_DIR / "synthetic", args.docs, args.seed, overwrite=args.overwrite)
    print(manifest["notice"])
    print({k: v for k, v in manifest.items() if k != "notice"})
    return 0


def _export(args: argparse.Namespace) -> int:
    pdf = Path(args.pdf)
    out = Path(args.out) if args.out else DATA_DIR / "annotations" / f"{pdf.stem}.csv"
    bundle = load_model(args.model) if args.model else None
    path, rows = export_template(
        pdf, DATA_DIR / "raw_pdfs", out, pages=parse_page_ranges(args.pages), bundle=bundle, overwrite=args.overwrite
    )
    print(f"Wrote {rows} rows to {path}" + (" (with model suggestions; review every row)" if bundle else ""))
    return 0


def _status(_: argparse.Namespace) -> int:
    files = sorted((DATA_DIR / "annotations").glob("*.csv"))
    if not files:
        print("No human annotation files in data/annotations/")
    for path in files:
        try:
            frame = read_annotation_csv(path)
        except AnnotationError as exc:
            print(f"INVALID  {path.name}: {exc}")
            continue
        labelled = frame["label_id"].notna().sum()
        counts = frame["label_id"].dropna().map(lambda i: LABEL_NAMES[int(i)]).value_counts().to_dict()
        print(f"{path.name}: {labelled}/{len(frame)} rows labelled ({labelled / len(frame):.0%}) {counts}")
    return 0


def _train(args: argparse.Namespace) -> int:
    sources = default_sources()
    chosen = [sources[o.strip()] for o in args.origins.split(",")]
    frame, stats = build_dataset(chosen)
    for s in stats:
        print(f"  [{s.origin}] {s.file}: {s.labelled_rows}/{s.total_rows} labelled")
    if frame.empty:
        print("No labelled data found for origins:", args.origins)
        return 1
    config = TrainingConfig(n_estimators=args.n_estimators, random_state=args.seed)
    try:
        report = run_training(frame, args.out, config=config, seed=args.seed)
    except InsufficientDataError as exc:
        print(f"Cannot train: {exc}")
        return 1
    print(format_report(report))
    print(f"\nModel: {args.out}\nReport: {Path(args.out).with_suffix('.metrics.json')}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    bundle = load_model(args.model)
    predictions = predict_document(bundle, extract_document(args.pdf))
    pages = parse_page_ranges(args.pages)
    if pages:
        predictions = predictions[predictions["page_number"].isin(pages)]
    with pd.option_context("display.width", 200, "display.max_colwidth", 70, "display.max_rows", 500):
        print(predictions[["page_number", "predicted_label", "confidence", "text"]].round(3).to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ml.cli", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-synthetic", help="generate SYNTHETIC starter PDFs with exact labels")
    p.add_argument("--docs", type=int, default=60)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_generate)

    p = sub.add_parser("export-template", help="write an annotation CSV for a PDF in data/raw_pdfs")
    p.add_argument("pdf")
    p.add_argument("--pages", help="e.g. 1-5,8 (default: all)")
    p.add_argument("--model", help="pre-fill suggestions from this model (review every row)")
    p.add_argument("--out")
    p.add_argument("--overwrite", action="store_true", help="replace an existing file (destroys its labels)")
    p.set_defaults(func=_export)

    p = sub.add_parser("annotation-status", help="validate human annotation files and show progress")
    p.set_defaults(func=_status)

    p = sub.add_parser("train", help="train + evaluate the Random Forest baseline")
    p.add_argument("--origins", default="human,synthetic", help="comma list of: human, synthetic")
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=str(DEFAULT_MODEL))
    p.set_defaults(func=_train)

    p = sub.add_parser("predict", help="predict line labels for a PDF")
    p.add_argument("pdf")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--pages")
    p.set_defaults(func=_predict)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (AnnotationError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
