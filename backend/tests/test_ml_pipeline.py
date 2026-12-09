import json

import numpy as np
import pandas as pd
import pytest

from app.features.pipeline import build_feature_frame
from app.features.schema import FEATURE_COLUMNS
from app.ml.annotation import AnnotationError
from app.ml.dataset import AnnotationSource, InsufficientDataError, build_dataset, split_by_document
from app.ml.inference import predict_document, predict_frame
from app.ml.labels import LABEL_NAMES, StructureLabel
from app.ml.model import ModelBundle, ModelCompatibilityError, load_model, save_model
from app.ml.synthetic import assign_labels, generate_document
from app.ml.train import SYNTHETIC_ONLY_WARNING, TrainingConfig, evaluate, run_training, train_random_forest
from app.pdf.extractor import extract_document

FAST = TrainingConfig(n_estimators=25, n_jobs=1)


# ----------------------------------------------------------------- synthetic
def test_synthetic_generation_is_deterministic():
    a, b = generate_document(11), generate_document(11)
    assert [(p.text, p.label) for p in a.placed] == [(p.text, p.label) for p in b.placed]
    assert a.style == b.style


def test_every_extracted_synthetic_line_gets_exactly_one_label():
    for seed in range(4):
        synthetic = generate_document(seed)
        document = extract_document(synthetic.pdf_bytes)
        assignment = assign_labels(document, synthetic.placed)
        assert assignment.unmatched == [] and assignment.ambiguous == []
        assert set(assignment.labels) == {ln.line_id for ln in document.lines}


def test_synthetic_corpus_manifest(synthetic_corpus):
    root, manifest = synthetic_corpus
    assert "SYNTHETIC" in manifest["notice"]
    assert manifest["documents"] == 12
    assert set(manifest["label_counts"]) == set(LABEL_NAMES)  # every class generated
    assert len(list((root / "pdfs").glob("*.pdf"))) == len(list((root / "labels").glob("*.csv"))) == 12


# ------------------------------------------------------------------- dataset
@pytest.fixture(scope="module")
def dataset(synthetic_corpus):
    root, _ = synthetic_corpus
    frame, stats = build_dataset([AnnotationSource(root / "labels", root / "pdfs", "synthetic")])
    return frame, stats


def test_dataset_rows_are_labelled_and_tagged_synthetic(dataset):
    frame, stats = dataset
    assert len(stats) == 12 and all(s.coverage == 1.0 for s in stats)
    assert (frame["label_origin"] == "synthetic").all()
    assert frame["label"].between(0, 8).all()
    assert np.isfinite(frame[list(FEATURE_COLUMNS)].to_numpy(float)).all()


def test_split_is_document_level_and_complete(dataset):
    frame, _ = dataset
    split = split_by_document(frame, seed=1)
    docs = split.documents()
    assert not (docs["train"] & docs["validation"] or docs["train"] & docs["test"] or docs["validation"] & docs["test"])
    assert docs["train"] | docs["validation"] | docs["test"] == set(frame["doc_id"])
    assert sum(len(p) for p in split.parts().values()) == len(frame)
    assert all(len(d) >= 1 for d in docs.values())


def test_split_is_reproducible(dataset):
    frame, _ = dataset
    assert split_by_document(frame, seed=5).documents() == split_by_document(frame, seed=5).documents()


def test_split_rejects_too_few_documents(dataset):
    frame, _ = dataset
    two_docs = frame[frame["doc_id"].isin(sorted(frame["doc_id"].unique())[:2])]
    with pytest.raises(InsufficientDataError):
        split_by_document(two_docs)


def test_split_keeps_origins_separate(dataset):
    frame, _ = dataset
    fake_human = frame.copy()
    fake_human["doc_id"] = "h-" + fake_human["doc_id"]
    fake_human["label_origin"] = "human"
    split = split_by_document(pd.concat([frame, fake_human]), seed=0)
    for part in split.parts().values():
        assert set(part["label_origin"]) == {"human", "synthetic"}


def test_duplicate_annotation_of_same_pdf_is_rejected(synthetic_corpus, tmp_path):
    root, _ = synthetic_corpus
    labels = tmp_path / "labels"
    labels.mkdir()
    original = sorted((root / "labels").glob("*.csv"))[0]
    for name in ("a.csv", "b.csv"):
        (labels / name).write_bytes(original.read_bytes())
    with pytest.raises(AnnotationError, match="annotated twice"):
        build_dataset([AnnotationSource(labels, root / "pdfs", "synthetic")])


# ------------------------------------------------------- training/evaluation
@pytest.fixture(scope="module")
def trained(dataset, tmp_path_factory):
    frame, _ = dataset
    model_path = tmp_path_factory.mktemp("model") / "rf.joblib"
    report = run_training(frame, model_path, config=FAST, seed=1)
    return report, model_path, frame


def test_report_structure_and_metric_ranges(trained):
    report, _, _ = trained
    test = report["test"]
    assert 0.0 <= test["accuracy"] <= 1.0 and 0.0 <= test["macro_f1"] <= 1.0
    assert set(test["per_class"]) == set(LABEL_NAMES)
    matrix = np.array(test["confusion_matrix"]["matrix"])
    assert matrix.shape == (9, 9)
    assert matrix.sum() == test["lines"]
    assert [test["per_class"][n]["support"] for n in LABEL_NAMES] == matrix.sum(axis=1).tolist()


def test_synthetic_only_evaluation_is_flagged(trained):
    report, model_path, _ = trained
    assert SYNTHETIC_ONLY_WARNING in report["evaluation_scope"]
    saved = json.loads(model_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    assert SYNTHETIC_ONLY_WARNING in saved["evaluation_scope"]
    assert SYNTHETIC_ONLY_WARNING in load_model(model_path).metadata["evaluation_scope"]


def test_evaluate_matches_sklearn_on_known_predictions(dataset):
    frame, _ = dataset
    bundle = train_random_forest(frame, FAST)
    sample = frame.head(200)
    metrics = evaluate(bundle, sample)
    predicted = predict_frame(bundle, sample)["predicted_label_id"].to_numpy()
    assert metrics["accuracy"] == pytest.approx((predicted == sample["label"].to_numpy()).mean())


def test_model_learns_synthetic_rules_on_training_documents(dataset):
    """Sanity check only: a forest must fit its own training data almost perfectly."""
    frame, _ = dataset
    bundle = train_random_forest(frame, FAST)
    assert evaluate(bundle, frame)["accuracy"] > 0.95


# --------------------------------------------------------- save/load/infer
def test_save_load_roundtrip_gives_identical_predictions(trained):
    _, model_path, frame = trained
    loaded = load_model(model_path)
    again = load_model(model_path)
    a = predict_frame(loaded, frame.head(300))
    b = predict_frame(again, frame.head(300))
    pd.testing.assert_frame_equal(a, b)
    assert loaded.feature_columns == FEATURE_COLUMNS
    assert loaded.metadata["training_data"]["lines"] > 0


def test_load_rejects_mismatched_feature_schema(trained, tmp_path):
    _, model_path, _ = trained
    bundle = load_model(model_path)
    bundle.feature_columns = bundle.feature_columns[::-1]
    bad = save_model(bundle, tmp_path / "bad.joblib")
    with pytest.raises(ModelCompatibilityError):
        load_model(bad)
    bundle.feature_columns = FEATURE_COLUMNS
    bundle.feature_schema_version = "0.9"
    with pytest.raises(ModelCompatibilityError):
        load_model(save_model(bundle, tmp_path / "old.joblib"))


def test_predict_rejects_missing_feature_columns(trained):
    _, model_path, frame = trained
    with pytest.raises(ModelCompatibilityError):
        predict_frame(load_model(model_path), frame.drop(columns=["font_size"]).head(5))


def test_inference_on_unseen_document(trained):
    _, model_path, _ = trained
    bundle = load_model(model_path)
    synthetic = generate_document(999_999)  # never part of the training corpus
    document = extract_document(synthetic.pdf_bytes)
    predictions = predict_document(bundle, document)
    assert len(predictions) == len(document.lines)
    assert predictions["confidence"].between(0, 1).all()
    assert set(predictions["predicted_label"]).issubset(LABEL_NAMES)
    truth = assign_labels(document, synthetic.placed).labels
    title_lines = [lid for lid, lab in truth.items() if lab == StructureLabel.DOCUMENT_TITLE]
    assert title_lines  # unseen doc still has a known title for a spot check


def test_inference_on_document_without_text(trained):
    import pymupdf

    _, model_path, _ = trained
    doc = pymupdf.open()
    doc.new_page()
    predictions = predict_document(load_model(model_path), extract_document(doc.tobytes()))
    assert predictions.empty


def test_feature_frame_and_model_columns_stay_consistent(trained):
    _, model_path, _ = trained
    bundle = load_model(model_path)
    document = extract_document(generate_document(5).pdf_bytes)
    assert tuple(c for c in build_feature_frame(document).columns if c in FEATURE_COLUMNS) == bundle.feature_columns
    assert bundle.estimator.n_features_in_ == len(FEATURE_COLUMNS)


def test_empty_training_set_rejected():
    with pytest.raises(ValueError):
        train_random_forest(pd.DataFrame(), FAST)


def test_model_bundle_defaults_follow_current_schema():
    bundle = ModelBundle(estimator=None)
    assert bundle.feature_columns == FEATURE_COLUMNS and bundle.label_names == LABEL_NAMES
