import pytest

from app.ml.synthetic import build_synthetic_corpus


@pytest.fixture(scope="session")
def synthetic_corpus(tmp_path_factory):
    """Small synthetic corpus (12 docs) shared by the ML tests."""
    root = tmp_path_factory.mktemp("synthetic")
    manifest = build_synthetic_corpus(root, n_docs=12, seed=3)
    return root, manifest
