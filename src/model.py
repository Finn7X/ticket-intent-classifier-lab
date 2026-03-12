from __future__ import annotations

import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_tfidf_logreg_pipeline(max_features: int = 5000, c: float = 1.0) -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=max_features)),
            ("classifier", LogisticRegression(max_iter=1000, C=c, class_weight="balanced")),
        ]
    )


def save_sklearn_model(model: Pipeline, output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(model, handle)
    return target


def load_sklearn_model(path: str | Path) -> Pipeline:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)
