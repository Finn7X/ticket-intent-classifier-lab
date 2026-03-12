from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.metrics import compute_metrics_dict, make_classification_report, save_confusion_matrix
from src.model import build_tfidf_logreg_pipeline, save_sklearn_model
from src.utils import dump_json, ensure_dir


@dataclass(frozen=True)
class SklearnArtifacts:
    model_path: Path
    metrics_path: Path
    report_path: Path
    confusion_matrix_path: Path
    metrics: dict[str, float]


def train_sklearn_baseline(
    train_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
    labels: list[str],
    output_dir: str | Path,
    text_column: str = "text",
    label_column: str = "label",
    max_features: int = 5000,
    c: float = 1.0,
) -> SklearnArtifacts:
    directory = ensure_dir(output_dir)
    pipeline = build_tfidf_logreg_pipeline(max_features=max_features, c=c)
    pipeline.fit(train_frame[text_column], train_frame[label_column])

    predictions = pipeline.predict(eval_frame[text_column])
    metrics = compute_metrics_dict(eval_frame[label_column], predictions, labels=labels)
    report_text = make_classification_report(eval_frame[label_column], predictions, labels=labels)

    model_path = save_sklearn_model(pipeline, directory / "model.pkl")
    metrics_path = dump_json(metrics, directory / "metrics.json")
    report_path = directory / "classification_report.txt"
    report_path.write_text(report_text + "\n", encoding="utf-8")
    confusion_matrix_path = save_confusion_matrix(
        eval_frame[label_column],
        predictions,
        labels=labels,
        output_path=directory / "confusion_matrix.png",
    )

    return SklearnArtifacts(
        model_path=model_path,
        metrics_path=metrics_path,
        report_path=report_path,
        confusion_matrix_path=confusion_matrix_path,
        metrics=metrics,
    )
