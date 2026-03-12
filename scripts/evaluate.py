from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.metrics import compute_metrics_dict, make_classification_report, save_confusion_matrix
from src.utils import dump_json, ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a prediction CSV with label/prediction columns.")
    parser.add_argument("--input", required=True, help="CSV path containing gold and prediction columns.")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--prediction-column", default="prediction")
    parser.add_argument("--output-dir", default="outputs/logs/manual_eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input)
    labels = sorted(frame[args.label_column].dropna().astype(str).unique().tolist())
    y_true = frame[args.label_column].astype(str).tolist()
    y_pred = frame[args.prediction_column].astype(str).tolist()

    output_dir = ensure_dir(args.output_dir)
    metrics = compute_metrics_dict(y_true, y_pred, labels=labels)
    report_text = make_classification_report(y_true, y_pred, labels=labels)

    dump_json(metrics, Path(output_dir) / "metrics.json")
    Path(output_dir, "classification_report.txt").write_text(report_text + "\n", encoding="utf-8")
    save_confusion_matrix(y_true, y_pred, labels=labels, output_path=Path(output_dir) / "confusion_matrix.png")

    print(f"metrics saved to {Path(output_dir) / 'metrics.json'}")


if __name__ == "__main__":
    main()
