from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import build_label_mappings, load_intent_csv
from src.trainer import train_sklearn_baseline
from src.utils import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Logistic Regression baseline.")
    parser.add_argument("--config", default="configs/tfidf_logreg.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    text_column = config.get("text_column", "text")
    label_column = config.get("label_column", "label")
    train_frame = load_intent_csv(config["train_path"], text_column=text_column, label_column=label_column)
    val_frame = load_intent_csv(config["val_path"], text_column=text_column, label_column=label_column)

    all_labels = train_frame[label_column].tolist() + val_frame[label_column].tolist()
    _, _, ordered_labels = build_label_mappings(all_labels)

    artifacts = train_sklearn_baseline(
        train_frame=train_frame,
        eval_frame=val_frame,
        labels=ordered_labels,
        output_dir=config["output_dir"],
        text_column=text_column,
        label_column=label_column,
        max_features=int(config.get("max_features", 5000)),
        c=float(config.get("c", 1.0)),
    )

    print("validation metrics:")
    for key, value in artifacts.metrics.items():
        print(f"  {key}: {value:.4f}")
    print(f"model saved to {artifacts.model_path}")
    print(f"report saved to {artifacts.report_path}")


if __name__ == "__main__":
    main()
