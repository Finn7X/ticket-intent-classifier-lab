from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.model import load_sklearn_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a saved sklearn baseline model.")
    parser.add_argument("--model", required=True, help="Path to model.pkl")
    parser.add_argument("--text", action="append", default=[], help="Input text. Can be passed multiple times.")
    parser.add_argument("--input-file", help="Optional CSV file with a text column.")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output-file", help="Optional CSV file for batch predictions.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_sklearn_model(args.model)

    texts: list[str] = []
    frame: pd.DataFrame | None = None

    if args.input_file:
        frame = pd.read_csv(args.input_file)
        texts.extend(frame[args.text_column].astype(str).tolist())
    texts.extend(args.text)

    if not texts:
        raise ValueError("provide --text or --input-file")

    predictions = model.predict(texts)

    if frame is not None and args.output_file:
        output = frame.copy()
        output["prediction"] = predictions[: len(frame)]
        Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(args.output_file, index=False)
        print(f"saved predictions to {args.output_file}")

    start = len(frame) if frame is not None else 0
    for text, label in zip(texts[start:], predictions[start:]):
        print(f"[{label}] {text}")


if __name__ == "__main__":
    main()
