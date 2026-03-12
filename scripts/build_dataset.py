from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import LABEL_COLUMN, TEXT_COLUMN, load_intent_csv, stratified_split_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split raw intent CSV into train/val/test.")
    parser.add_argument("--input", required=True, help="Path to the raw CSV file.")
    parser.add_argument("--output-dir", default="data/processed", help="Directory to save splits.")
    parser.add_argument("--text-column", default=TEXT_COLUMN)
    parser.add_argument("--label-column", default=LABEL_COLUMN)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_intent_csv(args.input, text_column=args.text_column, label_column=args.label_column)
    splits = stratified_split_dataset(
        frame,
        label_column=args.label_column,
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits.train.to_csv(output_dir / "train.csv", index=False)
    splits.val.to_csv(output_dir / "val.csv", index=False)
    splits.test.to_csv(output_dir / "test.csv", index=False)

    print(f"saved train split to {output_dir / 'train.csv'} ({len(splits.train)} rows)")
    print(f"saved val split to {output_dir / 'val.csv'} ({len(splits.val)} rows)")
    print(f"saved test split to {output_dir / 'test.csv'} ({len(splits.test)} rows)")


if __name__ == "__main__":
    main()
