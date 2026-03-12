from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
LABELS_V1 = ("fault", "consult", "process", "chat")


@dataclass(frozen=True)
class DatasetSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_intent_csv(
    path: str | Path,
    text_column: str = TEXT_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {text_column, label_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    frame = frame[[text_column, label_column]].dropna().copy()
    frame[text_column] = frame[text_column].astype(str).str.strip()
    frame[label_column] = frame[label_column].astype(str).str.strip()
    frame = frame[(frame[text_column] != "") & (frame[label_column] != "")]
    return frame


def stratified_split_dataset(
    frame: pd.DataFrame,
    label_column: str = LABEL_COLUMN,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> DatasetSplits:
    if val_size + test_size >= 1:
        raise ValueError("val_size + test_size must be < 1")

    label_counts = frame[label_column].value_counts()
    if label_counts.min() < 3:
        raise ValueError("each label needs at least 3 samples for stratified train/val/test split")

    train_frame, temp_frame = train_test_split(
        frame,
        test_size=val_size + test_size,
        random_state=random_state,
        stratify=frame[label_column],
    )
    relative_val_size = val_size / (val_size + test_size)
    val_frame, test_frame = train_test_split(
        temp_frame,
        test_size=1 - relative_val_size,
        random_state=random_state,
        stratify=temp_frame[label_column],
    )
    return DatasetSplits(
        train=train_frame.reset_index(drop=True),
        val=val_frame.reset_index(drop=True),
        test=test_frame.reset_index(drop=True),
    )


def build_label_mappings(labels: list[str]) -> tuple[dict[str, int], dict[int, str], list[str]]:
    observed = list(dict.fromkeys(labels))
    ordered_labels = [label for label in LABELS_V1 if label in observed]
    ordered_labels.extend(sorted(label for label in observed if label not in ordered_labels))
    label2id = {label: idx for idx, label in enumerate(ordered_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label, ordered_labels


try:
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover
    Dataset = object  # type: ignore[assignment]


class TextClassificationDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizer,
        label2id: dict[str, int],
        text_column: str = TEXT_COLUMN,
        label_column: str = LABEL_COLUMN,
        max_length: int = 64,
    ) -> None:
        self.texts = frame[text_column].astype(str).tolist()
        self.labels = [label2id[label] for label in frame[label_column].tolist()]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int):
        encoded = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = self.labels[index]
        return item
