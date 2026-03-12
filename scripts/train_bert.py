from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from src.dataset import TextClassificationDataset, build_label_mappings, load_intent_csv
from src.metrics import compute_metrics_dict, make_classification_report, save_confusion_matrix
from src.utils import dump_json, ensure_dir, load_yaml, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a BERT classifier.")
    parser.add_argument("--config", default="configs/bert_base_chinese.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    set_seed(int(config.get("seed", 42)))

    text_column = config.get("text_column", "text")
    label_column = config.get("label_column", "label")
    train_frame = load_intent_csv(config["train_path"], text_column=text_column, label_column=label_column)
    val_frame = load_intent_csv(config["val_path"], text_column=text_column, label_column=label_column)
    test_frame = load_intent_csv(config["test_path"], text_column=text_column, label_column=label_column)

    all_labels = train_frame[label_column].tolist() + val_frame[label_column].tolist() + test_frame[label_column].tolist()
    label2id, id2label, ordered_labels = build_label_mappings(all_labels)

    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"],
        num_labels=len(ordered_labels),
        label2id=label2id,
        id2label=id2label,
    )

    train_dataset = TextClassificationDataset(
        train_frame,
        tokenizer=tokenizer,
        label2id=label2id,
        text_column=text_column,
        label_column=label_column,
        max_length=int(config.get("max_length", 64)),
    )
    val_dataset = TextClassificationDataset(
        val_frame,
        tokenizer=tokenizer,
        label2id=label2id,
        text_column=text_column,
        label_column=label_column,
        max_length=int(config.get("max_length", 64)),
    )
    test_dataset = TextClassificationDataset(
        test_frame,
        tokenizer=tokenizer,
        label2id=label2id,
        text_column=text_column,
        label_column=label_column,
        max_length=int(config.get("max_length", 64)),
    )

    output_dir = ensure_dir(config["output_dir"])

    def compute_trainer_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        y_true = [id2label[int(index)] for index in labels]
        y_pred = [id2label[int(index)] for index in predictions]
        metrics = compute_metrics_dict(y_true, y_pred, labels=ordered_labels)
        return {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
        }

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=10,
        learning_rate=float(config.get("learning_rate", 2e-5)),
        per_device_train_batch_size=int(config.get("batch_size", 16)),
        per_device_eval_batch_size=int(config.get("batch_size", 16)),
        num_train_epochs=float(config.get("epochs", 3)),
        weight_decay=float(config.get("weight_decay", 0.01)),
        warmup_ratio=float(config.get("warmup_ratio", 0.1)),
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        report_to="none",
        seed=int(config.get("seed", 42)),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_trainer_metrics,
    )

    trainer.train()

    metrics_dir = ensure_dir(Path("outputs/logs") / "bert_base_chinese")
    tokenizer.save_pretrained(output_dir / "tokenizer")
    trainer.save_model(output_dir / "best_model")

    for split_name, dataset, frame in (("val", val_dataset, val_frame), ("test", test_dataset, test_frame)):
        prediction_output = trainer.predict(dataset)
        prediction_ids = np.argmax(prediction_output.predictions, axis=-1)
        y_true = frame[label_column].tolist()
        y_pred = [id2label[int(index)] for index in prediction_ids]

        metrics = compute_metrics_dict(y_true, y_pred, labels=ordered_labels)
        report_text = make_classification_report(y_true, y_pred, labels=ordered_labels)
        dump_json(metrics, metrics_dir / f"{split_name}_metrics.json")
        (metrics_dir / f"{split_name}_classification_report.txt").write_text(report_text + "\n", encoding="utf-8")
        save_confusion_matrix(
            y_true,
            y_pred,
            labels=ordered_labels,
            output_path=metrics_dir / f"{split_name}_confusion_matrix.png",
        )

    print(f"checkpoint saved to {output_dir}")
    print(f"evaluation artifacts saved to {metrics_dir}")


if __name__ == "__main__":
    main()
