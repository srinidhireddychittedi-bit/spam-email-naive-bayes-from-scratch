"""Train and evaluate the from-scratch SMS spam classifier."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from src.data_loader import load_sms_dataset
from src.evaluation import classification_report
from src.naive_bayes import MultinomialNaiveBayes
from src.preprocessing import preprocess
from src.split import train_test_split_indices
from src.visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_top_words,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/raw", help="Folder containing SMSSpamCollection or spam.csv.")
    parser.add_argument("--model-path", default="models/naive_bayes.pkl", help="Where to save the trained model.")
    parser.add_argument("--metrics-path", default="reports/metrics.json", help="Where to save evaluation metrics.")
    parser.add_argument("--assets-dir", default="assets", help="Where to save generated plots.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split fraction.")
    parser.add_argument("--alpha", type=float, default=1.0, help="Laplace smoothing strength.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)
    metrics_path = Path(args.metrics_path)
    assets_dir = Path(args.assets_dir)

    df = load_sms_dataset(args.data_dir)
    df["tokens"] = df["message"].apply(preprocess)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    train_idx, test_idx = train_test_split_indices(len(df), args.test_size, args.seed)
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    model = MultinomialNaiveBayes(alpha=args.alpha)
    model.fit(train_df["tokens"].tolist(), train_df["target"].to_numpy())

    y_true = test_df["target"].to_numpy()
    y_pred = model.predict(test_df["tokens"].tolist())
    report = classification_report(y_true, y_pred)

    output = {
        "dataset_size": int(len(df)),
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "class_distribution": df["label"].value_counts().to_dict(),
        "vocabulary_size": int(len(model.vocabulary_)),
        **report,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(model, file)
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    plot_class_distribution(df["label"], assets_dir / "spam_vs_ham_distribution.png")
    plot_top_words(df["tokens"], df["label"], assets_dir / "word_frequencies.png")
    plot_confusion_matrix(report["confusion_matrix"], assets_dir / "confusion_matrix.png")

    print(json.dumps(output, indent=2))
    print(f"\nSaved model to {model_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved plots to {assets_dir.resolve()}")


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()

