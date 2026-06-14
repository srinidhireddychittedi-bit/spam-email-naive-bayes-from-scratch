"""Classify new SMS messages with the trained Naive Bayes model."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from src.preprocessing import preprocess


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", nargs="*", help="Message text to classify.")
    parser.add_argument("--model-path", default="models/naive_bayes.pkl", help="Path to trained pickle model.")
    return parser.parse_args()


def classify(model, message: str) -> dict[str, object]:
    tokens = preprocess(message)
    prediction = int(model.predict([tokens])[0])
    probabilities = model.predict_proba([tokens])[0]
    class_to_probability = {
        int(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }
    return {
        "label": "spam" if prediction == 1 else "ham",
        "p_ham": class_to_probability.get(0, 0.0),
        "p_spam": class_to_probability.get(1, 0.0),
        "tokens": tokens,
    }


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found. Run `python train.py` first.")

    with model_path.open("rb") as file:
        model = pickle.load(file)

    if args.message:
        message = " ".join(args.message)
        result = classify(model, message)
        print(f"{result['label'].upper()} | P(spam)={result['p_spam']:.4f} | tokens={result['tokens']}")
        return

    print("Enter messages to classify. Submit a blank line to quit.")
    while True:
        message = input("> ").strip()
        if not message:
            break
        result = classify(model, message)
        print(f"{result['label'].upper()} | P(spam)={result['p_spam']:.4f}")


if __name__ == "__main__":
    main()

