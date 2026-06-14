"""Visualization utilities for dataset and model outputs."""

from __future__ import annotations

from collections import Counter
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_class_distribution(labels, output_path: str | Path) -> None:
    counts = Counter(labels)
    names = ["ham", "spam"]
    values = [counts.get("ham", 0), counts.get("spam", 0)]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=["#3b6ea8", "#c44e52"])
    ax.set_title("Spam vs Ham Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Message count")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    _save(fig, output_path)


def plot_top_words(tokenized_messages, labels, output_path: str | Path, top_n: int = 15) -> None:
    counters = {"ham": Counter(), "spam": Counter()}
    for tokens, label in zip(tokenized_messages, labels):
        counters[label].update(tokens)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    settings = [
        ("ham", "Top Words in Ham Messages", "#3b6ea8"),
        ("spam", "Top Words in Spam Messages", "#c44e52"),
    ]

    for ax, (label, title, color) in zip(axes, settings):
        common = counters[label].most_common(top_n)
        words = [word for word, _ in common][::-1]
        frequencies = [count for _, count in common][::-1]
        ax.barh(words, frequencies, color=color)
        ax.set_title(title)
        ax.set_xlabel("Frequency")

    fig.tight_layout()
    _save(fig, output_path)


def plot_confusion_matrix(cm: dict[str, int], output_path: str | Path) -> None:
    matrix = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xticks([0, 1], labels=["Predicted ham", "Predicted spam"])
    ax.set_yticks([0, 1], labels=["Actual ham", "Actual spam"])

    threshold = matrix.max() / 2 if matrix.max() else 0
    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
                fontsize=12,
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    _save(fig, output_path)


def _save(fig, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
