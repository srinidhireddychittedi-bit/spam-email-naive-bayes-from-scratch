"""Multinomial Naive Bayes implemented from scratch with NumPy."""

from __future__ import annotations

from collections import Counter

import numpy as np


class MultinomialNaiveBayes:
    """Naive Bayes classifier for tokenized text documents.

    The model estimates class priors P(c) and smoothed word likelihoods
    P(w | c), then predicts the class that maximizes the log posterior:

        log P(c | document) = log P(c) + sum(log P(word | c)) + constant
    """

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive for Laplace smoothing.")
        self.alpha = alpha
        self.classes_: np.ndarray | None = None
        self.vocabulary_: dict[str, int] = {}
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None

    def fit(self, documents: list[list[str]], labels: list[int] | np.ndarray) -> "MultinomialNaiveBayes":
        labels = np.asarray(labels)
        if len(documents) != len(labels):
            raise ValueError("documents and labels must have the same length.")

        self.classes_ = np.unique(labels)
        self.vocabulary_ = {
            token: index
            for index, token in enumerate(sorted({t for doc in documents for t in doc}))
        }

        n_classes = len(self.classes_)
        vocab_size = len(self.vocabulary_)
        class_counts = np.zeros(n_classes, dtype=float)
        token_counts = np.zeros((n_classes, vocab_size), dtype=float)

        class_to_row = {label: row for row, label in enumerate(self.classes_)}
        for tokens, label in zip(documents, labels):
            row = class_to_row[label]
            class_counts[row] += 1
            counts = Counter(tokens)
            for token, count in counts.items():
                if token in self.vocabulary_:
                    token_counts[row, self.vocabulary_[token]] += count

        self.class_log_prior_ = np.log(class_counts / class_counts.sum())
        smoothed_counts = token_counts + self.alpha
        smoothed_denominators = smoothed_counts.sum(axis=1, keepdims=True)
        self.feature_log_prob_ = np.log(smoothed_counts / smoothed_denominators)
        return self

    def predict_log_proba(self, documents: list[list[str]]) -> np.ndarray:
        """Return normalized log posterior probabilities for each class."""
        self._check_is_fitted()
        assert self.classes_ is not None
        assert self.class_log_prior_ is not None
        assert self.feature_log_prob_ is not None

        log_scores = []
        for tokens in documents:
            scores = self.class_log_prior_.copy()
            counts = Counter(tokens)
            for token, count in counts.items():
                token_index = self.vocabulary_.get(token)
                if token_index is not None:
                    scores += count * self.feature_log_prob_[:, token_index]
            log_scores.append(scores)

        raw = np.vstack(log_scores)
        max_scores = raw.max(axis=1, keepdims=True)
        log_sum_exp = max_scores + np.log(np.exp(raw - max_scores).sum(axis=1, keepdims=True))
        return raw - log_sum_exp

    def predict_proba(self, documents: list[list[str]]) -> np.ndarray:
        """Return posterior probabilities for each class."""
        return np.exp(self.predict_log_proba(documents))

    def predict(self, documents: list[list[str]]) -> np.ndarray:
        """Predict the most likely class for each document."""
        self._check_is_fitted()
        assert self.classes_ is not None
        proba = self.predict_proba(documents)
        return self.classes_[np.argmax(proba, axis=1)]

    def _check_is_fitted(self) -> None:
        if (
            self.classes_ is None
            or self.class_log_prior_ is None
            or self.feature_log_prob_ is None
        ):
            raise RuntimeError("Model is not fitted. Call fit() before prediction.")

