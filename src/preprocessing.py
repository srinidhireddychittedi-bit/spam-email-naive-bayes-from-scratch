"""Text cleaning, tokenization, and stop-word removal."""

from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "is", "are", "was",
    "were", "be", "been", "being", "am", "to", "of", "in", "on", "for", "with",
    "as", "at", "by", "from", "this", "that", "these", "those", "it", "its",
    "i", "you", "he", "she", "we", "they", "them", "his", "her", "their", "my",
    "your", "our", "me", "him", "us", "so", "do", "does", "did", "have", "has",
    "had", "will", "would", "can", "could", "should", "shall", "may", "might",
    "must", "about", "into", "than", "then", "there", "here", "out", "up",
    "down", "off", "over", "under", "again", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "only", "own", "same",
    "too", "very", "just", "now", "im", "u", "ur",
}

TOKEN_PATTERN = re.compile(r"[a-z]+")


def clean_text(text: str) -> str:
    """Normalize text and replace common signal types with stable tokens."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"\S+@\S+", " email ", text)
    text = re.sub(r"\b\d+\b", " number ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Split cleaned text into alphabetic tokens."""
    return TOKEN_PATTERN.findall(text)


def remove_stopwords(tokens: list[str], min_length: int = 2) -> list[str]:
    """Remove common stop words and one-character tokens."""
    return [
        token
        for token in tokens
        if token not in STOPWORDS and len(token) >= min_length
    ]


def preprocess(text: str) -> list[str]:
    """Run the complete preprocessing pipeline."""
    return remove_stopwords(tokenize(clean_text(text)))

