# Spam Email Detection Using Naive Bayes From Scratch

A complete, GitHub-ready Python project that classifies SMS messages as `ham` or `spam` using a Multinomial Naive Bayes classifier implemented from scratch with NumPy and Pandas.

This project intentionally does not use scikit-learn's Naive Bayes implementation. The model code covers priors, likelihood estimation, posterior scoring, and Laplace smoothing directly.

## Project Structure

```text
spam-email-naive-bayes-from-scratch/
├── assets/                 # Generated plots
├── data/raw/               # Put SMSSpamCollection or spam.csv here
├── models/                 # Saved trained model
├── reports/                # Metrics and detailed report
├── src/
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── naive_bayes.py
│   ├── preprocessing.py
│   ├── split.py
│   └── visualization.py
├── tests/
│   └── test_naive_bayes.py
├── predict.py
├── train.py
├── requirements.txt
└── README.md
```

## Dataset

Use the SMS Spam Collection Dataset.

Place one of the following files in `data/raw/`:

- `SMSSpamCollection`: original UCI tab-separated file
- `spam.csv`: common Kaggle export with `v1` and `v2` columns

Sources:

- UCI: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- Kaggle: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

If no local dataset is found, `train.py` attempts to download the UCI dataset. If download is unavailable, it uses a small built-in fallback dataset so the pipeline remains executable.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train and Evaluate

```bash
python train.py
```

This command:

- loads the SMS dataset
- cleans and tokenizes message text
- removes stop words
- trains a from-scratch Multinomial Naive Bayes classifier
- evaluates accuracy, precision, recall, F1 score, and confusion matrix
- saves plots to `assets/`
- saves metrics to `reports/metrics.json`
- saves the model to `models/naive_bayes.pkl`

## Predict a New Message

```bash
python predict.py "WINNER! claim your free prize now"
python predict.py "Can we meet after work?"
```

Interactive mode:

```bash
python predict.py
```

## Mathematical Summary

Bayes' Theorem:

```text
P(c | d) = P(d | c) P(c) / P(d)
```

For classification, the denominator `P(d)` is the same for every class, so the model compares:

```text
score(c) = P(c) P(d | c)
```

In Multinomial Naive Bayes, a document is represented as word counts. The "naive" assumption treats words as conditionally independent given the class:

```text
P(d | c) = product over words w of P(w | c) ^ count(w,d)
```

To avoid zero probabilities for unseen words, Laplace smoothing is applied:

```text
P(w | c) = (count(w,c) + alpha) / (total_words_in_c + alpha * vocabulary_size)
```

The implementation uses log probabilities to avoid numerical underflow:

```text
log score(c) = log P(c) + sum count(w,d) * log P(w | c)
```

## Evaluation Metrics

For spam as the positive class:

- Accuracy: `(TP + TN) / (TP + TN + FP + FN)`
- Precision: `TP / (TP + FP)`
- Recall: `TP / (TP + FN)`
- F1 Score: `2 * precision * recall / (precision + recall)`

## Visualizations

The training pipeline generates:

- `assets/spam_vs_ham_distribution.png`
- `assets/word_frequencies.png`
- `assets/confusion_matrix.png`

## Sample Output

Example console output after training:

```json
{
  "dataset_size": 16,
  "train_size": 13,
  "test_size": 3,
  "class_distribution": {
    "ham": 8,
    "spam": 8
  },
  "vocabulary_size": 58,
  "accuracy": 1.0,
  "precision": 1.0,
  "recall": 1.0,
  "f1_score": 1.0,
  "confusion_matrix": {
    "TP": 2,
    "FP": 0,
    "FN": 0,
    "TN": 1
  }
}
```

Results on the full UCI dataset will differ depending on split settings and preprocessing.

## Notes on Original Uploaded Material

The uploaded prior output was not a coherent repository. It contained duplicated metric and plotting code, an incomplete training script, inconsistent filenames, screenshots from a small run, and no complete dataset or report. This version consolidates the useful fragments into a single reproducible project and replaces incomplete pieces with production-quality modules.
