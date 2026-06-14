# Detailed Report: Spam Email Detection Using Naive Bayes From Scratch

## 1. Objective

The goal of this project is to build a spam classifier for SMS messages using a Naive Bayes model implemented from scratch. The classifier predicts whether a message is `ham` or `spam` using token frequencies learned from labeled training examples.

## 2. Review of Uploaded Files

The original uploaded material had useful fragments but was not GitHub-ready:

- The evaluation code appeared twice under different headings.
- The `naive bayer` section mistakenly repeated evaluation metrics instead of implementing Naive Bayes.
- The visualization module was duplicated and partly pasted.
- The training script was truncated at an import statement.
- Screenshots showed plots but no reproducible source pipeline behind them.
- Formatting was inconsistent and there was no complete report, test, or repository structure.

This rebuilt repository keeps the valid ideas from those fragments: preprocessing, metric calculation, plotting, training, prediction, and dataset instructions. It replaces incomplete or duplicated sections with clean, tested Python modules.

## 3. Dataset

The intended dataset is the SMS Spam Collection Dataset. It contains labeled SMS messages, where each message is marked as either `ham` or `spam`.

Supported local formats:

- UCI file: `SMSSpamCollection`, tab-separated as `label<TAB>message`
- Kaggle file: `spam.csv`, usually with columns `v1` and `v2`

The loader first checks local files, then attempts a UCI download, then falls back to a small built-in sample if offline.

## 4. Preprocessing Pipeline

The preprocessing pipeline is implemented in `src/preprocessing.py`.

Steps:

1. Convert text to lowercase.
2. Replace URLs with a `url` token.
3. Replace emails with an `email` token.
4. Replace numbers with a `number` token.
5. Remove punctuation and non-letter characters.
6. Tokenize using a regular expression.
7. Remove stop words and very short tokens.

This produces compact token lists suitable for multinomial word-count modeling.

## 5. Model Theory

Bayes' Theorem states:

```text
P(c | d) = P(d | c) P(c) / P(d)
```

Where:

- `c` is a class, either ham or spam.
- `d` is a document/message.
- `P(c)` is the prior probability of the class.
- `P(d | c)` is the likelihood of the document under the class.
- `P(c | d)` is the posterior probability of the class after observing the document.

For classification, `P(d)` is constant across classes, so the model chooses:

```text
argmax_c P(c) P(d | c)
```

Naive Bayes assumes the words in a message are conditionally independent given the class. This is rarely perfectly true, but it works well for text classification because individual word frequencies are often strong signals. Words such as "free", "claim", "winner", and "prize" tend to be much more common in spam than ham.

For the Multinomial model:

```text
P(d | c) = product P(w | c) ^ count(w,d)
```

Laplace smoothing prevents unseen words from making an entire class probability zero:

```text
P(w | c) = (count(w,c) + alpha) / (total_words_in_c + alpha * |V|)
```

The implementation uses logs:

```text
log P(c | d) proportional to log P(c) + sum count(w,d) log P(w | c)
```

This is numerically stable and easier to compute.

## 6. Implementation Details

The model in `src/naive_bayes.py` implements:

- class prior estimation
- vocabulary construction
- token count likelihood estimation
- Laplace smoothing
- posterior probability prediction
- class prediction

The project also implements evaluation metrics from scratch in `src/evaluation.py`.

## 7. Evaluation

The training pipeline evaluates:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

Spam is treated as the positive class.

## 8. Visualizations

The pipeline creates three plots:

- Spam vs ham distribution
- Top word frequencies for each class
- Confusion matrix

These plots are saved in the `assets/` directory.

## 9. Running the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Train and evaluate:

```bash
python train.py
```

Predict:

```bash
python predict.py "WINNER! claim your free prize now"
```

Run tests:

```bash
pytest
```

## 10. Conclusion

This project demonstrates that a clear preprocessing pipeline plus a from-scratch Multinomial Naive Bayes classifier can produce a strong baseline for spam detection. The model is interpretable, fast, and well-suited to small and medium text classification tasks.

