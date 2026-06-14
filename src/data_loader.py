"""Dataset loading utilities for the SMS Spam Collection project."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

UCI_ZIP_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
]

FALLBACK_MESSAGES = [
    ("ham", "Hey, are we still meeting for dinner tonight?"),
    ("ham", "Can you call me when you get home?"),
    ("ham", "Thanks for the update, see you tomorrow at work."),
    ("ham", "Please review the notes before the meeting."),
    ("ham", "Happy birthday! Hope you have a great day."),
    ("ham", "I will pick up groceries after lunch."),
    ("ham", "The movie starts at seven, don't be late."),
    ("ham", "Your appointment is confirmed for Monday morning."),
    ("spam", "WINNER! Claim your free prize now, call this number."),
    ("spam", "Congratulations, you have won cash. Reply YES to claim."),
    ("spam", "Urgent! Your account has a limited time offer."),
    ("spam", "Free entry in a weekly competition, text WIN now."),
    ("spam", "Click this link to receive your exclusive reward."),
    ("spam", "You have been selected for a guaranteed voucher."),
    ("spam", "Claim your bonus cash today, offer expires soon."),
    ("spam", "Txt STOP to unsubscribe from prize alerts."),
]


def load_sms_dataset(data_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Load SMS Spam Collection from local files, UCI, or fallback sample."""
    data_dir = Path(data_dir)
    local_collection = data_dir / "SMSSpamCollection"
    local_csv = data_dir / "spam.csv"

    if local_collection.exists():
        return _load_uci_file(local_collection)

    if local_csv.exists():
        return _load_kaggle_csv(local_csv)

    try:
        return _download_uci_dataset()
    except (URLError, TimeoutError, OSError, zipfile.BadZipFile):
        return pd.DataFrame(FALLBACK_MESSAGES, columns=["label", "message"])


def _load_uci_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", names=["label", "message"], encoding="latin-1")
    return _normalize_labels(df)


def _load_kaggle_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    if {"v1", "v2"}.issubset(df.columns):
        df = df.rename(columns={"v1": "label", "v2": "message"})
    elif not {"label", "message"}.issubset(df.columns):
        raise ValueError("spam.csv must contain v1/v2 or label/message columns.")
    return _normalize_labels(df[["label", "message"]])


def _download_uci_dataset() -> pd.DataFrame:
    last_error: Exception | None = None
    for url in UCI_ZIP_URLS:
        try:
            with urlopen(url, timeout=15) as response:
                raw_zip = response.read()
            break
        except (URLError, TimeoutError, OSError) as error:
            last_error = error
    else:
        raise last_error or URLError("Unable to download UCI dataset.")

    with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
        with archive.open("SMSSpamCollection") as file:
            df = pd.read_csv(
                file,
                sep="\t",
                names=["label", "message"],
                encoding="latin-1",
            )
    return _normalize_labels(df)


def _normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned["label"] = cleaned["label"].astype(str).str.strip().str.lower()
    cleaned["message"] = cleaned["message"].astype(str).str.strip()
    cleaned = cleaned[cleaned["label"].isin(["ham", "spam"])]
    cleaned = cleaned[cleaned["message"].ne("")]
    return cleaned.drop_duplicates().reset_index(drop=True)
