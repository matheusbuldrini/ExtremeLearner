"""
UCI Human Activity Recognition Using Smartphones (UCI HAR).

Official partition:
    7,352 training windows
    2,947 test windows
    561 engineered input features
    6 activity classes

The UCI-provided feature vectors are already scaled to approximately [-1, 1].
The official subject-disjoint train/test partition is preserved.
Windows overlap and come from the same volunteers, so the pipeline must split
train/validation by subject (see load_train_subjects) to keep validation honest.

Source:
    https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones
"""

from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from sklearn.preprocessing import OneHotEncoder


URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
)
DATA_DIR = Path("./data/uci_har")
ARCHIVE_PATH = DATA_DIR / "UCI HAR Dataset.zip"
EXTRACTED_DIR = DATA_DIR / "UCI HAR Dataset"


def _ensure_downloaded():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not (EXTRACTED_DIR / "train" / "X_train.txt").exists():
        if not ARCHIVE_PATH.exists():
            print("Downloading UCI HAR...")
            with urlopen(URL) as response:
                ARCHIVE_PATH.write_bytes(response.read())

        print("Extracting UCI HAR...")
        with ZipFile(ARCHIVE_PATH) as archive:
            archive.extractall(DATA_DIR)


def _load_partition(split):
    X_path = EXTRACTED_DIR / split / f"X_{split}.txt"
    y_path = EXTRACTED_DIR / split / f"y_{split}.txt"

    X = np.loadtxt(X_path, dtype=np.float64)
    labels = np.loadtxt(y_path, dtype=np.int64) - 1

    return X, labels


# subject id (1-30) of each window of the official training partition, same row
# order as X_train. Used to split train/validation by subject (no subject in both).
def load_train_subjects():
    _ensure_downloaded()
    return np.loadtxt(EXTRACTED_DIR / "train" / "subject_train.txt", dtype=np.int64)


def load(official_split=False):
    _ensure_downloaded()

    X_train, y_train = _load_partition("train")
    X_test, y_test = _load_partition("test")

    # Fit the encoder on training labels and reuse it for test labels.
    encoder = OneHotEncoder(sparse_output=False)
    Y_train = encoder.fit_transform(y_train.reshape(-1, 1))
    Y_test = encoder.transform(y_test.reshape(-1, 1))

    if official_split:
        return X_train, Y_train, X_test, Y_test

    X = np.concatenate((X_train, X_test), axis=0)
    Y = np.concatenate((Y_train, Y_test), axis=0)
    return X, Y
