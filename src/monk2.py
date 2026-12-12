"""MONK-2 classification dataset.

Dataset:
    169 training samples
    432 test samples
    6 categorical input features, scaled independently to [-1, 1]
    2 output classes (0 and 1)

The official train/test split is preserved when load(official_split=True).
Targets are one-hot encoded.
"""

import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np


def _get_cardinalities():
    return (3, 3, 2, 3, 4, 2)


def _load_split(split, one_hot=False):
    # Cache the original UCI files locally after the first download.
    data_dir = Path("./data/monks")
    data_dir.mkdir(parents=True, exist_ok=True)

    filename = f"monks-2.{split}"
    filepath = data_dir / filename
    url = (
        "https://archive.ics.uci.edu/ml/"
        "machine-learning-databases/monks-problems/"
        f"{filename}"
    )

    if not filepath.exists():
        with urlopen(url) as response:
            filepath.write_bytes(response.read())

    # Each row: class, six categorical attributes, instance ID.
    raw = np.genfromtxt(
        io.StringIO(filepath.read_text()),
        dtype=str
    )

    y = raw[:, 0].astype(int)
    attributes = raw[:, 1:7].astype(int)

    cardinalities = np.array(_get_cardinalities())
    if one_hot:
        X = np.concatenate(
            [
                np.eye(cardinality, dtype=np.float64)[attributes[:, i] - 1]
                for i, cardinality in enumerate(cardinalities)
            ],
            axis=1
        )
    else:
        # Scale each categorical attribute independently to [-1, 1].
        X = 2.0 * (attributes - 1) / (cardinalities - 1) - 1.0

    # Class labels are integers starting at 0.
    Y = np.eye(2, dtype=np.float64)[y]

    return X, Y


def load(official_split=False):
    X_train, Y_train = _load_split("train")
    X_test, Y_test = _load_split("test")

    if official_split:
        return X_train, Y_train, X_test, Y_test

    X = np.concatenate((X_train, X_test), axis=0)
    Y = np.concatenate((Y_train, Y_test), axis=0)

    return X, Y
