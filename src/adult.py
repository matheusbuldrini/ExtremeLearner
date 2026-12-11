"""
UCI Adult (Census Income) classification dataset.

Official partition:
    32,561 training examples (adult.data)
    16,281 test examples (adult.test)
    14 original input features
    2 income classes

Preprocessing:
    - '?' values are treated as missing.
    - Numeric columns are median-imputed and standardized.
    - Categorical columns are mode-imputed and one-hot encoded.
    - All preprocessing is fitted on the official training partition only.
    - The official test partition is transformed using the fitted preprocessor.

The resulting input dimension is determined by the categories observed in
the training partition. Unknown test categories are ignored by the encoder.

Source:
    https://archive.ics.uci.edu/dataset/2/adult
"""

import csv
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = Path("./data/adult")
TRAIN_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/adult/adult.data"
)
TEST_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/adult/adult.test"
)

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income",
]
NUMERIC_COLUMNS = [0, 2, 4, 10, 11, 12]
CATEGORICAL_COLUMNS = [1, 3, 5, 6, 7, 8, 9, 13]


def _download_if_needed(filename, url):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename

    if not path.exists():
        print(f"Downloading {filename}...")
        with urlopen(url) as response:
            path.write_bytes(response.read())

    return path


def _read_partition(path, skip_first_line=False):
    rows = []

    with path.open("r", encoding="utf-8") as file:
        if skip_first_line:
            # adult.test begins with a comment/header line.
            next(file)

        reader = csv.reader(file, skipinitialspace=True)
        for row in reader:
            if not row:
                continue

            row = [value.strip() for value in row]
            if len(row) != len(COLUMNS):
                continue

            rows.append(row)

    values = np.asarray(rows, dtype=object)
    raw_X = values[:, :-1]
    y_text = np.asarray(
        [value.rstrip(".") for value in values[:, -1]],
        dtype=str,
    )

    # The official labels are "<=50K" and ">50K".
    if not np.isin(y_text, ["<=50K", ">50K"]).all():
        raise ValueError("Unexpected income label in Adult dataset.")
    y = (y_text == ">50K").astype(np.int64)

    # Convert numeric columns explicitly; '?' becomes NaN for imputation.
    X_numeric = np.empty((len(raw_X), len(NUMERIC_COLUMNS)), dtype=np.float64)
    for output_column, source_column in enumerate(NUMERIC_COLUMNS):
        X_numeric[:, output_column] = [
            float(value) if value != "?" else np.nan
            for value in raw_X[:, source_column]
        ]

    # Categorical '?' values become np.nan for most-frequent imputation.
    X_categorical = raw_X[:, CATEGORICAL_COLUMNS].astype(object)
    X_categorical[X_categorical == "?"] = np.nan

    return X_numeric, X_categorical, y


def _build_preprocessors():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return numeric_pipeline, categorical_pipeline


def load(official_split=False):
    train_path = _download_if_needed("adult.data", TRAIN_URL)
    test_path = _download_if_needed("adult.test", TEST_URL)

    X_train_num, X_train_cat, y_train = _read_partition(train_path)
    X_test_num, X_test_cat, y_test = _read_partition(
        test_path,
        skip_first_line=True,
    )

    # Fit imputation, scaling and encoding on train only.
    numeric_preprocessor, categorical_preprocessor = _build_preprocessors()

    X_train_num = numeric_preprocessor.fit_transform(X_train_num)
    X_test_num = numeric_preprocessor.transform(X_test_num)

    X_train_cat = categorical_preprocessor.fit_transform(X_train_cat)
    X_test_cat = categorical_preprocessor.transform(X_test_cat)

    X_train = np.concatenate((X_train_num, X_train_cat), axis=1).astype(np.float64)
    X_test = np.concatenate((X_test_num, X_test_cat), axis=1).astype(np.float64)

    Y_train = np.eye(2, dtype=np.float64)[y_train]
    Y_test = np.eye(2, dtype=np.float64)[y_test]

    if official_split:
        return X_train, Y_train, X_test, Y_test

    X = np.concatenate((X_train, X_test), axis=0)
    Y = np.concatenate((Y_train, Y_test), axis=0)
    return X, Y
