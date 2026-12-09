"""
Iris dataset.

Dataset:
    150 samples
    4 input features
    3 output classes

Targets are one-hot encoded.
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import OneHotEncoder


def load():
    X, y = load_iris(return_X_y=True)

    # one-hot encode
    encoder = OneHotEncoder(sparse_output=False)
    Y = encoder.fit_transform(y.reshape(-1, 1))

    return X.astype(np.float64), Y.astype(np.float64)