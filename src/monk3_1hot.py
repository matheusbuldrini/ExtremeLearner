"""MONK-3 classification dataset using one-hot encoded inputs.

This module reuses the data-loading implementation from monk3.py.
"""

import numpy as np

from monk3 import _load_split


def load(official_split=False):
    X_train, Y_train = _load_split("train", one_hot=True)
    X_test, Y_test = _load_split("test", one_hot=True)

    if official_split:
        return X_train, Y_train, X_test, Y_test

    X = np.concatenate((X_train, X_test), axis=0)
    Y = np.concatenate((Y_train, Y_test), axis=0)

    return X, Y
