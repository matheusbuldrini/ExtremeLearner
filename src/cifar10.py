"""
CIFAR-10 image classification dataset.

Official partition:
    50,000 training images
    10,000 test images
    32 x 32 RGB images (3,072 input features after flattening)
    10 output classes

Images are flattened and normalized from [0, 255] to [-1, 1].
Targets are one-hot encoded.

Source:
    https://www.cs.toronto.edu/~kriz/cifar.html
"""

import numpy as np
from sklearn.preprocessing import OneHotEncoder
from torchvision.datasets import CIFAR10


def load(official_split=False):
    image_size = 32 * 32 * 3

    train_dataset = CIFAR10(
        root="./data",
        train=True,
        download=True,
    )
    test_dataset = CIFAR10(
        root="./data",
        train=False,
        download=True,
    )

    # torchvision stores CIFAR-10 images as N x H x W x C.
    X_train = train_dataset.data.reshape(-1, image_size)
    X_test = test_dataset.data.reshape(-1, image_size)

    X_train = X_train.astype(np.float64) / 127.5 - 1.0
    X_test = X_test.astype(np.float64) / 127.5 - 1.0

    y_train = np.asarray(train_dataset.targets, dtype=np.int64)
    y_test = np.asarray(test_dataset.targets, dtype=np.int64)

    encoder = OneHotEncoder(sparse_output=False)
    Y_train = encoder.fit_transform(y_train.reshape(-1, 1))
    Y_test = encoder.transform(y_test.reshape(-1, 1))

    if official_split:
        return X_train, Y_train, X_test, Y_test

    X = np.concatenate((X_train, X_test), axis=0)
    Y = np.concatenate((Y_train, Y_test), axis=0)
    return X, Y
