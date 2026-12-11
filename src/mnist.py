"""
MNIST handwritten digits dataset.

Dataset:
    60,000 training images
    10,000 test images
    28 x 28 grayscale pixels
    784 input features
    10 output classes (digits 0-9)

Images are flattened and normalized to [-1, 1].
Targets are one-hot encoded.
"""

import numpy as np
from torchvision.datasets import MNIST
from sklearn.preprocessing import OneHotEncoder

def load(official_split=False):
    image_size = 28 * 28

    # download or load 
    train_dataset = MNIST(
        root="./data",
        train=True,
        download=True
    )

    test_dataset = MNIST(
        root="./data",
        train=False,
        download=True
    )

    # Convert images to NumPy arrays and flatten them.
    X_train = train_dataset.data.numpy().reshape(-1, image_size)
    X_test = test_dataset.data.numpy().reshape(-1, image_size)

    # Normalize pixel values from [0, 255] to [-1, 1].
    X_train = X_train.astype(np.float64) / 127.5 - 1.0
    X_test = X_test.astype(np.float64) / 127.5 - 1.0

    # Extract labels.
    y_train = train_dataset.targets.numpy()
    y_test = test_dataset.targets.numpy()

    # one-hot encoding
    encoder = OneHotEncoder(sparse_output=False)
    Y_train = encoder.fit_transform(y_train.reshape(-1, 1))
    Y_test = encoder.transform(y_test.reshape(-1, 1))

    if official_split:
        return X_train, Y_train, X_test, Y_test
    
    X = np.concatenate((X_train, X_test), axis=0)
    Y = np.concatenate((Y_train, Y_test), axis=0)

    # labels are integers starting at 0
    # because we use argmax and bincount
    return X, Y