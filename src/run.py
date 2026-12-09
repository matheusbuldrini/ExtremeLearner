
import numpy as np
from elm import ELM
import iris
import mnist
from sklearn.model_selection import train_test_split
import activation_functions as af

datasets = [iris, mnist]
split_seeds = [42, 67, 4267, 6767, 4242]
model_seeds = [42, 67, 4267, 6767, 4242]
ns_hidden = [2,4,100,500]

for n_hidden in ns_hidden:
    for model_seed in model_seeds:
        for split_seed in split_seeds:
            for ds in datasets:

                X, Y = ds.load()
                # TODO stratify
                X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2,random_state=split_seed)

                model = ELM(hidden_units=n_hidden, regularization=1e-3,seed=model_seed, activation=af.tanh)
                model.fit(X_train, Y_train)

                train_predictions = model.predict(X_train)
                test_predictions = model.predict(X_test)

                # convert one-hot
                train_targets = np.argmax(Y_train, axis=1)
                test_targets = np.argmax(Y_test, axis=1)

                train_accuracy = np.mean(train_targets == train_predictions)
                test_accuracy = np.mean(test_targets == test_predictions)

                print(f"{ds.__name__} / training: {train_accuracy} / test: {test_accuracy} / split_seed:{split_seed} / model seed:{model_seed} / n_hidden:{n_hidden}")
