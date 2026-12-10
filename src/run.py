
import numpy as np
from voting_elm import VotingELM
import iris
import mnist
from sklearn.model_selection import train_test_split
import activation_functions as af
import lms_solvers as ls

datasets = [iris, mnist]
split_seeds = [42, 67, 4267, 6767, 4242]
model_seeds = [42, 67, 4267, 6767, 4242]
hidden_units = [10, 50, 100, 300, 500]
Ks = [1, 10, 30]
activations = [af.sigmoid, af.tanh]

for ds in datasets:
    X, Y = ds.load()
    for split_seed in split_seeds:
        # TODO stratify
        X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=0.2,random_state=split_seed)
        for k in Ks:
            for n_hidden in hidden_units:
                for activation in activations:
                    for model_seed in model_seeds:

                        model = VotingELM(k=k, hidden_units=n_hidden, regularization=1e-3,solver = ls.np_linalg,initial_seed=model_seed, activation=activation)
                        model.fit(X_train, Y_train)

                        train_predictions = model.predict(X_train)
                        test_predictions = model.predict(X_test)

                        # convert one-hot
                        train_targets = np.argmax(Y_train, axis=1)
                        test_targets = np.argmax(Y_test, axis=1)

                        train_accuracy = np.mean(train_targets == train_predictions)
                        test_accuracy = np.mean(test_targets == test_predictions)

                        print(f"{ds.__name__} / k={k} / training: {train_accuracy} / test: {test_accuracy} / activation:{activation.__name__} / split_seed:{split_seed} / model seed:{model_seed} / n_hidden:{n_hidden}")
