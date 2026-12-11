import numpy as np
from elm import ELM


class VotingELM:
    def __init__(self,k,hidden_units,activation,regularization,solver,initial_seed):
        self.k = k
        self.hidden_units = hidden_units
        self.regularization = regularization
        self.activation = activation
        self.solver = solver
        self.initial_seed = initial_seed
        self.models = []

    # create and train k ELMs
    def fit(self, X, Y):
        self.models = []
        # each initial_seed gets a SeedSequence basedon the seed
        child_seeds = np.random.SeedSequence(self.initial_seed).spawn(self.k)
        for seed in child_seeds:
            elm = ELM(self.hidden_units,self.activation, self.regularization, self.solver, seed)
            self.models.append(elm.fit(X, Y))

        return self

    # call predict of k ELMs then pick the most voted result
    # predictions are integers starting in 0
    def predict(self, X):
        if len(self.models) == 0:
            raise ValueError("call fit first :)")

        predictions = []
        for model in self.models:
            predictions.append(model.predict(X)) #model.predict returns array of size num_patterns
        predictions = np.array(predictions)

        voted_predictions = []
        # each column of predictions array contains K predictions (one for each ELM)
        for k_predictions in predictions.T:
            votes = np.bincount(k_predictions) # counts how many times each number appear in the array
            voted_predictions.append(np.argmax(votes))

        return voted_predictions


