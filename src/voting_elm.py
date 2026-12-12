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
    # if two or more classes tie, the one with the highest sum of raw outputs wins
    # predictions are integers starting in 0
    def predict(self, X):
        if len(self.models) == 0:
            raise ValueError("call fit first :)")

        num_patterns = X.shape[0]
        num_classes = self.models[0].W2.shape[1]

        # how many elms voted for a class on each pattern
        votes = np.zeros((num_patterns, num_classes))
        # summed out() - (before argmax in elm code)
        summed_outputs = np.zeros((num_patterns, num_classes))

        for model in self.models:
            outputs = model.out(X)
            voted_class = np.argmax(outputs, axis=1) # elm predict()
            votes[np.arange(num_patterns), voted_class] += 1
            summed_outputs += outputs

        # classes with the most votes are candidates - tie if more than one
        candidates = (votes == votes.max(axis=1, keepdims=True))

        # among the candidates, take the highest summed output;
        # non-candidates get -inf so they can never win
        summed_outputs[~candidates] = -np.inf
        return np.argmax(summed_outputs, axis=1)


