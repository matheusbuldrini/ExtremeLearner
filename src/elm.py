import numpy as np
import activation_functions as af
import lms_solvers as ls


class ELM:

    def __init__(self, hidden_units,activation = af.tanh, regularization = 1e-3, solver = ls.np_linalg,seed = 0):

        self.W1 = None #input to hidden -> random / size=input_size*num_hidden_units
        self.b1 = None # bias for hidden layer -> random / size=num_hidden_units
        self.W2 = None # hidden to output -> will train these / size=num_hidden_units*out_size
        
        
        self.number_of_hidden_units = hidden_units
        self.L2_regularization = regularization
        self.rng = np.random.default_rng(seed=seed)
        self.activation = activation
        self.solver = solver

    # init hidden layer and compute non-rand weights
    # X and y are all the data that we will train on 
    # X size=num_patterns * num_features
    # y size=num_patterns * output_size -> one-hot encoded
    def fit(self, X, y):
        self.num_patterns, self.input_size = X.shape
        self.output_size = y.shape[1]

        self.W1 = self.rng.normal(loc=0.0,scale=1.0 / np.sqrt(self.input_size), size=(self.input_size, self.number_of_hidden_units))
        self.b1 = self.rng.uniform(
            low=-1.0,
            high=1.0,
            size=self.number_of_hidden_units
        )

        # hidden layer output
        H = self.activation(X @ self.W1 + self.b1)

        #augmented least squares
        #A = H
        #    I
        # B = y
        #     0

        A = np.vstack([H,
                       np.sqrt(self.L2_regularization) * np.eye(self.number_of_hidden_units)
                      ])

        B = np.vstack([y,
                       np.zeros((self.number_of_hidden_units, self.output_size))
                      ])

        #solve to get weights
        self.W2 = self.solver(A, B)

        return self
         
    # compute output layer output / still need to pick the max
    def out(self, X):
        return self.activation(X @ self.W1 + self.b1) @ self.W2

    # predictions are integers starting in 0
    def predict(self, X):
        out = self.out(X)
        return np.argmax(out, axis=1)