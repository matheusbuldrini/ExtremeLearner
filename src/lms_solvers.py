import numpy as np

def np_linalg(A, B):
    return np.linalg.lstsq(A, B, rcond=None)[0]

def qr(A,B): #TODO implement
    raise NotImplementedError