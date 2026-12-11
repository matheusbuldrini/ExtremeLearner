import numpy as np

def np_linalg(A, B):
    return np.linalg.lstsq(A, B, rcond=None)[0]

# solves using qr decomposition
# the use of np.linalg.qr and np.linalg.solve will be 
# replaced by our own implementation for the CM project
def qr(A,B):
    # A and B are already in the augmented form
    # thin QR decomposition
    Q, R = np.linalg.qr(A, mode='reduced')

    # solve R*x = Q^T*b via back substitution
    return np.linalg.solve(R, Q.T@B)