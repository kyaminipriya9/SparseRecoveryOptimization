import numpy as np

def generate_sparse_vector(n, k):
    """
    Generate a sparse vector of dimension n with k non-zero entries
    """
    x = np.zeros(n)
    idx = np.random.choice(n, k, replace=False)
    x[idx] = np.random.randn(k)
    return x


def generate_measurements(A, x, noise_std):
    """
    Generate noisy observations y = Ax + noise
    """
    noise = noise_std * np.random.randn(A.shape[0])
    y = A @ x + noise
    return y
