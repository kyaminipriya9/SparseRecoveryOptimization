import numpy as np
from data_generation import generate_sparse_vector, generate_measurements
from solvers import least_squares, lasso

def run_experiment(
    n=100,
    m=40,
    sparsity_levels=[5, 10, 15],
    noise_levels=[0.01, 0.05, 0.1],
    lam=0.1,
    trials=20
):
    results = []

    for k in sparsity_levels:
        for noise in noise_levels:
            ls_err = []
            lasso_err = []

            for _ in range(trials):
                A = np.random.randn(m, n)
                x_true = generate_sparse_vector(n, k)
                y = generate_measurements(A, x_true, noise)

                x_ls = least_squares(A, y)
                x_lasso = lasso(A, y, lam)

                ls_err.append(np.linalg.norm(x_ls - x_true))
                lasso_err.append(np.linalg.norm(x_lasso - x_true))

            results.append({
                "sparsity": k,
                "noise": noise,
                "ls_error": np.mean(ls_err),
                "lasso_error": np.mean(lasso_err)
            })

    return results
