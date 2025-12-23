import numpy as np
import cvxpy as cp

def least_squares(A, y):
    """
    Closed-form Least Squares solution
    """
    return np.linalg.pinv(A) @ y


def lasso(A, y, lam):
    """
    LASSO via convex optimization
    """
    n = A.shape[1]
    x = cp.Variable(n)

    objective = cp.Minimize(cp.sum_squares(A @ x - y) + lam * cp.norm1(x))
    problem = cp.Problem(objective)
    problem.solve()

    return x.value
