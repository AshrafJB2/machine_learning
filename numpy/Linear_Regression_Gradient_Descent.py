import numpy as np

def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    """
    Perform linear regression using gradient descent.

    Args:
        X: Feature matrix of shape (m, n) where first column is all ones (for intercept)
        y: Target vector of shape (m,)
        alpha: Learning rate
        iterations: Number of gradient descent iterations
    
    Returns:
        Learned weights as a 1D array of shape (n,)
    """
    m = 0
    c = 0

    n = float(len(X))

    for _ in range(iterations):
        Y_pred = m*X + c
        Da = (-2/n)*np.sum(X*(y - Y_pred))
        Db = (-2/n)*np.sum((y - Y_pred))
        m = m - alpha*Da
        c = c - alpha*Db

    return (m,c)

print(linear_regression_gradient_descent(np.array([0, 2, 4]), np.array([3, 5, 7]), 0.1, 1000))