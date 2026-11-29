import numpy as np

def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    m, n = X.shape # m = rows, n = cols
    y = y.reshape(-1, 1) # Reshape so its the same shape as predictions
    theta = np.zeros((n, 1)) # Initialised zero weights

    for _ in range(iterations):
        predictions = X @ theta
        errors = predictions - y
        gradient = (X.T @ errors) / m
        theta = theta - alpha * gradient

    return theta.flatten()
