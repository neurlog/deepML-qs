import numpy as np

def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    
    theta = np.linalg.inv(X.T @ X) @ X.T @ y     # Gradient descent approaches minmising the squared error step by step, here you set the gradient to zero and solve for theta.
    
    return theta
