import torch

def linear_regression_normal_equation(X, y) -> torch.Tensor:
    X = torch.as_tensor(X, dtype=torch.float)
    y = torch.as_tensor(y, dtype=torch.float).reshape(-1,1)
    
    theta = torch.linalg.inv(X.T @ X) @ X.T @ y                # Same idea as the numpy example, just in pytorch.
    return theta.flatten()                                     # Flatten so the shape is = (1,), not (1,1)
