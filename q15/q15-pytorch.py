import numpy as np
import torch
    
def linear_regression_gradient_descent(X: np.ndarray, y: np.ndarray, alpha: float, iterations: int) -> np.ndarray:
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32).reshape(-1, 1)
    m, n = X.shape
    theta = torch.zeros((n, 1), dtype=torch.float32, requires_grad=True)

    for _ in range(iterations):
        loss = ((X @ theta - y) ** 2).sum() / (2 * m) # Formula for MSE   # Forward pass is hidden within this loss function
        loss.backward()                                                   # Backpropagation calculating the gradients (replaces gradient calcualtions in numpy approach)

        with torch.no_grad():                                             # Stop recording operations, needed because the update step isn't apart of the compuation
            theta -= alpha * theta.grad                                   # the .grad is an attribute to the tensor, a place where pytorch stores the gradient. 
        theta.grad.zero_()                                                # Reset stored gradients to zero so .backward() can add the new gradients

    return theta.detach().flatten()                                       # .detach() detaches the gradient tracking, so it returns a version of theta with the recording swithced off.
