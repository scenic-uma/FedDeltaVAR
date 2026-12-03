import numpy as np

def cast_data(X, y):
    """
    Casts time-series data to float32 and ensures y has shape (N, 1).
    """
    X_out = X.astype(np.float32)

    # Ensure y is 2D (N, 1) and float32
    if y.ndim == 1:
        y_out = y.reshape(-1, 1).astype(np.float32)
    else:
        y_out = y.astype(np.float32)

    return X_out, y_out