"""
Synthetic multivariate time series: one stable VAR(1) process per node.

No files are needed: the data is generated deterministically from the seed.
All nodes share a base VAR(1) coefficient matrix and a zero mean; `heterogeneity`
controls how far each node departs from them:

    A_i  = base + heterogeneity * N(0, 1)^(d x d)     (rescaled until stable)
    mu_i = heterogeneity * N(0, 1)^d                   (node-specific mean)

heterogeneity = 0 gives identically distributed nodes (IID federation); larger
values give increasingly different node dynamics and levels (non-IID).

In config.yaml the dataset name selects it: SYNTH-VAR (default heterogeneity) or
SYNTH-VAR-H<value>, e.g. SYNTH-VAR-H0.2.
"""

import numpy as np
import pandas as pd


def _stable_var_coeffs(rng: np.random.Generator, d: int, base: np.ndarray, spread: float) -> np.ndarray:
    """Draws node-specific VAR(1) coefficients and rescales them until stable."""
    A = base + spread * rng.normal(size=(d, d))
    rho = max(abs(np.linalg.eigvals(A)))
    if rho >= 0.9:
        A = A * (0.9 / rho)
    return A


def read_synthetic_var(
    n_nodes: int = 12,
    n_features: int = 5,
    n_rows: int = 10000,
    heterogeneity: float = 0.15,
    noise: float = 0.3,
    seed: int = 42,
    target: str = "y",
) -> dict:
    """
    Returns {client_id: DataFrame} with columns x1..x{n_features-1} and the target,
    indexed by an hourly DatetimeIndex shared by all clients.
    """
    rng = np.random.default_rng(seed)
    d = n_features
    # the shared base does not depend on the heterogeneity: the same seed gives the
    # same base process for every heterogeneity level
    base = 0.7 * np.eye(d) + 0.1 * rng.normal(size=(d, d))
    index = pd.date_range("2024-01-01", periods=n_rows, freq="h")
    out = {}
    for c in range(n_nodes):
        node_rng = np.random.default_rng([seed, c])
        A = _stable_var_coeffs(node_rng, d, base, heterogeneity)
        mu = heterogeneity * node_rng.normal(size=d)
        x = np.zeros((n_rows, d))
        for t in range(1, n_rows):
            x[t] = A @ x[t - 1] + noise * node_rng.normal(size=d)
        x += mu
        cols = [f"x{i}" for i in range(1, d)] + [target]
        out[f"synth_{c + 1:03d}"] = pd.DataFrame(x, index=index, columns=cols)
    return out
