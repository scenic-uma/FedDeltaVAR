import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def kalman_smooth_fill(values: np.ndarray, process_var: float | None = None, obs_var: float | None = None) -> np.ndarray:
    """
    Local-level Kalman filter + RTS smoother for a single 1-D series.
    Missing observations (NaN) are skipped in the update step, so the
    prediction carries through the gap — this is what lets it BOTH smooth
    outliers (masked to NaN beforehand) and fill NaN gaps in one pass.
    """
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]

    if process_var is None:
        d = np.diff(finite)
        process_var = float(np.var(d)) if len(d) > 1 else 1.0
        process_var = max(process_var, 1e-6)  # avoid a degenerate all-flat series locking the filter rigid

    if obs_var is None:
        if len(finite) >= 5:
            s = pd.Series(finite)
            resid = s - s.rolling(5, center=True, min_periods=1).median()
            obs_var = float(np.var(resid))
        else:
            obs_var = process_var
        obs_var = max(obs_var, 1e-6)

    n = len(values)
    x = np.empty(n); P = np.empty(n)
    x_pred = np.empty(n); P_pred = np.empty(n)

    x_prev = float(finite[0]) if len(finite) else 0.0
    P_prev = 1.0

    for t in range(n):
        x_p = x_prev
        P_p = P_prev + process_var
        x_pred[t], P_pred[t] = x_p, P_p

        z = values[t]
        if not np.isfinite(z):
            x_t, P_t = x_p, P_p
        else:
            K = P_p / (P_p + obs_var)
            x_t = x_p + K * (z - x_p)
            P_t = (1.0 - K) * P_p

        x[t], P[t] = x_t, P_t
        x_prev, P_prev = x_t, P_t

    xs, Ps = x.copy(), P.copy()
    for t in range(n - 2, -1, -1):
        if P_pred[t + 1] <= 0:
            continue
        C = P[t] / P_pred[t + 1]
        xs[t] = x[t] + C * (xs[t + 1] - x_pred[t + 1])
        Ps[t] = P[t] + C * (Ps[t + 1] - P_pred[t + 1]) * C

    return xs


def detect_outlier_mask(df: pd.DataFrame, contamination: float | str = "auto", random_state: int = 42) -> pd.Series:
    """
    Multivariate outlier flag per ROW: IsolationForest trained on all
    columns jointly, so a row anomalous in the COMBINATION of features
    gets caught even if no single column looks extreme alone.
    """
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    labels = iso.fit_predict(df.values)
    return pd.Series(labels == -1, index=df.index)


def clean_outliers(
    df: pd.DataFrame,
    method: str = "kalman",              # "kalman" or "interpolate"
    contamination: float | str = "auto",
    max_outlier_ratio: float = 0.5,
    kalman_process_var: float | None = None,   # None = estimated per column from the data
    kalman_obs_var: float | None = None,       # None = estimated per column from the data
    name: str = "",
    verbose: bool = False,
) -> pd.DataFrame | None:
    """
    Detects outlier ROWS (multivariate) and replaces them with NaN, then
    fills the gap the same way as any other missing data — either linear
    interpolation, or a Kalman smoother that also lightly smooths the
    rest of the series in the process.
    """
    mask = detect_outlier_mask(df, contamination=contamination, random_state=42)
    ratio = float(mask.mean())

    if verbose:
        print(f"[DATASET] {name}: {int(mask.sum())}/{len(df)} outlier row(s) ({100*ratio:.2f}%)")

    if ratio > max_outlier_ratio:
        if verbose:
            print(f"[DATASET] {name}: outlier ratio {ratio:.2f} exceeds {max_outlier_ratio} — client discarded")
        return None

    if mask.sum() == 0:
        return df

    df_clean = df.copy()
    df_clean.loc[mask, :] = np.nan

    if method == "kalman":
        for col in df_clean.columns:
            df_clean[col] = kalman_smooth_fill(
                df_clean[col].to_numpy(dtype=float),
                process_var=kalman_process_var,
                obs_var=kalman_obs_var,
            )
    else:
        df_clean = df_clean.interpolate(method="linear", limit_direction="both")

    return df_clean
