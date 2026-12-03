from __future__ import annotations

import time
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller
from pathlib import Path
from typing import Dict, List, Optional
import pyarrow.parquet as pq
 
from settings.config import DATASET_PATH
from settings.outlier_clean import clean_outliers

dataset_time_series_dir = DATASET_PATH / "time_series"
 
# =============================================================================
#  STATISTICAL / ANALYTICAL UTILITIES
# =============================================================================
def detect_sampling_interval(df: pd.DataFrame, name: str = "", verbose: bool = False) -> pd.Timedelta | None:
    """
    Detects the sampling interval of a series (the typical gap between
    consecutive rows of its DatetimeIndex) and reports gaps and duplicated
    timestamps.
    """
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 2:
        return None

    diffs = df.index.to_series().diff().dropna()
    if diffs.empty:
        return None

    mode_interval = diffs.mode().iloc[0]
    median_interval = diffs.median()
    n_irregular = int((diffs != mode_interval).sum())

    print(f"[DATASET] {name}: sampling interval = {mode_interval} "
          f"(median={median_interval}, {n_irregular}/{len(diffs)} row(s) deviate from the mode)")

    if verbose and n_irregular > 0:
        irregular = diffs[diffs != mode_interval]
        print(f"[DATASET]   {name}: irregular gaps found, e.g. {irregular.head(5).to_dict()}")

    return mode_interval

def make_stationary(
    df: pd.DataFrame,
    exclude_cols: Optional[List[str]] = None,
    name: str = "",
    verbose: bool = False,
    max_diff: int = 3,
    p_value_threshold: float = 0.05,
    min_length: int = 10,
) -> Dict[str, int]:
    """
    For each column the Augmented Dickey-Fuller test is applied at each
    differencing order d = 0, 1, …, max_diff.  
    """
    exclude = set(exclude_cols or [])
    feature_cols = [
        col for col in df.select_dtypes(include=["number"]).columns
        if col not in exclude
    ]
 
    if not feature_cols:
        if verbose:
            print(f"[DATASET] {name}: no numeric columns to process after excluding {exclude}.")
        return {}
 
    differencing_orders: Dict[str, int] = {}
    any_differencing = False
 
    for col in feature_cols:
        series = df[col].dropna()
 
        if len(series) < min_length:
            if verbose:
                print(f"[DATASET] {name} - {col}: insufficient data ({len(series)} < {min_length}), skipped.")
            differencing_orders[col] = 0
            continue
 
        current   = series.copy()
        diff_order = 0
 
        while diff_order <= max_diff:
            # Run ADF; treat failures as non-stationary
            try:
                p_value = adfuller(current.dropna(), regression="c")[1]
            except Exception as exc:
                print(f"[DATASET] ADF failed for {name} - {col} (d={diff_order}): {exc}")
                p_value = 1.0
 
            is_stationary = p_value < p_value_threshold
 
            if verbose:
                status = "Stationary" if is_stationary else "Non-stationary"
                print(f"[DATASET] {name} - {col}: d={diff_order}, p={p_value:.6f} → {status}")
 
            if is_stationary:
                break
 
            if diff_order == max_diff:
                print(f"[DATASET] {name} - {col}: Maximum differencing order ({max_diff}) reached.")
                break
 
            # Apply one more difference and advance the counter
            current    = current.diff().dropna()
            diff_order += 1
 
            if len(current) < min_length:
                if verbose:

                    print(f"[DATASET] {name} - {col}: Insufficient data after {diff_order} differencing step(s).")
                diff_order -= 1  # revert — the last diff left too little data
                break
 
        # Apply the accepted number of differencing steps to the original column
        if diff_order > 0:
            if verbose:
                print(f"[DATASET] Applying {diff_order} differencing step(s) to '{col}' in {name}.")
            for _ in range(diff_order):
                df[col] = df[col].diff()
            any_differencing = True
 
        differencing_orders[col] = diff_order
 
    # Drop the rows left without value by the differencing
    if any_differencing:
        n_before = len(df)
        df.dropna(inplace=True)
        if verbose and len(df) != n_before:
            print(f"[DATASET] {name}: Dropped {n_before - len(df)} NaN rows after differencing.")
 
    return differencing_orders
 
# =============================================================================
#  PRIVATE HELPERS
# =============================================================================
def _select_files(path: Path, ext: str, seed: int = 42) -> List[Path]:
    """
    Every file of `path` with the given extension, shuffled with `seed`.
    """
    files = sorted(path.glob(f"*.{ext}"))
    if not files:
        raise FileNotFoundError(f"No .{ext} files in {path}: see the Datasets section of the README")
    rng = np.random.default_rng(seed)
    rng.shuffle(files)
    return files
 
def _detect_outliers(
    df: pd.DataFrame,
    name: str,
    contamination: float | str = "auto",
    random_state: int = 42,
    threshold: float = 0.5,
    verbose: bool = False
) -> None:
    """
    Run IsolationForest on the full (multivariate) DataFrame and log results.
    """
    iso    = IsolationForest(contamination=contamination, random_state=random_state)
    labels = iso.fit_predict(df)
 
    n_samples  = len(df)
    n_outliers = (labels == -1).sum()
    ratio = n_outliers / n_samples if n_samples > 0 else 0.0

    if verbose: 
        print(f"[DATASET] {name} - {n_samples} samples | {n_outliers} outliers ({100 * n_outliers / n_samples:.2f}%)")

    return ratio > threshold
 
def global_scaler(
    dfs: List[pd.DataFrame], 
    train_ratio: float,
    exclude_cols: Optional[List[str]] = None
) -> tuple[StandardScaler, List[str]]:
    """
    Fits a StandardScaler on the training part of every node's data together,
    over every column except exclude_cols.
    """

    exclude_cols = exclude_cols or []
    train_parts = [df.iloc[: int(len(df) * train_ratio)] for df in dfs]
    concat = pd.concat(train_parts, ignore_index=True)

    cols_to_scale = [c for c in concat.columns if c not in exclude_cols]

    scaler = StandardScaler()
    scaler.fit(concat[cols_to_scale].values)
    return scaler, cols_to_scale
 
def apply_scaler(
    df: pd.DataFrame, 
    scaler: StandardScaler, 
    cols_to_scale: List[str]
) -> pd.DataFrame:
    """
    Apply scaler to df, preserving its index and column names.
    """

    df = df.copy()
    df[cols_to_scale] = scaler.transform(df[cols_to_scale].values)

    return df
 
def split(
    df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_horizon: int = None,
    test_horizon_margin: int = 50,
) -> Dict[str, pd.DataFrame]:
    """
    Chronological train / val / test split.
    """
    n     = len(df)
    t_end = int(n * train_ratio)
    v_end = int(n * (train_ratio + val_ratio))

    test_df = df.iloc[v_end:]
    if test_horizon is not None:
        test_df = test_df.iloc[-(test_horizon + test_horizon_margin):]

    return {
        "train": df.iloc[:t_end].copy(),
        "val":   df.iloc[t_end:v_end].copy(),
        "test":  test_df.copy(),
    }
 
def load_and_clean(
    file: Path,
    index_col: str,
    verbose: bool = False,
    row_limit: Optional[int] = None,
    drop_cols: Optional[List[str]] = None,
    is_calendar_time: bool = True,
) -> Optional[pd.DataFrame]:
    """
    Preprocessing of one file, shared by the dataset loaders: index, constant
    columns, gaps, outliers and differencing to stationarity. With
    is_calendar_time=False the index is kept as elapsed time (it is not
    converted to dates).
    """
    _t0 = time.time()
    df = pd.read_parquet(file, engine="pyarrow")
 
    # Remove unwanted metadata columns before setting the index
    if drop_cols:
        df = df.drop(columns=drop_cols, errors="ignore")
 
    if is_calendar_time:
        df[index_col] = pd.to_datetime(df[index_col])

    df = df.set_index(index_col).sort_index()

    if is_calendar_time:
        detect_sampling_interval(df, name=file.stem, verbose=verbose)

    df = df.apply(pd.to_numeric, errors="coerce")
 
    # Optional row cap (keeps memory manageable for large datasets)
    if row_limit is not None:
        df = df.iloc[:row_limit]
 
    # Constant columns carry no predictive signal — remove them
    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
    if constant_cols:
        if verbose:
            print(f"[DATASET] Dropping constant features {constant_cols} in {file.stem}")
        df.drop(columns=constant_cols, inplace=True)
 
    # Fill gaps with linear interpolation (forward and backward)
    df = df.interpolate(method="linear", limit_direction="both")
 
    # Outlier diagnostic
    df = clean_outliers(df, method="kalman", name=file.stem, verbose=verbose)
    if df is None:
        return None
 
    # Enforce stationarity via ADF-driven differencing
    make_stationary(df, name=file.stem, verbose=verbose)

    # always-on progress line: partitioning a real dataset can take minutes
    print(f"[DATASET] {file.stem}: {len(df)} rows x {df.shape[1]} cols cleaned in {time.time() - _t0:.1f}s",
          flush=True)
    return df

def align_clients_to_common_window(dfs: List[tuple]) -> tuple[List[tuple], List[str]]:
    """
    Trims every node's data so that all of them cover the same time window.
    A node whose range does not overlap the others is dropped and its id
    returned, so the caller can load another file in its place.
    """
    ranges = {}
    for id_, df in dfs:
        if not isinstance(df.index, pd.DatetimeIndex) or len(df) == 0:
            continue
        ranges[id_] = (df.index.min(), df.index.max())

    if len(ranges) < 2:
        return dfs, []

    # Iteratively drop whichever client prevents ANY common overlap,
    # until what remains shares at least one common instant. Usually
    # converges in one pass (a single clearly-misaligned client), but
    # loops defensively in case dropping one reveals another mismatch.
    dropped_ids: List[str] = []
    working = dict(ranges)

    while True:
        common_start = max(r[0] for r in working.values())
        latest_possible_end = min(r[1] for r in working.values())

        if common_start <= latest_possible_end:
            break  # a valid common window exists among what's left

        if len(working) <= 2:
            raise ValueError(
                f"[DATASET] Could not find ANY common calendar window, even "
                f"after dropping outliers. Remaining client(s): {list(working)}"
            )

        # Drop whichever client's start is furthest out — the usual
        # culprit when everyone else already agrees on a window.
        worst_id = max(working, key=lambda k: working[k][0])
        print(f"[DATASET] Dropping client '{worst_id}' — its calendar range "
              f"{working[worst_id]} shares no common window with the others.")
        dropped_ids.append(worst_id)
        del working[worst_id]

    print(f"[DATASET] Client calendar ranges ({len(working)} client(s)) before alignment:")
    for id_, (t_min, t_max) in working.items():
        print(f"  {id_}: {t_min}  ->  {t_max}")

    common_start = max(r[0] for r in working.values())
    print(f"[DATASET] Trimming all clients to start at {common_start} (the latest of all clients' start dates)")

    aligned = []
    for id_, df in dfs:
        if id_ in dropped_ids or id_ not in ranges:
            continue
        trimmed = df[df.index >= common_start]
        removed = len(df) - len(trimmed)
        if removed > 0:
            print(f"  {id_}: removed {removed} row(s) before {common_start} ({len(trimmed)} row(s) remain)")
        aligned.append((id_, trimmed))

    return aligned, dropped_ids
 
def build_client_data(
    dfs: List[pd.DataFrame],
    train_ratio: float,
    val_ratio: float,
    target: str = None,
    task_type: str = "regression",
    test_horizon: int = None
) -> tuple:
    """
    Shared post-processing applied after all files have been loaded.
    """

    if target is not None:
        kept = [(id_, df) for id_, df in dfs if target in df.columns]
        dropped_ids = [id_ for id_, df in dfs if target not in df.columns]
        if dropped_ids:
            print(
                f"[DATASET] Excluding client(s) {dropped_ids}: target column "
                f"'{target}' missing (likely constant/dropped during per-file cleaning)"
            )
        dfs = kept

    if not dfs:
        raise ValueError(f"[DATASET] No clients left with target column '{target}' present")

    dfs, _dropped_alignment_ids = align_clients_to_common_window(dfs)

    plain_dfs = [df for _, df in dfs]

    common_cols = list(plain_dfs[0].columns)
    for df in plain_dfs[1:]:
        common_cols = [c for c in common_cols if c in df.columns]

    if target is not None and target not in common_cols:
        common_cols.append(target)

    plain_dfs = [df[common_cols] for df in plain_dfs]
    dfs = [(id_, df[common_cols]) for id_, df in dfs]

    scaler, cols_to_scale = global_scaler(plain_dfs, train_ratio)
 
    data = {
        id_: {**split(apply_scaler(df, scaler, cols_to_scale), train_ratio, val_ratio, test_horizon=test_horizon), "y_scaler": scaler}
        for id_, df in dfs
    }

    return data, len(dfs)
 
# =============================================================================
#  PUBLIC DATASET LOADERS
# =============================================================================
def read_prsa(
    n_nodes: int = 1,
    train_ratio: float = 1.0,
    val_ratio: float = 0.15,
    target: str = None,
    task_type: str = "regression",
    seed: int = 42,
    test_horizon: int = None,
    verbose: bool = False,
) -> tuple:
    """
    Load the PRSA Air Quality dataset (Chinese cities).
 
    Features: PM2.5, PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN,
              wd, WSPM  (year/month/day/hour are merged into a DatetimeIndex)
    """
    path  = dataset_time_series_dir / "PRSA_Data"
    files = _select_files(path, "parquet", seed=seed)
 
    dfs = []
    for f in files:
        # Reconstruct a proper DatetimeIndex from the four temporal columns
        df = pd.read_parquet(f, engine="pyarrow")

        station_id = df["station"].iloc[0]

        df["date"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
        df = df.drop(
            columns=["year", "month", "day", "hour", "No", "station"],
            errors="ignore",
        )
        df = df.set_index("date").sort_index()
 
        # Same cleaning steps as load_and_clean
        df = df.apply(pd.to_numeric, errors="coerce")
        constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
        if constant_cols:
            if verbose:
                print(f"[DATASET] Dropping constant features {constant_cols} in {f.stem}")
            df.drop(columns=constant_cols, inplace=True)
        df = df.interpolate(method="linear", limit_direction="both")
        
        _t0 = time.time()
        if _detect_outliers(df, name = f.stem, verbose = verbose):
            print(f"[DATASET] {station_id}: discarded (too many outliers)", flush=True)
            continue

        make_stationary(df, name = f.stem, verbose = verbose)
        dfs.append((station_id, df))
        # always-on progress line: partitioning a real dataset can take minutes
        print(f"[DATASET] {station_id}: {len(df)} rows x {df.shape[1]} cols cleaned in "
              f"{time.time() - _t0:.1f}s ({len(dfs)}/{n_nodes})", flush=True)

        if len(dfs) >= n_nodes:
            break
 
    return build_client_data(dfs, train_ratio, val_ratio, target = target, task_type = task_type, test_horizon=test_horizon)
 
def read_stock_data(
    n_nodes: int = 1,
    train_ratio: float = 1.0,
    val_ratio: float = 0.15,
    target: str = None,
    task_type: str = "regression",
    seed: int = 42,
    test_horizon: int = None,
    verbose: bool = False,
) -> tuple:
    """
    Load the NIFTY-50 stock market dataset (1-min candle data).
    """
    path  = dataset_time_series_dir / "STOCK_Data"
    files = _select_files(path, "parquet", seed=seed)

    candidates: List[tuple] = []
    file_idx = 0

    # Load files one at a time, checking that they share a time window: a file
    # that does not overlap the others is replaced by the next one
    while len(candidates) < n_nodes and file_idx < len(files):
        f = files[file_idx]
        file_idx += 1

        try:
            df = load_and_clean(f, index_col="date", verbose=verbose, row_limit=30_000)
        except Exception:
            continue

        if df is None:
            continue

        candidates.append((f.stem, df))

        aligned, dropped_ids = align_clients_to_common_window(candidates)
    
        if dropped_ids:
            if verbose:
                print(f"[DATASET] read_stock_data: {dropped_ids} dropped for calendar "
                      f"misalignment, will try another file to replace them")
            candidates = [(id_, df) for id_, df in candidates if id_ not in dropped_ids]

    if len(candidates) < n_nodes:
        print(f"[DATASET] read_stock_data: only found {len(candidates)}/{n_nodes} "
              f"mutually-aligned client(s) after exhausting the file pool")

    return build_client_data(candidates, train_ratio, val_ratio, target=target,
                              task_type=task_type, test_horizon=test_horizon)


def read_wind_farm(
    n_nodes: int = 4,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    target: str = "Prod_LatestAvg_TotActPwr",
    task_type: str = "regression",
    verbose: bool = False,
    seed: int = 42,
    test_horizon: int = None,
) -> tuple:
    path = dataset_time_series_dir / "TURBINE_Data"
    files = _select_files(path, "parquet", seed=seed)[:n_nodes]

    feature_cols = {
        "Timestamp", "Turbine_ID",
        "Amb_WindSpeed_Avg", "Amb_WindDir_Abs_Avg", "Amb_Temp_Avg",
        "Rtr_RPM_Avg", "Gen_RPM_Avg", "Blds_PitchAngle_Avg",
        target,
    }

    dfs = []
    for f in files:
        all_cols = pq.ParquetFile(f).schema.names   
        drop_cols = [c for c in all_cols if c not in feature_cols]

        df = load_and_clean(
            f, index_col="Timestamp", verbose=verbose,
            drop_cols=drop_cols, is_calendar_time=True,
        )
        if df is None:
            continue
        dfs.append((f.stem, df))

    return build_client_data(dfs, train_ratio, val_ratio, target=target,
                              task_type=task_type, test_horizon=test_horizon)

def read_sdwpf(
    n_nodes: int = 100,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    target: str = "Patv",
    task_type: str = "regression",
    verbose: bool = False,
    seed: int = 42,
    test_horizon: int = None,
    row_limit: Optional[int] = 10_000,
) -> tuple:
    """
    SDWPF wind farm (Baidu KDD Cup 2022, 134 turbines).
    """
    path = dataset_time_series_dir / "SDWPF_Data"

    files = [f for f in _select_files(path, "parquet", seed=seed) if f.name.startswith("Turb")]

    feature_cols = {
        "Tmstamp",
        "Wspd", "Wdir", "Etmp", "Itmp", "Ndir", "Prtv", "Pab",
        "T2m", "Sp", "RelH", "Wspd_w", "Wdir_w", "Tp",
        target,
    }

    dfs = []
    for f in files:
        all_cols = pq.ParquetFile(f).schema.names
        drop_cols = [c for c in all_cols if c not in feature_cols]

        df = load_and_clean(
            f, index_col="Tmstamp", verbose=verbose,
            drop_cols=drop_cols, is_calendar_time=True, row_limit=row_limit,
        )
        if df is None:
            continue
        dfs.append((f.stem, df))

        # Some turbines can be rejected (outliers): walk the shuffled list until n_nodes are collected
        if len(dfs) >= n_nodes:
            break

    return build_client_data(dfs, train_ratio, val_ratio, target=target,
                             task_type=task_type, test_horizon=test_horizon)