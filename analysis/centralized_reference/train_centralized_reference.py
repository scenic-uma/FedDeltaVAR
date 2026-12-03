#!/usr/bin/env python3
"""
Trains and evaluates the centralized baselines (Cent, CentLSTM) on the data of
all the nodes together, read from each node's partition, once per run
(run_1..run_{n_runs}). The results are aggregated with aggregate_centralized_reference.py.

The rows are turned into lookback windows with the same rule as
FederatedNode.make_supervised, so the baselines get the same inputs as the
federated models.
"""

import json
import sys
import numpy as np
import pandas as pd

from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, dataset_results_dir, topology_mode
from settings.io import lazy_load_class

CENTRALIZED_CONFIG_PATH = Path(__file__).resolve().parent / "alg_cent.yaml"

CENTRALIZED_CLASSES = {
    "Cent": "algorithms.centralized.Cent:Cent",
    "CentLSTM": "algorithms.centralized.CentLSTM:CentLSTM",
}

# Models needing n_features fixed at construction time (their
# architecture is built before seeing any data), unlike sklearn-based
# models (Cent), which infer feature count from X at fit() time
NEURAL_MODELS = {"CentLSTM"}


def make_supervised(chunk_df: pd.DataFrame, target: str, lookback: int, prediction_mode: str) -> tuple:
    """
    Converts a raw contiguous chunk into sliding-window supervised
    samples — standalone version of FederatedNode.make_supervised, so
    it can be reused here without needing a live node instance.

    prediction_mode == "univariable": the target itself (its own lagged
    values) is the only feature, needed for a pure single-column series
    with no exogenous variables (e.g. a raw sensor count over time).
    Otherwise, every column except the target is used as a feature.
    """
    if prediction_mode in ("univariable", "var"):
        feature_cols = list(chunk_df.columns)
    else:
        feature_cols = [c for c in chunk_df.columns if c != target]

    data = chunk_df[feature_cols].values
    target_vals = chunk_df[target].values

    n_samples = len(chunk_df) - lookback
    if n_samples <= 0:
        return np.array([]), np.array([])

    n_features = data.shape[1]
    X = np.zeros((n_samples, lookback, n_features))
    y = np.zeros((n_samples,))

    for i in range(n_samples):
        X[i] = data[i:i + lookback]
        y[i] = target_vals[i + lookback]

    return X, y


def load_centralized_config(task_type: str = None) -> dict:
    """
    Loads and filters the enabled centralized baselines for this dataset.
    """
    cfg = load_yaml_config(CENTRALIZED_CONFIG_PATH)

    enabled = {}
    for name, params in cfg.items():
        if not params.get("use", False):
            continue

        alg_task_type = params.get("task_type")
        if alg_task_type is not None and task_type is not None and alg_task_type != task_type:
            continue

        enabled[name] = params

    return enabled


def load_all_node_splits(
    nodes_root: Path,
    lookback: int = None,
    prediction_mode: str = "multivariable",
) -> tuple:
    """
    Concatenates every node's splits for one run. For
    time-series data, each node's raw rows are converted into supervised
    lookback windows before concatenating — a plain single-column series
    (no exogenous features) is auto-switched to univariable mode, same
    rule as node_main.py's effective_prediction_mode.
    """
    X_train_all, y_train_all = [], []
    X_val_all, y_val_all = [], []
    X_test_all, y_test_all = [], []

    for node_dir in sorted(nodes_root.iterdir()):
        data_dir = node_dir / "data"
        train_path = data_dir / "consumed.csv"
        val_path = data_dir / "val.parquet"
        test_path = data_dir / "test.parquet"

        if not train_path.exists() or not test_path.exists():
            print(f"[Cent baseline] Skipping {node_dir.name}: missing train/test parquet")
            continue

        train_df = pd.read_csv(train_path)
        target_col = train_df.columns[-1]

        # A series with no exogenous columns (only the target) must
        # use its own lagged values as features — otherwise there
        # would be zero usable columns left after dropping the target
        raw_n_features = train_df.shape[1] - 1
        effective_mode = prediction_mode
        if raw_n_features <= 1 and prediction_mode == "multivariable":
            effective_mode = "univariable"

        test_df = pd.read_parquet(test_path)

        X_train, y_train = make_supervised(train_df, target_col, lookback, effective_mode)
        X_test, y_test = make_supervised(test_df, target_col, lookback, effective_mode)

        if len(X_train) == 0 or len(X_test) == 0:
            print(f"[Cent baseline] Skipping {node_dir.name}: not enough rows for lookback={lookback}")
            continue

        X_train_all.append(X_train)
        y_train_all.append(y_train)
        X_test_all.append(X_test)
        y_test_all.append(y_test)

        if val_path.exists():
            val_df = pd.read_parquet(val_path)
            X_val, y_val = make_supervised(val_df, target_col, lookback, effective_mode)
            if len(X_val) > 0:
                X_val_all.append(X_val)
                y_val_all.append(y_val)
        else:
            print(f"[Cent baseline] {node_dir.name}: no val.parquet found")

            print(f"[Cent baseline] {node_dir.name}: train_windows={len(X_train)}, test_windows={len(X_test)}")

    if not X_train_all:
        raise RuntimeError(
            "[Cent baseline] No node contributed training data — "
            "check that consumed.csv files are populated before running this script"
        )

    concat_fn = np.concatenate
    X_train_all = concat_fn(X_train_all)
    y_train_all = np.concatenate(y_train_all)
    X_test_all = concat_fn(X_test_all)
    y_test_all = np.concatenate(y_test_all)

    if X_val_all:
        X_val_all = concat_fn(X_val_all)
        y_val_all = np.concatenate(y_val_all)
    else:
        X_val_all, y_val_all = None, None

    return X_train_all, y_train_all, X_val_all, y_val_all, X_test_all, y_test_all


def run_one_baseline(name: str, params: dict, X_train, y_train, X_val, y_val, X_test, y_test) -> dict:
    """
    Trains and evaluates a single centralized baseline algorithm.
    """
    cls = lazy_load_class(CENTRALIZED_CLASSES[name])()
    params = {k: v for k, v in params.items() if k not in ("use", "task_type")}

    # n_features is derived from the data shape, not a YAML hyperparameter
    if name in NEURAL_MODELS:
        params["n_features"] = X_train.shape[-1]

    model = cls(**params)

    if name in NEURAL_MODELS:
        if X_val is None:
            raise RuntimeError(f"[{name}] requires val.parquet, but none was found for any node")
        model.fit(X_train, y_train, X_val, y_val)
    else:
        model.fit(X_train, y_train)

    metrics = model.evaluate(X_test, y_test)

    print(f"[{name}] {metrics}")
    return metrics


def run_for_single_run(
    nodes_root: Path,
    out_dir: Path,
    task_type: str,
    lookback: int = None,
    prediction_mode: str = "multivariable",
) -> dict:
    """
    Runs every enabled baseline for ONE run's data, saves its own JSON.
    """
    X_train, y_train, X_val, y_val, X_test, y_test = load_all_node_splits(
        nodes_root, lookback, prediction_mode
    )
    val_len = len(X_val) if X_val is not None else 0
    print(f"[Cent baseline] Combined: train={len(X_train)}, val={val_len}, test={len(X_test)}")

    enabled = load_centralized_config(task_type = task_type)
    results = {}
    for name, params in enabled.items():
        results[name] = run_one_baseline(name, params, X_train, y_train, X_val, y_val, X_test, y_test)

    out_path = out_dir / "centralized_baseline_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Cent baseline] Saved to {out_path}")

    return results


if __name__ == "__main__":
    cfg = load_yaml_config(ROOT_PATH / "config.yaml")
    dataset = cfg.get("dataset")
    hierarchical = topology_mode(cfg) == "hierarchical"
    n_runs = cfg.get("n_runs", 1)
    prediction_mode = cfg.get("prediction_mode", "multivariable")
    mode = "hierarchical" if hierarchical else "flat"

    dataset_name = next(iter(dataset))
    dataset_cfg = dataset[dataset_name]
    task_type = dataset_cfg["task_type"]

    # Same lookback rule as node_main.py: the largest lookback among the
    # enabled centralized algorithms for this task_type
    enabled_algs = load_centralized_config(task_type=task_type)
    lookback = max((params.get("lookback", 0) or 0 for params in enabled_algs.values()), default=0)

    mode_dir = dataset_results_dir(task_type, dataset_name) / mode

    # Run the baseline once per experiment run (1-indexed folders: run_1..run_N)
    all_results = {}
    for run_idx in range(1, n_runs + 1):
        run_dir = mode_dir / f"run_{run_idx}"
        nodes_root = run_dir / "nodes"

        if not nodes_root.exists():
            print(f"[Cent baseline] run_{run_idx}: {nodes_root} not found, skipping")
            continue

        print(f"\n=== Cent baseline — run {run_idx}/{n_runs} ===")
        results = run_for_single_run(nodes_root, run_dir, task_type, lookback, prediction_mode)
        all_results[run_idx] = results

    print("\n" + "=" * 60)
    print(f"RESULTS SUMMARY — dataset={dataset_name} ({task_type}), {len(all_results)}/{n_runs} run(s)")
    print("=" * 60)
    for run_idx, results in all_results.items():
        print(f"\n[run {run_idx}]")
        for name, metrics in results.items():
            print(f"  [{name}] {metrics}")
    print("=" * 60 + "\n")