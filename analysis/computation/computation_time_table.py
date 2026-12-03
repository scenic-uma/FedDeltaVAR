#!/usr/bin/env python3
"""
Local training time of every algorithm, for the dataset active in config.yaml.
For each algorithm it reports, over the pooled (run, node, round) observations:
  - mean ± std of the time per round (seconds)
  - median of the time per round (for reference)
  - mean total time per node over all rounds
"""

import sys
from pathlib import Path

import pandas as pd

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir, topology_mode

EXCLUDE_FIRST_ROUND = True

# Accepted column names in centralized_training_time.csv (first match wins)
CENTRAL_TIME_CANDIDATES = ["elapsed_seconds", "training_time_s", "training_time",
                           "time_s", "time", "elapsed", "seconds"]
CENTRAL_ALG_CANDIDATES = ["alg", "algorithm", "model", "method"]
CENTRAL_ROUND_CANDIDATES = ["round", "rnd", "iteration"]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def safe_read_csv(path: Path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        print(f"[computation_time_table] {path}: empty file, skipping")
        return None
    except Exception as exc:
        print(f"[computation_time_table] Could not read {path}: {exc}")
        return None


def load_all_times(mode_dir: Path) -> pd.DataFrame:
    """One row per (run, node, round, alg) with elapsed_seconds."""
    rows = []
    run_dirs = sorted(mode_dir.glob("run_*"), key=lambda p: int(p.name.split("_")[1]))

    for run_dir in run_dirs:
        nodes_root = run_dir / "nodes"
        if not nodes_root.exists():
            print(f"[computation_time_table] {run_dir.name}: missing nodes/, skipping")
            continue

        for node_dir in sorted(nodes_root.glob("N*")):
            path = node_dir / "results" / "training_time.csv"
            if not path.exists():
                continue
            df = safe_read_csv(path)
            if df is None or df.empty:
                continue
            missing = {"round", "alg", "elapsed_seconds"} - set(df.columns)
            if missing:
                print(f"[computation_time_table] {path}: missing columns {sorted(missing)}, skipping")
                continue
            df = df.copy()
            df["run"] = run_dir.name
            df["node"] = node_dir.name
            rows.append(df)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _pick(columns, candidates):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def load_central_times(mode_dir: Path) -> pd.DataFrame:
    """
    One row per (run, round, alg) from global_results/centralized_training_time.csv,
    normalized to the same columns as the federated table
    (round, alg, elapsed_seconds, run, node="central").
    """
    rows = []
    run_dirs = sorted(mode_dir.glob("run_*"), key=lambda p: int(p.name.split("_")[1]))

    for run_dir in run_dirs:
        path = run_dir / "global_results" / "centralized_training_time.csv"
        if not path.exists():
            continue
        df = safe_read_csv(path)
        if df is None or df.empty:
            continue

        time_col = _pick(df.columns, CENTRAL_TIME_CANDIDATES)
        alg_col = _pick(df.columns, CENTRAL_ALG_CANDIDATES)
        round_col = _pick(df.columns, CENTRAL_ROUND_CANDIDATES)

        if time_col is None or alg_col is None or round_col is None:
            print(f"[computation_time_table] {path}: could not identify the "
                  f"round/alg/time columns in {list(df.columns)}; skipping. "
                  f"Add the right names to CENTRAL_*_CANDIDATES.")
            continue

        out = pd.DataFrame({
            "round": df[round_col],
            "alg": df[alg_col],
            "elapsed_seconds": df[time_col],
        })
        out["run"] = run_dir.name
        out["node"] = "central"
        rows.append(out)

    if not rows:
        print("[computation_time_table] no centralized_training_time.csv found "
              "under run_*/global_results/ — centralized baselines omitted")
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

if __name__ == "__main__":
    cfg = load_yaml_config(CONFIG_PATH)
    dataset = cfg.get("dataset")
    hierarchical = topology_mode(cfg) == "hierarchical"
    mode = "hierarchical" if hierarchical else "flat"

    dataset_name = next(iter(dataset))
    dataset_cfg = dataset[dataset_name]
    task_type = dataset_cfg["task_type"]

    mode_dir = dataset_results_dir(task_type, dataset_name) / mode
    print(f"[computation_time_table] resolved mode_dir = {mode_dir}")

    if not mode_dir.exists():
        print("[computation_time_table] NOT FOUND — compare the line above against your real path")
        sys.exit(0)

    out_dir = mode_dir / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    fed_times = load_all_times(mode_dir)
    if fed_times.empty:
        print("[computation_time_table] no training_time.csv found under run_*/nodes/N*/results/")
    central_times = load_central_times(mode_dir)

    times = pd.concat([fed_times, central_times], ignore_index=True)
    if times.empty:
        sys.exit(0)

    first_round = int(times["round"].min())
    if EXCLUDE_FIRST_ROUND:
        n_before = len(times)
        times = times[times["round"] > first_round]
        print(f"[computation_time_table] excluding round {first_round} "
              f"(warm-up): {n_before - len(times)} observation(s) dropped")

    times["elapsed_seconds"] = pd.to_numeric(times["elapsed_seconds"], errors="coerce")
    times = times.dropna(subset=["elapsed_seconds"])

    rows = []
    for alg, d in times.groupby("alg"):
        per_round = d["elapsed_seconds"]
        total_per_node = d.groupby(["run", "node"])["elapsed_seconds"].sum()
        mean, std = per_round.mean(), per_round.std()
        rows.append({
            "dataset": dataset_name,
            "alg": alg,
            "scope": "centralized" if (d["node"] == "central").all() else "per node",
            "time_mean_s": mean,
            "time_std_s": std,
            "time_median_s": per_round.median(),
            "total_per_node_mean_s": total_per_node.mean(),
            "n_obs": len(per_round),
            "n_runs": d["run"].nunique(),
            "n_nodes": d["node"].nunique(),
        })

    out_df = pd.DataFrame(rows).sort_values("time_mean_s").reset_index(drop=True)

    out_csv = out_dir / "computation_time_table.csv"
    out_df.to_csv(out_csv, index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.6g}".format):
        print("\n" + out_df.to_string(index=False))
    print(f"\n[computation_time_table] Saved to {out_csv}")
