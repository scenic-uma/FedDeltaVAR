#!/usr/bin/env python3
"""
Aggregates the final summaries (last-round metrics of every federated and
centralized algorithm) of the N runs of one topology into mean ± std per
algorithm. The table is saved in <mode>/aggregated/.
"""

import sys
import pandas as pd
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir, topology_mode


def load_all_runs(mode_dir: Path, n_runs: int) -> pd.DataFrame:
    """
    Reads final_results/final_summary.csv from every run_1..run_{n_runs}
    under mode_dir, tagging each row with its run index.
    """
    rows = []
    for run_idx in range(1, n_runs + 1):
        csv_path = mode_dir / f"run_{run_idx}" / "final_results" / "final_summary.csv"
        if not csv_path.exists():
            print(f"[aggregate_final_summary] run_{run_idx}: missing final_summary.csv, skipping")
            continue
        df = pd.read_csv(csv_path)
        df["run"] = run_idx
        rows.append(df)

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True)


def aggregate_mean_std(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes mean and std across runs, for each algorithm — auto-detects
    which numeric columns are present (rmse/mae/r2/avg_elapsed_seconds),
    since federated rows have no avg_elapsed_seconds (always None/NaN)
    while centralized rows do.
    """
    if df.empty:
        return pd.DataFrame()

    metric_names = [c for c in df.columns if c not in ("run", "alg", "type", "final_round")]
    agg_funcs = {m: ["mean", "std"] for m in metric_names}

    grouped = df.groupby(["alg", "type"]).agg(agg_funcs)
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


if __name__ == "__main__":
    cfg = load_yaml_config(CONFIG_PATH)
    dataset = cfg.get("dataset")
    hierarchical = topology_mode(cfg) == "hierarchical"
    n_runs = cfg.get("n_runs", 1)
    mode = "hierarchical" if hierarchical else "flat"

    dataset_name = next(iter(dataset))
    dataset_cfg = dataset[dataset_name]
    task_type = dataset_cfg["task_type"]

    mode_dir = dataset_results_dir(task_type, dataset_name) / mode
    out_dir = mode_dir / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_all_runs(mode_dir, n_runs)
    if raw.empty:
        print(f"[aggregate_final_summary] No data found across {n_runs} run(s) for mode='{mode}'")
        sys.exit(0)

    n_runs_found = raw["run"].nunique()
    print(f"[aggregate_final_summary] Aggregating {n_runs_found}/{n_runs} run(s) for dataset={dataset_name} ({mode})")

    agg = aggregate_mean_std(raw)

    out_csv = out_dir / "final_summary_mean_std.csv"
    agg.to_csv(out_csv, index=False)
    print(f"[aggregate_final_summary] Mean/std CSV saved to {out_csv}")
    print("\n" + agg.to_string(index=False))