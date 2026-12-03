#!/usr/bin/env python3
"""
Aggregates centralized baseline results (Cent, CentLSTM) across
the N independent runs (run_1..run_{n_runs}) of a single topology's
dataset partition, into mean ± std per metric, per algorithm.
"""

import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir, topology_mode

def load_all_runs(mode_dir: Path, n_runs: int) -> pd.DataFrame:
    """
    Reads centralized_baseline_metrics.json from every run_1..run_{n_runs}.
    """
    rows = []
    for run_idx in range(1, n_runs):
        json_path = mode_dir / f"run_{run_idx}" / "centralized_baseline_metrics.json"
        if not json_path.exists():
            print(f"[aggregate_centralized] run_{run_idx}: missing centralized_baseline_metrics.json, skipping")
            continue

        with open(json_path) as f:
            results = json.load(f)

        for alg_name, metrics in results.items():
            row = {"run": run_idx, "alg": alg_name}
            row.update(metrics)
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


def aggregate_mean_std(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes mean and std across runs, for each algorithm — auto-detects
    which metric columns are present (mse/r2), since every centralized
    baseline reports the same {mse, r2} shape.
    """
    if df.empty:
        return pd.DataFrame()

    metric_names = [c for c in df.columns if c not in ("run", "alg")]
    agg_funcs = {m: ["mean", "std"] for m in metric_names}

    grouped = df.groupby("alg").agg(agg_funcs)
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def plot_mean_std_bars(df_agg: pd.DataFrame, metric_names: list[str], metric_titles: list[str], out_path: Path, title: str) -> None:
    """
    One panel per metric: one bar per algorithm, with ±1 std across runs as error bar.
    """
    fig, axes = plt.subplots(1, len(metric_names), figsize=(4.5 * len(metric_names), 4.5))
    if len(metric_names) == 1:
        axes = [axes]

    algs = df_agg["alg"].tolist()
    x = np.arange(len(algs))

    for ax, metric, metric_title in zip(axes, metric_names, metric_titles):
        means = df_agg[f"{metric}_mean"]
        stds = df_agg[f"{metric}_std"].fillna(0)

        ax.bar(x, means, yerr=stds, capsize=5, color="#4C72B0", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(algs, rotation=15, ha="right")
        ax.set_ylabel(metric_title)
        ax.grid(True, alpha=0.3, axis="y")

        if metric == "r2":
            ax.set_ylim(0, 1)

    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.90])

    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"[aggregate_centralized] Plot saved to {out_path}")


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
        print(f"[aggregate_centralized] No centralized baseline data found across {n_runs} run(s)")
        sys.exit(0)

    n_runs_found = raw["run"].nunique()
    print(f"[aggregate_centralized] Aggregating {n_runs_found}/{n_runs} run(s) for dataset={dataset_name} ({mode})")

    agg = aggregate_mean_std(raw)

    out_csv = out_dir / "centralized_baseline_metrics.csv"
    agg.to_csv(out_csv, index=False)
    print(f"[aggregate_centralized] Mean/std CSV saved to {out_csv}")
    print("\n" + agg.to_string(index=False))

    metric_names = [c.replace("_mean", "") for c in agg.columns if c.endswith("_mean")]
    metric_titles = [m.upper() if m in ("mse", "r2") else m.capitalize() for m in metric_names]

    out_png = out_dir / "centralized_baseline_metrics.png"
    plot_mean_std_bars(
        agg, metric_names, metric_titles, out_png,
        title=f"{dataset_name} ({mode}) — centralized baselines, mean ± std across {n_runs_found} run(s)"
    )