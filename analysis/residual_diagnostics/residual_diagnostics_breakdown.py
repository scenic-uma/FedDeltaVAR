#!/usr/bin/env python3
"""
Detail of the final-round residual diagnostics pooled by residual_diagnostics_table.py:
for each statistic, the node-run observations are printed sorted by absolute value,
so the most extreme ones come first.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir, topology_mode

# Reuse the exact same discovery + pooling logic as
# residual_diagnostics_table.py, so the breakdown is guaranteed to
# match what the summary table pools.
from analysis.residual_diagnostics.residual_diagnostics_table import (
    discover_algs_and_metrics,
    load_final_round_pooled,
)

if __name__ == "__main__":

    cfg = load_yaml_config(CONFIG_PATH)

    dataset = cfg.get("dataset")

    hierarchical = topology_mode(cfg) == "hierarchical"

    mode = "hierarchical" if hierarchical else "flat"

    dataset_name = next(iter(dataset))

    dataset_cfg = dataset[dataset_name]

    task_type = dataset_cfg["task_type"]

    mode_dir = (
        dataset_results_dir(task_type, dataset_name)
        / mode
    )

    print(f"[residual_diagnostics_breakdown] resolved mode_dir = {mode_dir}")

    if not mode_dir.exists():
        print("[residual_diagnostics_breakdown] NOT FOUND")
        sys.exit(0)

    out_dir = mode_dir / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    algs, metric_cols = discover_algs_and_metrics(mode_dir)

    if not algs or not metric_cols:
        print("[residual_diagnostics_breakdown] no usable data found")
        sys.exit(0)

    print(f"[residual_diagnostics_breakdown] algorithms: {algs}")
    print(f"[residual_diagnostics_breakdown] metrics: {metric_cols}")

    all_rows = []

    for alg_name in algs:

        pooled = load_final_round_pooled(mode_dir, alg_name, metric_cols)

        if pooled.empty:
            continue

        pooled.insert(0, "alg", alg_name)
        pooled.insert(0, "dataset", dataset_name)

        all_rows.append(pooled)

        print(
            f"\n[residual_diagnostics_breakdown] "
            f"{dataset_name} ({mode}) / {alg_name} "
            f"— {len(pooled)} (run, node) observation(s), final round only"
        )

        print(
            pooled[
                ["run", "node", "round"] + metric_cols
            ].to_string(index=False)
        )

        # Highlight the most extreme observation per metric, so an
        # outlier is pointed at directly rather than left to be
        # spotted by eye in the table above.
        for metric in metric_cols:
            values = pd.to_numeric(pooled[metric], errors="coerce")

            if values.notna().sum() == 0:
                continue

            idx_max_abs = values.abs().idxmax()
            worst = pooled.loc[idx_max_abs]

            print(
                f"  [MOST EXTREME {metric}] "
                f"run={worst['run']}, node={worst['node']}, "
                f"round={worst['round']}, {metric}={worst[metric]:.6g}"
            )

    if not all_rows:
        print("[residual_diagnostics_breakdown] nothing to save")
        sys.exit(0)

    full_df = pd.concat(all_rows, ignore_index=True)

    out_csv = out_dir / "residual_diagnostics_breakdown.csv"
    full_df.to_csv(out_csv, index=False)

    print(f"\n[residual_diagnostics_breakdown] Saved full breakdown to {out_csv}")
