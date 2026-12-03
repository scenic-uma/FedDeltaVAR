#!/usr/bin/env python3
"""
Spectral properties of the per-round aggregated matrix at the root, for the
dataset and topology active in config.yaml.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir, topology_mode  # noqa: E402


def load(mode_dir: Path, n_runs: int) -> pd.DataFrame:
    rows = []
    for run_idx in range(1, n_runs + 1):
        for csv in sorted((mode_dir / f"run_{run_idx}" / "nodes").glob("*/results/rank_*.csv")):
            df = pd.read_csv(csv)
            if df.empty:
                continue
            df["alg"] = csv.stem[len("rank_"):]
            df["node"] = csv.parts[-3]
            df["run"] = run_idx
            rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

if __name__ == "__main__":
    cfg = load_yaml_config(CONFIG_PATH)
    dataset_name = next(iter(cfg["dataset"]))
    dcfg = cfg["dataset"][dataset_name]
    mode = topology_mode(cfg)
    mode_dir = dataset_results_dir(dcfg["task_type"], dataset_name) / mode
    n_runs = cfg.get("n_runs", 1)

    df = load(mode_dir, n_runs)
    if df.empty:
        sys.exit(f"[spectral_table] no rank_*.csv under {mode_dir}/run_*/nodes/*/results/ "
                 f"(needs erank_diagnostics: True in the FedDeltaVAR block)")
    df = df[df["nodes_participating"] > 0]

    out = []
    for alg, d in df.groupby("alg"):
        per_run = d.groupby("run").agg(rounds=("dimension", "size"),
                                       full=("numerical_rank", lambda s: int((s == d["dimension"].iloc[0]).sum())))
        cond = d["condition_number"].replace([np.inf], np.nan)
        row = {
            "dataset": dataset_name, "mode": mode, "alg": alg,
            "runs": d["run"].nunique(),
            "rounds_per_run": f"{per_run['rounds'].min()}-{per_run['rounds'].max()}",
            "q": int(d["dimension"].iloc[0]),
            "num_rank_min": int(d["numerical_rank"].min()),
            "num_rank_max": int(d["numerical_rank"].max()),
            "full_rank_rounds_per_run": f"{per_run['full'].min()}-{per_run['full'].max()}",
            "singular_rounds_total": int((d["numerical_rank"] < d["dimension"]).sum()),
            "erank_median": d["effective_rank"].median(),
            "erank_min": d["effective_rank"].min(),
            "erank_max": d["effective_rank"].max(),
            "cond_median": float(np.nanmedian(cond)) if cond.notna().any() else float("inf"),
            "cond_max_finite": float(np.nanmax(cond)) if cond.notna().any() else float("inf"),
        }
        out.append(row)
        print(f"\n[spectral_table] {dataset_name} ({mode}) / {alg}: {row['runs']} run(s), "
              f"{row['rounds_per_run']} rounds per run, full rank in {row['full_rank_rounds_per_run']} rounds per run")

    res = pd.DataFrame(out)
    out_dir = mode_dir / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "spectral_table.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + res.to_string(index=False))
    print(f"\n[spectral_table] Saved to {out_dir / 'spectral_table.csv'}")
