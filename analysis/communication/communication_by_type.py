#!/usr/bin/env python3
"""
Communication cost broken down by message type, flat vs hierarchical, for the
dataset active in config.yaml.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir  # noqa: E402


def load(base_dir: Path, n_runs: int) -> pd.DataFrame:
    rows = []
    for mode in ("flat", "hierarchical"):
        for run_idx in range(1, n_runs + 1):
            nodes_root = base_dir / mode / f"run_{run_idx}" / "nodes"
            for csv in sorted(nodes_root.glob("*/results/network_latency.csv")):
                df = pd.read_csv(csv)
                df["run"] = run_idx
                df["mode"] = mode
                rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


if __name__ == "__main__":
    cfg = load_yaml_config(CONFIG_PATH)
    dataset_name = next(iter(cfg["dataset"]))
    dataset_cfg = cfg["dataset"][dataset_name]
    base_dir = dataset_results_dir(dataset_cfg["task_type"], dataset_name)
    n_runs = cfg.get("n_runs", 1)

    df = load(base_dir, n_runs)
    if df.empty:
        sys.exit(f"[communication_by_type] no network_latency.csv under {base_dir}/<flat|hierarchical>/run_*/nodes/")

    df = df[df["round"] > 0]
    alg = sorted(df["alg"].unique())[0]
    df = df[df["alg"] == alg]          # election rows are repeated once per algorithm: keep one copy
    df["group"] = df["type"].astype(str).map(lambda t: "election (ce_*)" if t.startswith("ce_") else t)

    per_round = (df.groupby(["mode", "run", "round", "group"])
                   .agg(MB=("size_bytes", lambda s: s.sum() / 1e6),
                        latency_s=("latency_ms", lambda s: s.sum() / 1e3),
                        messages=("size_bytes", "size"))
                   .reset_index())
    by_type = per_round.groupby(["mode", "group"])[["MB", "latency_s", "messages"]].mean().round(4)
    total = (per_round.groupby(["mode", "run", "round"])[["MB", "latency_s", "messages"]].sum()
             .groupby("mode").mean().round(4))
    total.index = pd.MultiIndex.from_tuples([(m, "TOTAL") for m in total.index], names=["mode", "group"])
    out = pd.concat([by_type, total]).sort_index()

    out_dir = base_dir / "communication_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "communication_by_type.csv")

    pd.set_option("display.width", 200)
    print(f"[communication_by_type] {dataset_name}, algorithm rows taken from {alg!r} "
          f"(mean per round over runs x rounds)\n")
    print(out.to_string())
    print(f"\n[communication_by_type] Saved to {out_dir / 'communication_by_type.csv'}")