#!/usr/bin/env python3
"""
Per-round communication cost (data volume and cumulative message latency)
for the flat and hierarchical topologies.
"""

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------

# Label of the FedDeltaVAR row used as reference.
FEDDELTAVAR_LABEL = "FedDeltaVAR (Personalization)"

# Algorithms left out of the tables (they duplicate another row).
EXCLUDE_ALGS = ["FedDeltaVAR"]

# Number of runs behind each per-round mean/std. If None, it is inferred
# from the run_* folders of the mode directories; otherwise falls back to 3.
N_RUNS = None
DEFAULT_N_RUNS = 3

BYTES_PER_MB = 1e6
MS_PER_S = 1e3

INPUT_NAME = "fine_grained_by_alg.csv"

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def resolve_input_from_config():
    """
    Locates the per-round communication values of the dataset active in config.yaml.
    """
    root_path = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root_path))
    from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir

    cfg = load_yaml_config(CONFIG_PATH)
    dataset = cfg.get("dataset")
    dataset_name = next(iter(dataset))
    dataset_cfg = dataset[dataset_name]
    dataset_dir = dataset_results_dir(dataset_cfg["task_type"], dataset_name)

    candidates = [dataset_dir / INPUT_NAME]
    for mode in ("hierarchical", "flat"):
        candidates += [dataset_dir / mode / INPUT_NAME,
                       dataset_dir / mode / "aggregated" / INPUT_NAME]
    candidates += sorted(dataset_dir.rglob(INPUT_NAME))

    for path in candidates:
        if path.exists():
            return path, dataset_name, dataset_dir
    print(f"[communication_cost_table] {INPUT_NAME} not found under {dataset_dir}")
    print("  Pass its path explicitly: python communication_cost_table.py <csv>")
    sys.exit(0)


def infer_n_runs(dataset_dir):
    if dataset_dir is None:
        return None
    counts = [len(list((dataset_dir / mode).glob("run_*")))
              for mode in ("flat", "hierarchical") if (dataset_dir / mode).exists()]
    counts = [c for c in counts if c > 0]
    return min(counts) if counts else None


def pooled_mean_std(means: pd.Series, stds: pd.Series, n: int):
    """Mean and sample std over all R*n (run, round) observations."""
    means = means.astype(float)
    stds = stds.fillna(0.0).astype(float)
    R = len(means)
    grand = means.mean()
    ss = ((n - 1) * stds ** 2 + n * (means - grand) ** 2).sum()
    dof = R * n - 1
    return grand, math.sqrt(ss / dof) if dof > 0 else float("nan")

def pct_reduction(before, after):
    return 100.0 * (before - after) / before if before else float("nan")

# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="?", help=f"path to {INPUT_NAME}")
    parser.add_argument("--runs", type=int, default=None, help="number of runs per round")
    parser.add_argument("--dataset", default=None, help="dataset name for the output tables")
    args = parser.parse_args()

    if args.csv:
        in_path = Path(args.csv)
        dataset_name = args.dataset or in_path.resolve().parent.name
        dataset_dir = None
    else:
        in_path, dataset_name, dataset_dir = resolve_input_from_config()
        dataset_name = args.dataset or dataset_name

    n_runs = args.runs or N_RUNS or infer_n_runs(dataset_dir) or DEFAULT_N_RUNS
    print(f"[communication_cost_table] input   = {in_path}")
    print(f"[communication_cost_table] dataset = {dataset_name}, runs per round = {n_runs}")

    df = pd.read_csv(in_path)
    required = {"round", "alg", "mode", "total_bytes_mean", "total_bytes_std",
                "total_latency_ms_mean", "total_latency_ms_std"}
    missing = required - set(df.columns)
    if missing:
        print(f"[communication_cost_table] missing columns {sorted(missing)}")
        sys.exit(1)

    # -------- per (mode, alg) statistics, per round --------
    rows = []
    for (mode, alg), d in df.groupby(["mode", "alg"]):
        d = d.sort_values("round")
        mb_mean, mb_std = pooled_mean_std(d["total_bytes_mean"] / BYTES_PER_MB,
                                          d["total_bytes_std"] / BYTES_PER_MB, n_runs)
        lat_mean, lat_std = pooled_mean_std(d["total_latency_ms_mean"] / MS_PER_S,
                                            d["total_latency_ms_std"] / MS_PER_S, n_runs)
        rows.append({
            "dataset": dataset_name, "mode": mode, "alg": alg,
            "n_rounds": d["round"].nunique(), "n_runs": n_runs,
            "MB_per_round_mean": mb_mean, "MB_per_round_std": mb_std,
            "latency_s_per_round_mean": lat_mean, "latency_s_per_round_std": lat_std,
            # totals, to cross-check against the previous tables
            "MB_total": (d["total_bytes_mean"] / BYTES_PER_MB).sum(),
            "latency_s_total": (d["total_latency_ms_mean"] / MS_PER_S).sum(),
        })
    long_df = pd.DataFrame(rows)
    out_dir = in_path.resolve().parent
    long_df.to_csv(out_dir / "communication_per_round_long.csv", index=False)

    stats = long_df.set_index(["mode", "alg"])
    modes = set(long_df["mode"])

    # Reference row: fall back to plain FedDeltaVAR when the personalized
    # variant was not run (e.g. SDWPF).
    ref = FEDDELTAVAR_LABEL
    if ref not in set(long_df["alg"]):
        fallback = [a for a in long_df["alg"].unique() if a.startswith("FedDeltaVAR")]
        if fallback:
            print(f"[communication_cost_table] '{ref}' not found, using '{fallback[0]}'")
            ref = fallback[0]
    algs = [a for a in long_df["alg"].unique() if a == ref or a not in EXCLUDE_ALGS]

    def get(mode, alg, col):
        return stats.loc[(mode, alg), col] if (mode, alg) in stats.index else float("nan")

    # -------- FedDeltaVAR, flat vs hierarchical --------
    if {"flat", "hierarchical"} <= modes:
        fm, fs = get("flat", ref, "MB_per_round_mean"), get("flat", ref, "MB_per_round_std")
        hm, hs = get("hierarchical", ref, "MB_per_round_mean"), get("hierarchical", ref, "MB_per_round_std")
        flm, fls = get("flat", ref, "latency_s_per_round_mean"), get("flat", ref, "latency_s_per_round_std")
        hlm, hls = get("hierarchical", ref, "latency_s_per_round_mean"), get("hierarchical", ref, "latency_s_per_round_std")
        table_a = pd.DataFrame([{
            "dataset": dataset_name, "alg": ref,
            "flat_MB": fm, "flat_MB_std": fs, "hier_MB": hm, "hier_MB_std": hs,
            "MB_reduction_pct": pct_reduction(fm, hm),
            "flat_latency_s": flm, "flat_latency_s_std": fls,
            "hier_latency_s": hlm, "hier_latency_s_std": hls,
            "latency_reduction_pct": pct_reduction(flm, hlm),
        }])
        table_a.to_csv(out_dir / "communication_table_A_topology.csv", index=False)
    else:
        table_a = None
        print("[communication_cost_table] only one topology present: Table A skipped")

    # -------- Methods under the hierarchical topology --------
    if "hierarchical" in modes and ("hierarchical", ref) in stats.index:
        ref_mb = get("hierarchical", ref, "MB_per_round_mean")
        ref_lat = get("hierarchical", ref, "latency_s_per_round_mean")
        rows_b = []
        for alg in algs:
            if ("hierarchical", alg) not in stats.index:
                continue
            m, s = get("hierarchical", alg, "MB_per_round_mean"), get("hierarchical", alg, "MB_per_round_std")
            lm, ls = get("hierarchical", alg, "latency_s_per_round_mean"), get("hierarchical", alg, "latency_s_per_round_std")
            rows_b.append({
                "dataset": dataset_name, "alg": alg,
                "MB": m, "MB_std": s, "MB_ratio_vs_feddeltavar": m / ref_mb,
                "latency_s": lm, "latency_s_std": ls, "latency_ratio_vs_feddeltavar": lm / ref_lat,
            })
        table_b = pd.DataFrame(rows_b).sort_values("MB").reset_index(drop=True)
        table_b.to_csv(out_dir / "communication_table_B_methods.csv", index=False)
    else:
        table_b = None
        print("[communication_cost_table] no hierarchical rows: Table B skipped")

    # -------- Latency reduction per method --------
    if {"flat", "hierarchical"} <= modes:
        rows_c = []
        for alg in algs:
            if ("flat", alg) not in stats.index or ("hierarchical", alg) not in stats.index:
                continue
            fl, hl = get("flat", alg, "latency_s_per_round_mean"), get("hierarchical", alg, "latency_s_per_round_mean")
            fmb, hmb = get("flat", alg, "MB_per_round_mean"), get("hierarchical", alg, "MB_per_round_mean")
            rows_c.append({
                "dataset": dataset_name, "alg": alg,
                "flat_latency_s": fl, "hier_latency_s": hl,
                "latency_saving_s_per_round": fl - hl,
                "latency_reduction_pct": pct_reduction(fl, hl),
                "MB_reduction_pct": pct_reduction(fmb, hmb),
            })
        table_c = pd.DataFrame(rows_c)
        table_c.to_csv(out_dir / "communication_table_C_reduction.csv", index=False)
    else:
        table_c = None

    # -------- console output --------
    with pd.option_context("display.width", 220, "display.max_columns", 30,
                           "display.float_format", "{:.4g}".format):
        cols = ["mode", "alg", "n_rounds", "MB_per_round_mean", "MB_per_round_std",
                "latency_s_per_round_mean", "latency_s_per_round_std",
                "MB_total", "latency_s_total"]
        print("\nPer round (mean ± std over all run×round observations):")
        print(long_df[cols].to_string(index=False))
        for name, t in [("Topology", table_a), ("Methods (hierarchical))", table_b),
                        ("Reduction", table_c)]:
            if t is not None:
                print(f"\n{name}:")
                print(t.to_string(index=False))
    print(f"\n[communication_cost_table] Saved to {out_dir}")
