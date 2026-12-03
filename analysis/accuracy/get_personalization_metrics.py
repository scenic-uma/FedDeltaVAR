#!/usr/bin/env python3
"""
Node-level RMSE/MAE/R2 (per algorithm) over the LAST K evaluation windows
of every node, across every run_* found on disk for the dataset/mode
currently active in config.yaml.

For R², evaluation windows with extremely small/invalid target variance
are excluded consistently across ALL algorithms. If a given
(run, node, round) is identified as problematic for any algorithm,
that same evaluation window is excluded from the R² aggregation of
all algorithms.

RMSE and MAE are always retained.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, OUTPUT_BASE, dataset_results_dir, topology_mode

# ---------------------------------------------------------------------
# Algorithm discovery
# ---------------------------------------------------------------------

def discover_algs(mode_dir: Path) -> list:
    """
    Scans every metrics.csv found under mode_dir and returns the sorted
    union of every distinct `alg` value present.

    Centralized baselines are not expected here because this script
    operates on node-level local evaluation metrics.
    """
    algs = set()

    for metrics_path in mode_dir.glob(
        "run_*/nodes/N*/results/metrics.csv"
    ):
        try:
            df = pd.read_csv(
                metrics_path,
                usecols=["alg"]
            )
            algs.update(df["alg"].dropna().unique())
        except Exception as exc:
            print(
                f"[personalization_table] Could not read "
                f"{metrics_path}: {exc}"
            )

    return sorted(algs)


# ---------------------------------------------------------------------
# Load the last K evaluation windows of every node
# ---------------------------------------------------------------------

def load_all_metrics(mode_dir: Path, algs: list) -> pd.DataFrame:
    """
    Reads every run_*/nodes/N*/results/metrics.csv under mode_dir and
    returns one row per (run, node, round, alg) with rmse/mae/r2.
    """
    frames = []
    run_dirs = sorted(mode_dir.glob("run_*"), key=lambda p: int(p.name.split("_")[1]))
    for run_dir in run_dirs:
        nodes_root = run_dir / "nodes"
        if not nodes_root.exists():
            print(f"[personalization_table] {run_dir.name}: missing nodes/, skipping")
            continue
        for node_dir in sorted(nodes_root.glob("N*")):
            metrics_path = node_dir / "results" / "metrics.csv"
            if not metrics_path.exists():
                continue
            try:
                df = pd.read_csv(metrics_path)
            except Exception as exc:
                print(f"[personalization_table] Could not read {metrics_path}: {exc}")
                continue
            missing = {"round", "alg", "rmse", "mae", "r2"} - set(df.columns)
            if missing:
                print(f"[personalization_table] {metrics_path}: missing columns {sorted(missing)}, skipping")
                continue
            df = df[df["alg"].isin(algs)][["round", "alg", "rmse", "mae", "r2"]].copy()
            # duplicated (round, alg) entries: keep the last one
            df = df.drop_duplicates(subset=["round", "alg"], keep="last")
            df["run"] = run_dir.name
            df["node"] = node_dir.name
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["run", "node", "round", "alg", "rmse", "mae", "r2"])
    out = pd.concat(frames, ignore_index=True)
    for c in ("rmse", "mae", "r2"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def select_last_k_windows(all_metrics: pd.DataFrame, algs: list, k: int) -> pd.DataFrame:
    """
    For every (run, node), keeps the last k rounds that were evaluated for
    every algorithm, so that all algorithms are compared on exactly the
    same evaluation windows.
    """
    keep = []
    for _, g in all_metrics.groupby(["run", "node"]):
        rounds_per_alg = [set(g.loc[g["alg"] == a, "round"]) for a in algs]
        common = set.intersection(*rounds_per_alg) if rounds_per_alg else set()
        if not common:
            continue
        last_k = sorted(common)[-k:]
        keep.append(g[g["round"].isin(last_k)])
    if not keep:
        return all_metrics.iloc[0:0]
    return pd.concat(keep, ignore_index=True)


# ---------------------------------------------------------------------
# Identify problematic R² evaluation windows
# ---------------------------------------------------------------------

def find_invalid_r2_cases(windows: pd.DataFrame, r2_threshold: float = -100.0) -> set:
    """
    A (run, node, round) window whose R² is non-finite or <= r2_threshold
    for ANY algorithm (almost-zero target variance) is excluded from the
    R² of ALL algorithms, so they are compared on the same windows.
    """
    r2 = windows["r2"].astype(float)
    bad = windows[~np.isfinite(r2) | (r2 <= r2_threshold)]
    invalid_cases = set(zip(bad["run"], bad["node"], bad["round"]))

    print("\n[personalization_table] Checking for invalid/extreme R² evaluation windows...")
    for _, row in bad.iterrows():
        print(f"  [INVALID R²] run={row['run']}, node={row['node']}, round={row['round']}, "
              f"alg={row['alg']}, R²={row['r2']:.3e}")
    print(f"[personalization_table] Unique invalid evaluation windows: {len(invalid_cases)}")
    if invalid_cases:
        print("[personalization_table] These windows will be excluded from R² for ALL algorithms.")
    return invalid_cases


# ---------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------
def summarize(windows: pd.DataFrame, invalid_cases: set) -> dict:
    """
    Two steps:
      1. per (run, node): mean RMSE, mean MAE and mean R² over its last k
         windows (R² only over the valid windows);
      2. across (run, node) observations: median and interquartile range
         (Q1–Q3) of the per-node values, for the three metrics (robust to
         the few nodes with extreme values).
    """
    empty = {"rmse_median": None, "rmse_q1": None, "rmse_q3": None,
             "mae_median": None, "mae_q1": None, "mae_q3": None,
             "r2_median": None, "r2_q1": None, "r2_q3": None,
             "n_obs": 0, "windows_per_node": 0,
             "r2_valid_windows": 0, "r2_excluded_windows": 0}
    if windows.empty:
        return empty

    w = windows.copy()
    w["r2_valid"] = [
        np.isfinite(r) and (run, node, rnd) not in invalid_cases
        for r, run, node, rnd in zip(w["r2"], w["run"], w["node"], w["round"])
    ]
    w["r2_ok"] = w["r2"].where(w["r2_valid"])

    per_node = w.groupby(["run", "node"]).agg(
        rmse=("rmse", "mean"), mae=("mae", "mean"), r2=("r2_ok", "mean"), n_windows=("round", "size"))

    def med_iqr(s: pd.Series, name: str) -> dict:
        s = s.dropna()
        if s.empty:
            return {f"{name}_median": None, f"{name}_q1": None, f"{name}_q3": None}
        return {f"{name}_median": round(s.median(), 3),
                f"{name}_q1": round(s.quantile(0.25), 3),
                f"{name}_q3": round(s.quantile(0.75), 3)}

    return {
        **med_iqr(per_node["rmse"], "rmse"),
        **med_iqr(per_node["mae"], "mae"),
        **med_iqr(per_node["r2"], "r2"),
        "n_obs": len(per_node),
        "windows_per_node": round(per_node["n_windows"].mean(), 1),
        "r2_valid_windows": int(w["r2_valid"].sum()),
        "r2_excluded_windows": int((~w["r2_valid"]).sum()),
    }

# ---------------------------------------------------------------------
# Paired comparison: personalized vs. global model, node by node
# ---------------------------------------------------------------------

def per_node_means(windows: pd.DataFrame, invalid_cases: set) -> pd.DataFrame:
    """Mean RMSE, MAE and R² (valid windows only) of every (run, node) over its last k windows."""
    w = windows.copy()
    w["r2_ok"] = [
        r if np.isfinite(r) and (run, node, rnd) not in invalid_cases else np.nan
        for r, run, node, rnd in zip(w["r2"], w["run"], w["node"], w["round"])
    ]
    return w.groupby(["run", "node"]).agg(rmse=("rmse", "mean"), mae=("mae", "mean"), r2=("r2_ok", "mean"))


def paired_comparison(windows: pd.DataFrame, invalid_cases: set, pers_alg: str, base_alg: str):
    """
    Compares the personalized and the global model on the same nodes and windows.
    For every (run, node), diff = personalized - global (negative is better for RMSE and
    MAE, positive is better for R²). Reports how many nodes improve, the median and mean
    difference, the median relative change, and a Wilcoxon signed-rank test (two-sided)
    on the paired per-node values.
    """
    pers = per_node_means(windows[windows["alg"] == pers_alg], invalid_cases)
    base = per_node_means(windows[windows["alg"] == base_alg], invalid_cases)
    both = pers.join(base, lsuffix="_pers", rsuffix="_global", how="inner")

    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    rows = []
    for metric, better in (("rmse", "lower"), ("mae", "lower"), ("r2", "higher")):
        d = (both[f"{metric}_pers"] - both[f"{metric}_global"]).dropna()
        ref = both.loc[d.index, f"{metric}_global"]
        sign = -1.0 if better == "lower" else 1.0          # > 0 means the personalized model is better
        gain = sign * d
        tol = 1e-12
        p = np.nan
        if wilcoxon is not None and (d.abs() > tol).sum() >= 1:
            try:
                p = float(wilcoxon(d[d.abs() > tol]).pvalue)
            except ValueError:
                p = np.nan
        rows.append({
            "metric": metric.upper() if metric != "r2" else "R²",
            "better_if": better,
            "nodes": len(d),
            "improved": int((gain > tol).sum()),
            "worse": int((gain < -tol).sum()),
            "equal": int((gain.abs() <= tol).sum()),
            "median_diff": float(d.median()),
            "mean_diff": float(d.mean()),
            "median_rel_change_pct": float((100.0 * d / ref.abs()).median()),
            "wilcoxon_p": p,
        })
    return pd.DataFrame(rows), both.reset_index()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

if __name__ == "__main__":

    import argparse
    ap = argparse.ArgumentParser(description="Node-level metrics over the last K evaluation windows.")
    ap.add_argument("--last-k", type=int, default=5,
                    help="number of final evaluation windows averaged per node (1 = final round only)")
    args = ap.parse_args()
    K = max(1, args.last_k)

    cfg = load_yaml_config(CONFIG_PATH)
    dataset = cfg.get("dataset")
    mode = topology_mode(cfg)
    dataset_name = next(iter(dataset))
    dataset_cfg = dataset[dataset_name]
    task_type = dataset_cfg["task_type"]
    mode_dir = (
        dataset_results_dir(task_type, dataset_name)
        / mode
    )

    print(
        f"[personalization_table] "
        f"OUTPUT_BASE  = {OUTPUT_BASE}"
    )

    print(
        f"[personalization_table] "
        f"dataset_name = {dataset_name!r}"
    )

    print(
        f"[personalization_table] "
        f"task_type    = {task_type!r}"
    )

    print(
        f"[personalization_table] "
        f"mode         = {mode!r}"
    )

    print(
        f"[personalization_table] "
        f"resolved mode_dir = {mode_dir}"
    )

    if not mode_dir.exists():

        print(
            "[personalization_table] NOT FOUND — "
            "compare the line above against your real path"
        )

        if OUTPUT_BASE.exists():

            print(
                "[personalization_table] contents of "
                f"{OUTPUT_BASE}: "
                f"{[p.name for p in OUTPUT_BASE.iterdir()]}"
            )

        sys.exit(0)

    # -------------------------------------------------------------
    # Output directory
    # -------------------------------------------------------------

    out_dir = (
        mode_dir / "aggregated"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------------------------------------------
    # Discover algorithms
    # -------------------------------------------------------------

    algs = discover_algs(
        mode_dir
    )

    if not algs:

        print(
            "[personalization_table] "
            f"no metrics.csv found under {mode_dir} "
            "at all — check run_*/nodes/N*/results/"
        )

        sys.exit(0)

    print(
        "[personalization_table] "
        f"algorithms found on disk: {algs}"
    )

    # -------------------------------------------------------------
    # Last K windows common to every algorithm, and invalid R² windows
    # -------------------------------------------------------------

    all_metrics = load_all_metrics(mode_dir, algs)
    windows = select_last_k_windows(all_metrics, algs, K)
    print(f"[personalization_table] using the last {K} evaluation window(s) of every node")
    invalid_cases = find_invalid_r2_cases(windows)

    # -------------------------------------------------------------
    # Calculate statistics for every algorithm
    # -------------------------------------------------------------
    rows = []
    for alg_name in algs:
        stats = summarize(windows[windows["alg"] == alg_name], invalid_cases)
        print(f"\n[personalization_table] {dataset_name} ({mode}) / {alg_name}")
        print(f"  node observations: {stats['n_obs']} "
              f"({stats['windows_per_node']} window(s) per node)")
        print(f"  R² windows: {stats['r2_valid_windows']} valid, {stats['r2_excluded_windows']} excluded")
        print(f"  RMSE median [IQR]: {stats['rmse_median']} [{stats['rmse_q1']}–{stats['rmse_q3']}]")
        print(f"  MAE  median [IQR]: {stats['mae_median']} [{stats['mae_q1']}–{stats['mae_q3']}]")
        print(f"  R²   median [IQR]: {stats['r2_median']} [{stats['r2_q1']}–{stats['r2_q3']}]")
        rows.append({"dataset": dataset_name, "alg": alg_name, "last_k": K, **stats})
    # -------------------------------------------------------------
    # Save table
    # -------------------------------------------------------------

    out_df = pd.DataFrame(
        rows
    )

    out_csv = (
        out_dir
        / f"personalization_table_last{K}.csv"
    )

    out_df.to_csv(
        out_csv,
        index=False
    )

    print(
        f"\n[personalization_table] "
        f"Saved to {out_csv}"
    )

    print(
        "\n"
        + out_df.to_string(
            index=False
        )
    )

    # -------------------------------------------------------------
    # Paired comparison: every personalized algorithm vs. its global version
    # -------------------------------------------------------------

    for pers_alg in [a for a in algs if "personaliz" in a.lower()]:
        base_alg = pers_alg.replace(" (Personalization)", "").strip()
        if base_alg not in algs:
            print(f"\n[personalization_table] {pers_alg}: global version {base_alg!r} not found, "
                  f"no paired comparison")
            continue
        paired, per_node = paired_comparison(windows, invalid_cases, pers_alg, base_alg)
        paired.insert(0, "dataset", dataset_name)
        paired.insert(1, "last_k", K)

        print(f"\n[personalization_table] Paired comparison, node by node: {pers_alg} vs. {base_alg} "
              f"(diff = personalized - global; Wilcoxon signed-rank, two-sided)")
        print(paired.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

        tag = "".join(c if c.isalnum() else "_" for c in base_alg).strip("_")
        paired_csv = out_dir / f"personalization_paired_{tag}_last{K}.csv"
        nodes_csv = out_dir / f"personalization_paired_{tag}_per_node_last{K}.csv"
        paired.to_csv(paired_csv, index=False)
        per_node.to_csv(nodes_csv, index=False)
        print(f"[personalization_table] Saved to {paired_csv}")
        print(f"[personalization_table] Per-node values saved to {nodes_csv}")