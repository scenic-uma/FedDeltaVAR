#!/usr/bin/env python3
"""
Pools every node's FINAL-round residual-diagnostic statistics (per
algorithm) across every run_* found on disk for the dataset/mode
currently active in config.yaml.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_PATH = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_PATH))

from settings.config import load_yaml_config, CONFIG_PATH, OUTPUT_BASE, dataset_results_dir, topology_mode

# Test statistics beyond this magnitude are treated as non-finite (numerical
# blow-up on near-constant residuals) and excluded from the mean and std.
STAT_MAGNITUDE_THRESHOLD = 1e6

FEDDELTAVAR_VERSION = "global"   # "global", "personalized" or "both"

def select_feddeltavar_algs(algs: list, version: str) -> list:
    """Keeps the global FedDeltaVAR, the personalized one, or both."""
    if version == "both":
        return algs
    def is_fdv(a): return a.strip().lower().startswith("feddeltavar")
    def is_pers(a): return is_fdv(a) and "pers" in a.lower()
    if version == "personalized":
        if not any(is_pers(a) for a in algs):
            return algs
        return [a for a in algs if not (is_fdv(a) and not is_pers(a))]
    return [a for a in algs if not is_pers(a)]   # "global"
# ---------------------------------------------------------------------
# Safe CSV reading (tolerates stale/empty files left by a failed run)
# ---------------------------------------------------------------------

def safe_read_csv(path: Path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        print(
            f"[residual_diagnostics_table] {path}: "
            f"empty file, skipping"
        )
        return None
    except Exception as exc:
        print(
            f"[residual_diagnostics_table] Could not read "
            f"{path}: {exc}"
        )
        return None

# ---------------------------------------------------------------------
# Algorithm + metric-column discovery
# ---------------------------------------------------------------------

def discover_algs_and_metrics(mode_dir: Path) -> tuple:
    """
    Scans every residual_diagnostics.csv found under mode_dir and
    returns:
      - the sorted union of every distinct `alg` value present
      - the sorted union of every column other than {round, alg}
        found across all files (the diagnostic metrics themselves,
        whatever they happen to be named).

    Not every file is guaranteed to carry the exact same metric
    columns (e.g. if the set of diagnostics changed between runs, or
    an algorithm doesn't produce every metric), so this is the union,
    not an intersection.
    """
    algs = set()
    metric_cols = set()

    diag_paths = list(
        mode_dir.glob("run_*/nodes/N*/results/residual_diagnostics.csv")
    )

    for diag_path in diag_paths:
        df = safe_read_csv(diag_path)

        if df is None or df.empty:
            continue

        if "alg" in df.columns:
            algs.update(df["alg"].dropna().unique())

        non_metric_cols = {"round", "alg"}
        metric_cols.update(
            c for c in df.columns if c not in non_metric_cols
        )

    if not diag_paths:
        print(
            "[residual_diagnostics_table] "
            f"no residual_diagnostics.csv found under {mode_dir} "
            "at all — check run_*/nodes/N*/results/"
        )

    return sorted(algs), sorted(metric_cols)


# ---------------------------------------------------------------------
# Metric classification: unbounded raw statistics vs. everything else
# ---------------------------------------------------------------------

def classify_metric_cols(metric_cols: list) -> tuple:
    """
    Splits metric_cols into:
      - stat_cols: columns ending in "_stat" (e.g. arch_stat,
        bds_stat, bds_pw_stat, lb_stat) — unbounded raw test
        statistics, subject to the invalid-window exclusion below;
        summarized by their median.
      - reject_cols: columns ending in "_reject" (0/1 flags) —
        summarized as a rejection rate in %; always retained in full.
      - other_cols: everything else (e.g. entropy measures) — bounded
        by construction, always retained in full; mean ± std.
    """
    stat_cols = sorted(c for c in metric_cols if c.endswith("_stat"))
    reject_cols = sorted(c for c in metric_cols if c.endswith("_reject"))
    other_cols = sorted(
        c for c in metric_cols if c not in stat_cols and c not in reject_cols
    )
    return stat_cols, reject_cols, other_cols


# ---------------------------------------------------------------------
# Load final-round local diagnostics
# ---------------------------------------------------------------------

def load_final_round_pooled(
    mode_dir: Path,
    alg_name: str,
    metric_cols: list
) -> pd.DataFrame:
    """
    Reads every run_* folder found on disk under mode_dir.

    For each node and algorithm, the node's own final available round
    (in residual_diagnostics.csv) is selected.

    Returns one observation per (run, node) pair, with whichever
    metric_cols are actually present in that file (missing ones are
    left as NaN for that row).
    """

    rows = []

    run_dirs = sorted(
        mode_dir.glob("run_*"),
        key=lambda p: int(p.name.split("_")[1])
    )

    for run_dir in run_dirs:

        nodes_root = run_dir / "nodes"

        if not nodes_root.exists():
            print(
                f"[residual_diagnostics_table] "
                f"{run_dir.name}: missing nodes/, skipping"
            )
            continue

        for node_dir in sorted(nodes_root.glob("N*")):

            diag_path = (
                node_dir / "results" / "residual_diagnostics.csv"
            )

            if not diag_path.exists():
                continue

            df = safe_read_csv(diag_path)

            if df is None or df.empty:
                continue

            required_columns = {"round", "alg"}
            missing = required_columns - set(df.columns)

            if missing:
                print(
                    f"[residual_diagnostics_table] {diag_path}: "
                    f"missing columns {sorted(missing)}, skipping"
                )
                continue

            # Keep only the requested algorithm.
            df = df[df["alg"] == alg_name]

            if df.empty:
                continue

            # Use the node's final available round.
            final_round = df["round"].max()

            final_rows = df[df["round"] == final_round]

            if final_rows.empty:
                continue

            # Normally there should be one row. Keep the last one
            # in case duplicate entries exist.
            final_row = final_rows.iloc[-1]

            row = {
                "run": run_dir.name,
                "node": node_dir.name,
                "round": final_round,
            }

            for metric in metric_cols:
                row[metric] = (
                    final_row[metric]
                    if metric in final_row.index
                    else np.nan
                )

            rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Identify problematic evaluation windows for the unbounded stats
# ---------------------------------------------------------------------

def find_invalid_stat_cases(
    mode_dir: Path,
    algs: list,
    stat_cols: list,
    stat_threshold: float = STAT_MAGNITUDE_THRESHOLD
) -> set:
    """
    Identifies evaluation windows with a non-finite or absurdly large
    value in ANY "_stat" column, for ANY algorithm — same root cause
    as R²'s near-zero-ss_tot instability (a near-constant target in
    that node's final-round walk-forward test window), now showing up
    in ARCH/BDS/LB-style raw test statistics instead.

    IMPORTANT:
    If a (run, node, round) is problematic for ANY "_stat" column of
    ANY algorithm, the same evaluation window is excluded from the
    "_stat" aggregation of ALL algorithms, ensuring a fair comparison
    between algorithms (same rule get_personalization_metrics.py applies to
    R²).

    "_reject" flags and entropy-style columns are NOT checked here —
    they're bounded by construction and are always retained in full.

    The key identifying the evaluation window is:
        (run, node, round)
    """

    invalid_cases = set()

    if not stat_cols:
        return invalid_cases

    print(
        "\n[residual_diagnostics_table] "
        "Checking for invalid/extreme raw test-statistic "
        "evaluation windows..."
    )

    for alg_name in algs:

        pooled = load_final_round_pooled(
            mode_dir,
            alg_name,
            stat_cols
        )

        if pooled.empty:
            continue

        for metric in stat_cols:

            values = pd.to_numeric(
                pooled[metric],
                errors="coerce"
            )

            invalid_mask = (
                ~np.isfinite(values)
                | (values.abs() > stat_threshold)
            )

            invalid = pooled[invalid_mask]

            for _, row in invalid.iterrows():

                case = (
                    row["run"],
                    row["node"],
                    row["round"]
                )

                invalid_cases.add(case)

                print(
                    f"  [INVALID {metric}] "
                    f"run={row['run']}, "
                    f"node={row['node']}, "
                    f"round={row['round']}, "
                    f"alg={alg_name}, "
                    f"{metric}={row[metric]:.3e}"
                )

    print(
        f"[residual_diagnostics_table] "
        f"Unique invalid evaluation windows: "
        f"{len(invalid_cases)}"
    )

    if invalid_cases:
        print(
            "[residual_diagnostics_table] "
            "These windows will be excluded from every '_stat' "
            "column, for ALL algorithms."
        )

        for run, node, round_num in sorted(invalid_cases):
            print(
                f"  -> run={run}, "
                f"node={node}, "
                f"round={round_num}"
            )

    return invalid_cases

# ---------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------

def summarize(
    df: pd.DataFrame,
    stat_cols: list,
    reject_cols: list,
    other_cols: list,
    invalid_cases: set
) -> dict:
    """
    Summarizes the pooled node/run observations of every diagnostic
    metric column.

    "_stat" columns: median. Observations whose (run, node, round)
    belongs to invalid_cases are excluded, on top of excluding
    non-finite values within what's left.

    "_reject" columns: rejection rate in % (mean of the 0/1 flags
    × 100). Always retained in full; only non-finite values excluded.

    Everything else (entropy measures): mean ± std. Always retained in
    full; only non-finite values are excluded.
    """

    stats = {"n_obs": len(df)}

    if df.empty:
        for metric in stat_cols:
            stats[f"{metric}_median"] = None
            stats[f"{metric}_valid_n"] = 0
        for metric in reject_cols:
            stats[f"{metric}_rate_pct"] = None
            stats[f"{metric}_valid_n"] = 0
        for metric in other_cols:
            stats[f"{metric}_mean"] = None
            stats[f"{metric}_std"] = None
            stats[f"{metric}_valid_n"] = 0
        return stats

    # Evaluation windows to drop for "_stat" columns only.
    case_index = list(
        zip(df["run"], df["node"], df["round"])
    )

    invalid_mask = pd.Series(
        [case in invalid_cases for case in case_index],
        index=df.index
    )

    for metric in stat_cols:

        if metric not in df.columns:
            stats[f"{metric}_median"] = None
            stats[f"{metric}_valid_n"] = 0
            continue

        values = pd.to_numeric(df[metric], errors="coerce")

        valid_mask = np.isfinite(values) & ~invalid_mask

        valid = values[valid_mask]

        stats[f"{metric}_median"] = (
            round(valid.median(), 3) if not valid.empty else None
        )
        stats[f"{metric}_valid_n"] = len(valid)

    for metric in reject_cols:

        if metric not in df.columns:
            stats[f"{metric}_rate_pct"] = None
            stats[f"{metric}_valid_n"] = 0
            continue

        values = pd.to_numeric(df[metric], errors="coerce")
        valid = values[np.isfinite(values) & ~invalid_mask]

        stats[f"{metric}_rate_pct"] = (
            round(100 * valid.mean(), 1) if not valid.empty else None
        )
        stats[f"{metric}_valid_n"] = len(valid)

    for metric in other_cols:

        if metric not in df.columns:
            stats[f"{metric}_mean"] = None
            stats[f"{metric}_std"] = None
            stats[f"{metric}_valid_n"] = 0
            continue

        values = pd.to_numeric(df[metric], errors="coerce")
        valid = values[np.isfinite(values) & ~invalid_mask]

        stats[f"{metric}_mean"] = (
            round(valid.mean(), 3) if not valid.empty else None
        )
        stats[f"{metric}_std"] = (
            round(valid.std(), 3) if len(valid) > 1 else None
        )
        stats[f"{metric}_valid_n"] = len(valid)

    stats["stat_excluded_n"] = int(invalid_mask.sum())

    return stats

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

    mode_dir = (
        dataset_results_dir(task_type, dataset_name)
        / mode
    )

    print(f"[residual_diagnostics_table] OUTPUT_BASE  = {OUTPUT_BASE}")
    print(f"[residual_diagnostics_table] dataset_name = {dataset_name!r}")
    print(f"[residual_diagnostics_table] task_type    = {task_type!r}")
    print(f"[residual_diagnostics_table] mode         = {mode!r}")
    print(f"[residual_diagnostics_table] resolved mode_dir = {mode_dir}")

    if not mode_dir.exists():

        print(
            "[residual_diagnostics_table] NOT FOUND — "
            "compare the line above against your real path"
        )

        if OUTPUT_BASE.exists():
            print(
                "[residual_diagnostics_table] contents of "
                f"{OUTPUT_BASE}: "
                f"{[p.name for p in OUTPUT_BASE.iterdir()]}"
            )

        sys.exit(0)

    # -------------------------------------------------------------
    # Output directory
    # -------------------------------------------------------------

    out_dir = mode_dir / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------
    # Discover algorithms + diagnostic metric columns
    # -------------------------------------------------------------

    algs, metric_cols = discover_algs_and_metrics(mode_dir)

    algs = select_feddeltavar_algs(algs, FEDDELTAVAR_VERSION)

    if not algs or not metric_cols:

        print(
            "[residual_diagnostics_table] "
            "no usable residual_diagnostics.csv data found — "
            "this is expected for algorithms that don't expose "
            "compute_residual_diagnostics() (only time-series-"
            "capable algorithms with a `lookback` attribute write "
            "this file; check that FedDeltaVAR's algorithm class "
            "actually defines compute_residual_diagnostics, not just "
            "a residual_diagnostics flag)"
        )
        sys.exit(0)

    stat_cols, reject_cols, other_cols = classify_metric_cols(metric_cols)

    print(f"[residual_diagnostics_table] algorithms found on disk: {algs}")
    print(f"[residual_diagnostics_table] metric columns found on disk: {metric_cols}")
    print(f"[residual_diagnostics_table] '_stat' columns (median, exclusion-checked): {stat_cols}")
    print(f"[residual_diagnostics_table] '_reject' columns (rejection rate %): {reject_cols}")
    print(f"[residual_diagnostics_table] other columns (mean ± std): {other_cols}")

    # -------------------------------------------------------------
    # Find common invalid evaluation windows for the raw statistics
    # -------------------------------------------------------------

    invalid_cases = find_invalid_stat_cases(
        mode_dir,
        algs,
        stat_cols
    )

    # -------------------------------------------------------------
    # Calculate statistics for every algorithm
    # -------------------------------------------------------------

    rows = []

    for alg_name in algs:

        pooled = load_final_round_pooled(mode_dir, alg_name, metric_cols)

        stats = summarize(pooled, stat_cols, reject_cols, other_cols, invalid_cases)

        print(
            f"\n[residual_diagnostics_table] "
            f"{dataset_name} ({mode}) / {alg_name}"
        )

        print(f"  pooled observations: {stats['n_obs']}")
        print(f"  excluded (invalid stat windows): {stats.get('stat_excluded_n', 0)}")

        for metric in stat_cols:
            print(
                f"  {metric}: median {stats[f'{metric}_median']} "
                f"(n={stats[f'{metric}_valid_n']})"
            )
        for metric in reject_cols:
            print(
                f"  {metric}: {stats[f'{metric}_rate_pct']}% of nodes reject "
                f"(n={stats[f'{metric}_valid_n']})"
            )
        for metric in other_cols:
            print(
                f"  {metric}: "
                f"{stats[f'{metric}_mean']} ± "
                f"{stats[f'{metric}_std']} "
                f"(n={stats[f'{metric}_valid_n']})"
            )

        rows.append({
            "dataset": dataset_name,
            "alg": alg_name,
            **stats
        })

    # -------------------------------------------------------------
    # Save table
    # -------------------------------------------------------------

    out_df = pd.DataFrame(rows)

    out_csv = out_dir / "residual_diagnostics_table.csv"

    out_df.to_csv(out_csv, index=False)

    print(f"\n[residual_diagnostics_table] Saved to {out_csv}")

    print("\n" + out_df.to_string(index=False))
