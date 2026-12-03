import os
from pathlib import Path

import yaml
import numpy as np

ROOT_PATH       = Path(__file__).parents[1]
CONFIG_PATH     = ROOT_PATH / "config.yaml"
# FEDDELTA_DATA_PATH lets you keep the datasets outside the repository
DATASET_PATH    = Path(os.environ.get("FEDDELTA_DATA_PATH", ROOT_PATH / "data"))
# FEDDELTA_OUTPUT_BASE lets the experiment orchestrator give every run its own folder
OUTPUT_BASE     = Path(os.environ.get("FEDDELTA_OUTPUT_BASE", ROOT_PATH / "resources"))

def dataset_results_dir(task_type: str, dataset_name: str) -> Path:
    """
    Folder of a dataset's results (inside it: <flat|hierarchical>/run_<k>/).

      default runs:          resources/<task_type>/default/<dataset>
      fault-tolerance runs: resources/<task_type>/fault_tolerance/<experiment>/seed_<k>/<dataset>
                            (the experiment runner sets FEDDELTA_DATASET_PARENT)
    """
    parent = os.environ.get("FEDDELTA_DATASET_PARENT")
    if parent:
        return Path(parent) / dataset_name
    return OUTPUT_BASE / task_type / "default" / dataset_name

def load_yaml_config(path: Path) -> dict:
    if not path.exists():
        return {}

    if yaml is None:
        print(f"Warning: {path} was found but the 'pyyaml' package is not installed.")
        print("Install it with: pip install pyyaml")
        return {}

    with open(path) as f:
        data = yaml.safe_load(f) or {}

    # Experiment orchestration (fault_experiments/run_fault_experiments.py) overrides
    # config.yaml without touching it: FEDDELTA_CONFIG_OVERRIDES points to a YAML
    # file that is deep-merged on top. 'dataset' is replaced as a whole, since
    # exactly one dataset must be active.
    if Path(path).resolve() == CONFIG_PATH.resolve():
        override_path = os.environ.get("FEDDELTA_CONFIG_OVERRIDES")
        if override_path and Path(override_path).exists():
            with open(override_path) as f:
                overrides = yaml.safe_load(f) or {}
            data = _deep_merge(data, overrides, replace_keys={"dataset"})

    return data


def _deep_merge(base: dict, extra: dict, replace_keys: set = frozenset()) -> dict:
    """
    Recursively merges `extra` into a copy of `base`.
    """
    out = dict(base)
    for k, v in extra.items():
        if k in replace_keys or not isinstance(v, dict) or not isinstance(out.get(k), dict):
            out[k] = v
        else:
            out[k] = _deep_merge(out[k], v)
    return out

def generate_run_seeds(global_seed: int, n_runs: int) -> list[int]:
    """
    Deterministically derives n_runs distinct seeds from a single
    global_seed. Both flat and hierarchical runs use this same list.
    """
    rng = np.random.default_rng(global_seed)
    return [int(s) for s in rng.integers(0, 2**31 - 1, size=n_runs)]

def is_single_cluster(cfg: dict) -> bool:
    """
    True when every node belongs to one cluster, False when the nodes are
    grouped into clusters of clusters (cluster_tree or branching_factors).
    Both run the same protocol; a single cluster is the tree of depth 1.
    The key `hierarchical` is also accepted (single_cluster = not hierarchical).
    """
    if "single_cluster" in cfg:
        return bool(cfg["single_cluster"])
    if "hierarchical" in cfg:
        return not bool(cfg["hierarchical"])
    return False


def topology_mode(cfg: dict) -> str:
    """
    Name of the results folder of this topology: "flat" (single cluster)
    or "hierarchical" (clusters of clusters).
    """
    return "flat" if is_single_cluster(cfg) else "hierarchical"
