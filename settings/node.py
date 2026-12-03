
import pandas as pd
import sys
import random
import json

from pathlib import Path
from typing import List, Dict
from settings.config import dataset_results_dir

def load_metadata(node_dir: Path, default: str = "unknown") -> str:
    """
    Returns the node's metadata.
    """
    meta_path = node_dir / "data" / "metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            return json.load(f)
    return default

def load_local_data(
        name: str, 
        task_type: str, 
        dataset_name: str, 
        mode: str, 
        run_idx: int
) -> tuple[dict | None, Path]:
    """
    Loads this node's partition (train and, if present, test).
    """

    node_dir = dataset_results_dir(task_type, dataset_name) / mode / f"run_{run_idx}" / "nodes" / name
    data_dir = node_dir / "data"

    splits = {}

    for split_name in ("train",):
        split_path = data_dir / f"{split_name}.parquet"
        if not split_path.exists():
            return None, node_dir
        splits[split_name] = pd.read_parquet(split_path)

    test_path = data_dir / "test.parquet"
    splits["test"] = pd.read_parquet(test_path) if test_path.exists() else None

    val_path = data_dir / "val.parquet"
    splits["val"] = pd.read_parquet(val_path) if val_path.exists() else None

    return splits, node_dir

def generate_node_capacities(
    node_ids: List[str],
    heterogeneity: str = "moderate",   # "none", "low", "moderate", "high", "extreme"
    min_capacity: float = 0.5,
    max_capacity: float = 5.0,
    random_seed: int = 42
) -> Dict[str, float]:
    """
    Draws the hardware capacity of every node, with the given heterogeneity
    (used by the leader elections and to set the local epochs).
    """
    random.seed(random_seed)
    n_nodes = len(node_ids)
    
    if n_nodes == 0:
        return {}

    # Generate capacities based on desired heterogeneity level
    if heterogeneity == "None":
        # No heterogeneity: every node gets the exact same capacity
        base = (min_capacity + max_capacity) / 2
        capacities = [base for _ in range(n_nodes)]
    elif heterogeneity == "low":
        # Nodes have very similar sizes
        lo, hi = sorted((min_capacity * 3, max_capacity / 2))
        base = random.uniform(lo, hi)
        capacities = [base * random.uniform(0.85, 1.15) for _ in range(n_nodes)]
        
    elif heterogeneity == "moderate":
        # Recommended: most nodes medium-sized, some small and some large
        capacities = []
        for _ in range(n_nodes):
            r = random.random()
            if r < 0.15:
                cap = random.uniform(min_capacity, min_capacity * 3)           # small nodes
            elif r < 0.85:
                cap = random.uniform(min_capacity * 2, max_capacity / 2)      # medium nodes
            else:
                cap = random.uniform(max_capacity / 2, max_capacity)          # large nodes
            capacities.append(cap)
            
    elif heterogeneity == "high":
        # Completely random within the full range
        capacities = [random.uniform(min_capacity, max_capacity) for _ in range(n_nodes)]
        
    elif heterogeneity == "extreme":
        # Very few large nodes, majority are small
        capacities = []
        big_node_count = max(1, n_nodes // 5)
        for i in range(n_nodes):
            if i < big_node_count:
                cap = random.uniform(max_capacity * 2 / 3, max_capacity)
            else:
                cap = random.uniform(min_capacity, min_capacity * 4)
            capacities.append(cap)
    else:
        raise ValueError(f"Invalid heterogeneity '{heterogeneity}'. "
                        f"Valid options: low, moderate, high, extreme")

    # Shuffle to avoid order bias
    random.shuffle(capacities)
    
    # Create final dictionary
    node_capacities = {node_id: cap for node_id, cap in zip(node_ids, capacities)}

    # Logging summary
    caps = list(node_capacities.values())
    print(f"[Capacities] Generated for {n_nodes} nodes | "
          f"min={min(caps):.2f} | max={max(caps):.2f} | mean={sum(caps)/len(caps):.2f} | "
          f"heterogeneity={heterogeneity}")

    return node_capacities

def build_nodes(name: str, n_nodes: int, base_port: int, host: str, use_tls: bool = False) -> dict:
    """
    Build a dictionary of peer nodes for a distributed network setup.
    """
    scheme = "wss" if use_tls else "ws"
    peers = {}
    
    for i in range(1, n_nodes + 1):
        peer_name = f"N{i}"
        if peer_name == name:
            continue
        peer_port = base_port + i - 1
        peers[peer_name] = f"{scheme}://{host}:{peer_port}"
    
    return peers

def get_node_index(name: str) -> int:
    """
    Extract the numeric index from a node's name.
    """
    digits = "".join(ch for ch in name if ch.isdigit())
    if not digits:
        print(f"Error: invalid node name '{name}', expected something like N1, N2, ...")
        sys.exit(1)
    
    return int(digits)

def load_node_tls_paths(node_dir: Path) -> tuple[Path, Path] | tuple[None, None]:
    """
    Returns (cert_path, key_path) for this node's own TLS identity, or
    (None, None) if it wasn't generated.
    """
    cert_path = node_dir / "tls" / "cert.pem"
    key_path = node_dir / "tls" / "key.pem"
    if cert_path.exists() and key_path.exists():
        return cert_path, key_path
    return None, None
