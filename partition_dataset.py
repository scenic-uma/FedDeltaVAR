#!/usr/bin/env python3
import os
from pathlib import Path
from settings.certificate import generate_node_tls_cert
from settings.data import get_specific_time_series_dataset
from settings.config import load_yaml_config, CONFIG_PATH, dataset_results_dir, generate_run_seeds, topology_mode
from settings.network import positions_from_cfg, distance_km
from leader_election.cluster_structure import structure_from_cfg
from settings.node import generate_node_capacities
from settings import partition_cache

import pandas as pd
import json
import sys
import shutil

def main():

    # Load config.yaml
    cfg = load_yaml_config(Path(str(CONFIG_PATH)))

    dataset                      = cfg.get("dataset")
    n_nodes_cfg                  = cfg.get("n_nodes")
    verbose                      = cfg.get("verbose") 
    prediction_mode              = cfg.get("prediction_mode", "multivariable") 
    hierarchical                 = topology_mode(cfg) == "hierarchical"
    use_tls                      = cfg.get("use_tls", False)
    host                         = cfg.get("host", "127.0.0.1")
    simulate_network_latency     = cfg.get("simulate_network_latency", False)
    nodes_capacity_heterogeneity = cfg.get("nodes_capacity_heterogeneity", "None")
    use_walkforward_test         = cfg.get("use_walkforward_test", False)
    nodes_capacity_range         = cfg.get("nodes_capacity_range", [0.5, 15.0])
    nn_epochs_range              = cfg.get("nn_epochs_range", [50, 150])
    global_seed                  = cfg.get("global_seed", 42)
    n_runs                       = cfg.get("n_runs", 1)

    # Run this invocation belongs to (RUN_ID, set by run_default_experiments.sh)
    run_idx = int(os.environ.get("RUN_ID", "1"))
    if not (1 <= run_idx <= n_runs):
        print(f"Error: RUN_ID={run_idx} out of range for n_runs={n_runs}")
        sys.exit(1)

    run_seeds = generate_run_seeds(global_seed, n_runs)
    global_run_seed = run_seeds[run_idx - 1]
    print(f"[SYSTEM] Run {run_idx}/{n_runs} using seed={global_run_seed}")

    # Iterate over each dataset defined in the config
    for dataset_name, dataset_cfg in dataset.items():
        task_type        = dataset_cfg["task_type"]
        variable_target  = dataset_cfg["variable_target"]

        if n_nodes_cfg is not None:

            # Validate that the configured node count is valid
            if n_nodes_cfg < 1:
                print("Error: nodes must be >= 1")
                sys.exit(1)

        # Partition the dataset according to its task type
        print(f"[SYSTEM] Loading dataset '{dataset_name}' (the first time it is cleaned: outliers, "
              f"stationarity tests; this can take several minutes)...", flush=True)
        # The cleaned dataset only depends on these inputs (not on the run seed for time
        # series), so it is computed once and reused from .partition_cache/ afterwards

        # Synthetic series are regenerated from the run seed, so that every run is an
        # independent realization; real datasets keep a fixed assignment of series to nodes.
        synthetic = dataset_name.startswith("SYNTH-VAR")
        data_seed = global_run_seed if synthetic else 42
        cache_key = {"dataset_name": dataset_name, "task_type": task_type,
                        "target": variable_target, "n_nodes": n_nodes_cfg, "test_horizon": cfg.get("test_horizon")}
        if synthetic:
            cache_key["seed"] = data_seed      # one cached dataset per run seed
        data, n_nodes = partition_cache.cached(
            cache_key,
            lambda: get_specific_time_series_dataset(
                dataset_name    = dataset_name,
                task_type       = task_type,
                n_nodes         = n_nodes_cfg,
                variable_target = variable_target,
                seed            = data_seed,
                test_horizon    = cfg.get("test_horizon"),
                verbose         = verbose
            ),
        )

        # Build the list of node names
        node_names = [f"N{i}" for i in range(1, n_nodes + 1)]
        print(f"[SYSTEM] Nodes: {', '.join(node_names)}")

        # Precompute per-node network distances
        # (same positions as node_main.py: settings/network.py, from cluster_tree or
        # branching_factors; also validates cluster_tree against the number of nodes)
        network_metadata = {}
        layout = structure_from_cfg(cfg, n_nodes, single_cluster=False)
        if simulate_network_latency:
            positions = positions_from_cfg(cfg, n_nodes, global_run_seed)
            for nm in node_names:
                network_metadata[nm] = {
                    "position_km": list(positions[nm]),
                    "distances": {o: distance_km(positions, nm, o) for o in node_names if o != nm},
                    "cluster_members": [o for o in layout.cluster(layout.first_cluster(nm)).nodes if o != nm],
                }

        node_capacities = {}
        node_capacities = generate_node_capacities(
            node_ids      = node_names,
            heterogeneity = nodes_capacity_heterogeneity,
            min_capacity  = nodes_capacity_range[0],
            max_capacity  = nodes_capacity_range[1],
            random_seed   = global_run_seed
        )

        # Derive each node's epoch count from its capacity
        node_nn_epochs = {}
        if node_capacities:
            caps = list(node_capacities.values())
            cap_min, cap_max = min(caps), max(caps)

            nn_low, nn_high = nn_epochs_range

            for node_id, capacity in node_capacities.items():
                frac = (capacity - cap_min) / (cap_max - cap_min) if cap_max > cap_min else 1.0
                node_nn_epochs[node_id] = int(nn_low + frac * (nn_high - nn_low))

        mode = "hierarchical" if hierarchical else "flat"
        out_dir = dataset_results_dir(task_type, dataset_name) / mode / f"run_{run_idx}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save the seed used for this run
        with open(out_dir / "global_run_seed.txt", "w") as f:
            f.write(str(global_run_seed))
        
        # Save each node's data partition and metadata
        for i, (node_name, node_data) in enumerate(data.items(), start=1):
            node_id = f"N{i}"
            node_dir = out_dir / "nodes" / node_id

            if node_dir.exists():
                shutil.rmtree(node_dir)

            data_dir = node_dir / "data"
            data_dir.mkdir(parents=True, exist_ok=True)

            # Node metadata: name of the data source, network distances (if simulated),
            # capacity, local epochs and seed
            metadata = {"name": str(node_name)}
            if node_id in network_metadata:
                metadata.update(network_metadata[node_id])

            if node_id in node_capacities:
                metadata["capacity"] = node_capacities[node_id]

            if node_id in node_nn_epochs:
                metadata["nn_epochs"] = node_nn_epochs[node_id]

            metadata["node_seed"] = global_run_seed + i

            with open(data_dir / "metadata.json", "w") as f:
                json.dump(metadata, f)

            if use_tls:
                generate_node_tls_cert(node_dir, host=host)

            # Write each split (train, val, test) as a parquet file
            for split_name in ("train", "val", "test"):
                split = node_data[split_name]

                if split is None:
                    continue

                if split_name == "test" and use_walkforward_test:
                    continue

                # Ensure the split is a DataFrame before saving
                if isinstance(split, pd.DataFrame):
                    split_df = split
                else:
                    split_df = pd.DataFrame(split)

                if prediction_mode == "univariable":
                    if variable_target in split_df.columns:
                        split_df = split_df[[variable_target]]

                # Skip saving if the split has no data
                if split_df.empty:
                    print(f"{node_id}: {split_name} -> empty, skipping")
                    continue

                out_path = data_dir / f"{split_name}.parquet"
                split_df.to_parquet(out_path, index=True)

                print(f"[SYSTEM] {node_id}: {split_name} -> {len(split_df)} samples")

        with open(out_dir / "n_nodes.txt", "w") as f:
            f.write(str(n_nodes))

        print(f"[SYSTEM] Dataset partitioning completed (run {run_idx}). {n_nodes} node(s) generated.")

if __name__ == "__main__":
    main()