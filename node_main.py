#!/usr/bin/env python3
"""
Starts one node of the federation: loads its data partition and configuration,
builds the enabled algorithms and joins the elections and training rounds.
Usage: python node_main.py N<i>   (launch_nodes.sh starts every node)
"""

import asyncio
import os
import random
import numpy as np
import sys

from pathlib import Path
from nodes.base_node import BaseNode
from settings.config import CONFIG_PATH, load_yaml_config, generate_run_seeds, is_single_cluster, topology_mode
from settings.node import load_local_data, build_nodes, get_node_index, load_metadata, load_node_tls_paths
from settings.algorithms import build_algorithm_instances
from settings.logging_setup import setup_node_logger, show_banner
from leader_election.cluster_structure import structure_from_cfg
from settings.network import positions_from_cfg

from settings.topology import generate_node_positions

async def input_async(prompt: str) -> str:
    """
    Asynchronously prompt the user for input without blocking the event loop.
    """
    loop = asyncio.get_event_loop()
    
    return await loop.run_in_executor(None, input, prompt)

async def main(
    name: str,
    dataset_name: str,
    use_tls: bool,
    n_nodes: int,
    base_port: int,
    host: str,
    gossip_rounds: int,
    fl_rounds: int,
    peer_response_timeout: float,
    quorum_ratio: float,
    prediction_mode: str,
    min_samples_to_train: int,
    single_cluster: bool,
    simulate_network_latency: bool, 
    bandwidth_bps: float | None,
    base_latency_ms: float,           
    latency_per_unit: float,         
    branching_factors: list,
    node_seed: int,
    global_run_seed: int,
    variable_target: str,
    task_type: str,
    algs_cfg: dict,
    min_batch_size: int,
    max_batch_size: int,
    run_idx: int,
    auto_start: bool,
    use_walkforward_test: bool,
    val_split_fraction: float,
    val_split_min_rows: int,
    test_horizon: int,
    verbose: bool
):
    # Get the numeric index of this node from its name
    idx = get_node_index(name)

    mode = "flat" if single_cluster else "hierarchical"

    # Validate that the node's index falls within the expected range
    if not (1 <= idx <= n_nodes):
        print(f"Error: {name} is out of range for {n_nodes} nodes")
        sys.exit(1)
    
    # Compute this node's listening port based on its index
    port = base_port + idx - 1
    
    # Build the full list of peer nodes (name -> websocket address)
    peers = build_nodes(name, n_nodes, base_port, host, use_tls=use_tls)

    # --- Static cluster structure (the same on every node) ---
    # The clusters come from cluster_tree (general tree with distant nodes) or
    # branching_factors (balanced tree), or one cluster with every node when
    # single_cluster is true. WHO leads each cluster is elected by gossip
    # (at the start and when the membership changes, or every round), so no
    # node has a role yet.
    structure = structure_from_cfg(cfg, n_nodes, single_cluster)
    this_immediate_leader, this_leader_level, this_is_root, this_children = None, 0, False, []

    # Positions (km) of every node, the same on every node: they give the
    # distance, hence the simulated latency, of every link (settings/network.py)
    positions = positions_from_cfg(cfg, n_nodes, global_run_seed)

    # Diagram of the cluster structure and the distance matrix (the tree used in
    # every round is recorded by the root of that round)
    generate_node_positions(
        name                     = name,
        structure                = structure,
        network_seed             = global_run_seed,
        positions                = positions,
        task_type                = task_type,
        dataset_name             = dataset_name,
        mode                     = mode,
        run_idx                  = run_idx
    )

    # Load this node's local dataset and its data directory
    node_data, node_dir = load_local_data(name, task_type, dataset_name, mode, run_idx)

    # Real-world identity of this node's data source (region, station, etc.)
    metadata = load_metadata(node_dir, default=name) if node_dir else name

    capacity  = metadata.get("capacity", None)
    nn_epochs = metadata.get("nn_epochs", None)

    # Set up a logger for this node, using its data directory or a default resources path
    logger = setup_node_logger(name, node_dir, not single_cluster, verbose = verbose)

    # Determine the number of input features from the training data
    raw_n_features = (node_data["train"].shape[1] - 1) if node_data is not None else 0  

    effective_prediction_mode = prediction_mode
    if raw_n_features == 1 and prediction_mode == "multivariable":
        effective_prediction_mode = "univariable"

    autoregressive = effective_prediction_mode in ("univariable", "var")
    n_features = raw_n_features + 1 if autoregressive else raw_n_features

    # Instantiate the enabled algorithms for this task type
    algs = build_algorithm_instances(algs_cfg, task_type, n_features, verbose=verbose)

    # Abort if no algorithms were enabled/configured
    if not algs:
        print(f"[ERROR]: no enabled algorithms found in config.yaml")
        sys.exit(1)

    tls_cert_path, tls_key_path = load_node_tls_paths(node_dir) if node_dir else (None, None)

    # Create the node object with all its configuration and runtime state
    node = BaseNode(
        name                     = name,
        use_tls                  = use_tls,
        tls_cert_path            = tls_cert_path,
        tls_key_path             = tls_key_path,
        metadata                 = metadata,
        host                     = host,
        port                     = port,
        peers                    = peers,
        prediction_mode          = effective_prediction_mode,
        single_cluster           = single_cluster,
        immediate_leader         = this_immediate_leader,
        leader_level             = this_leader_level,
        is_root                  = this_is_root,
        children                 = this_children,
        logger                   = logger,
        capacity                 = capacity,
        node_seed                = node_seed,   
        simulate_network_latency = simulate_network_latency, 
        bandwidth_bps            = bandwidth_bps,
        base_latency_ms          = base_latency_ms,           
        latency_per_unit         = latency_per_unit,         
        nn_epochs                = nn_epochs,
        data                     = node_data,
        node_dir                 = node_dir,
        min_samples_to_train     = min_samples_to_train,
        target                   = variable_target,   
        task_type                = task_type,
        fl_rounds                = fl_rounds,
        peer_response_timeout    = peer_response_timeout,
        quorum_ratio             = quorum_ratio,
        algs                     = algs,
        min_batch_size           = min_batch_size,
        max_batch_size           = max_batch_size,
        use_walkforward_test     = use_walkforward_test,
        val_split_fraction       = val_split_fraction,
        val_split_min_rows       = val_split_min_rows,
        test_horizon             = test_horizon,
        verbose                  = verbose
    )

    node.net_positions = positions
    # elections at start + on membership changes (on_failure) or every round
    node.election_mode_cfg = cfg.get("election", "on_failure")
    # second term of the bid: capacity_samples (default) | capacity
    node.election_bid_cfg = cfg.get("election_bid", "capacity_samples")

    # Fault-tolerance layer (protocol baseline|fault_tolerant, instrumentation, fault injection)
    node.gossip_rounds_cfg = gossip_rounds
    # residual diagnostics (Ljung-Box, BDS, entropy) are slow; experiment batches can switch them off
    node.residual_diagnostics_enabled = bool(cfg.get("residual_diagnostics", True))
    node.ft_init(
        ft_cfg            = cfg.get("fault_tolerance", {}),
        n_total           = n_nodes,
        branching_factors = branching_factors,
        run_seed          = global_run_seed,
    )
    restarted = node.ft_restarted
    # per-round cluster elections (after ft_init: bids carry the state version)
    node.ce_init(structure)

    if name == "N1" and not restarted:
        node.reset_global_results()

    # Start the node's websocket server as a background task
    node.spawn_background_task(node.start_server())

    # Log a summary of this node's configuration
    mode_desc = (f"single cluster ({n_nodes} nodes)" if single_cluster else
                 f"clusters of clusters ({' / '.join(str(len(l)) for l in structure.levels)} cluster(s) per level"
                 f"{f', distant nodes {sorted(structure.distant, key=lambda n: int(n[1:]))}' if structure.distant else ''})")
    logger.info(
        f" - Node {name}] Prediction: {prediction_mode} ({n_features} feats) | Capacity: {capacity:.2f} | "
        f"NN Epochs: {nn_epochs} | Topology: {mode_desc}, elections {node.ce_mode} | "
        f"Clusters of this node: {' -> '.join(structure.chain[name])} | "
        f"Algorithms: {list(algs)} | TLS: {'Enabled' if use_tls else 'Disabled'}"
    )

    logger.info(f" - Node {name} - Level {this_leader_level}] Walkforward Testing: {use_walkforward_test}")

    # Give the server a moment to fully start before accepting commands
    await asyncio.sleep(1)

    if auto_start:
        should_start = True
    else:
        cmd = (await input_async("\nStart Federated Learning process (Y): ")).strip().lower()
        should_start = (cmd == "y")

    # heartbeats + failure detector (fault-tolerant protocol only)
    node.ft_start_background()

    if restarted:
        logger.info(f" - Node {name}] Restarted after a crash: recovering state and waiting for messages...")
    elif should_start:
        # N1 asks every node to elect the tree of round 1; every later round is
        # started by the root of the previous one
        if idx == 1:
            node.spawn_background_task(node.ce_broadcast_start(1, node.ft_epoch, reason="first_round"))
        else:
            logger.info(f" - Node {name}] Waiting for N1 to start the election of round 1...")
    else:
        print("Invalid command")

    # Keep the node running indefinitely so the websocket server and all
    # background tasks (elections, training rounds, message handling) keep
    # going, without blocking on any further stdin input
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        logger.info(f"[{name}] Shutting down.")

if __name__ == "__main__":

    cfg = load_yaml_config(Path(str(CONFIG_PATH)))

    dataset                    = cfg.get("dataset")
    use_tls                    = cfg.get("use_tls", False)
    gossip_rounds              = cfg.get("gossip_rounds")
    min_batch_size             = cfg.get("min_batch_size")
    max_batch_size             = cfg.get("max_batch_size")
    quorum_ratio               = cfg.get("quorum_ratio", 0.5)
    base_port                  = cfg.get("base_port")
    single_cluster             = is_single_cluster(cfg)
    branching_factors          = cfg.get("branching_factors", [])
    host                       = cfg.get("host")
    algs_cfg                   = cfg.get("algorithms", {})
    fl_rounds                  = cfg.get("fl_rounds", 10)
    peer_response_timeout      = cfg.get("peer_response_timeout", 15)
    min_samples_to_train       = cfg.get("min_samples_to_train", 1)
    name                       = sys.argv[1].upper()
    simulate_network_latency   = cfg.get("simulate_network_latency", False)
    bandwidth_bps              = cfg.get("bandwidth_bps", None)
    base_latency_ms            = cfg.get("base_latency_ms", 1.0)
    latency_per_unit           = cfg.get("latency_per_unit", 0.5)
    prediction_mode            = cfg.get("prediction_mode", "multivariable")
    global_seed                = cfg.get("global_seed", 42)
    n_runs                     = cfg.get("n_runs", 1)
    use_walkforward_test       = cfg.get("use_walkforward_test", False)
    val_split_fraction         = cfg.get("val_split_fraction", 0.15)
    val_split_min_rows         = cfg.get("val_split_min_rows", 30)
    test_horizon               = cfg.get("test_horizon", 60)
    auto_start                 = cfg.get("auto_start", True)
    verbose                    = cfg.get("verbose")

    if n_runs > 1:
        auto_start = True  # For multi-run experiments, auto-start is always enabled

    run_idx = int(os.environ.get("RUN_ID", "1"))
    if not (1 <= run_idx <= n_runs):
        print(f"Error: RUN_ID={run_idx} out of range for n_runs={n_runs}")
        sys.exit(1)

    run_seeds = generate_run_seeds(global_seed, n_runs)
    global_run_seed = run_seeds[run_idx - 1]

    # Deterministic per-node seed, so all random draws are reproducible across runs
    node_idx = get_node_index(name)
    node_seed = global_run_seed + node_idx
    random.seed(node_seed)
    np.random.seed(node_seed)

    mode = topology_mode(cfg)

    # The real number of nodes is the one written by partition_dataset.py for this run
    dataset_name_probe = next(iter(dataset))
    dataset_cfg_probe = dataset[dataset_name_probe]
    from settings.config import dataset_results_dir
    n_nodes_file = (
        dataset_results_dir(dataset_cfg_probe["task_type"], dataset_name_probe)
        / mode / f"run_{run_idx}" / "n_nodes.txt"
    )
    if n_nodes_file.exists():
        with open(n_nodes_file) as f:
            n_nodes = int(f.read().strip())
    else:
        n_nodes = cfg.get("n_nodes")

    # Run the federated process once per dataset defined in config file
    for dataset_name, dataset_cfg in dataset.items():
        task_type       = dataset_cfg["task_type"]
        variable_target = dataset_cfg["variable_target"]

        show_banner(
            task_type       = task_type, 
            dataset_name    = dataset_name,
            variable_target = variable_target
        )

        asyncio.run(
            main(
                name                       = name,
                dataset_name               = dataset_name,
                use_tls                    = use_tls,
                n_nodes                    = n_nodes,
                base_port                  = base_port,
                host                       = host,
                gossip_rounds              = gossip_rounds,
                fl_rounds                  = fl_rounds,
                peer_response_timeout      = peer_response_timeout,
                quorum_ratio               = quorum_ratio,
                prediction_mode            = prediction_mode,
                single_cluster             = single_cluster,
                simulate_network_latency   = simulate_network_latency,
                bandwidth_bps              = bandwidth_bps,
                base_latency_ms            = base_latency_ms,
                latency_per_unit           = latency_per_unit,
                branching_factors          = branching_factors,
                node_seed                  = node_seed,  
                global_run_seed            = global_run_seed,
                min_samples_to_train       = min_samples_to_train,
                variable_target            = variable_target,
                task_type                  = task_type,
                algs_cfg                   = algs_cfg,
                min_batch_size             = min_batch_size,
                max_batch_size             = max_batch_size,
                run_idx                    = run_idx,
                auto_start                 = auto_start,
                use_walkforward_test       = use_walkforward_test,
                val_split_fraction         = val_split_fraction,
                val_split_min_rows         = val_split_min_rows,
                test_horizon               = test_horizon,
                verbose                    = verbose
            )
        )