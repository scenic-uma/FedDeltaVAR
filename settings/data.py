from settings.data_type.loaders.datasets import (
    build_client_data,
    read_prsa,
    read_sdwpf,
    read_stock_data,
    read_wind_farm,
)

def get_specific_time_series_dataset(
    dataset_name: str, 
    task_type: str,
    n_nodes: int, 
    train_ratio = 0.70, 
    val_ratio = 0.15,  
    variable_target: str = None,
    seed: int = 42,
    test_horizon: int = None,
    verbose = False
):
    """
    Unified interface to load multiple real-world datasets.
    """

    if dataset_name.startswith('SYNTH-VAR'):
        # Synthetic, file-free VAR dataset (one process per node). The heterogeneity
        # between nodes can be set in the name: SYNTH-VAR-H0.2 -> heterogeneity 0.2
        # (plain SYNTH-VAR -> the default of read_synthetic_var).
        from settings.data_type.loaders.synthetic import read_synthetic_var
        kwargs = {}
        suffix = dataset_name[len('SYNTH-VAR'):]
        if suffix.startswith('-H'):
            kwargs['heterogeneity'] = float(suffix[2:])
        elif suffix:
            raise ValueError(f"[ERROR] Dataset '{dataset_name}': expected SYNTH-VAR or SYNTH-VAR-H<value>.")
        raw = read_synthetic_var(n_nodes=n_nodes or 12, seed=seed, target=variable_target or "y", **kwargs)
        return build_client_data(
            list(raw.items()), train_ratio, val_ratio,
            target=variable_target or "y", task_type=task_type, test_horizon=test_horizon,
        )

    if dataset_name == 'PRSA':
        return read_prsa(
            train_ratio = train_ratio, val_ratio = val_ratio,
            task_type = task_type, n_nodes = n_nodes, 
            target = variable_target,
            test_horizon = test_horizon,
            verbose = verbose
        )
    
    elif dataset_name == 'STOCK-MARKET':
        return read_stock_data(
            train_ratio = train_ratio, val_ratio = val_ratio,
            task_type = task_type, n_nodes = n_nodes, 
            target = variable_target,
            test_horizon = test_horizon,
            verbose = verbose
        )

    elif dataset_name == 'WIND_FARM':
        return read_wind_farm(
            train_ratio = train_ratio, val_ratio = val_ratio, 
            task_type = task_type, n_nodes = n_nodes, 
            test_horizon = test_horizon,
            target = variable_target, verbose = verbose
        )

    elif dataset_name == 'SDWPF':
        return read_sdwpf(
            train_ratio = train_ratio, val_ratio = val_ratio, 
            task_type = task_type, n_nodes = n_nodes, 
            test_horizon = test_horizon,
            target = variable_target, verbose = verbose
        )

    else:
        raise ValueError(f"[ERROR] Dataset '{dataset_name}' is not recognized.")