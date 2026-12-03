from settings.io import lazy_load_class

import numpy as np
import inspect

# Mapping algorithm names to their corresponding implementation classes
ALGORITHM_IMPORT_PATHS = {
    "FedLSTM": "algorithms.federated.models.FedLSTM:FedLSTM",
    "FedGRU": "algorithms.federated.models.FedGRU:FedGRU",
    "FedLinear": "algorithms.federated.models.FedLinear:FedLinear",
    "FedDeltaVAR": "algorithms.federated.models.FedDeltaVAR:FedDeltaVAR"
}

# Mapping aggregation method names to their implementation classes
AGGREGATION_IMPORT_PATHS = {
    "FedAvg": "algorithms.federated.aggregation.FedAvg:FedAvg",
    "FedNova": "algorithms.federated.aggregation.FedNova:FedNova",
    "FedProx": "algorithms.federated.aggregation.FedProx:FedProx",
}

def resolve_aggregation_method(agg_name: str):
    """Instantiates an aggregation class from its string name."""
    load = lazy_load_class(AGGREGATION_IMPORT_PATHS[agg_name])
    cls = load()
    instance = cls()
    return instance

def get_selected_algorithms(algs):
    """
    Return only the algorithms that are enabled.
    """
    return {
        name: params
        for name, params in algs.items()
        if params.get("use", False)  # Keep only enabled algorithms
    }

def build_algorithms_config(alg_params):
    """
    Returns a dictionary mapping algorithm names to:
      {
        "class": lazy_loaded_class,
        "params": filtered_params
      }
    Only enabled algorithms with a known class are included.
    """
    filtered_algos = get_selected_algorithms(alg_params)

    result = {}

    for name, params in filtered_algos.items():

        clean_name = name.split()[0]

        if clean_name not in ALGORITHM_IMPORT_PATHS:
            continue

        # Lazy load
        cls_loader = lazy_load_class(ALGORITHM_IMPORT_PATHS[clean_name])

        # Remove fields not needed downstream
        filtered_params = {
            k: v for k, v in params.items()
            if k != "use"
        }

        result[name] = {
            "class": cls_loader,
            "params": filtered_params
        }

    return result

def get_algorithm_instance(
    alg_config: dict,
    n_features: int,
    task_type: str,
    verbose: bool = False,
) -> dict:
    """
    Instantiates each algorithm in alg_config with the appropriate arguments.
    - dynamic_args provide runtime values (weights, verbosity, etc.)
    - params from config override dynamic_args, except for protected keys.
    - aggregation_method strings are resolved to class instances before construction.
    """
    # Keys that must always come from dynamic_args, never from YAML params
    PROTECTED_KEYS = {"initial_weights", "verbose"}

    instances = {}

    for name, info in alg_config.items():
        cls    = info["class"]()
        params = dict(info["params"])

        # Resolve aggregation_method string → instance
        if isinstance(params.get("aggregation_method"), str):
            params["aggregation_method"] = resolve_aggregation_method(
                params["aggregation_method"]
            )

        # Base runtime arguments
        dynamic_args = {
            "verbose":         verbose,
            "n_features":      n_features,
            "initial_weights": np.zeros(n_features + 1),
            "task_type":       task_type
        }

        # Merge: YAML params take priority, except for protected keys
        merged = {
            **dynamic_args,
            **{k: v for k, v in params.items() if k not in PROTECTED_KEYS},
        }

        # Keep only args accepted by the constructor
        valid_args    = inspect.signature(cls.__init__).parameters.keys()
        filtered_args = {k: v for k, v in merged.items() if k in valid_args}

        instances[name] = cls(**filtered_args)

    return instances

def build_algorithm_instances(algs_cfg: dict, task_type: str, n_features: int,
                                verbose: bool = False) -> dict:
    """
    Instantiates every enabled algorithm, keyed by its name in config.yaml.
    """
    alg_config = build_algorithms_config(algs_cfg)
    return get_algorithm_instance(alg_config, n_features, task_type, verbose=verbose)