def compute_latency(distance: float, base_latency_ms: float = 1.0, latency_per_unit: float = 0.5) -> float:
    """
    Converts a precomputed distance into a simulated one-way network
    latency, in seconds.
    """
    latency_ms = base_latency_ms + distance * latency_per_unit
    return latency_ms / 1000.0