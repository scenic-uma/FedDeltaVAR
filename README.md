# FedDeltaVAR: federated VAR models over a hierarchical infrastructure

This repository contains the implementation of **FedDeltaVAR**, a federated vector autoregressive (VAR) model fitted in closed form from sufficient statistics, together with the federated infrastructure used to evaluate it: nodes that communicate over WebSockets, leaders elected by proximity and capacity, a hierarchical aggregation tree, a simulated network and a fault-tolerant protocol. Experiments are defined in `config.yaml` and every node runs as an independent process.

Additional results and figures are available on the companion website: <https://scenic.uma.es/feddeltavar>.

## Algorithms

- **FedDeltaVAR**: each node sends the sufficient statistics of its data (A_i = X_iᵀX_i, B_i = X_iᵀy_i); the root adds them up and solves the ridge system, which gives the same model as training on the pooled data. Optional per-node personalization (fixed μ, or μ chosen on local validation data).
- **Federated baselines**: `FedGRU`, `FedLSTM` and `FedLinear` (the same linear model as FedDeltaVAR, trained by local gradient descent), each combinable with `FedAvg`, `FedProx` or `FedNova` aggregation.
- **Centralized baselines**: `Cent` (ridge regression) and `CentLSTM`, trained on the data of all the nodes together.

## Core Ideas

* **Decentralized data**: each node holds its own data; raw data never leaves the node, only sufficient statistics (FedDeltaVAR) or model weights (gradient-based models) are exchanged.
* **One coordination protocol, two topologies**: the nodes are grouped in fixed clusters of nearby nodes (`cluster_tree`, a general tree that may include distant nodes, or `branching_factors`) or in a single cluster (`single_cluster: true`). Each cluster elects its leader by gossip, bottom-up, with bid [state version, capacity of the round], so the most capable nodes of each round take the upper levels; the winner of the top cluster is the root (`leader_election/cluster_election.py`).
* **Exact aggregation**: the closed-form update of FedDeltaVAR is the same whether it is computed centrally or aggregated over any partition of the nodes, flat or hierarchical.
* **Extensible**: new algorithms, aggregation methods or datasets are added through the registry in `settings/algorithms.py` and the loaders in `settings/data.py`, without touching the node and communication layer.

## Network Communication

Every node is an independent asyncio process exposing a **WebSocket server** (`ws://` or, with `use_tls: True`, `wss://` with a self-signed certificate generated for each node when the dataset is partitioned). Nodes connect to each other directly over these links: there is no central server or message broker.

**Message-driven architecture.** All coordination (elections, round requests, contributions, model broadcasts, evaluation reports) happens through typed JSON messages (`{"type": "...", ...}`), dispatched on the receiving node to the matching handler. Messages to several nodes in the same step are sent concurrently, so no node waits for the simulated delay of another.

**Coordination: clusters by proximity, leaders by capacity.**
- The clusters are fixed and group nodes that are close in the network (`cluster_tree`, or `branching_factors`; one cluster with every node when `single_cluster: true`). A bare node name inside a cluster of clusters in `cluster_tree` is a distant node: it forms no cluster, never runs for leader and only sends its contribution to the leader of that cluster.
- The leader of each cluster is elected bottom-up: each level-1 cluster runs a gossip election (`ce_bid`, bid = [state version, capacity of the round]) and its winner announces itself to the cluster (`ce_leader`); the winner then asks any node of each sibling cluster who won there (`ce_query`/`ce_reply`) and the winners vote again one level up, up to the top cluster, whose winner is the root.
- `election: every_round` (the value in `config.yaml`): the tree is elected before every round. `election: on_failure` (used when `election` is not set): the tree is elected at the start and again only when the membership changes (a node fails or rejoins); then a cluster only votes if its leader is gone or it has a new candidate. A single cluster always votes every round.
- Each leader aggregates its children's contributions and forwards the partial aggregate upward; only the root computes the global model and broadcasts it back down the tree. After every committed round the root records the tree actually used (clusters, leaders, distance and latency of every link) in `topology_rounds/`.

**Simulated network latency.** With `simulate_network_latency: True`, the delay of every message is `propagation + transmission`: propagation is `base_latency_ms + latency_per_unit · distance_km`, from a position in km assigned to each node (`node_positions_km`, or generated deterministically from the clusters; the same positions are used with one and with several clusters, so both topologies are compared over the same physical network), and transmission is the payload size divided by `bandwidth_bps`. Every fault-tolerance wait adds the round-trip latency of the link it waits on (`settings/network.py`). Every simulated delay is recorded per node (round, algorithm, sender, receiver, bytes, latency, hop type), so the communication cost can be computed per round, algorithm or topology afterwards (`analysis/communication/`).

**Fault tolerance.** Two protocols can be selected with `fault_tolerance.protocol` in `config.yaml`:
- `baseline`: no fault-tolerance mechanisms; a quorum (`quorum_ratio`) decides whether enough contributions arrived for a round to proceed.
- `fault_tolerant`: epochs, versioned global state with per-node high-water marks (every batch is incorporated exactly once), heartbeats and a failure detector, a failed leader is declared dead and the tree of the round is elected again, strict-majority quorum and crash-recovery.

Fault-injection scenarios, the experiment runner and the analysis scripts are documented in [`fault_experiments/README_fault_tolerance.md`](fault_experiments/README_fault_tolerance.md).

## Repository Layout

```
config.yaml                       # experiment configuration (dataset, topology, network, algorithms)
partition_dataset.py              # loads and partitions the active dataset across nodes
node_main.py                      # entry point of one node
launch_nodes.sh                   # one run: partitions the dataset, then launches one process per node (tmux)
run_default_experiments.sh        # all n_runs runs of an experiment without injected faults, one after another

settings/                         # configuration, network, topology, dataset loaders, algorithm registry
algorithms/
├── federated/
│   ├── models/                   # FedDeltaVAR, FedLinear, FedGRU, FedLSTM (and their base FedRNN)
│   ├── aggregation/              # FedAvg, FedProx, FedNova
│   └── solvers.py                # solvers of the global system P W = B
└── centralized/                  # Cent, CentLSTM
nodes/                            # BaseNode, FederatedNode, LeaderNode, HierarchicalLeader, MetricsRecorder
leader_election/                  # cluster structure and cluster-by-cluster gossip election
fault_tolerance/                  # fault-tolerant protocol (epochs, HWM, failure detector, fault injector)
data_sampler/                     # per-round batch sampling of each node's time series

analysis/                         # scripts run after the experiments
├── accuracy/                     # mean ± std over runs, per-round metrics, personalization
├── computation/                  # local training time
├── communication/                # communication cost, one cluster vs. several (figures and tables)
├── centralized_reference/        # Cent/CentLSTM on all the data (outside the federated protocol)
├── residual_diagnostics/         # white-noise tests of the residuals (Ljung-Box, ARCH, BDS, entropy)
└── numerical_diagnostics/        # solver accuracy, numerical stability and spectral properties

fault_experiments/                # fault-tolerance experiments (see its README)
├── run_fault_experiments.py
├── ft_check_logs.py  ft_audit.py  verify_runs.py  analyze_faults.py
├── scenarios/
└── suites/

resources/                        # every result
└── <task_type>/
    ├── default/<dataset>/<flat|hierarchical>/run_<k>/          # runs without injected faults
    └── fault_tolerance/<experiment>/seed_<k>/<dataset>/...     # fault-tolerance experiments
```

## Getting Started

### Requirements

- Linux or macOS (the launch scripts are bash scripts).
- Python 3.12 or 3.13 and the packages in `requirements.txt`.
- `tmux`, used by `launch_nodes.sh` and `run_default_experiments.sh` to run every node in its own window:

  ```bash
  sudo apt install tmux      # Debian/Ubuntu
  brew install tmux          # macOS
  ```

  The fault-tolerance experiments (`fault_experiments/run_fault_experiments.py`) launch the nodes directly and do not need `tmux`.
- `openssl`, used to create the TLS certificate of each node when `use_tls: True` (installed by default on most Linux and macOS systems).

### Datasets

The real datasets are public but not included in the repository. Download them from their sources and save them as Parquet files, one file per node, under `data/time_series/` (or under `$FEDDELTA_DATA_PATH/time_series/`):

| `dataset` in `config.yaml` | Source | Folder | One file per | Time column |
|---|---|---|---|---|
| `PRSA` | [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G) (UCI) | `PRSA_Data/` | station | `year`, `month`, `day`, `hour` |
| `STOCK-MARKET` | [Stock Market Data: Nifty 50 Stocks](https://www.kaggle.com/datasets/debashis74017/stock-market-data-nifty-50-stocks-1-min-data) (Kaggle) | `STOCK_Data/` | stock | `date` |
| `WIND_FARM` | [SCADA dataset of the EDP onshore wind farm](https://doi.org/10.17632/zjxjnjp3xs.2) (Mendeley Data) | `TURBINE_Data/` | turbine | `Timestamp` |
| `SDWPF` | [SDWPF wind farm](https://doi.org/10.1038/s41597-024-03427-5) (Baidu KDD Cup 2022) | `SDWPF_Data/` | turbine, named `Turb<id>.parquet` | `Tmstamp` (date and time) |

The files keep the column names of the sources; a CSV file is converted with `pandas.read_csv("file.csv").to_parquet("file.parquet")`, and a source that stores every turbine in one file is split by turbine first. The synthetic datasets (`SYNTH-VAR`, `SYNTH-VAR-H<h>`) are generated on the fly and need no files.

The first run on a dataset cleans it (gaps, outliers, differencing to stationarity), which can take a few minutes; the result is cached in `.partition_cache/` and reused by the following runs.

### Steps

1. **Clone** the repository.

2. **Create** a virtual environment and install the dependencies:

   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

   `launch_nodes.sh` and `run_default_experiments.sh` run the nodes with `python3`, so activate the virtual environment first. To use a different interpreter, set `PYTHON_BIN`, e.g. `PYTHON_BIN=~/venv/bin/python ./run_default_experiments.sh`.

   Place the real datasets under `data/time_series/` as described in [Datasets](#datasets); the synthetic ones need no files.

3. **Configure** the experiment in `config.yaml`: the active `dataset`, the topology (`single_cluster`, and `cluster_tree` or `branching_factors`), `election` / `election_bid`, the network (`simulate_network_latency`, distances and latencies), `n_runs`, `fl_rounds` and the algorithms to use (`use: True`).

4. **Run** the experiment. All the runs (`n_runs` in `config.yaml`):

   ```bash
   ./run_default_experiments.sh
   ```

   or a single run (partitions the dataset and launches one process per node):

   ```bash
   RUN_ID=1 ./launch_nodes.sh
   ```

   Results go to `resources/<task_type>/default/<dataset>/<flat|hierarchical>/run_<k>/`. To compare both topologies, run once with `single_cluster: False` and once with `single_cluster: True`.

5. **Aggregate the runs** (mean ± std over `run_1..run_<n_runs>`), for the dataset and topology active in `config.yaml`:

   ```bash
   python analysis/accuracy/aggregate_runs_same_topology.py          # metrics round by round
   python analysis/accuracy/aggregate_final_summary.py               # metrics of the last round
   python analysis/accuracy/get_personalization_metrics.py --last-k 5  # per-node metrics over the last K windows
   python analysis/computation/computation_time_table.py             # local training time
   ```

   Outputs go to `.../<flat|hierarchical>/aggregated/`.

6. **Compare the communication cost** of the runs with one cluster and with several clusters of the same dataset (both must have completed). The first script must run before the other two:

   ```bash
   python analysis/communication/communication_analysis.py       # figures and per-round values
   python analysis/communication/communication_tables.py         # tables per algorithm and ratios to FedDeltaVAR
   python analysis/communication/communication_cost_table.py     # per-round cost table
   python analysis/communication/communication_by_type.py        # cost by message type
   ```

   Outputs go to `resources/<task_type>/default/<dataset>/communication_comparison/`.

7. **Centralized reference** (Cent/CentLSTM trained on the data of all the nodes together, outside the federated protocol):

   ```bash
   python analysis/centralized_reference/train_centralized_reference.py
   python analysis/centralized_reference/aggregate_centralized_reference.py
   ```

   It needs each node's saved test split, which is not written with `use_walkforward_test: True`. With walk-forward testing, the centralized baselines enabled in `analysis/centralized_reference/alg_cent.yaml` are instead trained and evaluated round by round by the root during the run, on the same data as the federated models.

8. **Residual and numerical diagnostics** (optional):

   ```bash
   python analysis/residual_diagnostics/residual_diagnostics_table.py
   python analysis/residual_diagnostics/residual_diagnostics_breakdown.py
   python analysis/numerical_diagnostics/spectral_table.py       # needs erank_diagnostics: True in FedDeltaVAR
   python analysis/numerical_diagnostics/analyze_solvers.py      # needs solver_diagnostics: True in FedDeltaVAR
   python analysis/numerical_diagnostics/numerical_stability.py  # standalone, no nodes; see the fault_experiments README
   ```

9. **Fault-tolerance experiments**: see [`fault_experiments/README_fault_tolerance.md`](fault_experiments/README_fault_tolerance.md).

## Application Scenario

* Simulating federated learning on time series from distributed sources (air quality stations, wind turbines, sensors) without raw data ever leaving a node.
* Comparing communication cost (bytes, simulated latency) against model quality across algorithms and topologies.
* Studying how leaders are elected among nearby nodes according to their capacity, and how the system recovers when one of them fails.

## License

This project is licensed under the MIT License. See [LICENSE](./LICENSE) for details.
