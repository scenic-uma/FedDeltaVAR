# Fault tolerance in FedDeltaVAR: user guide

This folder (`fault_experiments/`) contains everything needed to run and
analyse the fault-tolerance experiments: the experiment runner, the fault
scenarios, the suites and the analysis (tables and figures). The protocol
itself lives in `fault_tolerance/` and the leader election in
`leader_election/`.

All commands are run from the root of the project.

## 1. Components

| Component | File | What it does |
|---|---|---|
| Protocol | `fault_tolerance/node_mixin.py` | Fault-tolerance layer of every node (see §2) |
| Cluster election | `leader_election/cluster_election.py`, `leader_election/cluster_structure.py` | Every cluster elects its leader by gossip, bottom-up; the winner of the top cluster is the root. A single cluster (`single_cluster: true`) is the depth-1 case (see §8) |
| Exactly-once | `fault_tolerance/pending.py` | Batch numbering and high-water marks (HWM) |
| Injector | `fault_tolerance/injector.py` | Crashes, freezes, disconnections, partitions and message loss, deterministic per seed |
| Event log | `fault_tolerance/events.py` | Log of every node: everything that happens, with a timestamp |
| Scenarios | `fault_experiments/scenarios/*.yaml` | Parameterised catalogue of faults |
| Suites | `fault_experiments/suites/*.yaml` | `fault_tolerance_experiments.yaml` and `heterogeneity.yaml` |
| Runner | `fault_experiments/run_fault_experiments.py` | Launches every run, restarts crashed nodes (crash-recovery), detects stalls |
| Checks | `fault_experiments/ft_check_logs.py` | Checks every run from its logs (C1–C9) and prints the timeline of a run |
| Verification | `fault_experiments/verify_runs.py` | Checks, run by run, that the injected faults fired and were handled as expected |
| Audit | `fault_experiments/ft_audit.py` | Data accounting (lost, duplicated) and error against Cent |
| Analysis | `fault_experiments/analyze_faults.py` | Tables and figures |
| Synthetic dataset | `settings/data_type/loaders/synthetic.py` | `SYNTH-VAR`: heterogeneous VAR(1) per node, no files needed |

With `fault_tolerance.protocol: baseline` and no scenario, the code runs the
protocol without fault-tolerance mechanisms: `run_default_experiments.sh` and
`launch_nodes.sh` work as usual.

## 2. The fault-tolerant protocol (`protocol: fault_tolerant`)

Same estimator and same message flow as the baseline protocol, plus:

1. **Epochs on every message.** An old leader (for example, one that was
   frozen and comes back) is fenced off: its messages are rejected and it is
   told the current epoch.
2. **Versioned global state + HWM (exactly-once).** Every batch is numbered
   `(node, seq)`. A node keeps the statistics of a batch until it **sees** an
   accepted global state that includes it (`HWM[node] >= seq`); if the
   coordinator dies, it simply sends them again to the next one. A batch that
   is already included is discarded before it can be counted twice.
3. **Failure detector.** Every coordinator sends heartbeats; if a child hears
   nothing for `leader_timeout·(1+jitter·u)` plus the round-trip time of the
   link, it becomes suspicious. Before acting it checks with a ping that the
   coordinator really does not answer **or no longer coordinates** (a
   restarted node answers but does not coordinate).
4. **Pre-vote.** Before changing the epoch, a strict majority of the affected
   nodes must confirm that they also lost contact. This way an isolated node
   cannot disrupt a healthy system.
5. **Failed leader: declaration and new election.** The member with the
   lowest index of the cluster led by the failed node declares the membership
   change (epoch + 1) and broadcasts it to everyone. Any membership change
   aborts the round in progress and the tree of that round is elected again
   with the new epoch; the leaves resend what is pending. If during an
   election the expected winner does not announce itself and does not answer a
   ping, it is declared dead as well.
6. **Cluster election.** The bid is `[state version, capacity of the round]`:
   the node with the most recent state wins, so the state never goes back, and
   with equal versions the most capable one. When elections take place and how
   the capacity is computed is explained in §8. A node declared dead does not
   take part until it is readmitted.
7. **Strict-majority quorum** (`⌊N/2⌋+1` responding nodes): only the majority
   side of a partition can commit states.
8. **Crash-recovery.** The pending state, the model and the roles of the round
   are persisted on disk (`ft/state/`). A node that restarts stays silent as a
   coordinator until the epoch changes (its children detect it); if it was
   declared dead, it asks to rejoin and the root readmits it in the election of
   the next round.

## 3. How to run it

### 3.1. Setup (once)

```bash
pip install -r requirements.txt     # tensorflow is only needed for the Keras models (E3)
pkill -f node_main.py               # make sure no nodes of previous runs are left
```

### 3.2. Fault-tolerance experiments

```bash
python fault_experiments/run_fault_experiments.py --suite fault_experiments/suites/fault_tolerance_experiments.yaml --parallel 2
python fault_experiments/ft_check_logs.py resources/regression/fault_tolerance
python fault_experiments/verify_runs.py resources/regression/fault_tolerance
python fault_experiments/analyze_faults.py --results resources/regression/fault_tolerance
```

- `--only E1_ E2_` runs only those blocks.
- If it is interrupted, run the same command again: finished runs are skipped
  (`--force` repeats them).
- `--parallel K` executes K runs at the same time, each one with its own ports.
  Recommended: K ≈ cores/4 (every run launches N processes).
- `--list` shows the runs that would be executed.

Every experiment uses `config.yaml` plus what the suite sets (`base` and
`overrides`); `config.yaml` itself is never modified. If you have
`cluster_tree` in `config.yaml`, E5 (which changes `n_nodes`) needs
`cluster_tree: null` in its `overrides`, because the tree must name exactly
N1…N<n_nodes>.

Size and recommended order (≈300 runs in total; with 20 nodes each one takes
2 to 6 minutes depending on the machine, more in E3 because of the recurrent
models):

| Block | Runs | Priority |
|---|---|---|
| E1 failover | 12 configurations × 5 seeds = 60 | 1 |
| E2 correctness (baseline vs fault-tolerant) | 22 × 5 = 110 | 1 |
| E4 timeout | 16 × 3 = 48 | 2 |
| E5 scale (up to 70 nodes) | 8 × 3 = 24 | 2 |
| E3 accuracy vs failure rate (with FedLSTM and FedGRU) | 20 × 3 = 60 | 3 (the slowest) |

Start with `--only E1_ E2_`: those two blocks give the main tables.

Blocks of `fault_tolerance_experiments.yaml`:

| Block | Question | Outputs |
|---|---|---|
| E1 | Who takes over and how long does it take, at every critical point? (root, intermediate leader, root of a single cluster; aggregation, commit, partial broadcast, election; cascade; crash-recovery) | `table_failover`, `fig_timeline_*`, `fig_failover_breakdown` |
| E2 | Is data lost or duplicated? Baseline vs fault-tolerant protocol | `table_correctness`, `fig_incorporation`, `fig_error_vs_cent` |
| E3 | Accuracy vs failure rate, FedDeltaVAR vs FedLSTM/FedGRU (FedAvg/FedProx), random and biased failures | `fig_accuracy_vs_rate` |
| E4 | Choice of the timeout: detection speed vs false positives | `fig_timeout_tradeoff` |
| E5 | Cost of a failover by system size (10–70 nodes) | `fig_control_messages` |

`fig_blast_radius` is computed directly from the tree.

The suite `heterogeneity.yaml` (personalization vs. heterogeneity of the nodes,
synthetic data, no faults) is run the same way and analysed with
`analysis/accuracy/get_synthetic_personalization_metrics.py`.

### 3.3. What you will see in the terminal

Every run reports live what it is doing, with the time and a tag
`[experiment seed=k]` (useful with `--parallel`):

```
START  dataset=PRSA  nodes=12  topology=hierarchical  protocol=fault_tolerant  scenario=single_crash
partitioning PRSA (log: .../logs/partition.log)
  [DATASET] Aotizhongxin: 35064 rows x 12 cols cleaned in 14.2s (1/12)
  ...
partition done in 160s: 12 node(s)
launched 12 node processes (...); waiting for the first round
round 1 committed by N1 (state version 1, 12 nodes answered)
...
CRASH N1 (after_aggregation)
N2 suspects N1
N2 declares N1 dead -> new membership (epoch 1)
N2 is the NEW ROOT
round 5 committed by N2 (...)
...
END    status=COMPLETED  rounds=15  time=410s
```

If nothing happens for 30 s, it prints a status line (`still
partitioning...` or `running: last committed round ...`), so silence never
means "stuck". `--quiet` leaves only one line per run.

### 3.4. Where everything goes

```
resources/<task_type>/fault_tolerance/
    <experiment>/seed_<k>/
        run_summary.json      status: completed | stalled | timeout | all_dead
        overrides.yaml        exact configuration used
        scenario.yaml         fault scenario used
        logs/N*.log           output of every node
        <dataset>/<flat|hierarchical>/run_<k>/      (same as a run without faults)
            ft/events/        event log of every node (the basis of the whole analysis)
            ft/batches/       data of every batch (to recompute Cent)
            ft/commits/       W of every committed global state
            global_results/   metrics as usual
            topology_rounds/  tree used in every round
    analysis/
        runs.csv, tables and figures
```

To audit a single run:
`python fault_experiments/ft_audit.py <path to .../run_k>`.

To see the timeline of a run (who crashes, who suspects, who takes over, which
rounds are committed):
`python fault_experiments/ft_check_logs.py <path to .../run_k> --timeline`.

### 3.5. How to read the tables

`table_correctness` (one row per scenario × topology × protocol):

- **Completed (%)**: runs that reached `fl_rounds`. The baseline protocol
  stalls (`stalled`) when the coordinator fails: nobody starts another round.
- **Recovery success (%)**: completed and with no loss or duplication caused by
  the protocol.
- **Lost obs. (protocol)**: observations delivered by nodes that never failed
  and that did not reach the model. It must be 0 for the fault-tolerant protocol.
- **Lost obs. (crash-stop)**: data that died with a node before being sent. No
  protocol can recover it; it is reported separately.
- **Live nodes cut off**: live nodes whose data stopped arriving (in the
  baseline protocol, the subtree of a failed intermediate leader is isolated).
- **Duplicated obs.**: observations counted twice.
- **Incorporation lag**: rounds a batch takes to enter the model (the price of
  fault tolerance: the fault-tolerant protocol delays data, it does not lose it).
- **Max rel. error vs Cent**: `‖W_fed − W_Cent‖/‖W_Cent‖` against the
  centralized ridge on the delivered data (every observation once). ~1e-15 =
  exact.

`table_failover`: detection (crash → first suspicion), takeover (suspicion →
successor declared or new leader elected), resynchronization (→ first
committed state) and false positives (unnecessary failovers with a frozen but
alive leader).

## 4. Writing your own scenarios

A scenario is a YAML file with a list of faults; `${param}` is replaced from
the suite (`scenario_params` or `matrix: {scenario.param: [...]}`). In the
suite it is referenced as `scenario: fault_experiments/scenarios/<file>.yaml`.

```yaml
faults:
  - type: crash            # crash | freeze | isolate | partition | random_crash | random_isolate | message_loss
    role: root             # root | intermediate | leaf | leader  (or node: N4)
    point: after_commit    # round_start | after_local_train | after_aggregation | after_commit
                           # | after_partial_broadcast | during_election (role root)
    round: 5
    restart_after: 5       # null = crash-stop; seconds = crash-recovery
  - type: crash            # cascade: waits until fault 0 has happened
    role: root
    point: round_start
    round: 5
    after: 0
```

The full documentation of every type is at the beginning of
`fault_tolerance/injector.py`.

## 5. `config.yaml` options

```yaml
fault_tolerance:
  protocol: baseline         # baseline | fault_tolerant
  instrument: False          # event log + exactly-once audit (forced on by the experiment runner)
  heartbeat_interval: 1.0    # s
  leader_timeout: 6.0        # s of coordinator silence before suspecting it
  timeout_jitter: 0.5        # per-node random extra fraction of leader_timeout
  probe_timeout: 2.0         # s to wait for ping/pong and pre-vote answers
  unreachable_backoff: 10.0  # s a refused peer is not retried
  connect_attempts: 2        # per send, fault-tolerant protocol only
  persist_state: True        # crash-recovery: pending statistics and state on disk
  max_quorum_retries: 30
  plots: True                # per-round plots (disable for long experiment batches)
residual_diagnostics: True   # switch it off in long batches: it is slow
```

The options of the clusters, the election and the simulated network are in §8.

## 6. Accuracy and numerical stability experiment (SMW)

`analysis/numerical_diagnostics/numerical_stability.py` launches no nodes and
no network: it replays the sequence of updates of the global model with the
real `FedDeltaVAR` class and compares it with other solvers. All of them solve
the same `P W = B`, and the reference is the high-precision solution (mpmath,
50 digits). Outputs go to `resources/numerics/` (`--out` to change it).

```bash
python analysis/numerical_diagnostics/numerical_stability.py                                  # synthetic (~10-20 min)
python analysis/numerical_diagnostics/numerical_stability.py --exp stream --dataset PRSA --n-nodes 12   # real PRSA stream
```

| Experiment | What it measures | Figure |
|---|---|---|
| `stream` | error of W and drift of `P·P⁻¹` over the rounds, several λ, with and without forgetting | `fig_numerics_error_vs_updates` |
| `rankdef` | rounds with fewer rows than q (rank-deficient U) | `fig_numerics_rank_deficient` |
| `cond` | error vs condition number κ(P) (controlled collinearity) | `fig_numerics_error_vs_condition` |
| `timing` | ms per update vs model size q | `fig_numerics_time_vs_q` |
| `comm` | numbers sent per message: full matrix vs upper triangle | `communication.csv` |

Methods: `smw_legacy` (Sherman–Morrison–Woodbury), `smw_fixed` (SMW restricted
to the non-null directions of the update, with an accuracy check), Cholesky,
Cholesky + iterative refinement and explicit inverse.

## 7. Solver diagnostics in every FedDeltaVAR run

In `config.yaml` (FedDeltaVAR blocks):

```yaml
inverse_update: cholesky      # cholesky | cholesky_refined | smw_fixed | smw_legacy | inverse | pinvh
solver_diagnostics: True      # also runs the other solvers and records their accuracy
```

Only the method of `inverse_update` produces the model and counts in the
communication cost; the others are diagnostic "shadows". Every coordinator
records one row per round and method, both in its own results and at run level.

Summary and figures:

```bash
python analysis/numerical_diagnostics/analyze_solvers.py                                          # dataset and topology active in config.yaml
python analysis/numerical_diagnostics/analyze_solvers.py --root resources/regression/default         # every run without faults
python analysis/numerical_diagnostics/analyze_solvers.py --root resources/regression/fault_tolerance # fault-tolerance experiments
```

With `erank_diagnostics: True`, `analysis/numerical_diagnostics/spectral_table.py`
summarises the rank and condition number of the aggregated matrices.

## 8. Clusters by proximity, leaders by capacity

**Clusters.** They are fixed and group nodes that are close in the network.
They are defined with `cluster_tree` (general tree) or, if it is not set, with
`branching_factors` (balanced tree):

```yaml
cluster_tree: [[[N1, N2, N3], [N4, N5, N6]], [[N7, N8, N9], [N12], N10, N11]]
```

* `[N1, N2, N3]`: level-1 cluster (nearby nodes that elect a leader among themselves).
* `[[...], [...]]`: cluster of clusters (the leaders of its sub-clusters vote).
* `[N12]`: one-node cluster (that node is its leader, no messages).
* `N10` on its own inside a cluster of clusters: **distant node**. It forms no
  cluster, never runs for leader and only sends its contribution to the leader
  of that cluster.

Clusters are numbered C1, C2, … level by level and from left to right. In the
logs they appear as `C1(N1, N2, N3)`, `C5(C1, C2)` or
`C6(C3, C4; distant N10, N11)`.

**Start of an election (`ce_start`).** It goes down the cluster tree instead of
from one node to all:

* N1 in the first round, or the root afterwards, sends it to one node of each
  child cluster of the root cluster, preferably the one that led it;
* that node passes it to one node of each of its child clusters, and so on
  down to the bottom;
* inside a level-1 cluster it reaches all its members;
* every node also tells the distant nodes of its cluster.

That is n − 1 messages in total. If a destination does not answer, another
node of the same cluster is tried.

**Election.** It is bottom-up and by gossip, with bid `[state version, b]`: the
node with the most up-to-date state wins and, with equal versions, the one
with the highest `b`. That winner moves up to the next level. `election_bid`
decides `b`:

* `capacity_samples` (default): `b = capacity of the round = base capacity ·
  samples of the round / mean batch size`. The base capacity is drawn once per
  node; the number of samples changes every round, so the capacity and the
  leaders change too. Every node writes its own in the log every round.
* `capacity`: `b = base capacity`. It is fixed, so the same nodes always win.

The gossip of every cluster stops as soon as the bids of all its alive
candidates are known; `gossip_rounds` is only the maximum.

The steps:

1. Every level-1 cluster votes (`ce_bid`).
2. The winner announces itself to its whole cluster, distant nodes included (`ce_leader`).
3. It asks any node of each sibling cluster who leads it (`ce_query`/`ce_reply`).
4. It votes in the cluster above.
5. The winner of the top cluster is the root.

**When elections take place** (`election`):

* `on_failure` (default): at start-up and when the membership changes (a node
  declared dead or readmitted). The tree is kept between rounds. After a
  change, a cluster **only votes again** if its leader is gone or it has a new
  candidate; otherwise its leader announces itself again (event
  `ce_cluster_kept`).
* `every_round`: the whole tree is elected before every round.
* `single_cluster: true` always votes every round, with the same bid.

**Simulated network.** Every node has a position in km: `node_positions_km`,
or generated from the clusters with `intra_cluster_spread`, `cluster_spread`
and `distant_node_km`. The one-way latency of a link is
`base_latency_ms + latency_per_unit · km` (plus `size/bandwidth_bps`). **Every
fault-tolerance wait adds the RTT of the link it waits on**:

* silence of the parent: `τ(1+δu) + 2·lat(parent)`;
* probe: `probe_timeout + 2·lat`;
* pre-vote: `probe_timeout + max RTT to the voters`;
* election waits (bids, announcement, queries);
* wait for the contributions of the subtree.

This way a distant node is not declared dead just because it is far away, and
the measured times (detection, takeover, first commit) include the latency.
The `probe` and `suspect` events record the `rtt_ms` of the link.

**Logs and figures.**

* Every step is written to the log of every node
  (`nodes/N*/results/node_registry.log`) with the prefix `[ELECTION r= e=]`.
  At start-up every node also writes its latency to every peer.
* After every committed round, the root records in `topology_rounds/` the tree
  **actually used**: clusters, leader of each one, distant nodes, failed nodes
  and the distance and latency of every link. It rebuilds it from the
  contributions it receives, which carry the parent of every node of the
  subtree and are not counted as traffic.
* The run folder also contains the cluster structure, the node positions and
  the pairwise distance matrix (with its heatmap).
