import asyncio
import json
import websockets
import ssl

from pathlib import Path
from settings.clusters import compute_latency
from leader_election.cluster_election import ClusterElection
from nodes.federated_node import FederatedNode
from nodes.hierarchical_leader import HierarchicalLeader
from nodes.metrics_recorder import MetricsRecorder
from fault_tolerance.node_mixin import FaultTolerantNode

MESSAGE_TYPE_LABELS = {
    "subtree_round_start": "subtree round start",
    "subtree_contribution": "subtree contribution",
    "global_update_broadcast": "global model update",
    "eval_report": "evaluation metrics",
    "heartbeat": "heartbeat",
    "ping": "liveness probe",
    "pong": "liveness probe answer",
    "prevote": "pre-vote request",
    "prevote_ack": "pre-vote answer",
    "membership_update": "membership update",
    "membership_request": "membership request",
    "rejoin_request": "rejoin request",
    "epoch_notice": "stale-epoch notice",
    "ce_start": "election start",
    "ce_bid": "cluster election bids",
    "ce_leader": "cluster leader announcement",
    "ce_query": "cluster leader query",
    "ce_reply": "cluster leader answer",
}

class BaseNode(FaultTolerantNode, ClusterElection, FederatedNode, HierarchicalLeader, MetricsRecorder):
    def __init__(
        self,
        name,
        use_tls,
        tls_cert_path,
        tls_key_path,
        metadata,
        host,
        port,
        peers,
        algs: dict,
        data: dict,
        logger,
        prediction_mode: str = "multivariable",
        single_cluster: bool = False,
        simulate_network_latency: bool = False,
        bandwidth_bps: float | None = None,
        base_latency_ms: float = 1.0,
        latency_per_unit: float = 0.5,
        immediate_leader: str = None,
        leader_level: int = 0,
        is_root: bool = False,
        children: list = None,
        capacity: float=1.0,
        node_seed: int = 42,
        node_dir: Path = None,
        target: str = None,  
        task_type: str = None, 
        fl_rounds: int = 10,
        peer_response_timeout: float = 15,
        quorum_ratio: float = 0.5,
        nn_epochs: int = 100,
        min_samples_to_train: int = 1,
        min_batch_size = 5,
        max_batch_size = 40,
        use_walkforward_test: bool = False,
        val_split_fraction: float = 0.15,
        val_split_min_rows: int = 30,
        test_horizon: int = 60,
        verbose = False
    ):
        # Basic node identity and network configuration
        self.name = name 
        self.logger = logger
        self.host = host
        self.port = port
        self.peers = peers
        self.metadata = metadata
        self.use_tls = use_tls
        self.tls_cert_path = tls_cert_path
        self.tls_key_path = tls_key_path

        self.ssl_context = None
        if self.use_tls:
            self.ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self.ssl_context.load_cert_chain(certfile=str(self.tls_cert_path), keyfile=str(self.tls_key_path))

        self.prediction_mode = prediction_mode

        # Every topology is a tree of clusters whose leaders are elected in every
        # round (cluster_election.py). A single cluster (single_cluster=True) is the
        # tree of depth 1; it only changes labels and the hop type of the network log.
        self.single_cluster = bool(single_cluster)

        self.simulate_network_latency = simulate_network_latency
        self.bandwidth_bps = bandwidth_bps
        self.base_latency_ms = base_latency_ms
        self.latency_per_unit = latency_per_unit

        # Roles in the tree of the current round (set by every election)
        self.immediate_leader = immediate_leader
        self.leader_level = leader_level
        self.is_root = is_root
        self.children = children or []

        # Active peer connections (name -> websocket) and tracked background tasks
        self.connections = {}
        self.background_tasks = set()

        # Per-round quorum/accumulation state, shared across both flat and
        # hierarchical modes (used by leader.py and hierarchical_leader.py)
        self.accumulated_contributions = {}
        self.pending_retry_peers = {}
        self.contributed_this_round = {}

        # Determine the largest lookback window required by any algorithm
        # (0 means no algorithm needs time-series windowing)
        max_lookback = max(
            (getattr(alg, "lookback", 0) or 0 for alg in algs.values()),
            default=0,
        )

        if data is not None:
            train_df = data["train"]
            self.y_scaler = data.get("y_scaler")

            if max_lookback > 0:
                # Time-series case: build sliding-window supervised test samples.
                # With walk-forward testing, test.parquet is not written: the test windows
                # are rebuilt every round (refresh_walkforward_test). Without it, the node
                # starts with no test set.
                if data.get("test") is not None and len(data["test"]) > 0:
                    test_df = data["test"]
                    if test_horizon is not None:
                        test_df = test_df.iloc[-(test_horizon + max_lookback):]

                    X_test, y_test = self.make_supervised(test_df, target, max_lookback)
                    if len(X_test) == 0:
                        self.logger.info(
                            f"[{self.name}] Test split too small to build any window "
                            f"(need > {max_lookback} rows, got {len(test_df)})"
                        )
                        X_test, y_test = None, None
                else:
                    X_test, y_test = None, None

            else:
                # No lookback (no algorithm uses windows): split the test set into features and target
                test_df = data["test"]
                if target in test_df.columns:
                    X_test = test_df.drop(columns=[target])
                    y_test = test_df[target]
                else:
                    X_test = test_df.iloc[:, :-1]
                    y_test = test_df.iloc[:, -1]

        else:
            train_df, X_test, y_test = None, None, None
            self.y_scaler = None

        # Capacity of this node (used by the leader elections)
        self.capacity = capacity

        # Initialize federated learning state
        self._init_federated_state(
            algs                  = algs,
            node_dir              = node_dir,
            target                = target, 
            task_type             = task_type,   
            train_df              = train_df,
            X_test                = X_test,
            y_test                = y_test,
            nn_epochs             = nn_epochs,
            min_samples_to_train  = min_samples_to_train,
            n_peers               = len(peers),
            fl_rounds             = fl_rounds,
            peer_response_timeout = peer_response_timeout,
            quorum_ratio          = quorum_ratio,
            min_batch_size        = min_batch_size,
            max_batch_size        = max_batch_size,
            max_lookback          = max_lookback,
            use_walkforward_test  = use_walkforward_test,
            val_split_fraction    = val_split_fraction,
            val_split_min_rows    = val_split_min_rows,
            test_horizon          = test_horizon,
            node_seed             = node_seed,
            verbose               = verbose
        )

    def write_completion_marker(self) -> None:
        """
        Writes a marker file once this experiment run has reached its
        configured fl_rounds — the orchestrator polls for this file to
        know when it's safe to tear down this run.
        """
        marker_path = self.node_dir.parent.parent / "experiment_complete.txt"
        marker_path.write_text("done")
        if self.verbose:
            self.logger.info(f"[{self.name}] Wrote completion marker to {marker_path}")

    def get_distance_to(self, target: str) -> tuple[float, str]:
        """
        Returns (distance, hop_type) for `target`. Falls back to (0.0, "unknown")
        when latency simulation is off or the pair isn't known, so callers
        never need to check for None.
        """
        if not self.simulate_network_latency:
            return 0.0, "unknown"

        # positions in km shared by every node (settings/network.py), exact for every pair
        positions = getattr(self, "net_positions", None)
        if positions and target in positions and self.name in positions:
            from settings.network import distance_km
            s = getattr(self, "ce_structure", None)
            if s is None:
                hop_type = "unknown"
            elif s.is_distant(self.name) or s.is_distant(target):
                hop_type = "distant"
            elif s.first_cluster(self.name) == s.first_cluster(target):
                hop_type = "intra_cluster"
            else:
                hop_type = "inter_cluster"
            return distance_km(positions, self.name, target), hop_type

        if not isinstance(self.metadata, dict):
            return 0.0, "unknown"
        distances = self.metadata.get("distances", {})
        if target not in distances:
            return 0.0, "unknown"

        hop_type = "intra_cluster" if target in self.metadata.get("cluster_members", []) else "inter_cluster"
        return distances[target], hop_type

    def link_latency(self, target: str | None) -> float:
        """
        Simulated one-way propagation latency (s) of the link to `target`
        (0 when latency is not simulated). Timeouts that wait for an answer
        over this link add twice this value (see fault_tolerance/node_mixin.py).
        """
        if target is None or not self.simulate_network_latency:
            return 0.0
        distance, _ = self.get_distance_to(target)
        return compute_latency(distance, self.base_latency_ms, self.latency_per_unit)

    def rtt(self, targets) -> float:
        """Largest simulated round-trip latency (s) to any of `targets`."""
        return 2.0 * max((self.link_latency(t) for t in (targets or []) if t != self.name), default=0.0)

    async def wait_with_countdown(self, event: asyncio.Event, timeout: float, label: str, alg_name: str) -> bool:
        """
        Wait for `event` to be set, logging progress once per second up to
        `timeout` seconds. Returns True if the event was set in time, False
        if the timeout was reached first.
        """
        elapsed = 0.0
        interval = 1.0

        while elapsed < timeout:
            remaining = timeout - elapsed
            step = min(interval, remaining)
            try:
                await asyncio.wait_for(event.wait(), timeout=step)
                return True
            except asyncio.TimeoutError:
                elapsed += step
                if self.verbose:
                    self.logger.info(f"{label} — waited {elapsed:.0f}s / {timeout:.0f}s")

        return False

    def spawn_background_task(self, coro):
        """
        Launch a background coroutine and keep track of it.
        """
        task = asyncio.create_task(coro)
        self.background_tasks.add(task)

        def _on_done(t):
            self.background_tasks.discard(t)
            if not t.cancelled():
                exc = t.exception()
                if exc is not None:
                    import traceback
                    self.logger.info(
                        f"[{self.name}] Background task failed: "
                        f"{''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))}"
                    )

        task.add_done_callback(_on_done)

        return task

    async def start_server(self):
        """
        Start the WebSocket server and serve requests indefinitely.
        """

        role = self.current_role()

        async with websockets.serve(
            self.handle_inbound_connection, 
            self.host, self.port, 
            ping_interval=None, max_size=None, 
            ssl=self.ssl_context
        ):
            if self.verbose: 
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Listening on {self.host}:{self.port}")
            await asyncio.Future()

    async def handle_inbound_connection(self, websocket):
        """
        Handle incoming WebSocket messages.
        """

        role = self.current_role()

        try:
            async for raw in websocket:
                await self.dispatch(json.loads(raw))
        except websockets.exceptions.ConnectionClosed as e:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] A peer connection was closed (code={e.code}, reason={e.reason!r})")
        except Exception as e:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Error in handler: {e!r}")

    async def connect_to_peer(self, target, max_attempts: int | None = None, retry_delay: float | None = None):
        """
        Establish a connection with a peer, retrying with a short delay
        between attempts.
        """
        if target not in self.peers:
            if self.verbose:
                self.logger.info(f" - {self.name}] Unknown peer: {target}")
            return False

        if target in self.connections:
            return True

        # fault-tolerant protocol: few, fast attempts (a dead peer is handled by the failure detector)
        if max_attempts is None:
            max_attempts = getattr(self, "connect_attempts", 5)
        if retry_delay is None:
            retry_delay = 0.3 if getattr(self, "ft_fault_tolerant", False) else 1.0

        role = self.current_role()
        uri = self.peers[target]

        for attempt in range(1, max_attempts + 1):
            try:
                ssl_context = None
                if self.use_tls:
                    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                    # Self-signed certificates on a controlled network: hostname and chain
                    # are not verified. With CA-issued certificates, keep the secure defaults.
                    ssl_context.check_hostname = False
                    ssl_context.verify_mode = ssl.CERT_NONE

                ws = await websockets.connect(uri, ping_interval=None, max_size=None, ssl=ssl_context)
                self.connections[target] = ws

                if self.verbose: 
                    self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Connected to Node {target}")

                self.spawn_background_task(self.listen_to_peer(target, ws))
                return True

            except Exception as e:
                if attempt < max_attempts:
                    if self.verbose:
                        self.logger.info(
                            f" - {role} {self.name} - Level {self.leader_level}] Node {target} not ready yet "
                            f"(attempt {attempt}/{max_attempts}): {e!r} — retrying in {retry_delay}s"
                        )
                    await asyncio.sleep(retry_delay)
                else:
                    self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Node {target} is offline after {max_attempts} attempts: {e!r}")
                    if hasattr(self, "ft_mark_unreachable"):
                        self.ft_mark_unreachable(target)

        return False

    async def listen_to_peer(self, target, ws):

        role = self.current_role()

        try:
            async for raw in ws:
                await self.dispatch(json.loads(raw))
        except websockets.exceptions.ConnectionClosed as e:
            self.logger.info(
                f" - {role} {self.name} - Level {self.leader_level}] Connection to {target} closed "
                f"(code={e.code}, reason={e.reason!r})"
            )
        except Exception as e:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Error in listen({target}): {e!r}")
        finally:
            self.connections.pop(target, None)

    async def dispatch(self, msg: dict) -> None:
        """
        Route an incoming message to the appropriate handler based on its type.
        """
        mtype = msg.get("type", "chat")

        role = self.current_role()

        # Fault-tolerance layer: control messages, epoch fencing, contact tracking
        if not await self.ft_filter_message(msg):
            return

        # Per-round cluster elections (both protocols)
        if str(mtype).startswith("ce_"):
            await self.ce_dispatch(msg)
            return

        if self.ft_fault_tolerant:
            await self.ft_dispatch_fault_tolerant(msg)
            return

        if mtype == "subtree_round_start":
            # The coordinator (parent) is notifying this node that a new round
            # has started and it must run its own subtree round
            self.logger.debug(f" - {role} {self.name} - Level {self.leader_level} - Alg. {msg["alg"]}] Requested by Leader {msg['from']} to start round {msg['round_id']}")
            self.spawn_background_task(self.run_subtree_round_for_alg(msg["round_id"], msg["alg"]))

        elif mtype == "subtree_contribution":
            # A direct child reported its contribution
            await self.receive_contribution(msg["from"], msg["alg"], msg.get("stats"), log_prefix="cluster ", msg=msg)

        elif mtype == "eval_report":
            # A peer or a direct child reported its evaluation metrics for this round
            await self.receive_eval_metrics(msg["from"], msg["alg"], msg["metrics"])

        elif mtype == "global_update_broadcast":
            # The global model of this round: apply it and pass it down the tree
            self.spawn_background_task(self.run_subtree_update_evaluate_report(msg["alg"], msg["beta"], msg["round_id"], msg=msg))

        else:
            self.logger.info(f"- {role} {self.name} - Level {self.leader_level}] Unknown message type: {mtype}")

    async def ft_dispatch_fault_tolerant(self, msg: dict) -> None:
        """
        Message routing for the fault-tolerant protocol.
        """
        mtype = msg.get("type")
        if mtype == "subtree_contribution":
            await self.ft_receive_contribution(msg)
        elif mtype == "subtree_round_start":
            self.spawn_background_task(self.ft_on_subtree_round_start(msg))
        elif mtype == "eval_report":
            await self.receive_eval_metrics(msg["from"], msg["alg"], msg["metrics"])
        elif mtype == "global_update_broadcast":
            if msg.get("from") != self.immediate_leader:
                self.ft_log("ignored_broadcast", round_id=msg.get("round_id"), alg=msg.get("alg"),
                            sender=msg.get("from"), expected=self.immediate_leader)
                return
            self.spawn_background_task(self.run_subtree_update_evaluate_report(msg["alg"], msg["beta"], msg["round_id"], msg=msg))
        else:
            self.logger.info(f"[{self.name}] Unknown message type: {mtype}")

    async def request_peer(self, peer: str, payload: dict, log_before: bool = False, role: str = "", alg_name: str = "") -> tuple[str, bool]:
        """
        Sends payload to a single peer and returns (peer, success). 
        Multiple peers can be requested in parallel instead of sequentially.
        """
        if log_before and self.verbose:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Requesting contribution from Node {peer}")
        ok = await self.send_payload_to_peer(peer, payload)
        return peer, ok

    async def retry_pending_peers(self, alg_name: str, round_id: int, payload_type: str) -> None:
        """
        Re-requests contributions only from peers/children that didn't
        respond in the previous attempt.
        """
        pending = self.pending_retry_peers.get(alg_name, set())
        if not pending:
            return

        role = self.current_role()
        self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Retrying {len(pending)} peer(s) that didn't contribute: {sorted(pending)}")

        payload = {"type": payload_type, "from": self.name, "round_id": round_id, "alg": alg_name}

        results = await asyncio.gather(*[self.request_peer(p, payload) for p in list(pending)])

        reachable = []
        for peer_name, ok in results:
            if ok:
                reachable.append(peer_name)
            else:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] {peer_name} still unreachable")

        if not reachable:
            return

        self.responses_expected = len(reachable)
        self.responses_received = 0
        self.stats_done_event = asyncio.Event()

        completed = await self.wait_with_countdown(
            self.stats_done_event,
            self.peer_response_timeout,
            f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Waiting for retry responses",
            alg_name
        )
        if not completed:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Timeout waiting for retry responses")

    async def send_payload_to_peer(
        self,
        target: str,
        payload: dict,
        retries: int = 1
    ) -> bool:
        """
        Send a JSON payload to a peer.

        When network simulation is enabled, the communication delay includes:
        - Propagation latency based on network distance.
        - Transmission latency based on payload size and bandwidth.
        """

        role = self.current_role()

        # Get the network distance and connection type.
        distance, hop_type = self.get_distance_to(target)
        effective_hop_type = "flat" if self.single_cluster else hop_type

        if target is None:
            return False

        # Fault injection / unreachable cache (fault_tolerance layer)
        verdict = self.ft_before_send(target, payload)
        if verdict == "blocked":
            return False
        if verdict == "dropped":
            return True   # silently lost: the sender believes it was delivered

        # Connect to the peer if needed.
        if target not in self.connections:
            ok = await self.connect_to_peer(target)

            if not ok:
                return False

        try:
            raw = json.dumps(payload)
            # audit-only fields (_audit) are instrumentation, never counted as protocol traffic
            size_bytes = self._payload_size(payload)

            propagation_latency = 0.0
            transmission_latency = 0.0
            total_latency = 0.0

            # Calculate propagation latency based on distance.
            propagation_latency = compute_latency(
                distance,
                self.base_latency_ms,
                self.latency_per_unit
            )

            # Calculate transmission latency based on payload size.
            # bandwidth_bps is expressed in bits per second.
            bandwidth_bps = getattr(self, "bandwidth_bps", None)
            if bandwidth_bps:
                transmission_latency = (size_bytes * 8) / bandwidth_bps
            elif self.verbose:
                self.logger.info(
                    f" - {role} {self.name} - Level {self.leader_level}] "
                    f"bandwidth_bps not set — transmission latency skipped, "
                    f"only propagation latency simulated"
                )

            # Total simulated one-way communication delay.
            total_latency = propagation_latency + transmission_latency

            # Save network latency metrics.
            self.save_network_latency(
                round_id   = payload.get("round_id", -1),
                alg_name   = payload.get("alg", "unknown"),
                msg_type   = payload.get("type", "unknown"),
                sender     = self.name,
                receiver   = target,
                size_bytes = size_bytes,
                latency_ms = total_latency * 1000,
                hop_type   = effective_hop_type,
            )

            if self.verbose:
                label = MESSAGE_TYPE_LABELS.get(payload.get("type"), payload.get("type", "message"))
                alg_segment = f" - Alg. {payload['alg']}]" if "alg" in payload else "]"
                target_role = "Leader" if target in (getattr(self, "leader", None), getattr(self, "immediate_leader", None)) else "Node"

                self.logger.info(
                    f" - {role} {self.name} - "
                    f"Level {self.leader_level}"
                    f"{alg_segment} "
                    f"Sending {label} to {target_role} {target} "
                    f"(dist. {distance:.02f} km): {size_bytes} bytes | "
                    f"latency: {total_latency * 1000:.2f} ms "
                    f"(propagation: {propagation_latency * 1000:.2f} ms, "
                    f"transmission: {transmission_latency * 1000:.2f} ms)"
                )

            # Simulate the one-way network delay.
            await asyncio.sleep(total_latency)

            # Send the payload after the simulated delay.
            await self.connections[target].send(raw)

            return True

        except Exception as e:
            self.logger.info(
                f" - {role} {self.name} - "
                f"Level {self.leader_level} - "
                f"Alg. {payload.get('alg', 'unknown')}] "
                f"Error sending message to Node {target}: {e!r}"
            )

            # Remove the failed connection.
            self.connections.pop(target, None)

            # Retry the connection if attempts remain.
            if retries > 0:
                self.logger.info(
                    f" - {role} {self.name} - "
                    f"Level {self.leader_level} - "
                    f"Alg. {payload.get('alg', 'unknown')}] "
                    f"Retrying connection to Node {target}..."
                )

                ok = await self.connect_to_peer(target)

                if ok:
                    return await self.send_payload_to_peer(
                        target,
                        payload,
                        retries=retries - 1
                    )

            return False