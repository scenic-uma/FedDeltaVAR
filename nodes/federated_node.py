import asyncio
import inspect
import numpy as np
import pandas as pd
import math

from nodes.leader import LeaderNode
from data_sampler.time_series_sampler import TimeSeriesSampler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from pathlib import Path

class FederatedNode(LeaderNode):

    def _init_federated_state(
        self,
        algs: dict,
        node_dir: Path,
        target: str, 
        task_type: str = None,    
        train_df=None,
        X_test=None,
        y_test=None,
        n_peers: int = 0,
        fl_rounds: int = 10,
        peer_response_timeout: float = 15,
        quorum_ratio: float = 15,
        nn_epochs: int = 100,
        min_samples_to_train: int = 1,
        min_batch_size: int = 5,
        max_batch_size: int = 40,
        val_split_fraction: float = 0.15,
        val_split_min_rows: int = 30,
        test_horizon: int = 60,
        max_lookback: int = 0,
        use_walkforward_test: bool = False, 
        node_seed: int = 42, 
        verbose: bool = False,
    ) -> None:
        
        self.min_samples_to_train = min_samples_to_train
        self.task_type = task_type     

        # Store algorithm instances keyed by name, each gets its own async lock
        self.algs = algs  # {name: instance}
        for alg in self.algs.values():
            alg.lock   = asyncio.Lock()
            alg.logger = self.logger

        self.node_dir = node_dir

        # Local test split used to evaluate the model after each round
        self.X_test = X_test
        self.y_test = y_test
        
        # Tracking of how many peer contributions are expected/received per round
        self.responses_expected = n_peers
        self.responses_received = 0
        self.contributions_with_data = 0

        self.quorum_ratio = quorum_ratio

        # Track contributions accumulated across rounds until quorum is reached,
        # and which peers still haven't contributed, keyed by algorithm name
        self.accumulated_contributions = {}
        self.pending_retry_peers = {}
        self.contributed_this_round = {}   
        
        # Whether this node still has local data left to contribute
        self.active = True

        self.node_seed = node_seed
        self.nn_epochs = nn_epochs
        self.batch_size = 16
        self.target = target

        self.fl_rounds = fl_rounds
        self.peer_response_timeout = peer_response_timeout
        self.round_number = 0

        # Tracks which algorithms have reported in the current round
        self.plot_round_id = None
        self.plot_algs_done = set()

        # Cache of the current round's training batch
        self.round_batch = None
        self.batch_consumed = True
        self.last_batch_round_id = None     
        self.last_supervised_train = None

        self.val_split_fraction = val_split_fraction
        self.val_split_min_rows = val_split_min_rows
        self.round_val_chunk = None

        self.test_horizon = test_horizon

        self.eval_metrics: dict[str, dict] = {}

        self.verbose = verbose

        # Determine whether any algorithm requires time-series windowing
        self.is_time_series = max_lookback > 0
        self.lookback = max_lookback
        # mean batch size: reference of the capacity of each round (cluster_election.py)
        self.mean_batch_size = (float(min_batch_size) + float(max_batch_size)) / 2.0
        self.use_walkforward_test = use_walkforward_test

        if train_df is not None:
            self.sampler = TimeSeriesSampler(
                logger         = self.logger,
                node_dir       = node_dir,
                train_df       = train_df,
                overlap        = max_lookback,
                min_batch_size = min_batch_size,
                max_batch_size = max_batch_size,
                seed           = self.node_seed,
            )

        else:
            # No local data assigned to this node
            self.sampler = None

    def current_role(self) -> str:
        """
        Returns this node's role in the current tree, for log messages. 
        """
        if self.is_root:
            return "Root"
        return "Leader" if self.children else "Node"

    def reset_eval_tracking(self) -> None:
        """
        Resets this round's subtree evaluation tracking.
        """
        self.eval_done_event = asyncio.Event()
        self.eval_metrics: dict[str, dict] = {}
        self.eval_expected = len(self.children)
        self.eval_received = 0


    def current_batch_size(self) -> int:
        """
        Number of samples in the batch drawn for the current round (0 if none).
        """
        if self.round_batch is None:
            return 0
        
        return max(0, len(self.round_batch) - self.lookback)
        
    def fetch_next_batch(self) -> None:
        """
        Draws this round's data from the sampler. If the previous batch was not
        used for training (e.g. the node did not take part in that round), it is
        merged with the new data instead of being discarded, as in a stream.
        """

        role = self.current_role()

        if self.sampler is None or not self.active:
            return

        carried_over = 0
        if not self.batch_consumed and self.round_batch is not None:
            
            # Count how many samples were sitting unconsumed before this fetch
            carried_over = len(self.round_batch)

        chunk_df = self.sampler.next_batch(self.verbose)
        if chunk_df is None:
            self.active = False
            if self.verbose: 
                self.logger.info(f"- {role} {self.name} - Level {self.leader_level}] No more local data. Leaving federated training.")
            return

        new_samples = len(chunk_df)

        if not self.batch_consumed and self.round_batch is not None:
            merged = pd.concat([self.round_batch, chunk_df])
            self.round_batch = merged[~merged.index.duplicated(keep="last")].sort_index()
        else:
            self.round_batch = chunk_df

        # Set aside a portion of THIS round's batch as a rolling validation chunk
        self.round_val_chunk = None
        if self.is_time_series and self.round_batch is not None:
            n_total = len(self.round_batch)
            if n_total >= self.val_split_min_rows:
                n_val = max(1, int(n_total * self.val_split_fraction))
                self.round_val_chunk = self.round_batch.iloc[-n_val:]
                self.round_batch = self.round_batch.iloc[:-n_val]

        self.batch_consumed = False
        # new data drawn: it gets its own batch id (exactly-once bookkeeping)
        self.ft_on_new_batch()

        total = new_samples + carried_over

        # Real date range covered by this round's batch — only applies to
        # time series, where self.round_batch carries a DatetimeIndex
        time_range = ""
        if self.is_time_series and self.round_batch is not None and len(self.round_batch) > 0:
            t_start = self.round_batch.index[0]
            t_end = self.round_batch.index[-1]
            if isinstance(self.round_batch.index, pd.DatetimeIndex):
                time_range = f" | Data from {t_start:%Y-%m-%d %H:%M} to {t_end:%Y-%m-%d %H:%M}"
            else:
                time_range = f" | Elapsed time from {t_start:.2f}s to {t_end:.2f}s"

        if carried_over > 0 and self.verbose:
            self.logger.info(
                f" - {role} {self.name} - Level {self.leader_level}] Batch for this round: "
                f"{new_samples} new sample(s) + {carried_over} carried over from previous round(s) "
                f"= {total} total{time_range}"
            )
        else:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Batch for this round: {new_samples} new sample(s){time_range}")

    def make_supervised(self, chunk_df: pd.DataFrame, target: str, lookback: int):
        """
        Converts a raw contiguous chunk into sliding-window supervised samples.
        """
        if self.prediction_mode in ("univariable", "var"):
            feature_cols = list(chunk_df.columns)
        else:
            feature_cols = [c for c in chunk_df.columns if c != target]

        data = chunk_df[feature_cols].values
        target_vals = chunk_df[target].values

        n_samples = len(chunk_df) - lookback
        if n_samples <= 0:
            return np.array([]), np.array([])

        n_features = data.shape[1]
        X = np.zeros((n_samples, lookback, n_features))
        y = np.zeros((n_samples,))

        for i in range(n_samples):
            X[i] = data[i:i + lookback]
            y[i] = target_vals[i + lookback]

        return X, y

    def refresh_walkforward_test(self) -> None:
        """
        Rebuilds the test windows from the data that comes right after the
        sampler's current position, so the model is always tested on data
        it has not been trained on.
        """
        
        if self.sampler is None or not self.is_time_series:
            return

        chunk = self.sampler.peek_next(self.test_horizon + self.lookback)

        role = self.current_role()

        if chunk is None or len(chunk) <= self.lookback:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Walk-forward: not enough look-ahead data this round, keeping previous test window")
            return

        X_test, y_test = self.make_supervised(chunk, self.target, self.lookback)
        if len(X_test) == 0:
            return

        self.X_test = X_test
        self.y_test = y_test

        t_start = chunk.index[0]
        t_end = chunk.index[-1]
        if isinstance(chunk.index, pd.DatetimeIndex):
            time_range = f"Data from {t_start:%Y-%m-%d %H:%M} to {t_end:%Y-%m-%d %H:%M}"
        else:
            time_range = f"Elapsed time from {t_start:.2f}s to {t_end:.2f}s"

        self.logger.debug(
            f" - {role} {self.name} - Level {self.leader_level}] Walk-forward test window: {len(chunk)} rows | {time_range}"
        )
    
    def compute_quorum(self, n_total: int) -> int:
        """
        Minimum number of contributions (with real data) required for this
        round's update to be considered valid, based on quorum_ratio.
        """
        return max(1, math.ceil(n_total * self.quorum_ratio))

    def train_local(self, alg_name: str, round_id: int):
        """
        Train the given algorithm on this node's current round batch.
        Returns the algorithm's local update, or None when this node contributes nothing
        this round (no batch, too few samples, or the algorithm rejected/failed the fit).
        """
        if self.round_batch is None:
            return None

        role = self.current_role()

        alg = self.algs[alg_name]
        params = inspect.signature(alg.fit).parameters
        lookback = getattr(alg, "lookback", None)

        if lookback:
            # Build sliding-window supervised samples from it
            X_batch, y_batch = self.make_supervised(self.round_batch, self.target, lookback)
            if len(X_batch) == 0:
                if self.verbose:
                    self.logger.info(f"- {role} {self.name} - Level {self.leader_level}] Chunk too small to build any window (need > {lookback} rows)")
                return None
        else:
            X_batch, y_batch = self.round_batch

        # Skip training if there isn't enough data for a meaningful update
        if len(y_batch) < self.min_samples_to_train:
            if self.verbose:
                self.logger.info(
                    f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] "
                    f"Cannot train: only {len(y_batch)} samples available "
                    f"; skipping training this round"
                )
            return None

        # Mark the batch as consumed only once it's actually used for training.
        self.batch_consumed = True

        # Cache the exact supervised (X, y) this round trained on
        self.last_supervised_train = (X_batch, y_batch)

        # Each family of algorithms takes different arguments; pick the branch from fit()'s signature
        if 'nn_epochs' in params:
            # Neural networks: validation windows for early stopping / monitoring
            X_val, y_val = (None, None)
            if self.round_val_chunk is not None and len(self.round_val_chunk) > lookback:
                X_val, y_val = self.make_supervised(self.round_val_chunk, self.target, lookback)

            local_update = alg.fit(X_batch, y_batch, X_val, y_val, self.nn_epochs, self.batch_size, node_seed=self.node_seed)
        elif 'round_id' in params:
            # FedDeltaVAR: round_id makes the local statistics idempotent under retried requests;
            # validation windows are only built when the algorithm will use them
            # (personalization_mu: auto -> mu chosen on this node's own recent validation windows)
            X_val, y_val = (None, None)
            if (
                lookback
                and getattr(alg, "mu_auto", False)
                and self.round_val_chunk is not None
                and len(self.round_val_chunk) > lookback
            ):
                X_val, y_val = self.make_supervised(self.round_val_chunk, self.target, lookback)

            local_update = alg.fit(X_batch, y_batch, X_val=X_val, y_val=y_val, round_id=round_id)
        else:
            local_update = alg.fit(X_batch, y_batch)

        # fit() returns None (FedDeltaVAR with non-finite statistics) or a tuple whose first
        # element is None (a Keras model whose training failed): no contribution this round.
        if local_update is None or local_update[0] is None:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Alg. {alg_name}] Local training rejected or failed; treating as no contribution this round")
            return None

        # local_update's last element is always `elapsed` (fit duration in seconds)
        elapsed = local_update[-1]
        self.save_training_time(round_id, alg_name, len(y_batch), elapsed)

        if self.verbose:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Trained on {len(y_batch)} samples in {elapsed:.3f}s")

        return local_update

    async def receive_contribution(self, sender: str, alg_name: str, stats: dict | None, log_prefix: str = "", msg: dict | None = None) -> None:
        """
        Adds a child's contribution to this round's aggregate and records that it
        has answered.
        """
        role = self.current_role()

        self.contributed_this_round.setdefault(alg_name, set())

        if sender in self.contributed_this_round[alg_name]:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Ignoring duplicate contribution from Node {sender}")
            return
        self.contributed_this_round[alg_name].add(sender)
        if hasattr(self, "ce_tree_add"):
            self.ce_tree_add(alg_name, msg)

        if self.verbose and not self.peer_aggregation_started:
            self.peer_aggregation_started = True
            self.logger.info(f"] {'=' * 80}")
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Aggregating {log_prefix}updates from Level {self.leader_level}")
            self.logger.info(f"] {'=' * 80}")

        if stats is None:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Node {sender} responded with no local update, skipping")
            self.pending_retry_peers.setdefault(alg_name, set()).add(sender)
        else:
            alg = self.algs[alg_name]
            update = alg.deserialize_update(stats)

            if hasattr(alg, "aggregation_method"):
                w_i, _, n_i, tau_i, elapsed = update
                current_global = getattr(alg, "global_model", None)
                if current_global is not None and hasattr(current_global, "get_weights"):
                    w_global = current_global.get_weights()
                else:
                    w_global = current_global
                update = (w_i, w_global, n_i, tau_i, elapsed)

            await alg.aggregate_update(update)
            self.contributions_with_data += 1
            self.accumulated_contributions.setdefault(alg_name, 0)
            self.accumulated_contributions[alg_name] += 1
            if msg is not None and self.ft_instrument:
                meta = self.ft_meta_of(msg)
                self.ft_note_batches(alg_name, meta.get("batches"), meta.get("responders"))
                self.ft_checkpoint()
            self.pending_retry_peers.setdefault(alg_name, set()).discard(sender)

            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Aggregated {log_prefix}update from Node {sender}")

        self.responses_received += 1
        if self.verbose:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Responses received = {self.responses_received}/{self.responses_expected}")

        if self.responses_received >= self.responses_expected:
            if self.verbose:
                self.logger.info(
                    f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] All expected responses received "
                    f"({self.responses_received}/{self.responses_expected} -> "
                    f"{self.contributions_with_data}/{self.responses_received} with real data)"
                )
            self.stats_done_event.set()

    def evaluate_local(self, alg_name: str, round_id: int) -> dict | None:
        """
        Evaluates an algorithm on this node's test windows and saves the metrics.
        """
        role = self.current_role()

        if self.verbose:
            self.logger.info(f"] {'=' * 80}")
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Evaluating global model using local data")
            self.logger.info(f"] {'=' * 80}")

        if self.X_test is None or self.y_test is None or len(self.X_test) == 0:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] No local test set to evaluate on.")
            return None

        alg = self.algs[alg_name]

        preds = alg.predict(self.X_test).reshape(-1)
        y_true = np.asarray(self.y_test).reshape(-1)

        if getattr(self, "y_scaler", None) is not None:
            preds  = self.y_scaler.inverse_transform(preds.reshape(-1, 1)).ravel()
            y_true = self.y_scaler.inverse_transform(y_true.reshape(-1, 1)).ravel()
        
        mse = mean_squared_error(y_true, preds)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, preds)

        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        r2 = r2_score(y_true, preds) if ss_tot > 0 else float("nan")

        ss_res = float(np.sum((y_true - preds) ** 2))
        sum_y  = float(np.sum(y_true))
        sum_y2 = float(np.sum(y_true ** 2))

        if (hasattr(alg, "compute_residual_diagnostics") and getattr(alg, "lookback", None)
                and getattr(self, "residual_diagnostics_enabled", True)):
            try:
                diagnostics = self.algs[alg_name].compute_residual_diagnostics(y_true, preds)
                self.save_residual_diagnostics(round_id, alg_name, diagnostics)
                if self.verbose:
                    formatted = ", ".join(
                        f"{k}={v:.4f}" if isinstance(v, (int, float)) else f"{k}={v}"
                        for k, v in diagnostics.items()
                    )
                    if self.verbose:
                        self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Residual diagnostics: {formatted}")
            except Exception as e:
                if self.verbose:
                    self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Could not compute residual diagnostics: {e!r}")

        if getattr(alg, "lookback", None):
            self.save_predictions(round_id, alg_name, y_true, preds)

        metrics = {
            "n_test": int(len(y_true)), 
            "rmse": float(rmse),
            "mae": float(mae), 
            "r2": float(r2),
            "ss_res": ss_res,
            "sum_y":  sum_y,
            "sum_y2": sum_y2,
            "ss_tot": float(ss_tot),
        }

        self.logger.debug(
            f" - {role} {self.name} - "
            f"mean_y={np.mean(y_true):.6f}, "
            f"std_y={np.std(y_true):.6f}, "
            f"SS_tot={ss_tot:.6f}, "
            f"SS_res={ss_res:.6f}"
        )

        self.logger.debug(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Local eval. (Test = {len(self.X_test)} samples) -> RMSE:{rmse:.4f} MAE:{mae:.4f} R2:{r2:.4f}")

        self.save_regression_round_metrics(
            round_id     = round_id, 
            alg_name     = alg_name, 
            metrics      = metrics
        )

        return metrics