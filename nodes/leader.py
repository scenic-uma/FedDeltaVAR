import asyncio
import numpy as np
import json
import pandas as pd
import time
import csv

from settings.io import lazy_load_class
from analysis.centralized_reference.train_centralized_reference import load_centralized_config

class LeaderNode:

    async def broadcast_global_update(
        self, 
        targets: list[str], 
        alg_name: str, 
        round_id: int, 
        serialized_model, 
        extra: dict | None = None
    ) -> int:
        """
        Sends the global model to the given nodes (the children of this node)
        and returns how many received it.
        """

        payload = {
            "type": "global_update_broadcast", 
            "from": self.name,
            "alg": alg_name, 
            "round_id": round_id, 
            "beta": serialized_model,
        }
        payload.update(extra or self.ft_state_payload(alg_name))

        targets = list(targets)
        if not targets:
            return 0
        if self.injector is None or not self.injector.enabled:
            # no fault injection: all targets in parallel
            results = await asyncio.gather(*[self.request_peer(t, dict(payload)) for t in targets])
            return sum(1 for _, ok in results if ok)
        # The first target is served alone so that a crash "after_partial_broadcast"
        # leaves exactly one node with the new state (the hardest case for recovery).
        first = await self.request_peer(targets[0], dict(payload))
        self.ft_hook("after_partial_broadcast", round_id, alg_name)
        rest = await asyncio.gather(*[self.request_peer(target, dict(payload)) for target in targets[1:]])
        return sum(1 for _, ok in [first, *rest] if ok)

    async def receive_eval_metrics(self, sender: str, alg_name: str, metrics: dict | None) -> None:
        """
        Handles an evaluation summary sent by a child.
        """

        role = self.current_role()

        if metrics is None:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg.{alg_name}] Node {sender} was unable to evaluate")
        else:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Received evaluation metrics from Node {sender}")
            self.register_eval_metrics(sender, metrics, alg_name)

        self.eval_received += 1
        if self.eval_received >= self.eval_expected:
            self.eval_done_event.set()

    def register_eval_metrics(self, name: str, metrics: dict, alg_name: str) -> None:
        """
        Stores one node's evaluation metrics for this round.
        """
        self.eval_metrics[name] = metrics

        if "residual_S" in metrics:
            S_i = np.array(metrics["residual_S"])
            N_i = np.array(metrics["residual_N"])
            alg = self.algs[alg_name]
            if alg.global_terms.get('S') is None:
                alg.global_terms['S'] = np.zeros_like(S_i)
                alg.global_terms['N'] = np.zeros_like(N_i)
            alg.global_terms['S'] += S_i
            alg.global_terms['N'] += N_i

    def report_global_metrics(self, alg_name: str, round_id: int, final: bool = False) -> dict | None:
        """
        Combines a set of individual evaluation reports into a single sample-weighted summary. 
        """
        role = self.current_role()

        if not self.eval_metrics:
            self.logger.info(f"[{role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] No eval metrics were reported this round.")
            return None

        total_n = sum(m["n_test"] for m in self.eval_metrics.values())
        if total_n == 0:
            if self.verbose:
                self.logger.info(f"[{role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Eval metrics reported but with 0 test samples.")
            return None

        ss_res_total = sum(m["ss_res"] for m in self.eval_metrics.values())
        sum_y_total  = sum(m["sum_y"]  for m in self.eval_metrics.values())
        sum_y2_total = sum(m["sum_y2"] for m in self.eval_metrics.values())

        ss_tot_total = sum_y2_total - (sum_y_total ** 2) / total_n if total_n > 0 else 0.0
        r2_global = 1.0 - (ss_res_total / ss_tot_total) if ss_tot_total > 0 else float("nan")
        rmse_global = (ss_res_total / total_n) ** 0.5 if total_n > 0 else float("nan")

        weighted = {
            "n_test": total_n,
            "rmse": rmse_global,
            "mae":  sum(m["mae"] * m["n_test"] for m in self.eval_metrics.values()) / total_n,
            "r2":   r2_global,
            "ss_res": ss_res_total, 
            "sum_y":  sum_y_total,   
            "sum_y2": sum_y2_total,
            "ss_tot": ss_tot_total   
        }

        self.logger.debug(
            f" - GLOBAL] "
            f"SS_res={ss_res_total:.6f}, "
            f"SS_tot={ss_tot_total:.6f}, "
            f"mean_y={sum_y_total / total_n:.6f}, "
            f"n={total_n}"
        )

        self.save_global_round_metrics(round_id, alg_name, weighted)
        self.plot_global_regression_metrics_evolution(not self.single_cluster)

        self.logger.info(f"] {'-' * 80}")
        self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] === Results, round {round_id} ({len(self.eval_metrics)} node(s)) ===")

        for name, m in self.eval_metrics.items():
            self.logger.debug(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] {name} -> RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, R2={m['r2']:.4f}, n_test={m['n_test']}")
        self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Global metrics (n_test={total_n}): RMSE={weighted['rmse']:.4f}, MAE={weighted['mae']:.4f}, R2={weighted['r2']:.4f}")

        self.logger.info(f"] {'-' * 80}")

        if final:
            self.logger.info(f"] {'*' * 80}")
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Round {round_id} completed")
            self.logger.info(f"] {'*' * 80}")

        return weighted

    def collect_centralized_training_data(self, round_id: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Gathers the data of every node for the centralized baselines:
          - batch_df: this round's new windows (for continual training, CentLSTM)
          - accumulated_df: all the windows seen so far (for models refitted from scratch, Cent)
          - test_df: this round's test windows
        """
        batch_parts, accumulated_parts, test_parts = [], [], []

        for node_dir in sorted(self.node_dir.parent.glob("N*")):
            round_dir = node_dir / "round_batch"
            status_path = round_dir / "status.json"
            if not status_path.exists():
                continue

            with open(status_path) as f:
                status = json.load(f)

            if status.get("round_id") == round_id and status.get("participated"):
                batch_path = round_dir / "batch.csv"
                if batch_path.exists():
                    batch_parts.append(pd.read_csv(batch_path))

            accumulated_path = round_dir / "accumulated.csv"
            if accumulated_path.exists():
                accumulated_parts.append(pd.read_csv(accumulated_path))

            test_path = round_dir / "test.csv"
            if status.get("round_id") == round_id and test_path.exists():
                test_parts.append(pd.read_csv(test_path))

        batch_df = pd.concat(batch_parts, ignore_index=True) if batch_parts else pd.DataFrame()
        accumulated_df = pd.concat(accumulated_parts, ignore_index=True) if accumulated_parts else pd.DataFrame()
        test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()
        return batch_df, accumulated_df, test_df

    def run_centralized_comparison(
        self, 
        alg_name: str, 
        round_id: int, 
        batch_df: pd.DataFrame, 
        accumulated_df: pd.DataFrame, 
        test_df: pd.DataFrame
    ) -> None:
        """
        Trains every enabled centralized baseline for this round and evaluates
        it on test_df. Cent is refitted from scratch on all the data seen so far
        (accumulated_df), like the sufficient statistics of FedDeltaVAR; CentLSTM
        continues training on this round's new data (batch_df) from its previous
        weights, like the federated neural models. Its weights are stored with the
        run's global results, so training continues whichever node coordinates
        the round. The metrics are recorded with the same schema as the federated
        global metrics, so both can be compared round by round.
        """
        if test_df.empty:
            return

        target_col = test_df.columns[-1]
        X_test_flat = test_df.drop(columns=[target_col]).values
        y_test = test_df[target_col].values

        CENTRALIZED_CLASSES = {
            "Cent": "algorithms.centralized.Cent:Cent",
            "CentLSTM": "algorithms.centralized.CentLSTM:CentLSTM",
        }
        NEURAL_MODELS = {"CentLSTM"}

        enabled = load_centralized_config(task_type=self.task_type)

        rows = []
        for cent_name, params in enabled.items():
            params = {k: v for k, v in params.items() if k not in ("use", "task_type")}

            start = time.perf_counter()

            if cent_name in NEURAL_MODELS:
                if not self.is_time_series or batch_df.empty:
                    continue

                lookback = self.lookback
                X_batch_flat = batch_df.drop(columns=[target_col]).values
                y_batch = batch_df[target_col].values
                n_features = X_batch_flat.shape[1] // lookback
                X_batch = X_batch_flat.reshape(-1, lookback, n_features)
                X_test = X_test_flat.reshape(-1, lookback, n_features)

                n_val = max(1, int(len(X_batch) * 0.15))
                if len(X_batch) <= n_val:
                    if self.verbose:
                        self.logger.info(f" - Alg. {alg_name}] Skipping CentLSTM this round: not enough rows for a val split")
                    continue
                X_val, y_val = X_batch[-n_val:], y_batch[-n_val:]
                X_fit, y_fit = X_batch[:-n_val], y_batch[:-n_val]

                weights_path = self.global_results_dir / f"centralized_{cent_name}_model.keras"

                cls = lazy_load_class(CENTRALIZED_CLASSES[cent_name])()
                params["n_features"] = n_features
                model = cls(**params)

                # Reload the model trained in the previous round, so training continues
                # even if a different node coordinates this round
                if weights_path.exists():
                    import tensorflow as tf
                    model.global_model = tf.keras.models.load_model(weights_path)

                model.fit(X_fit, y_fit, X_val, y_val)
                metrics = model.evaluate(X_test, y_test)

                # Persist for the next round's leader (possibly a different node)
                model.global_model.save(weights_path)

                n_train_reported = len(X_fit)

            else:
                if accumulated_df.empty:
                    continue

                X_train = accumulated_df.drop(columns=[target_col]).values
                y_train = accumulated_df[target_col].values

                cls = lazy_load_class(CENTRALIZED_CLASSES[cent_name])()
                model = cls(**params)
                model.fit(X_train, y_train)
                metrics = model.evaluate(X_test_flat, y_test)
                n_train_reported = len(X_train)

            elapsed = time.perf_counter() - start

            mse = metrics.get("mse")
            rmse = mse ** 0.5 if mse is not None else None
            rows.append({
                "round": round_id, "alg": f"{cent_name}",
                "rmse": rmse, "mae": metrics.get("mae"), "r2": metrics.get("r2"),
                "n_train": n_train_reported, "n_test": len(X_test_flat), "elapsed_seconds": elapsed
            })

        if not rows:
            return

        path = self.global_results_dir / "centralized_per_round_metrics.csv"
        file_exists = path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerows(rows)

        time_path = self.global_results_dir / "centralized_training_time.csv"
        file_exists = time_path.exists()
        with open(time_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["round", "alg", "elapsed_seconds"])
            if not file_exists:
                writer.writeheader()
            for row in rows:
                writer.writerow({"round": row["round"], "alg": row["alg"], "elapsed_seconds": row["elapsed_seconds"]})

        if self.verbose:
            for row in rows:
                self.logger.info(f" - Alg. {alg_name}] Per-round {row['alg']} (round {round_id}): rmse={row['rmse']}, r2={row['r2']}")