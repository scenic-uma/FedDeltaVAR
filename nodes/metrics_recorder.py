import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path
import pandas as pd
import numpy as np
import json

class MetricsRecorder:
    """
    Records this node's results (metrics, residual diagnostics, training time,
    network delays and the data of each round) and draws the progress plots.
    """

    @property
    def results_dir(self) -> Path:
        d = self.node_dir / "results"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_regression_round_metrics(self, round_id: int, alg_name: str, metrics: dict) -> None:
        """
        Records this node's regression metrics for one round and algorithm.
        """
        row = {
            "round": round_id,
            "alg": alg_name,
            "n_test": metrics["n_test"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "ss_tot": metrics["ss_tot"]
        }

        # Only write the header the first time the file is created
        metrics_path = self.results_dir / f"metrics.csv"
        file_exists = metrics_path.exists()
        
        with open(metrics_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


    def save_residual_diagnostics(self, round_id: int, alg_name: str, diagnostics: dict) -> None:
        """
        Records the white-noise tests of this node's residuals for one round and algorithm.
        """
        row = {
            "round": round_id,
            "alg": alg_name,
            **diagnostics,
        }

        diagnostics_path = self.results_dir / "residual_diagnostics.csv"
        file_exists = diagnostics_path.exists()

        with open(diagnostics_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def save_training_time(self, round_id: int, alg_name: str, n_samples: int, elapsed: float) -> None:
        """
        Records how long this node's local training took for one round and algorithm.
        """
        row = {
            "round": round_id,
            "alg": alg_name,
            "n_samples": n_samples,
            "elapsed_seconds": elapsed,
        }

        time_path = self.results_dir / "training_time.csv"
        file_exists = time_path.exists()
        with open(time_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def save_global_round_metrics(self, round_id: int, alg_name: str, metrics: dict) -> None:
        """
        Records the global (sample-weighted) metrics of one round, shared by all the nodes of the run.
        """
        row = {
            "round": round_id,
            "alg": alg_name,
            "leader": self.name,
            "n_test": metrics["n_test"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "r2": metrics["r2"],
            "ss_tot": metrics["ss_tot"]
        }

        metrics_path = self.global_results_dir / f"global_metrics.csv"
        file_exists = metrics_path.exists()

        with open(metrics_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    
    def save_predictions(self, round_id: int, alg_name: str, y_true, y_pred) -> None:
        """
        Records the observed and predicted values of one round and algorithm.
        """

        predictions_dir = self.results_dir / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)

        predictions_path = predictions_dir / "predictions.csv"
        file_exists = predictions_path.exists()

        df = pd.DataFrame({
            "round": round_id,
            "alg": alg_name,
            "step": range(len(y_true)),
            "y_true": np.asarray(y_true).ravel(),
            "y_pred": np.asarray(y_pred).ravel(),
        })
        df.to_csv(predictions_path, mode="a", header=not file_exists, index=False)
    
    def save_network_latency(
        self, 
        round_id: int, 
        alg_name: str, 
        msg_type: str, 
        sender: str, 
        receiver: str, 
        size_bytes: int, 
        latency_ms: float, 
        hop_type: str
    ) -> None:
        """
        Records one simulated network delay (sender -> receiver). hop_type is
        'intra_cluster' or 'inter_cluster', or 'flat' when there is a single cluster.
        """

        target_algs = list(self.algs.keys()) if alg_name == "unknown" else [alg_name]

        for a in target_algs:
            row = {
                "round": round_id,
                "alg": a,
                "type": msg_type,
                "sender": sender,
                "receiver": receiver,
                "size_bytes": size_bytes,
                "latency_ms": latency_ms,
                "hop_type": hop_type,
            }

            latency_path = self.results_dir / "network_latency.csv"
            file_exists = latency_path.exists()

            with open(latency_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)

    @staticmethod
    def weighted_average_by_round(df: pd.DataFrame, metric_names: list[str], weight_col: str = "n_test") -> pd.DataFrame:
        """
        Collapses multiple leader rows per (round, alg) into a single row,
        computing the weighted average of each metric using weight_col as
        the weight.
        """
        idx = df.groupby(["round", "alg"])[weight_col].idxmax()
        return df.loc[idx, ["round", "alg"] + metric_names + [weight_col]].reset_index(drop=True)

    def plot_metrics_evolution_generic(
        self,
        csv_path: Path,
        out_path: Path,
        title: str,
        metric_names: list[str] = None,
        metric_titles: list[str] = None,
        y_lims: dict[str, tuple] = None,
        include_time: bool = False,
        time_csv_path: Path | None = None,
        aggregate_weighted: bool = False,
        weight_col: str = "n_test",
        save_aggregated_csv_path: Path | None = None,
        extra_csv_path: Path | None = None,
    ) -> None:
        """
        Draws the evolution of the metrics over the rounds: one panel per metric
        and one line per algorithm (by default RMSE, MAE and R2). Used for both
        the node's own metrics and the global ones.
        """
        if not getattr(self, "plots_enabled", True):
            return
        df = pd.read_csv(csv_path)
        if df.empty:
            return

        metric_names = metric_names or ["rmse", "mae", "r2"]
        metric_titles = metric_titles or ["RMSE", "MAE", "R2"]
        y_lims = y_lims or {"r2": (0, 1)}

        if aggregate_weighted:
            df = self.weighted_average_by_round(df, metric_names, weight_col=weight_col)
            if save_aggregated_csv_path is not None:
                df.to_csv(save_aggregated_csv_path, index=False)

        if extra_csv_path is not None and extra_csv_path.exists():
            df_extra = pd.read_csv(extra_csv_path)
            if not df_extra.empty:
                df = pd.concat([df, df_extra], ignore_index=True)

        df_time = None
        if include_time and time_csv_path is not None and time_csv_path.exists():
            df_time = pd.read_csv(time_csv_path)

        n_metric_rows = len(metric_names)
        n_rows = n_metric_rows + 1 if df_time is not None and not df_time.empty else n_metric_rows
        fig, axes = plt.subplots(n_rows, 1, figsize=(5, 5 * n_rows), sharex=True)
        if n_rows == 1:
            axes = [axes]

        for ax in axes:
            ax.set_box_aspect(1)

        min_round = int(df["round"].min())

        for ax, metric, subtitle in zip(axes[:n_metric_rows], metric_names, metric_titles):
            for alg_name, group in df.groupby("alg"):
                group = group.sort_values("round")
                ax.plot(group["round"], group[metric], marker="o", label=alg_name)
            ax.set_ylabel(subtitle)
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlim(left=min_round)
            if metric in y_lims:
                ax.set_ylim(*y_lims[metric])

        if n_rows > n_metric_rows:
            ax_time = axes[n_metric_rows]
            time_avg = df_time.groupby(["round", "alg"], as_index=False)["elapsed_seconds"].mean()
            for alg_name, group in time_avg.groupby("alg"):
                group = group.sort_values("round")
                ax_time.plot(group["round"], group["elapsed_seconds"], marker="o", label=alg_name)
            ax_time.set_ylabel("Training time (s)")
            ax_time.grid(True, alpha=0.3)
            ax_time.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax_time.set_xlim(left=min_round)

        axes[-1].set_xlabel("Round")

        handles, labels = axes[0].get_legend_handles_labels()
        ncol = 3  # force 3 algorithms per legend row

        # Title placed at the very top of the figure
        fig.suptitle(title, y=0.99, fontsize=12)

        n_legend_rows = -(-len(labels) // ncol)

        # Reserve only the space needed for the title and the legend
        top_margin = 1 - (0.06 + 0.035 * n_legend_rows)

        fig.tight_layout(rect=[0, 0, 1, top_margin])

        # Legend placed right above the plots, just below the title
        legend = fig.legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, top_margin + 0.02),
            ncol=ncol,
            fontsize="small",
            frameon=True,
        )

        legend.get_frame().set_edgecolor("gray")   
        legend.get_frame().set_linewidth(0.8)      
        legend.get_frame().set_facecolor("white")

        fig.savefig(out_path, dpi=100)
        plt.close(fig)

    def plot_regression_metrics_evolution(self, hierarchical: bool) -> None:
        """
        Plots this node's regression metrics over the rounds.
        """
        try:
            role = self.current_role()
            self.plot_metrics_evolution_generic(
                csv_path=self.results_dir / f"metrics.csv",
                out_path=self.results_dir / f"metrics_evolution.png",
                title=f"[{'Hierarchical' if hierarchical else 'Flat'}] Node {self.name} — Metrics evolution",
                include_time=True,
                time_csv_path=self.results_dir / "training_time.csv",
            )
        except Exception as e:
            self.logger.info(f" - {role} {self.name}] Failed to generate metrics plot: {e!r}")

    def plot_global_regression_metrics_evolution(self, hierarchical: bool) -> None:
        """
        Plots the global regression metrics over the rounds.
        """
        try:
            self.plot_metrics_evolution_generic(
                csv_path=self.global_results_dir / f"global_metrics.csv",
                out_path=self.global_results_dir / f"global_metrics_evolution.png",
                title=f"[{'Hierarchical' if hierarchical else 'Flat'}] Global metrics evolution",
                include_time=False,
                aggregate_weighted=True,
                save_aggregated_csv_path=self.global_results_dir / f"global_metrics_aggregated.csv",
                extra_csv_path=self.global_results_dir / "centralized_per_round_metrics.csv", 
            )
        except Exception as e:
            self.logger.info(f"[{self.name}] Failed to generate global metrics plot: {e!r}")

    def plot_round_if_complete(self, round_id: int, alg_name: str) -> None:
        """
        Regenerates the evolution plot once every algorithm has reported for this round
        """
        if round_id != self.plot_round_id:
            self.plot_round_id = round_id
            self.plot_algs_done = set()

        self.plot_algs_done.add(alg_name)

        if self.plot_algs_done >= set(self.algs.keys()):
            self.plot_regression_metrics_evolution(not self.single_cluster)
            self.plot_predictions_comparison(round_id)

    def plot_predictions_comparison(self, round_id: int) -> None:
        """
        Plots the real series against every time-series algorithm's prediction
        for this round, all on the same chart.
        """
        if not getattr(self, "plots_enabled", True):
            return
        try:
            role = self.current_role()

            predictions_dir = self.results_dir / "predictions"
            predictions_path = predictions_dir / "predictions.csv"

            if not predictions_path.exists():
                return

            df = pd.read_csv(predictions_path)
            df_round = df[df["round"] == round_id]

            if df_round.empty:
                return

            fig, ax = plt.subplots(figsize=(10, 4))

            first_alg = df_round["alg"].iloc[0]
            y_true = df_round[df_round["alg"] == first_alg].sort_values("step")["y_true"]
            ax.plot(y_true.values, label="Actual", linewidth=2, color="black")

            for alg_name, group in df_round.groupby("alg"):
                group = group.sort_values("step")
                ax.plot(group["y_pred"].values, label=alg_name, linewidth=1.2, linestyle="--")

            ax.set_title(f" - {role} {self.name} - Level {self.leader_level}] Actual vs Predicted — Round {round_id}")
            ax.set_xlabel("Time step (test)")
            ax.set_ylabel("Value")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()

            out_path = predictions_dir / f"predictions_comparison_round{round_id}.png"
            fig.savefig(out_path, dpi=100)
            plt.close(fig)

        except Exception as e:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Failed to generate predictions comparison plot: {e!r}")

    @property
    def global_results_dir(self) -> Path:
        """
        Shared directory for cross-node global metrics, outside any single
        node's own folder.
        """
        d = self.node_dir.parent.parent / "global_results"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def reset_global_results(self) -> None:
        """
        Clears this run's shared cross-node global_results directory before a
        fresh experiment starts.
        """
        import shutil

        d = self.node_dir.parent.parent / "global_results"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    def _to_df(self, X, y) -> pd.DataFrame:
        """
        Flattens supervised windows into a table: one column per
        (lag, variable) pair, plus the target.
        """
        if X.ndim == 3:
            n_samples, lookback, n_features = X.shape
            X_flat = X.reshape(n_samples, lookback * n_features)
            cols = [f"t{-lookback + t + 1}_f{f}" for t in range(lookback) for f in range(n_features)]
            df = pd.DataFrame(X_flat, columns=cols)
        else:
            df = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()

        df[self.target] = np.asarray(y).ravel()
        return df

    def save_round_batch_snapshot(self, round_id: int, participated: bool) -> None:
        """
        Stores the windows this node trained and was tested on in this round
        (the same arrays used by the algorithms, not recomputed). The training
        data is only stored when the node took part in the round; the test
        windows are stored every round, since they move with walk-forward testing.
        """
        round_dir = self.node_dir / "round_batch"
        round_dir.mkdir(parents=True, exist_ok=True)

        already_saved = False
        status_path = round_dir / "status.json"
        if status_path.exists():
            with open(status_path) as f:
                prev = json.load(f)
            already_saved = prev.get("round_id") == round_id and prev.get("participated", False)

        if participated and self.last_supervised_train is not None:
            X_batch, y_batch = self.last_supervised_train
            df_batch = self._to_df(X_batch, y_batch)

            # This round's new data, for models trained continually (CentLSTM)
            df_batch.to_csv(round_dir / "batch.csv", index=False)

            # Cumulative history, for models refitted from scratch every round (Cent)
            accumulated_path = round_dir / "accumulated.csv"
            file_exists = accumulated_path.exists()
            if not already_saved:
                df_batch.to_csv(accumulated_path, mode="a", index=False, header=not file_exists)

        if self.X_test is not None and self.y_test is not None:
            df_test = self._to_df(self.X_test, self.y_test)
            df_test.to_csv(round_dir / "test.csv", index=False)

        if not already_saved:
            with open(round_dir / "status.json", "w") as f:
                json.dump({"round_id": round_id, "participated": participated}, f)

    def save_final_summary_table(self) -> None:
        """
        Builds a summary with one row per algorithm: the metrics of the last
        round for every federated algorithm and every centralized baseline.
        """
        final_dir = self.global_results_dir.parent / "final_results"
        final_dir.mkdir(parents=True, exist_ok=True)

        rows = []

        # Federated algorithms: last round per alg, weighted-averaged across leaders
        global_metrics_path = self.global_results_dir / "global_metrics.csv"
        if global_metrics_path.exists():
            df = pd.read_csv(global_metrics_path)
            if not df.empty:
                df_agg = self.weighted_average_by_round(df, ["rmse", "mae", "r2"], weight_col="n_test")
                for alg_name, group in df_agg.groupby("alg"):
                    last_row = group.sort_values("round").iloc[-1]
                    rows.append({
                        "alg": alg_name, "type": "federated",
                        "final_round": int(last_row["round"]),
                        "rmse": last_row.get("rmse"), "mae": last_row.get("mae"), "r2": last_row.get("r2"),
                    })

        # Centralized baselines: last round per alg
        centralized_path = self.global_results_dir / "centralized_per_round_metrics.csv"
        if centralized_path.exists():
            df = pd.read_csv(centralized_path)
            if not df.empty:
                for alg_name, group in df.groupby("alg"):
                    last_row = group.sort_values("round").iloc[-1]
                    rows.append({
                        "alg": alg_name, "type": "centralized",
                        "final_round": int(last_row["round"]),
                        "rmse": last_row.get("rmse"), "mae": last_row.get("mae"), "r2": last_row.get("r2"),
                    })

        if not rows:
            return

        summary_df = pd.DataFrame(rows)
        summary_path = final_dir / "final_summary.csv"
        summary_df.to_csv(summary_path, index=False)

        if self.verbose:
            self.logger.info(f"[{self.name}] Final summary table saved to {summary_path}")