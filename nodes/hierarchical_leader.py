import asyncio

class HierarchicalLeader:
    """
    Recursive N-level coordination over the tree elected for the round
    (leader_election/cluster_election.py). Every node — leaf, intermediate
    leader or root — runs the same method to coordinate its own subtree and
    report the aggregated result up to its immediate leader. A single cluster
    is the tree of depth 1 (the root and all the other nodes as its children).
    """

    async def run_subtree_round(self) -> None:
        """
        Runs one full federated learning round across the tree elected for this
        round, for every enabled algorithm in sequence. Called on the root of the
        round; when the round is over the root asks every node to elect the tree
        of the next round.
        """

        round_id = self.round_number + 1
        role = self.current_role()

        # Stop once the configured number of FL rounds has been reached
        if round_id > self.fl_rounds:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] Reached configured FL rounds={self.fl_rounds}. Stopping.")
            return

        self.logger.info(f"] {'=' * 80}")
        self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] === Starting round {round_id}/{self.fl_rounds} ===")
        self.logger.info(f"] {'=' * 80}")

        any_alg_contributed = False

        # Run one sub-round per algorithm, sequentially
        for alg_name in self.algs:
            if self.verbose:
                self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Starting sub-round (round {round_id}/{self.fl_rounds})")

            # Coordinate the entire tree for this algorithm and collect whether quorum was reached
            contributed = await self.run_subtree_round_for_alg(round_id, alg_name)
            if contributed:
                any_alg_contributed = True
                # Finalize the global model for this algorithm and broadcast it down the tree
                await self.finalize_round_and_report(alg_name, round_id)

        # If no algorithm got any contribution from anywhere in the tree, stop the whole process
        if not any_alg_contributed:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level}] No subtree contributed data this round. Stopping federated learning.")
            return

        self.round_number = round_id

        batch_df, accumulated_df, test_df = self.collect_centralized_training_data(round_id)
        self.run_centralized_comparison(alg_name, round_id, batch_df, accumulated_df, test_df)

        self.plot_regression_metrics_evolution(not self.single_cluster)
        self.ce_save_round_figure(round_id, getattr(self, "ft_epoch", 0))

        # Next round: with elections every_round the tree of the next round is
        # elected first; with elections on_failure the same tree is kept (the
        # baseline protocol has no failure detector, so it is never re-elected)
        if self.round_number < self.fl_rounds:
            if self.ce_reelect_each_round():
                await self.ce_after_round(round_id)
            else:
                self.ce_log(self.ce_key, f"round {round_id + 1} runs on the same tree (elections on_failure)")
                self.spawn_background_task(self.run_subtree_round())
        else:
            self.logger.info(f" - Root {self.name} - Level {self.leader_level}] Reached configured FL rounds={self.fl_rounds}. Stopping.")
            self.save_final_summary_table()
            self.write_completion_marker()

    async def run_subtree_round_for_alg(self, round_id: int, alg_name: str) -> bool:
        """
        Runs local training + subtree coordination for a single algorithm
        """

        # Prevent a parent's retry from spawning a second concurrent run of this round on this node
        if not hasattr(self, "active_rounds"):
            self.active_rounds = set()

        round_key = (round_id, alg_name)

        if round_key in self.active_rounds:
            role = self.current_role()
            if self.verbose:
                self.logger.info(
                    f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] "
                    f"Round {round_id} already in progress on this node; ignoring duplicate 'subtree_round'"
                )
            return False

        try:
            # Only initialize on first sight, never wipe an existing counter here
            self.accumulated_contributions.setdefault(alg_name, 0)
            self.pending_retry_peers.setdefault(alg_name, set())
            # Hard reset: contributors must start empty every fresh round
            self.contributed_this_round[alg_name] = set()

            self.responses_received = 0
            self.contributions_with_data = 0
            self.stats_done_event = asyncio.Event()
            self.peer_aggregation_started = False
            role = self.current_role()

            # Pull this round's batch once per round on this node, shared by every algorithm
            if getattr(self, "last_batch_round_id", None) != round_id:
                self.fetch_next_batch()
                self.last_batch_round_id = round_id
            self.ce_tree_reset(alg_name)
            self.logger.debug(f" - Node {self.name}] round {round_id}: capacity of the round "
                             f"{self.round_capacity():.3f} (base {float(self.capacity or 0):.2f}, "
                             f"{self.current_batch_size()} samples)")

            self.ft_hook("round_start", round_id, alg_name)
            own_batches = None
            try:
                own_update, own_batches = self.ft_local_contribution(alg_name, round_id)
            except Exception as e:
                import traceback
                self.logger.info(
                    f" - {role} {self.name} - Level {self.leader_level} - Alg.{alg_name}] Training raised an exception: "
                    f"{''.join(traceback.format_exception(type(e), e, e.__traceback__))}"
                )
                own_update = None

            participated = own_update is not None
            self.save_round_batch_snapshot(round_id, participated)
            self.ft_hook("after_local_train", round_id, alg_name)

            if own_update is not None:
                # Add this node's own update to the round aggregate (only once, see the guard above)
                await self.algs[alg_name].aggregate_update(own_update)
                self.responses_received += 1
                self.contributions_with_data += 1
                self.accumulated_contributions[alg_name] += 1
                self.ft_note_batches(alg_name, own_batches, [self.name])
                self.ft_checkpoint()
                if self.verbose:
                    self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Aggregated its own local update")
            else:
                if self.verbose:
                    self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] No local data, contributing without own update")

            # Ask every direct child to run its own subtree round
            if self.children:
                payload = {"type": "subtree_round_start", "from": self.name, "round_id": round_id, "alg": alg_name}

                self.responses_expected = self.responses_received + len(self.children)

                if self.verbose:
                    self.logger.info(f"] {'*' * 80}")
                    self.logger.info(
                        f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] "
                        f"Requested contributions from: {sorted(self.children)}"
                    )
                    self.logger.info(f"] {'*' * 80}")

                results = await asyncio.gather(*[
                    self.request_peer(child, payload) for child in list(self.children)
                ])

                reachable = []
                for child, ok in results:
                    if ok:
                        reachable.append(child)
                        self.pending_retry_peers[alg_name].add(child)
                    else:
                        self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Child {child} unreachable, counting as no data")
                        self.responses_expected -= 1
                
            else:
                # Leaf node: nothing to wait for beyond its own contribution
                self.responses_expected = self.responses_received

            self.quorum_needed = self.compute_quorum(self.responses_expected)

            # Don't wait at all if everything expected already arrived
            if self.responses_received >= self.responses_expected:
                self.stats_done_event.set()

            completed = await self.wait_with_countdown(
                self.stats_done_event, self.peer_response_timeout + self.rtt(self.children),
                f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Waiting for cluster responses",
                alg_name
            )
            if not completed and self.verbose:
                self.logger.info(f" - {role} {self.name} - Alg. {alg_name}] Timeout waiting for cluster responses")

            if self.children:
                self.ft_hook("after_aggregation", round_id, alg_name)

            # A still in-flight child will now ignore this retry thanks to the guard
            if self.accumulated_contributions[alg_name] < self.quorum_needed:
                if self.verbose:
                    self.logger.info(
                        f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Quorum NOT reached "
                        f"({self.accumulated_contributions[alg_name]}/{self.quorum_needed}); "
                        f"retrying pending cluster members directly"
                    )
                await self.retry_pending_peers(alg_name, round_id, payload_type="subtree_round_start")

            contributed = self.accumulated_contributions[alg_name] >= self.quorum_needed

            # Root folds the round aggregate into global state elsewhere, nothing to forward
            if self.is_root:
                return contributed

            ft_meta = {}
            if contributed:
                # Extract this round's (own + children) sum, then clear for the next round
                update = self.algs[alg_name].extract_round_aggregate()
                stats = self.algs[alg_name].serialize_update(update) if update is not None else None
                self.algs[alg_name].reset_round_accumulators()
                self.accumulated_contributions[alg_name] = 0
                self.pending_retry_peers[alg_name] = set()
                if self.ft_instrument:
                    ft_meta = self.ft_contribution_meta(alg_name, self.ft_round_batches[alg_name],
                                                        self.ft_round_responders[alg_name])
                    self.ft_clear_round(alg_name)
            else:
                # Keep everything accumulated so far so it carries over to next round
                stats = None
                self.logger.info(
                    f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Quorum still not reached; "
                    f"keeping accumulated contributions, forwarding no contribution this round"
                )

            self.logger.debug(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Forwarding cluster contribution to {self.immediate_leader}")
            payload = {
                "type": "subtree_contribution", "from": self.name,
                "alg": alg_name, "round_id": round_id, "stats": stats,
                "_tree": self.ce_tree_of(alg_name),
            }
            payload.update(ft_meta)
            ok = await self.send_payload_to_peer(self.immediate_leader, payload)
            if ft_meta:
                meta = ft_meta.get("_audit") or ft_meta.get("ft") or {}
                self.ft_log("contribution_sent", round_id=round_id, alg=alg_name, to=self.immediate_leader,
                            ok=ok, batches=meta.get("batches", {}))

            return contributed

        finally:
            # Always release the guard so a future round can run normally
            self.active_rounds.discard(round_key)

    async def finalize_round_and_report(self, alg_name: str, round_id: int) -> None:
        """
        Finalizes the aggregated model into the actual global
        model, distributes it down through the entire tree, and waits for
        the resulting tree-wide evaluation.
        """

        role = self.current_role()
        alg = self.algs[alg_name]

        # Consume the accumulated aggregate (round_terms) and fold it into the algorithm's real global model
        if self.verbose:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Applying global model update")
        alg.complete_aggregation_round()
        self.ft_commit(alg_name, round_id)
        self.ft_hook("after_commit", round_id, alg_name)

        if hasattr(alg, "save_diagnostics"):
            alg.save_diagnostics(self.results_dir, alg_name, round_id=round_id)

        if self.verbose:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Global model update applied")

        # Reset before broadcasting — children may reply almost immediately
        self.reset_eval_tracking()

        # Push the new global model down through the entire tree
        serialized = alg.serialize_global_model(alg.global_model)
        delivered = await self.broadcast_global_update(self.children, alg_name, round_id, serialized)
        if self.ft_fault_tolerant:
            self.eval_expected = delivered
            if self.eval_received >= self.eval_expected:
                self.eval_done_event.set()
        self.ft_round_ctx[alg_name] = None

        await self.evaluate_and_wait_for_subtree(alg_name, round_id, final=True)
        # Regenerate the metrics plot once every algorithm has reported for this round
        self.plot_round_if_complete(round_id, alg_name)

    async def apply_and_propagate_global_update(self, alg_name: str, beta_list: list, round_id: int, msg: dict | None = None) -> None:
        """
        Applies the incoming global update to this node's local algorithm
        instance, and — if this node has children — pushes it further down
        the subtree immediately, so those children can start evaluating in
        parallel while this node prepares its own evaluation.
        """

        # Apply the received global model to this node's local algorithm instance
        # (fault-tolerant protocol: only a strictly newer state version is adopted and forwarded)
        accepted = msg is None or self.ft_on_state_received(alg_name, msg)
        if accepted:
            self.algs[alg_name].deserialize_global_model(beta_list)
        self.round_number = max(self.round_number, round_id)

        role = self.current_role()
        self.logger.debug(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Received global model update from {self.immediate_leader}")

        if self.children:

            # Reset before broadcasting
            self.reset_eval_tracking()

            serialized = self.algs[alg_name].serialize_global_model(self.algs[alg_name].global_model)
            extra = {k: msg[k] for k in ("ft", "_audit") if msg is not None and k in msg} if accepted else None
            delivered = await self.broadcast_global_update(self.children, alg_name, round_id, serialized,
                                                           extra=extra or None)
            if self.ft_fault_tolerant:
                self.eval_expected = delivered
                if self.eval_received >= self.eval_expected:
                    self.eval_done_event.set()

    async def evaluate_and_wait_for_subtree(self, alg_name: str, round_id: int, final: bool = False) -> dict | None:
        """
        Evaluates this node's own local data, waits for every child's
        evaluation report (if this node has children), and returns the
        combined weighted summary.
        """
        role = self.current_role()

        if not self.children:
            # Leaf node: nothing to wait for, just evaluate locally
            if self.use_walkforward_test:
                self.refresh_walkforward_test()
            return self.evaluate_local(alg_name, round_id)

        if self.use_walkforward_test:
            self.refresh_walkforward_test()
        own_metrics = self.evaluate_local(alg_name, round_id)
        if own_metrics is not None:
            self.eval_expected += 1
            self.register_eval_metrics(self.name, own_metrics, alg_name)
            self.eval_received += 1

        if self.eval_expected == 0 or self.eval_received >= self.eval_expected:
            self.eval_done_event.set()

        completed = await self.wait_with_countdown(
            self.eval_done_event, self.peer_response_timeout,
            f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Waiting for cluster evaluation results",
            alg_name
        )
        if not completed:
            self.logger.info(f" - {role} {self.name} - Level {self.leader_level} - Alg. {alg_name}] Timeout waiting for cluster evaluation results")

        return self.report_global_metrics(alg_name, round_id, final=final)

    async def evaluate_and_report_subtree(self, alg_name: str, round_id: int) -> None:
        """
        Evaluates this node's own subtree, then forwards the resulting
        weighted summary up to its immediate leader.
        """

        summary = await self.evaluate_and_wait_for_subtree(alg_name, round_id, final=False)
        self.plot_round_if_complete(round_id, alg_name)

        await self.send_payload_to_peer(self.immediate_leader, {
            "type": "eval_report", "from": self.name,
            "alg": alg_name, "round_id": round_id, "metrics": summary
        })

    async def run_subtree_update_evaluate_report(self, alg_name: str, beta_list: list, round_id: int, msg: dict | None = None) -> None:
        """
        Applies the global model and passes it down the subtree, then evaluates
        the subtree and reports the result to the parent.
        """
        await self.apply_and_propagate_global_update(alg_name, beta_list, round_id, msg=msg)
        await self.evaluate_and_report_subtree(alg_name, round_id)