"""
Fault-tolerance layer for BaseNode.

Two protocols can be selected with `fault_tolerance.protocol` in config.yaml:

baseline   Base protocol, without fault-tolerance mechanisms.
           Only instrumentation is added (event log, batch numbering, commit
           snapshots) so that its behaviour under failures can be measured.

fault_tolerant  Same estimator and message flow, plus:
                * epochs on every message (stale leaders are fenced off),
                * versioned global state + per-node high-water marks (HWM):
                    every batch is incorporated exactly once, and a node keeps the
                    statistics of a batch until it sees it incorporated,
                * heartbeats + timeout-based failure detector,
                * the coordination tree is elected by gossip, cluster by cluster and
                    bottom-up (leader_election/cluster_election.py), at the start and
                    on every membership change (or every round, election: every_round);
                    bids are [state version, capacity term], so a new leader never starts
                    from an older global state,
                * every failure-detector wait adds the round-trip latency of the link
                    it waits on (simulated network), so a far node is not suspected
                    only because it is far,
                * a failed leader is detected by its children (heartbeats + timeout,
                    probe, pre-vote), declared dead in a new membership view (epoch
                    + 1) replicated to all nodes, and every node then re-elects the
                    tree of the round in progress; a node declared dead by mistake or
                    restarted asks to rejoin and is readmitted at the next election,
                * strict-majority quorum over responding nodes,
                * optional crash-recovery persistence of the node state.
"""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import random
import time

# sentinel: ft_local_contribution trains itself unless the update is passed in
_TRAIN = object()

import numpy as np

from fault_tolerance.events import EventLog
from fault_tolerance.injector import FaultInjector, load_scenario
from fault_tolerance.pending import PendingStore, merge_batches, overlaps_hwm, gaps_hwm

DEFAULT_FT_CFG = {
    "protocol": "baseline",       # baseline | fault_tolerant
    "instrument": False,          # event log + data audit (forced on when faults are injected)
    "heartbeat_interval": 1.0,    # s between heartbeats sent by a coordinator
    "leader_timeout": 6.0,        # s of silence before suspecting the coordinator
    "timeout_jitter": 0.5,        # each node waits leader_timeout * (1 + jitter * u), u ~ U(0,1)
    "probe_timeout": 2.0,         # s to wait for a ping/pong or pre-vote answers
    "unreachable_backoff": 10.0,  # s during which a peer that refused a connection is not retried
    "connect_attempts": 2,        # connection attempts per send
    "persist_state": True,        # crash-recovery: keep pending stats/state on disk
    "max_quorum_retries": 30,     # consecutive failed rounds before the coordinator gives up
    "plots": True,                # per-round matplotlib plots (slow; disable for experiment batches)
}

FT_CONTROL_TYPES = {
    "heartbeat", "ping", "pong", "prevote", "prevote_ack", "membership_update",
    "membership_request", "rejoin_request", "epoch_notice",
}

FT_FENCED_TYPES = {
    "subtree_round_start", "subtree_contribution", "global_update_broadcast",
    "eval_report", "heartbeat",
}

def alg_slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


def is_exactly_once(alg) -> bool:
    """
    True for algorithms whose updates are additive statistics (FedDeltaVAR).
    """
    gt = getattr(alg, "global_terms", None)
    return isinstance(gt, dict) and "P_inv" in gt


class FaultTolerantNode:
    # safe defaults, so code paths that run before ft_init() never break
    ft_fault_tolerant = False
    ft_instrument = False
    ft_events = None
    injector = None
    batch_fetch_id = 0
    ft_epoch = 0
    plots_enabled = True
    gossip_rounds_cfg = 3

    # ================================================================== setup
    def ft_init(self, ft_cfg: dict | None, n_total: int, branching_factors: list, run_seed: int) -> None:
        cfg = dict(DEFAULT_FT_CFG)
        cfg.update(ft_cfg or {})
        self.ft_cfg = cfg
        self.ft_protocol = str(cfg["protocol"]).lower()
        if self.ft_protocol not in ("baseline", "fault_tolerant"):
            raise ValueError(f"fault_tolerance.protocol must be baseline|fault_tolerant, got {self.ft_protocol}")
        self.ft_fault_tolerant = self.ft_protocol == "fault_tolerant"
        self.plots_enabled = bool(cfg.get("plots", True))

        self.ft_scenario = load_scenario(os.environ.get("FEDDELTA_FAULT_SCENARIO"))
        self.ft_instrument = bool(cfg["instrument"]) or self.ft_fault_tolerant or bool(self.ft_scenario["faults"])

        self.n_total = int(n_total)
        self.majority = self.n_total // 2 + 1
        self.branching_factors = list(branching_factors or [])
        self.run_seed = int(run_seed)
        self.ft_restarted = os.environ.get("FEDDELTA_RESTART") == "1"
        self.ft_rng = random.Random(f"{run_seed}-{self.name}-ft")

        self.ft_dir = self.node_dir.parent.parent / "ft"
        if self.ft_instrument:
            self.ft_dir.mkdir(parents=True, exist_ok=True)
        self.ft_events = EventLog(self.ft_dir / "events" / f"{self.name}.csv", self.name) if self.ft_instrument else None
        self.injector = FaultInjector(self, self.ft_scenario, self.ft_dir, self.run_seed, self.n_total)

        # replicated protocol state
        self.ft_epoch = 0
        self.ft_state = {a: {"version": 0, "hwm": {}, "round": 0, "commit_id": None} for a in self.algs}
        self.ft_audit = {a: {} for a in self.algs}          # node -> list of incorporated seqs (multiset)
        self.ft_pending = {a: PendingStore() for a, alg in self.algs.items() if is_exactly_once(alg)}
        self.ft_round_batches = {a: {} for a in self.algs}  # what this node aggregated in the current round
        self.ft_round_responders = {a: set() for a in self.algs}
        self.ft_round_hwm = {a: {} for a in self.algs}
        self.ft_round_ctx = {a: None for a in self.algs}    # (round_id, epoch) being aggregated
        self.ft_children_expected = {a: 0 for a in self.algs}
        self.ft_children_received = {a: set() for a in self.algs}
        self.batch_fetch_id = 0
        self.unreachable_until: dict[str, float] = {}
        self._stale_notified: dict[str, float] = {}
        self._pings: dict[str, asyncio.Future] = {}
        self._prevotes: dict[str, dict] = {}
        self._last_contact: dict[str, float] = {}
        self.ft_finished_flag = False

        # membership view (replicated): nodes declared dead ("demoted" is always empty,
        # kept so that saved states keep the same format)
        self.membership = {"epoch": 0, "dead": set(), "demoted": set()}
        self.last_parent_contact = time.time()
        self.ft_evicted = False
        self.root_loop_running = False
        self._suspect_task_running = False
        self.ft_silent_until_epoch = -1   # restarted coordinators stay silent until membership moves on

        if self.ft_fault_tolerant:
            # Retry an unreachable peer only briefly on each send
            self.connect_attempts = int(cfg["connect_attempts"])

        if self.ft_restarted:
            self.ft_restore()

        self.ft_log("node_start", restarted=self.ft_restarted, protocol=self.ft_protocol,
                    scenario=self.ft_scenario.get("name"),
                    parent=getattr(self, "immediate_leader", None),
                    children=list(getattr(self, "children", []) or []),
                    is_root=bool(getattr(self, "is_root", False)))

    def ft_start_background(self) -> None:
        """
        Starts heartbeat and failure-detector loops (fault-tolerant protocol only).
        """
        if not self.ft_fault_tolerant:
            return
        self.spawn_background_task(self.ft_heartbeat_loop())
        self.spawn_background_task(self.ft_watchdog_loop())
        if self.ft_restarted:
            self.spawn_background_task(self.ft_restart_rejoin())

    # ================================================================ helpers
    def ft_log(self, event: str, round_id=None, alg=None, **detail) -> None:
        if self.ft_events is not None:
            self.ft_events.log(event, round_id=round_id, epoch=self.ft_epoch, alg=alg, **detail)

    def ft_hook(self, point: str, round_id, alg_name=None) -> None:
        if getattr(self, "injector", None) is not None and self.injector.enabled:
            self.injector.hook(point, round_id, alg_name)

    def ft_committed_round(self) -> int:
        if not hasattr(self, "ft_state"):
            return int(getattr(self, "round_number", 0))
        return min((st["round"] for st in self.ft_state.values()), default=0)

    def ft_round_ref(self) -> int:
        return self.ft_committed_round() + 1

    def ft_version_total(self) -> int:
        return int(sum(st["version"] for st in self.ft_state.values()))

    def ft_timeout(self) -> float:
        c = self.ft_cfg
        return float(c["leader_timeout"]) * (1.0 + float(c["timeout_jitter"]) * self.ft_rng.random())

    def ft_done(self) -> bool:
        return self.ft_finished_flag or self.ft_committed_round() >= self.fl_rounds

    def ft_quorum_needed(self) -> int:
        return self.majority

    @staticmethod
    def _payload_size(payload: dict) -> int:
        """
        Bytes of a message as the protocol needs it: instrumentation (_audit) and the
        inverses kept only for the solver diagnostics (beta._diag) are not counted.
        """
        if "_audit" in payload or "_tree" in payload:
            # _tree: parent of every node of the subtree, carried only to draw the tree of each round
            payload = {k: v for k, v in payload.items() if k not in ("_audit", "_tree")}
        beta = payload.get("beta")
        if isinstance(beta, dict) and "_diag" in beta:
            payload = dict(payload, beta={k: v for k, v in beta.items() if k != "_diag"})
        return len(json.dumps(payload).encode("utf-8"))

    # ============================================================ persistence
    def ft_checkpoint(self) -> None:
        """Writes what this node still holds (audit) and, if enabled, its state."""
        if not self.ft_instrument:
            return
        held = {}
        for a in self.algs:
            held[a] = {
                # own batches kept for re-sending (fault-tolerant protocol)
                "pending": self.ft_pending[a].seqs() if a in self.ft_pending else [],
                # batches sitting in this node's round accumulators (aggregated, not yet forwarded/committed)
                "accumulated": {k: list(v) for k, v in self.ft_round_batches[a].items()},
            }
        d = self.ft_dir / "held"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{self.name}.json.tmp"
        with open(tmp, "w") as f:
            json.dump({"t": time.time(), "held": held}, f)
        os.replace(tmp, d / f"{self.name}.json")
        if self.ft_fault_tolerant and self.ft_cfg.get("persist_state", True):
            self.ft_persist()

    def ft_persist(self) -> None:
        if not (self.ft_fault_tolerant and self.ft_cfg.get("persist_state", True)):
            return
        algs_state = {}
        for a, alg in self.algs.items():
            if is_exactly_once(alg):
                algs_state[a] = {
                    "global": alg.serialize_global_model(alg.global_model) if alg.global_terms.get("P") is not None else None,
                    "local_terms": getattr(alg, "local_terms", None),
                    "last_local_round": getattr(alg, "last_local_round", None),
                }
        state = {
            "epoch": self.ft_epoch,
            "membership": self.membership,
            "ft_state": self.ft_state,
            "ft_audit": self.ft_audit,
            "pending": {a: p.to_state() for a, p in self.ft_pending.items()},
            "algs": algs_state,
            "round_batch": getattr(self, "round_batch", None),
            "round_val_chunk": getattr(self, "round_val_chunk", None),
            "batch_consumed": getattr(self, "batch_consumed", True),
            "last_batch_round_id": getattr(self, "last_batch_round_id", None),
            "batch_fetch_id": self.batch_fetch_id,
            "chain": getattr(self, "_ft_chain", None),
            "active": getattr(self, "active", True),
            "round_number": getattr(self, "round_number", 0),
            # roles of the round in progress, as elected (cluster_election.py)
            "ce": {
                "key": getattr(self, "ce_key", None),
                "children": list(getattr(self, "children", []) or []),
                "immediate_leader": getattr(self, "immediate_leader", None),
                "is_root": bool(getattr(self, "is_root", False)),
                "leader_level": int(getattr(self, "leader_level", 0) or 0),
                "won": list(getattr(self, "ce_won", []) or []),
                "lost": getattr(self, "ce_lost", None),
                "leaders": dict(getattr(self, "ce_leaders", {}) or {}),
                "prev_leaders": dict(getattr(self, "ce_prev_leaders", {}) or {}),
                "prev_cands": {k: sorted(v) for k, v in (getattr(self, "ce_prev_cands", {}) or {}).items()},
            },
        }
        d = self.ft_dir / "state"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{self.name}.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(state, f)
        os.replace(tmp, d / f"{self.name}.pkl")

    def ft_restore(self) -> None:
        path = self.ft_dir / "state" / f"{self.name}.pkl"
        if not path.exists():
            return
        with open(path, "rb") as f:
            st = pickle.load(f)
        self.ft_epoch = st["epoch"]
        self.membership = st["membership"]
        self.ft_state = st["ft_state"]
        self.ft_audit = st["ft_audit"]
        self.ft_pending = {a: PendingStore.from_state(s) for a, s in st["pending"].items()}
        for a, s in st["algs"].items():
            alg = self.algs.get(a)
            if alg is None:
                continue
            if s["global"] is not None:
                alg.deserialize_global_model(s["global"])
            if s["local_terms"] is not None:
                alg.local_terms = s["local_terms"]
            alg.last_local_round = s["last_local_round"]
        self.round_batch = st["round_batch"]
        self.round_val_chunk = st["round_val_chunk"]
        self.batch_consumed = st["batch_consumed"]
        self.last_batch_round_id = st["last_batch_round_id"]
        self.batch_fetch_id = st["batch_fetch_id"]
        if st.get("chain") is not None:
            self._ft_chain = st["chain"]
        self.active = st["active"]
        self.round_number = st["round_number"]
        ce = st.get("ce") or {}
        if ce.get("key") is not None:
            self.children = list(ce["children"])
            self.immediate_leader = ce["immediate_leader"]
            self.is_root = bool(ce["is_root"])
            self.leader_level = int(ce["leader_level"])
            self._ce_restored = ce        # applied by ce_init (cluster_election.py)
        self.ft_evicted = self.name in self.membership["dead"]
        # stay silent as a coordinator: if this node was a leader, its children must
        # detect the crash and declare it dead, which starts a new election
        self.ft_silent_until_epoch = self.ft_epoch

    # ======================================================= batches & audit
    def ft_on_new_batch(self) -> None:
        self.batch_fetch_id += 1

    async def ft_local_contribution_async(self, alg_name: str, round_id: int, hwm: dict | None = None):
        """
        As ft_local_contribution, but the local training runs in a worker thread, so that
        the event loop keeps answering heartbeats and probes while a slow model (e.g. a
        recurrent network on CPU) trains: a busy node must not look dead.
        """
        update = await asyncio.to_thread(self.train_local, alg_name, round_id)
        return self.ft_local_contribution(alg_name, round_id, hwm, update=update)

    def ft_local_contribution(self, alg_name: str, round_id: int, hwm: dict | None = None,
                              update=_TRAIN):
        """
        Runs local training and returns (update, batches) to contribute.
        baseline       : this round's fresh update only
        fault-tolerant : the sum of every batch the requester has not incorporated yet (HWM)
        `update` is given when the training already ran (ft_local_contribution_async).
        """
        if update is _TRAIN:
            update = self.train_local(alg_name, round_id)

        if not self.ft_instrument or alg_name not in self.ft_pending:
            return update, None

        store = self.ft_pending[alg_name]
        if update is not None:
            seq, is_new = store.add(self.batch_fetch_id, round_id, update)
            if is_new:
                self._ft_save_batch(alg_name, seq)
                self.ft_log("batch_created", round_id=round_id, alg=alg_name, seq=seq, n_rows=int(update[3]))

        if not self.ft_fault_tolerant:
            if update is None:
                return None, None
            seq = store.fetch_to_seq[self.batch_fetch_id]
            store.drop([seq])          # the baseline protocol keeps nothing once handed off
            return update, {self.name: [seq]}

        # exclude (do not delete) what the requester's state already contains: if that
        # state ends up on an orphaned branch, the batches are still here to be re-sent
        min_seq = int((hwm or {}).get(self.name, 0)) + 1
        agg, seqs = store.aggregate(min_seq=min_seq)
        self.ft_checkpoint()
        if agg is None:
            return None, None
        return agg, {self.name: seqs}

    def _ft_save_batch(self, alg_name: str, seq: int) -> None:
        if getattr(self, "last_supervised_train", None) is None:
            return
        X, y = self.last_supervised_train
        X = np.asarray(X, dtype=float)
        if X.ndim == 3:
            X = X.reshape(X.shape[0], -1)
        d = self.ft_dir / "batches" / alg_slug(alg_name)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{self.name}_{seq:05d}.npz", X=X, y=np.asarray(y, dtype=float))

    GC_DEPTH = 2   # successors a state needs on our adopted chain before its batches are deleted

    def _ft_track_chain(self, alg_name: str, commit_id, base, round_id=None) -> None:
        """Garbage-collects own pending batches that are buried under GC_DEPTH successor states."""
        if alg_name not in self.ft_pending:
            return
        if not hasattr(self, "_ft_chain"):
            self._ft_chain = {a: [] for a in self.algs}
        chain = self._ft_chain[alg_name]
        hwm_self = int(self.ft_state[alg_name]["hwm"].get(self.name, 0))
        if chain and chain[-1][0] == base:
            chain.append((commit_id, hwm_self))
        else:
            chain[:] = [(commit_id, hwm_self)]      # switched branch: start counting again
        if len(chain) > self.GC_DEPTH:
            safe_upto = chain[-1 - self.GC_DEPTH][1]
            dropped = self.ft_pending[alg_name].drop_upto(safe_upto)
            if dropped:
                self.ft_log("batch_confirmed", round_id=round_id, alg=alg_name, seqs=dropped, via="gc")
            del chain[:-self.GC_DEPTH - 1]

    def ft_note_batches(self, alg_name: str, batches: dict | None, responders=None) -> None:
        if not self.ft_instrument:
            return
        merge_batches(self.ft_round_batches[alg_name], batches)
        if responders:
            self.ft_round_responders[alg_name].update(responders)

    def ft_clear_round(self, alg_name: str) -> None:
        self.ft_round_batches[alg_name] = {}
        self.ft_round_responders[alg_name] = set()
        if self.ft_instrument:
            self.ft_checkpoint()

    def ft_contribution_meta(self, alg_name: str, batches: dict | None, responders) -> dict:
        """
        Metadata attached to a contribution. Counted in the message size only when
        the fault-tolerant protocol actually needs it on the wire.
        """
        meta = {"batches": batches or {}, "responders": sorted(responders or [])}
        return {"ft": meta} if self.ft_fault_tolerant else {"_audit": meta}

    @staticmethod
    def ft_meta_of(msg: dict) -> dict:
        return msg.get("ft") or (msg.get("_audit") or {}).get("ft") or (msg.get("_audit") or {})

    # ================================================================ commit
    def ft_commit(self, alg_name: str, round_id: int) -> None:
        """Bookkeeping right after alg.complete_aggregation_round()."""
        if not self.ft_instrument:
            return
        alg = self.algs[alg_name]
        st = self.ft_state[alg_name]
        base_commit = st["commit_id"]
        st["version"] += 1
        st["round"] = max(int(st["round"]), int(round_id))
        batches = self.ft_round_batches[alg_name]
        for node, seqs in batches.items():
            if seqs:
                st["hwm"][node] = max(int(st["hwm"].get(node, 0)), max(int(s) for s in seqs))
        st["commit_id"] = f"{self.name}:{self.ft_epoch}:{st['version']}"
        st["base"] = base_commit
        merge_batches(self.ft_audit[alg_name], batches)
        if self.ft_fault_tolerant:
            self._ft_track_chain(alg_name, st["commit_id"], base_commit, round_id)

        # NB: the committer does NOT drop its own pending batches here. If it is deposed
        # right after committing (e.g. it froze), the new coordinator may never see this
        # state; the batches are dropped later, when an HWM that covers them comes back
        # in a round request (its own next round, or the next coordinator's).

        self.ft_log("commit", round_id=round_id, alg=alg_name, version=st["version"],
                    commit_id=st["commit_id"], base=base_commit, batches=batches,
                    responders=len(self.ft_round_responders[alg_name]))
        if is_exactly_once(alg) and alg.global_model is not None:
            d = self.ft_dir / "commits" / alg_slug(alg_name)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                d / f"{st['commit_id'].replace(':', '_')}.npz",
                W=np.asarray(alg.global_model, dtype=float),
                meta=json.dumps({"commit_id": st["commit_id"], "version": st["version"], "round": round_id,
                                 "epoch": self.ft_epoch, "committer": self.name, "t": time.time(),
                                 "incorporated": self.ft_audit[alg_name], "hwm": st["hwm"]}),
            )
        self.ft_round_batches[alg_name] = {}
        self.ft_round_responders[alg_name] = set()
        self.ft_checkpoint()

    def ft_state_payload(self, alg_name: str) -> dict:
        """Fields added to a global_update_broadcast."""
        if not self.ft_instrument:
            return {}
        st = self.ft_state[alg_name]
        meta = {"version": st["version"], "hwm": st["hwm"], "round": st["round"],
                "commit_id": st["commit_id"], "base": st.get("base")}
        audit = {"incorporated": self.ft_audit[alg_name]}
        if self.ft_fault_tolerant:
            return {"ft": meta, "_audit": audit}
        audit["ft"] = meta
        return {"_audit": audit}

    def ft_on_state_received(self, alg_name: str, msg: dict) -> bool:
        """Returns True if the incoming global state must be adopted."""
        if not self.ft_instrument:
            return True
        meta = msg.get("ft") or (msg.get("_audit") or {}).get("ft")
        if meta is None:
            return True
        st = self.ft_state[alg_name]
        if self.ft_fault_tolerant and int(meta["version"]) <= int(st["version"]):
            self.ft_log("state_ignored", round_id=meta.get("round"), alg=alg_name,
                        version=meta["version"], own_version=st["version"], sender=msg.get("from"))
            return False
        self.ft_state[alg_name] = {"version": int(meta["version"]), "round": int(meta["round"]),
                                   "hwm": {k: int(v) for k, v in meta["hwm"].items()},
                                   "commit_id": meta.get("commit_id"), "base": meta.get("base")}
        inc = (msg.get("_audit") or {}).get("incorporated")
        if inc is not None:
            self.ft_audit[alg_name] = {k: list(v) for k, v in inc.items()}
        if self.ft_fault_tolerant:
            self._ft_track_chain(alg_name, meta.get("commit_id"), meta.get("base"), meta.get("round"))
        self.ft_log("state_adopted", round_id=meta.get("round"), alg=alg_name,
                    version=meta["version"], sender=msg.get("from"), commit_id=meta.get("commit_id"))
        self.ft_checkpoint()
        return True

    # ============================================================ networking
    def ft_before_send(self, target: str, payload: dict) -> str | None:
        """
        Returns None to send normally, "blocked" to fail the send (unreachable),
        or "dropped" to pretend it was sent (silent message loss).
        """
        if self.ft_fault_tolerant:
            payload.setdefault("epoch", self.ft_epoch)
        if self.injector is not None and self.injector.enabled:
            if self.injector.link_blocked(self.name, target, self.ft_round_ref()):
                return "blocked"
        if self.ft_fault_tolerant:
            until = self.unreachable_until.get(target)
            if until is not None and time.time() < until:
                return "blocked"
        if self.injector is not None and self.injector.enabled and self.injector.drop_message(payload.get("type", "")):
            self.ft_log("message_dropped", type=payload.get("type"), to=target)
            return "dropped"
        return None

    def ft_mark_unreachable(self, target: str) -> None:
        if self.ft_fault_tolerant:
            self.unreachable_until[target] = time.time() + float(self.ft_cfg["unreachable_backoff"])

    # ============================================================== dispatch
    async def ft_filter_message(self, msg: dict) -> bool:
        """
        Called first by BaseNode.dispatch. Returns False when the message was
        consumed here (control message) or must be discarded (stale epoch).
        """
        if not hasattr(self, "_last_contact"):
            return True
        sender = msg.get("from")
        mtype = msg.get("type")
        if sender is not None:
            self._last_contact[sender] = time.time()
            self.unreachable_until.pop(sender, None)

        if not self.ft_fault_tolerant:
            return True

        epoch = msg.get("epoch")
        if mtype in FT_CONTROL_TYPES:
            await self._ft_handle_control(msg)
            return False

        if epoch is not None and mtype in FT_FENCED_TYPES:
            if epoch < self.ft_epoch:
                self.ft_log("stale_message", type=mtype, sender=sender, msg_epoch=epoch)
                await self._ft_notify_stale(sender)
                return False
            if epoch > self.ft_epoch:
                # our membership view is outdated: fetch it, drop this message
                self.spawn_background_task(self._ft_send_safe(sender, {
                    "type": "membership_request", "from": self.name}))
                return False

        # contact tracking for the failure detector
        if sender is not None and sender == self.immediate_leader:
            self.last_parent_contact = time.time()
        return True

    async def _ft_notify_stale(self, target: str) -> None:
        if target is None:
            return
        now = time.time()
        if now - self._stale_notified.get(target, 0) < 2.0:
            return
        self._stale_notified[target] = now

        payload = {"type": "epoch_notice", "from": self.name, "epoch": self.ft_epoch,
            "leader": None, "membership": self._ft_membership_wire()}
        
        self.spawn_background_task(self._ft_send_safe(target, payload))

    async def _ft_send_safe(self, target: str, payload: dict) -> bool:
        try:
            return await self.send_payload_to_peer(target, payload)
        except Exception:
            return False

    async def _ft_handle_control(self, msg: dict) -> None:
        mtype = msg["type"]
        sender = msg.get("from")
        if mtype == "ping":
            silent = self.ft_evicted or self.ft_epoch <= self.ft_silent_until_epoch
            await self._ft_send_safe(sender, {
                "type": "pong", "from": self.name, "nonce": msg.get("nonce"),
                # alive is not enough: a restarted or confused node may answer pings
                # without coordinating anything
                "children": [] if silent else (self.ce_current_children() if hasattr(self, "ce_current_children")
                                               else list(getattr(self, "children", []) or [])),
            })
        elif mtype == "pong":
            fut = self._pings.pop(msg.get("nonce"), None)
            if fut is not None and not fut.done():
                fut.set_result(msg)
        elif mtype == "heartbeat":
            await self._ft_on_heartbeat(msg)
        elif mtype == "prevote":
            granted = self._ft_prevote_decision(msg.get("suspect"))
            await self._ft_send_safe(sender, {"type": "prevote_ack", "from": self.name,
                                              "nonce": msg.get("nonce"), "granted": granted})
        elif mtype == "prevote_ack":
            box = self._prevotes.get(msg.get("nonce"))
            if box is not None:
                box["answers"][sender] = bool(msg.get("granted"))
                if box["answers"] and sum(box["answers"].values()) + 1 >= box["needed"]:
                    if not box["event"].is_set():
                        box["event"].set()
        elif mtype == "membership_update":
            self.ft_adopt_membership(msg["membership"], source=sender)
        elif mtype == "membership_request":
            await self._ft_send_safe(sender, {"type": "membership_update", "from": self.name,
                                                "membership": self._ft_membership_wire()})
        elif mtype == "rejoin_request":
            await self._ft_on_rejoin_request(sender)
        elif mtype == "epoch_notice":
            if msg.get("membership"):
                self.ft_adopt_membership(msg["membership"], source=sender)

    # =============================================================== probing
    async def ft_probe(self, target: str, require: str | None = None) -> bool:
        """
        Application-level ping: a frozen process accepts TCP but never answers.
        require="leader"     -> also require that the target still acts as flat leader
        require="parent_of:X" -> also require that the target still coordinates X
        """
        nonce = f"{self.name}-{time.time():.6f}-{self.ft_rng.random():.6f}"
        fut = asyncio.get_running_loop().create_future()
        self._pings[nonce] = fut
        ok = await self._ft_send_safe(target, {"type": "ping", "from": self.name, "nonce": nonce})
        alive = False
        coordinating = None
        if ok:
            try:
                # round trip over the simulated link included
                pong = await asyncio.wait_for(fut, timeout=float(self.ft_cfg["probe_timeout"])
                                              + 2.0 * self.link_latency(target))
                alive = True
                if require and require.startswith("parent_of:"):
                    coordinating = require.split(":", 1)[1] in (pong.get("children") or [])
            except asyncio.TimeoutError:
                alive = False
        self._pings.pop(nonce, None)
        self.ft_log("probe", target=target, alive=alive, coordinating=coordinating,
                    rtt_ms=round(2000 * self.link_latency(target), 3))
        return alive and coordinating is not False

    def _ft_prevote_decision(self, suspect: str | None) -> bool:
        """Grant unless this node heard from the suspect very recently."""
        if suspect is None:
            return True
        last = self._last_contact.get(suspect, 0.0)
        return (time.time() - last) > 0.5 * float(self.ft_cfg["leader_timeout"])

    async def ft_prevote(self, suspect: str | None, voters: list[str]) -> bool:
        """
        Pre-vote (as in Raft): before changing the epoch, make sure a strict
        majority of `voters` (this node included) also lost contact with the
        suspect. Protects against an isolated node disrupting a healthy system.
        """
        voters = [v for v in voters if v not in (self.name, suspect)]
        needed = (len(voters) + 1) // 2 + 1
        if needed <= 1:
            self.ft_log("prevote", target=suspect, granted=1, needed=needed, voters=0)
            return True
        nonce = f"pv-{self.name}-{time.time():.6f}-{self.ft_rng.random():.6f}"
        box = {"answers": {}, "needed": needed, "event": asyncio.Event()}
        self._prevotes[nonce] = box
        await asyncio.gather(*[self._ft_send_safe(v, {"type": "prevote", "from": self.name,
                                                      "nonce": nonce, "suspect": suspect}) for v in voters])
        try:
            await asyncio.wait_for(box["event"].wait(),
                                   timeout=float(self.ft_cfg["probe_timeout"]) + self.rtt(voters))
        except asyncio.TimeoutError:
            pass
        self._prevotes.pop(nonce, None)
        granted = sum(box["answers"].values()) + 1
        self.ft_log("prevote", target=suspect, granted=granted, needed=needed,
                    voters=len(voters), answers=len(box["answers"]))
        return granted >= needed

    # ============================================================ heartbeats
    async def ft_heartbeat_loop(self) -> None:
        interval = float(self.ft_cfg["heartbeat_interval"])
        while True:
            await asyncio.sleep(interval)
            try:
                if self.ft_evicted or self.ft_epoch <= self.ft_silent_until_epoch:
                    continue
                # while still electing the upper levels, also keep alive the members of
                # the clusters already won (they already watch this node as their parent)
                targets = (self.ce_current_children() if hasattr(self, "ce_current_children")
                            else list(self.children))
                if not targets:
                    continue
                payload = {"type": "heartbeat", "from": self.name, "epoch": self.ft_epoch,
                           "round_id": self.ft_round_ref()}
                await asyncio.gather(*[self._ft_send_safe(t, dict(payload)) for t in targets])
            except Exception as e:  # never let the loop die
                self.logger.info(f"[{self.name}] heartbeat loop error: {e!r}")

    async def _ft_on_heartbeat(self, msg: dict) -> None:
        sender = msg.get("from")
        epoch = int(msg.get("epoch", 0))
        if epoch < self.ft_epoch:
            await self._ft_notify_stale(sender)
            return
        if epoch > self.ft_epoch:
            await self._ft_send_safe(sender, {"type": "membership_request", "from": self.name})
            return
        if sender == self.immediate_leader:
            self.last_parent_contact = time.time()

    # ========================================================= failure watch
    async def ft_watchdog_loop(self) -> None:
        # grace period: let the first election / first round start
        await asyncio.sleep(2.0 * float(self.ft_cfg["leader_timeout"]))
        threshold = self.ft_timeout()
        while True:
            await asyncio.sleep(0.25)
            try:
                if self.ft_done():
                    continue
                now = time.time()
                # Anti-entropy: a node whose committed round has not advanced for a long time
                # asks a few random peers for the current membership view. A node that was disconnected
                # while it was declared dead never received that declaration (it is not sent to
                # dead nodes); this is how it learns it, and then asks to be readmitted. A stale
                # coordinator learns the newer epoch the same way and steps aside.
                cr = self.ft_committed_round()
                if cr != getattr(self, "_ae_round", None):
                    self._ae_round, self._ae_since = cr, now
                elif cr >= 1 and now - self._ae_since > 3.0 * threshold and \
                        now - getattr(self, "_ae_last_pull", 0.0) > threshold:
                    # a few random peers are enough: any of them with a newer view answers it
                    self._ae_last_pull = now
                    if not hasattr(self, "_ae_rng"):
                        self._ae_rng = random.Random(f"{self.name}-membership-pull")
                    targets = self._ae_rng.sample(list(self.peers), min(3, len(self.peers)))
                    self.ft_log("membership_pull", round_id=cr + 1, stalled_s=round(now - self._ae_since, 1),
                                targets=targets)
                    for t in targets:
                        self.spawn_background_task(self._ft_send_safe(t, {"type": "membership_request",
                                                                          "from": self.name}))
                # during an election there is no parent yet: the election has its own timeouts
                if self.ft_evicted or self.is_root or self.immediate_leader is None \
                        or not getattr(self, "ce_ready", True):
                    continue
                # timeout of the detector + round trip of the link to the parent
                limit = threshold + self.rtt([self.immediate_leader])
                if now - self.last_parent_contact > limit and not self._suspect_task_running:
                    self.ft_log("suspect", target=self.immediate_leader, silence=round(now - self.last_parent_contact, 3),
                                limit=round(limit, 3), rtt_ms=round(1000 * self.rtt([self.immediate_leader]), 3))
                    self.spawn_background_task(self.ft_handle_parent_suspected(self.immediate_leader))
                    threshold = self.ft_timeout()

            except Exception as e:
                self.logger.info(f"[{self.name}] watchdog error: {e!r}")

    def _ft_membership_wire(self) -> dict:
        return {"epoch": self.membership["epoch"], "dead": sorted(self.membership["dead"]),
                "demoted": sorted(self.membership["demoted"])}

    def _ft_wake_waiters(self) -> None:
        for ev_name in ("stats_done_event", "eval_done_event"):
            ev = getattr(self, ev_name, None)
            if ev is not None:
                ev.set()

    @staticmethod
    def _ft_membership_order(m: dict) -> tuple:
        # equal epochs can only come from concurrent changes: every node picks the same one
        return (int(m["epoch"]), json.dumps([sorted(m["dead"]), sorted(m.get("demoted", []))]))

    def ft_adopt_membership(self, m: dict, source: str | None = None, trigger_election: bool = True) -> bool:
        """
        Adopts a newer membership view. Any change of membership starts a new
        election of the tree for the round in progress, with the new epoch
        (unless the view arrives inside a ce_start, which starts it itself).
        """
        epoch = int(m["epoch"])
        if self._ft_membership_order(m) <= self._ft_membership_order(self.membership):
            return False
        old_dead = set(self.membership["dead"])
        self.membership = {"epoch": epoch, "dead": set(m["dead"]), "demoted": set(m.get("demoted", []))}
        self.ft_epoch = max(self.ft_epoch, epoch)
        self.ft_evicted = self.name in self.membership["dead"]
        self.last_parent_contact = time.time()
        self._ft_wake_waiters()   # in-flight rounds of the old epoch abort
        new_dead = sorted(self.membership["dead"] - old_dead)
        back = sorted(old_dead - self.membership["dead"])
        self.ft_log("membership_adopted", source=source, dead=sorted(self.membership["dead"]),
                    newly_dead=new_dead, readmitted=back, evicted=self.ft_evicted)
        self.logger.info(f" - Node {self.name}] [MEMBERSHIP] epoch {epoch} from {source}: "
                         f"dead {sorted(self.membership['dead'])}"
                         f"{f', newly dead {new_dead}' if new_dead else ''}"
                         f"{f', readmitted {back}' if back else ''}")
        self.ft_checkpoint()
        if self.ft_evicted:
            self.children = []
            self.immediate_leader = None
            self.is_root = False
            self.ce_ready = False
            self.ce_key = None          # stops any election this node was running
            self.spawn_background_task(self.ft_rejoin_loop())
        elif trigger_election and not self.ft_done():
            self.ce_begin(self.ft_committed_round() + 1, self.ft_epoch,
                          reason=f"membership change (epoch {epoch}, dead {sorted(self.membership['dead'])})")
        return True

    async def ft_broadcast_membership(self, new_m: dict) -> None:
        payload = {"type": "membership_update", "from": self.name, "membership": new_m}
        targets = [p for p in self.peers if p not in set(new_m["dead"]) or p in set(new_m.get("notify", []))]
        await asyncio.gather(*[self._ft_send_safe(t, dict(payload)) for t in targets])
        self.ft_adopt_membership(new_m, source=self.name)

    async def ft_restart_rejoin(self) -> None:
        """
        A restarted node lost its in-memory round state. It learns the current
        membership view; if it was declared dead meanwhile, the rejoin loop asks
        to be readmitted. Otherwise it simply takes part in the next election
        (as a coordinator it stays silent until the epoch changes, so that its
        children detect the crash and elect a new tree).
        """
        await self.ft_request_membership_from_all()
        await asyncio.sleep(float(self.ft_cfg["probe_timeout"]))
        self.ft_log("restart_announced", evicted=self.ft_evicted)
        if self.ft_evicted:
            return  # ft_adopt_membership already started the rejoin loop

    async def ft_request_membership_from_all(self) -> None:
        await asyncio.sleep(0.5)
        await asyncio.gather(*[self._ft_send_safe(p, {"type": "membership_request", "from": self.name})
                               for p in self.peers])

    def _ft_declarer_for(self, suspect: str, extra_dead: set) -> str | None:
        """Deterministic node responsible for declaring `suspect` dead: the member, with
        the lowest index, of the cluster led by `suspect` where this node lost."""
        dead = set(self.membership["dead"]) | extra_dead
        members = [n for n in set(self.ce_siblings_under(suspect)) | {self.name} if n not in dead and n != suspect]
        if not members:
            return None
        return min(members, key=lambda n: int(n[1:]))

    async def ft_handle_parent_suspected(self, suspect: str) -> None:
        if self._suspect_task_running:
            return
        self._suspect_task_running = True
        try:
            start_epoch = self.membership["epoch"]
            extra_dead: set = set()
            for _ in range(len(self.peers) + 1):
                if self.membership["epoch"] != start_epoch:
                    return  # someone already declared a change
                if self.immediate_leader != suspect:
                    return  # a new tree was elected meanwhile: the suspect is no longer our parent
                declarer = self._ft_declarer_for(suspect, extra_dead)
                if declarer is None:
                    return
                if declarer == self.name:
                    if await self.ft_probe(suspect, require=f"parent_of:{self.name}"):
                        self.last_parent_contact = time.time()
                        return
                    voters = list(self.ce_siblings_under(suspect))
                    gp = self.ce_parent_of(suspect)
                    if gp:
                        voters.append(gp)
                    if not await self.ft_prevote(suspect, voters):
                        self.last_parent_contact = time.time()
                        return
                    if self.membership["epoch"] != start_epoch or suspect in self.membership["dead"]:
                        return  # another node declared it while we were probing / voting
                    if self.immediate_leader != suspect:
                        return  # the tree changed while we were probing / voting
                    new_dead = set(self.membership["dead"]) | {suspect} | extra_dead
                    new_m = {"epoch": self.membership["epoch"] + 1, "dead": sorted(new_dead), "demoted": []}
                    self.ft_log("declare_dead", target=sorted({suspect} | extra_dead), new_epoch=new_m["epoch"])
                    self.logger.info(f" - Node {self.name}] [FAILURE] {suspect} declared dead "
                                     f"(epoch {new_m['epoch']}): the tree of round "
                                     f"{self.ft_committed_round() + 1} is elected again")
                    await self.ft_broadcast_membership(new_m)
                    return
                # wait for the declarer; if it is silent too, it is presumed dead as well
                waited = 0.0
                limit = 2.0 * float(self.ft_cfg["leader_timeout"]) + self.rtt([declarer, suspect])
                while waited < limit and self.membership["epoch"] == start_epoch:
                    await asyncio.sleep(0.25)
                    waited += 0.25
                if self.membership["epoch"] != start_epoch or self.immediate_leader != suspect:
                    return
                if not await self.ft_probe(declarer):
                    extra_dead.add(declarer)
                    self.ft_log("suspect", target=declarer, reason="declarer_silent")
        finally:
            self._suspect_task_running = False

    async def ft_declare_dead_in_election(self, suspect: str, cid: str) -> None:
        """
        During an election, the expected winner of cluster `cid` never announced
        itself and does not answer a probe: after a pre-vote among the other
        candidates of the cluster, it is declared dead and the election restarts
        with the new epoch.
        """
        if self.ft_done() or suspect in self.membership["dead"]:
            return
        st = self.ce_state.get(cid) or {}
        voters = [n for n in st.get("candidates", set()) if n not in (self.name, suspect)]
        start_epoch = self.membership["epoch"]
        if not await self.ft_prevote(suspect, voters):
            return
        if self.membership["epoch"] != start_epoch or suspect in self.membership["dead"]:
            return
        new_dead = set(self.membership["dead"]) | {suspect}
        new_m = {"epoch": self.membership["epoch"] + 1, "dead": sorted(new_dead), "demoted": []}
        self.ft_log("declare_dead", target=[suspect], new_epoch=new_m["epoch"], during="election", cluster=cid)
        self.logger.info(f" - Node {self.name}] [FAILURE] {suspect} (expected winner of {cid}) declared dead "
                         f"during the election (epoch {new_m['epoch']})")
        await self.ft_broadcast_membership(new_m)

    async def ft_rejoin_loop(self) -> None:
        """A node declared dead (false positive or restart) asks to be readmitted; the root of
        the round readmits it in the ce_start of the next round."""
        while self.ft_evicted:
            targets = [p for p in self.peers if p not in self.membership["dead"]]
            self.ft_log("rejoin_request", targets=len(targets))
            self.logger.info(f" - Node {self.name}] [MEMBERSHIP] declared dead: asking to rejoin")
            await asyncio.gather(*[self._ft_send_safe(t, {"type": "rejoin_request", "from": self.name})
                                   for t in targets])
            await asyncio.sleep(float(self.ft_cfg["leader_timeout"]))

    async def _ft_on_rejoin_request(self, sender: str) -> None:
        # only the root of the round in progress readmits nodes, at the next ce_start
        if not self.is_root:
            return
        if sender not in self.membership["dead"]:
            await self._ft_send_safe(sender, {"type": "membership_update", "from": self.name,
                                              "membership": self._ft_membership_wire()})
            return
        if sender not in self.ce_pending_rejoin:
            self.ce_pending_rejoin.add(sender)
            self.ft_log("rejoined", target=sender, at="next_round")
            self.logger.info(f" - Node {self.name}] [MEMBERSHIP] {sender} asked to rejoin: readmitted "
                             f"at the election of the next round")

    def ft_membership_with_rejoins(self) -> dict:
        """Membership view of the next round: the nodes that asked to rejoin are readmitted."""
        back = set(self.ce_pending_rejoin)
        self.ce_pending_rejoin = set()
        dead = set(self.membership["dead"]) - back
        new_m = {"epoch": self.membership["epoch"] + 1, "dead": sorted(dead), "demoted": [],
                 "notify": sorted(back)}
        self.ft_adopt_membership(new_m, source=self.name, trigger_election=False)
        return new_m

    # ======================================== fault-tolerant rounds on the tree
    async def ft_root_round_cycle(self, key) -> None:
        """
        The root elected for `key` = (round, epoch) runs that round (retrying
        while the quorum is not reached). Once it is committed:
          * election every_round: it asks every node to elect the tree of the
            next round;
          * election on_failure: it runs the next round with the same tree,
            unless a node asked to rejoin (membership change -> election).
        If a round is aborted because the membership changed, the new election
        is already under way and this cycle stops.
        """
        # the cycle of the previous election may still be unwinding (its round was aborted)
        t0 = time.time()
        while self.root_loop_running:
            if self.ce_key != key or time.time() - t0 > 4.0 * float(self.ft_cfg["leader_timeout"]):
                return
            await asyncio.sleep(0.05)
        self.root_loop_running = True
        round_id, epoch = int(key[0]), int(key[1])
        if self.ft_committed_round() >= round_id:
            round_id = self.ft_committed_round() + 1
        try:
            while True:
                failures = 0
                while self.is_root and not self.ft_evicted and self.ce_key == key:
                    if self.ft_committed_round() >= round_id:
                        break
                    if round_id > self.fl_rounds:
                        self._ft_finish_run()
                        return
                    result = await self.ft_root_round(round_id, epoch)
                    if result == "ok":
                        self.round_number = round_id
                        self.ce_save_round_figure(round_id, epoch)
                        self._ft_after_round(round_id)
                        break
                    if result == "no_data":
                        self.ft_log("run_finished", round_id=round_id, reason="no_data_left")
                        self._ft_finish_run()
                        return
                    failures += 1
                    if result == "quorum_fail" and self.ce_pending_rejoin:
                        # The nodes that asked to rejoin may be the ones missing for the quorum:
                        # readmit them now and elect the tree of this same round again, instead
                        # of waiting for a commit that may never come without them.
                        membership = self.ft_membership_with_rejoins()
                        self.ft_log("readmit_on_quorum_fail", round_id=round_id,
                                    readmitted=membership.get("notify", []), new_epoch=membership["epoch"])
                        self.logger.info(f" - Node {self.name}] [MEMBERSHIP] quorum not reached in round "
                                         f"{round_id}: readmitting {membership.get('notify', [])} now")
                        await self.ce_broadcast_start(round_id, int(membership["epoch"]), membership=membership,
                                                      reason="readmission (quorum not reached)")
                        return
                    if result == "quorum_fail" and await self.ce_check_other_root(key):
                        return   # another root with a better bid leads this election: joined it
                    if failures > int(self.ft_cfg["max_quorum_retries"]):
                        self.ft_log("run_finished", round_id=round_id, reason="too_many_failed_rounds")
                        return
                    await asyncio.sleep(1.0 if result == "quorum_fail" else 0.2)
                if self.ce_key != key or not self.is_root or self.ft_evicted:
                    return   # superseded by a new election
                if self.ft_committed_round() >= self.fl_rounds:
                    self._ft_finish_run()
                    return
                if self.ce_reelect_each_round() or self.ce_pending_rejoin:
                    break
                round_id += 1
                self.ce_log(key, f"round {round_id} runs on the same tree (elections on_failure: no node "
                                 f"failed or rejoined)")
                self.ft_log("round_same_tree", round_id=round_id)
        finally:
            self.root_loop_running = False
        await self.ce_after_round(round_id)

    def _ft_finish_run(self) -> None:
        if self.ft_finished_flag:
            return
        self.ft_finished_flag = True
        self.ft_log("run_finished", round_id=self.ft_committed_round(), reason="completed")
        try:
            self.save_final_summary_table()
        except Exception as e:
            self.logger.info(f"[{self.name}] final summary failed: {e!r}")
        self.write_completion_marker()

    def _ft_after_round(self, round_id: int) -> None:
        try:
            batch_df, accumulated_df, test_df = self.collect_centralized_training_data(round_id)
            last_alg = list(self.algs)[-1]
            self.run_centralized_comparison(last_alg, round_id, batch_df, accumulated_df, test_df)
            if self.plots_enabled:
                self.plot_regression_metrics_evolution(not self.single_cluster)
        except Exception as e:
            self.logger.info(f"[{self.name}] post-round bookkeeping failed: {e!r}")

    async def ft_root_round(self, round_id: int, epoch: int) -> str:
        self.ft_log("round_start_coord", round_id=round_id)
        any_data = False
        for alg_name in self.algs:
            if self.ft_state[alg_name]["round"] >= round_id:
                continue

            res = await self.ft_subtree_round_for_alg(round_id, alg_name, epoch,
                                                     dict(self.ft_state[alg_name]["hwm"]))
            if res != "ok" or self.ft_epoch != epoch or not self.is_root:
                self.ft_log("round_aborted", round_id=round_id, alg=alg_name, reason=res if res != "ok" else "epoch_changed")
                self._ft_reset_alg_round(alg_name)
                return "aborted"
            responders = len(self.ft_round_responders[alg_name])
            if responders < self.ft_quorum_needed():
                self.ft_log("quorum_fail", round_id=round_id, alg=alg_name,
                            responders=responders, needed=self.ft_quorum_needed())
                self._ft_reset_alg_round(alg_name)
                return "quorum_fail"
            if self.contributions_with_data > 0:
                any_data = True
            t_collected = time.time()
            self.ft_hook("after_aggregation", round_id, alg_name)
            if not await self._ft_lease_ok(epoch, t_collected, round_id, alg_name):
                return "aborted"
            await self.finalize_round_and_report(alg_name, round_id)
        if not any_data and all(self.ft_state[a]["round"] >= round_id for a in self.algs):
            # every alg committed but nobody had data: end of the streams
            return "no_data" if self._ft_no_data_streak() else "ok"
        self._no_data_rounds = 0
        return "ok"

    async def _ft_lease_ok(self, epoch: int, t_collected: float, round_id: int, alg_name: str) -> bool:
        """
        Leader lease: commit only if the contributions are fresh and no epoch change
        is waiting in the socket buffers. A coordinator that stalled (GC pause,
        freeze, overload) for more than half the failure-detector timeout may
        already have been replaced, so it aborts instead of forking the state.
        """
        await asyncio.sleep(0.05)   # let queued messages (e.g. a membership update) be processed
        stale = time.time() - t_collected > 0.5 * float(self.ft_cfg["leader_timeout"])
        deposed = self.ft_epoch != epoch or self.is_root is False
        if stale or deposed:
            self.ft_log("round_aborted", round_id=round_id, alg=alg_name,
                        reason="lease_expired" if stale else "deposed")
            self._ft_reset_alg_round(alg_name)
            return False
        return True

    def _ft_no_data_streak(self) -> bool:
        self._no_data_rounds = getattr(self, "_no_data_rounds", 0) + 1
        return self._no_data_rounds >= 2

    def _ft_reset_alg_round(self, alg_name: str) -> None:
        try:
            self.algs[alg_name].reset_round_accumulators()
        except Exception:
            pass
        self.ft_clear_round(alg_name)
        self.ft_round_ctx[alg_name] = None

    async def ft_subtree_round_for_alg(self, round_id: int, alg_name: str, epoch: int, hwm: dict,
                                       budget: float | None = None) -> str:
        """
        One aggregation round of one algorithm on this node's subtree (root, intermediate or leaf).
        budget: seconds the parent will wait for this subtree, counted from the arrival of
        its request (None at the root). An intermediate leader waits for its own children
        only for what is left of that budget minus a margin, so that its (possibly partial)
        contribution still reaches the parent in time: a failure deep in the tree must cost
        the missing subtree only, not the whole branch above it.
        """
        t_request = time.time()
        ctx = (round_id, epoch)
        if self.ft_round_ctx.get(alg_name) == ctx:
            return "duplicate"
        self.ft_round_ctx[alg_name] = ctx
        alg = self.algs[alg_name]
        role = self.current_role()
        try:
            alg.reset_round_accumulators()
            self.ft_round_batches[alg_name] = {}
            self.ft_round_responders[alg_name] = {self.name}
            self.ft_round_hwm[alg_name] = {k: int(v) for k, v in hwm.items()}
            self.ft_children_received[alg_name] = set()
            self.ft_children_expected[alg_name] = 10 ** 9
            self.contributions_with_data = 0
            self.accumulated_contributions[alg_name] = 0
            self.stats_done_event = asyncio.Event()
            if getattr(self, "last_batch_round_id", None) != round_id:
                self.fetch_next_batch()
                self.last_batch_round_id = round_id
            self.ce_tree_reset(alg_name)
            self.logger.info(f" - Node {self.name}] round {round_id}: capacity of the round "
                             f"{self.round_capacity():.3f} (base {float(self.capacity or 0):.2f}, "
                             f"{self.current_batch_size()} samples)")

            self.ft_hook("round_start", round_id, alg_name)
            own, batches = await self.ft_local_contribution_async(alg_name, round_id, hwm)
            self.save_round_batch_snapshot(round_id, own is not None)
            self.ft_hook("after_local_train", round_id, alg_name)
            if own is not None:
                await alg.aggregate_update(own)
                self.contributions_with_data += 1
                self.accumulated_contributions[alg_name] += 1
                self.ft_note_batches(alg_name, batches)

            children = list(self.children)
            if children:
                self.ft_log("round_start_coord", round_id=round_id, alg=alg_name, children=children)
                if budget is None:
                    # root: the round trip of the slowest link is added to the wait
                    wait = self.peer_response_timeout + self.rtt(children)
                else:
                    # intermediate leader: what is left of the parent's budget
                    wait = max(0.5, budget - (time.time() - t_request))
                # the children answer over the same links; 1 s is left for aggregating and sending
                margin = 1.0 + self.rtt(children)
                payload = {"type": "subtree_round_start", "from": self.name, "round_id": round_id,
                           "alg": alg_name, "epoch": epoch, "hwm": hwm,
                           "budget": max(0.5, wait - margin)}
                # upper bound while the requests are in flight (fast children may answer before gather returns)
                self.ft_children_expected[alg_name] = len(children)
                results = await asyncio.gather(*[self.request_peer(c, dict(payload)) for c in children])
                # root: the wait starts once the requests are out; below the root: deadline of the budget
                deadline = time.time() + wait if budget is None else t_request + budget
                expected = {c for c, ok in results if ok}
                for c, ok in results:
                    if not ok:
                        self.logger.info(f" - {role} {self.name} - Alg. {alg_name}] Child {c} unreachable")
                self.ft_children_expected[alg_name] = len(expected)
                if len(self.ft_children_received[alg_name]) >= len(expected):
                    self.stats_done_event.set()
                await self.wait_with_countdown(self.stats_done_event, max(0.5, deadline - time.time()),
                                               f" - {role} {self.name} - Alg. {alg_name}] Waiting for subtree", alg_name)

            if self.ft_epoch != epoch or self.ft_evicted:
                return "epoch_changed"

            if self.is_root:
                return "ok"

            if children:
                self.ft_hook("after_aggregation", round_id, alg_name)
                if self.ft_epoch != epoch:
                    return "epoch_changed"

            update = alg.extract_round_aggregate() if self.contributions_with_data > 0 else None
            stats = alg.serialize_update(update) if update is not None else None
            payload = {"type": "subtree_contribution", "from": self.name, "alg": alg_name,
                       "round_id": round_id, "epoch": epoch, "stats": stats,
                       "_tree": self.ce_tree_of(alg_name)}
            payload.update(self.ft_contribution_meta(alg_name, self.ft_round_batches[alg_name],
                                                     self.ft_round_responders[alg_name]))
            alg.reset_round_accumulators()
            sent_batches = self.ft_round_batches[alg_name]
            self.ft_clear_round(alg_name)
            parent = self.immediate_leader
            ok = await self.send_payload_to_peer(parent, payload) if parent else False
            self.ft_log("contribution_sent", round_id=round_id, alg=alg_name, to=parent, ok=ok,
                        batches=sent_batches)
            return "ok"
        finally:
            if self.ft_round_ctx.get(alg_name) == ctx and not self.is_root:
                self.ft_round_ctx[alg_name] = None

    async def ft_on_subtree_round_start(self, msg: dict) -> None:
        sender = msg["from"]
        if sender != self.immediate_leader:
            self.ft_log("ignored_request", round_id=msg.get("round_id"), alg=msg.get("alg"),
                        sender=sender, expected=self.immediate_leader)
            return
        self.last_parent_contact = time.time()
        budget = msg.get("budget")
        await self.ft_subtree_round_for_alg(int(msg["round_id"]), msg["alg"], int(msg["epoch"]),
                                            msg.get("hwm") or {},
                                            float(budget) if budget is not None else None)

    async def ft_receive_contribution(self, msg: dict) -> None:
        """
        Contribution from a child (fault-tolerant protocol).
        """
        alg_name = msg["alg"]
        sender = msg["from"]
        ctx = self.ft_round_ctx.get(alg_name)
        if ctx is None or int(msg.get("round_id", -1)) != ctx[0] or int(msg.get("epoch", -1)) != ctx[1]:
            self.ft_log("late_contribution", round_id=msg.get("round_id"), alg=alg_name, sender=sender)
            return
        if sender in self.ft_children_received[alg_name]:
            return
        self.ft_children_received[alg_name].add(sender)
        self.ce_tree_add(alg_name, msg)
        meta = msg.get("ft") or {}
        batches = meta.get("batches") or {}
        responders = meta.get("responders") or [sender]
        stats = msg.get("stats")
        if stats is not None:
            overlap = overlaps_hwm(batches, self.ft_round_hwm[alg_name])
            gaps = [] if overlap else gaps_hwm(batches, self.ft_round_hwm[alg_name])
            if overlap or gaps:
                # repeated batches (overlap) or skipped batches (gaps): the contribution was
                # built against another state; reject it, its batches are re-sent later
                self.ft_log("contribution_rejected", round_id=ctx[0], alg=alg_name, sender=sender,
                            overlap=overlap[:20], gaps=gaps[:20])
                stats = None
                batches = {}
        if stats is not None:
            alg = self.algs[alg_name]
            update = alg.deserialize_update(stats)
            await alg.aggregate_update(update)
            self.contributions_with_data += 1
            self.accumulated_contributions[alg_name] = self.accumulated_contributions.get(alg_name, 0) + 1
            self.ft_note_batches(alg_name, batches)
        self.ft_round_responders[alg_name].update(responders)
        if len(self.ft_children_received[alg_name]) >= self.ft_children_expected.get(alg_name, 0):
            self.stats_done_event.set()
