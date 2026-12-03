"""
Cluster-by-cluster gossip leader election (bottom-up).
"""

from __future__ import annotations

import asyncio
import random
import time

from leader_election.cluster_structure import ClusterStructure


def _key_order(key) -> tuple:
    """Elections are identified by (round, epoch); a higher epoch always wins."""
    return (-1, -1) if key is None else (int(key[1]), int(key[0]))


def _bid_order(name: str, bid) -> tuple:
    """[state version, bid] first, then the lower node index on exact ties."""
    b = bid if isinstance(bid, (list, tuple)) else [0, float(bid or 0)]
    return (int(b[0]), float(b[1]), -int(name[1:]))


class ClusterElection:
    ce_key = None
    ce_ready = False
    ce_restored = False

    # ================================================================= setup
    def ce_init(self, structure: ClusterStructure) -> None:
        self.ce_structure = structure
        mode = str(getattr(self, "election_mode_cfg", "on_failure") or "on_failure").lower()
        if mode not in ("on_failure", "every_round"):
            raise ValueError(f"election must be on_failure|every_round, got {mode}")
        # a single cluster is always re-elected every round
        self.ce_mode = "every_round" if structure.single_cluster else mode
        bid_mode = str(getattr(self, "election_bid_cfg", "capacity_samples") or "capacity_samples").lower()
        if bid_mode not in ("capacity", "capacity_samples"):
            raise ValueError(f"election_bid must be capacity|capacity_samples, got {bid_mode}")
        self.ce_bid_mode = bid_mode
        self.ce_prev_leaders: dict[str, str] = {}     # cluster -> leader of the last tree
        self.ce_prev_cands: dict[str, set] = {}       # cluster -> its candidates in the last tree
        self.ce_round_tree: dict[str, dict] = {}      # alg -> {node: {"parent", "cap"}} of this round
        self.ce_key = None
        self.ce_ready = False
        self.ce_pending_rejoin: set[str] = set()
        self._ce_waiters: dict[str, asyncio.Future] = {}
        self._ce_reset_state()
        self.ce_restored = False
        restored = getattr(self, "_ce_restored", None)
        if restored:
            # restarted after a crash: keep the roles of the round in progress
            # (set by ft_restore); its election is no longer running here
            self.ce_key = tuple(restored["key"])
            self.ce_won = list(restored["won"])
            self.ce_lost = restored["lost"]
            self.ce_leaders = dict(restored["leaders"])
            self.ce_prev_leaders = dict(restored.get("prev_leaders") or {})
            self.ce_prev_cands = {k: set(v) for k, v in (restored.get("prev_cands") or {}).items()}
            self.ce_ready = True
            self.ce_restored = True
            self.ce_log(self.ce_key, f"restarted: keeping the roles of round {self.ce_key[0]} "
                                     f"(parent {self.immediate_leader}, children {self.children})")
        self.ce_log(None, "cluster structure: " + structure.describe())
        self.ce_log(None, f"this node belongs to: {' -> '.join(structure.chain[self.name])} "
                          f"(top cluster {structure.top})"
                          f"{'; DISTANT node: it never runs for leader' if structure.is_distant(self.name) else ''}")
        self.ce_log(None, f"bid: [state version, "
                          f"{'flat bid' if structure.single_cluster else ('base capacity' if self.ce_bid_mode == 'capacity' else 'capacity of the round = base capacity x samples of the round / mean batch size')}]")
        self.ce_log(None, f"elections: {self.ce_mode} "
                          f"({'every round' if self.ce_mode == 'every_round' else 'at start and on membership changes only'})")
        if getattr(self, "simulate_network_latency", False):
            lat = {p: round(1000 * self.link_latency(p), 2) for p in sorted(self.peers, key=_idx)}
            self.ce_log(None, f"one-way link latency (ms) to every peer: {lat}")

    def _ce_reset_state(self) -> None:
        self.ce_state: dict[str, dict] = {}
        self.ce_leaders: dict[str, str] = {}       # cluster id -> leader of this round
        self.ce_leader_bids: dict[str, list] = {}
        self.ce_won: list[str] = []                # clusters this node won (lowest first)
        self.ce_lost: str | None = None            # cluster where this node lost
        self.ce_my_bid = None
        self.ce_tree_map: dict[str, dict] = {}     # cluster -> {"leader", "members"} of this node's subtree

    def _ce_st(self, cid: str) -> dict:
        st = self.ce_state.get(cid)
        if st is None:
            st = {"candidates": set(), "bids": {}, "leader": None, "leader_bid": None,
                  "event": asyncio.Event(), "maps": {}, "represents": {}}
            self.ce_state[cid] = st
        return st

    # =============================================================== logging
    def ce_log(self, key, text: str, info: bool = False) -> None:
        tag = "[ELECTION]" if key is None else f"[ELECTION r={key[0]} e={key[1]}]"
        log = self.logger.info if info else self.logger.debug
        log(f" - Node {self.name}] {tag} {text}")

    def _ce_dead(self) -> set:
        m = getattr(self, "membership", None) or {}
        return set(m.get("dead", set()))

    def _ce_level(self, cid: str) -> int:
        return self.ce_structure.cluster(cid).level

    # ========================================================== start / join
    def ce_begin(self, round_id: int, epoch: int, reason: str) -> bool:
        """Starts (or joins) the election of the tree for (round_id, epoch)."""
        key = (int(round_id), int(epoch))
        if self.ce_key is not None and _key_order(key) <= _key_order(self.ce_key):
            return False
        if getattr(self, "ft_evicted", False):
            self.ce_log(key, "not taking part: this node is currently declared dead (waiting to rejoin)", info=True)
            return False
        if round_id > self.fl_rounds:
            return False
        old = self.ce_key
        self._ce_remember_tree()
        self.ce_key = key
        self.ce_ready = False
        self.ce_restored = False
        self._ce_reset_state()
        # no role until the election of this round says otherwise
        self.children = []
        self.immediate_leader = None
        self.is_root = False
        self.leader_level = 0
        # a restarted node stays silent only with the roles it had before crashing
        self.ft_silent_until_epoch = -1
        self.round_number = int(round_id) - 1
        if getattr(self, "last_batch_round_id", None) != round_id:
            self.fetch_next_batch()
            self.last_batch_round_id = round_id
        self.ce_my_bid = [self.ft_version_total(), self._ce_bid_value()]
        self.ce_log(key, "=" * 60)
        self.ce_log(key, f"election of the tree for round {round_id} starts (reason: {reason}"
                         f"{'' if old is None else f', previous election r={old[0]} e={old[1]}'})")
        if self.ce_structure.is_distant(self.name):
            self.ce_log(key, "distant node: no bid, waiting for the leader of "
                             f"{self.ce_structure.first_cluster(self.name)}")
        elif self.ce_structure.single_cluster:
            self.ce_log(key, f"own bid = [state version {self.ce_my_bid[0]}, bid {self.ce_my_bid[1]:.4f}] "
                             f"(capacity {float(self.capacity or 0):.2f}, batch size {self.current_batch_size()})")
        elif self.ce_bid_mode == "capacity":
            self.ce_log(key, f"own bid = [state version {self.ce_my_bid[0]}, capacity {self.ce_my_bid[1]:.4f}]")
        else:
            self.ce_log(key, f"own bid = [state version {self.ce_my_bid[0]}, capacity of the round "
                             f"{self.ce_my_bid[1]:.3f}] (base capacity {float(self.capacity or 0):.2f} x "
                             f"{self.current_batch_size()} samples / mean batch {self.mean_batch_size:.0f})")
        self.ft_log("ce_election_start", round_id=round_id, reason=reason, bid=self.ce_my_bid)
        self.spawn_background_task(self._ce_run(key))
        return True

    def round_capacity(self) -> float:
        """
        Capacity of the node in the current round. Every node has a base capacity,
        drawn at random once (partition_dataset.py); in each round it has more or
        less depending on the samples it received:

            capacity of the round = base capacity * samples of the round / mean batch size

        (mean batch size = (min_batch_size + max_batch_size) / 2). A node without
        data this round has capacity 0. With election_bid: capacity it is the base
        capacity, the same in every round.
        """
        base = float(self.capacity or 0.0)
        if getattr(self, "ce_bid_mode", "capacity_samples") == "capacity":
            return base
        mean = float(getattr(self, "mean_batch_size", 0.0) or 0.0)
        n = float(self.current_batch_size())
        return base * n / mean if mean > 0 else base

    def _ce_bid_value(self) -> float:
        """
        Second term of the bid (the first one is always the state version): the
        capacity of the node in this round (round_capacity).
        """
        return self.round_capacity()

    def _ce_remember_tree(self) -> None:
        """
        Keeps the leaders of the last tree (and the candidates of every cluster)
        so that, with elections on_failure, a cluster whose leader is alive and
        that has no new candidate does not vote again.
        """
        if self.ce_mode == "every_round":
            self.ce_prev_leaders, self.ce_prev_cands = {}, {}
            return
        for cid, st in (getattr(self, "ce_state", None) or {}).items():
            if st.get("leader"):
                self.ce_prev_leaders[cid] = st["leader"]
                self.ce_prev_cands[cid] = set(st.get("members") or st["candidates"])
        for cid, leader in (getattr(self, "ce_leaders", None) or {}).items():
            self.ce_prev_leaders[cid] = leader

    def ce_reelect_each_round(self) -> bool:
        return self.ce_mode == "every_round"

    async def ce_broadcast_start(self, round_id: int, epoch: int, membership: dict | None = None,
                                 reason: str = "next_round") -> None:
        """
        Starts the election of the tree of `round_id` on every alive node. The
        start goes DOWN the cluster tree instead of from one node to all: this
        node (N1 at the first round, the root afterwards) sends it to one node of
        each child cluster of the top cluster (its leader in the last tree, if
        alive), that node to one node of each of its child clusters, and so on;
        inside a level-1 cluster it goes to every member, and every leader also
        tells the distant nodes attached to its cluster. n - 1 messages in all.
        """
        payload = {"type": "ce_start", "from": self.name, "round_id": int(round_id), "epoch": int(epoch),
                   "reason": reason}
        if membership is not None:
            payload["membership"] = membership
        key = (int(round_id), int(epoch))
        dead = set((membership or {}).get("dead", self._ce_dead()))
        self.ce_log(key, f"starting the election of the tree of round {round_id}: sending it down the clusters")
        await self._ce_forward_start(key, self.ce_structure.top, payload, dead)
        self.ce_begin(round_id, epoch, reason)

    async def _ce_forward_start(self, key, cid: str, payload: dict, dead: set) -> None:
        """Passes the start of the election to the clusters below `cid` (see ce_broadcast_start)."""
        s = self.ce_structure
        me = self.name
        c = s.cluster(cid)
        jobs = []          # (ordered list of nodes to try, cluster they take the start into, or None)
        if c.level == 1:
            jobs += [([n], None) for n in c.items if n != me and n not in dead]
        else:
            for k in c.items:
                if me in s.candidates_of(k):
                    await self._ce_forward_start(key, k, payload, dead)
                    continue
                alive = [n for n in s.candidates_of(k) if n not in dead]
                prev = self.ce_leaders.get(k) or self.ce_prev_leaders.get(k)
                order = ([prev] if prev in alive else []) + [n for n in alive if n != prev]
                if order:
                    jobs.append((order, k))
        jobs += [([d], None) for d in c.contributors if d != me and d not in dead]

        async def send(order, into):
            for target in order:
                msg = dict(payload, **{"from": me, "scope": into})
                if await self._ce_send(target, msg):
                    return f"{target}" + (f" (for {into})" if into else "")
            return None

        sent = await asyncio.gather(*[send(o, k) for o, k in jobs])
        done = [x for x in sent if x]
        if done:
            self.ce_log(key, f"{s.label(cid)}: election start passed to {', '.join(done)}")
        failed = [o[0] for (o, _), x in zip(jobs, sent) if x is None]
        if failed:
            self.ce_log(key, f"{cid}: could not pass the election start to {failed}", info=True)

    async def _ce_send(self, target: str, payload: dict) -> bool:
        try:
            return await self.send_payload_to_peer(target, payload)
        except Exception:
            return False

    # ======================================================== election loop
    async def _ce_run(self, key) -> None:
        s = self.ce_structure
        me = self.name
        cid = s.first_cluster(me)
        dead = self._ce_dead()
        if s.is_distant(me):
            await self._ce_distant(key, cid)
            return
        candidates = {n for n in s.cluster(cid).items if n not in dead}
        try:
            while True:
                if self.ce_key != key:
                    return
                winner = await self._ce_elect(key, cid, candidates)
                if self.ce_key != key or winner is None or self.ce_lost is not None:
                    return
                if winner != me:
                    self._ce_lose(key, cid, winner)
                    return
                self.ce_won.append(cid)
                await self._ce_notify_subtree(key, cid)
                if self.ce_key != key or self.ce_lost is not None:
                    return
                if cid == s.top:
                    self._ce_finalize_roles(key)
                    await self.ce_start_round_as_root(key)
                    return
                found = await self._ce_discover(key, s.siblings(cid))
                if self.ce_key != key or self.ce_lost is not None:
                    return
                if self._ce_st(cid)["leader"] != me:
                    # a better candidate of this cluster appeared after we proclaimed ourselves
                    self._ce_lose(key, cid, self._ce_st(cid)["leader"])
                    return
                parent = s.cluster(cid).parent
                pst = self._ce_st(parent)
                pst["represents"][me] = cid
                for sib, leader in found.items():
                    pst["represents"][leader] = sib
                candidates = {me} | set(found.values())
                cid = parent
        except Exception as e:
            import traceback
            self.logger.info(f" - Node {me}] [ELECTION] error: "
                             f"{''.join(traceback.format_exception(type(e), e, e.__traceback__))}")

    async def _ce_distant(self, key, cid: str) -> None:
        """A distant node: no bid; it only needs to know the leader of the cluster it is attached to."""
        st = self._ce_st(cid)
        try:
            while self.ce_key == key:
                wait = float(self.ft_cfg["leader_timeout"]) + self.rtt(self.ce_structure.candidates_of(cid))
                if st["leader"] is None:
                    try:
                        await asyncio.wait_for(self._ce_wait_leader(key, cid), timeout=wait)
                    except asyncio.TimeoutError:
                        pass
                if self.ce_key != key:
                    return
                if st["leader"] is None:
                    self.ce_log(key, f"distant node: no announcement from the leader of {cid} after {wait:.1f}s; "
                                     f"asking its nodes")
                    leader = await self._ce_find_leader(key, cid)
                    if self.ce_key != key:
                        return
                    if leader is None:
                        continue
                    st["leader"] = leader
                    self.ce_leaders[cid] = leader
                leader = st["leader"]
                self.ce_lost = cid
                self.ce_log(key, f"distant node: {leader} leads {cid}; this node sends its contribution to it "
                                 f"(link {1000 * self.link_latency(leader):.1f} ms one way)")
                self._ce_finalize_roles(key)
                return
        except Exception as e:
            import traceback
            self.logger.info(f" - Node {self.name}] [ELECTION] error: "
                             f"{''.join(traceback.format_exception(type(e), e, e.__traceback__))}")

    async def _ce_elect(self, key, cid: str, candidates: set) -> str | None:
        """Gossip election inside one cluster. Returns the leader, or None if the election was abandoned."""
        s = self.ce_structure
        me = self.name
        lvl = self._ce_level(cid)
        st = self._ce_st(cid)
        st["candidates"] |= set(candidates)
        st["bids"][me] = self.ce_my_bid
        self.ce_log(key, f"level {lvl}, cluster {s.label(cid)}: candidates {sorted(st['candidates'], key=_idx)}")
        self.ft_log("ce_cluster_start", round_id=key[0], cluster=cid, level=lvl,
                    candidates=sorted(st["candidates"], key=_idx))

        gossip_rounds = int(getattr(self, "gossip_rounds_cfg", 3) or 3)
        # every wait adds the round-trip latency of the slowest link to a candidate
        rtt = self.rtt(st["candidates"])
        bid_wait = float(self.ft_cfg["probe_timeout"]) + rtt
        notify_wait = float(self.ft_cfg["leader_timeout"]) + rtt
        if rtt > 0:
            self.ce_log(key, f"level {lvl}, cluster {cid}: largest round-trip latency to a candidate "
                             f"{1000 * rtt:.1f} ms (added to every wait)")

        # elections on_failure: no vote if the previous leader is alive and no new candidate appeared
        prev = self.ce_prev_leaders.get(cid)
        prev_c = self.ce_prev_cands.get(cid)
        dead = self._ce_dead()
        if self.ce_mode == "on_failure" and prev and prev not in dead and prev in st["candidates"] \
                and prev_c is not None and st["candidates"] <= prev_c:
            st["novote"] = True
            self.ce_log(key, f"level {lvl}, cluster {cid}: no vote needed: its leader {prev} is alive and "
                             f"there is no new candidate; {prev} keeps it")
            self.ft_log("ce_cluster_kept", round_id=key[0], cluster=cid, level=lvl, winner=prev)
            if prev == me:
                # the members send this node their bid ([state version, b]); it keeps the
                # cluster unless one of them is more up to date (e.g. after a partially broadcast
                # commit) or, equally up to date, more capable: then it hands the cluster over
                # members still in an older election join this one when they get this message
                waiting = sorted(st["candidates"] - self._ce_dead() - set(st["bids"]), key=_idx)
                if waiting:
                    await asyncio.gather(*[self._ce_send(t, {
                        "type": "ce_bid", "from": me, "round_id": key[0], "epoch": key[1], "cluster": cid,
                        "bids": {me: self.ce_my_bid}, "candidates": sorted(st["candidates"], key=_idx),
                        "represents": st["represents"].get(me)}) for t in waiting])
                t_end = time.time() + bid_wait
                while time.time() < t_end and self.ce_key == key and st["leader"] is None \
                        and not (st["candidates"] - self._ce_dead()) <= set(st["bids"]):
                    await asyncio.sleep(0.05)
                if self.ce_key != key:
                    return None
                if st["leader"] is not None:
                    return st["leader"]
                known = {n: b for n, b in st["bids"].items() if n in st["candidates"] and n not in self._ce_dead()}
                best = max(known, key=lambda n: _bid_order(n, known[n]))
                missing = sorted(st["candidates"] - set(known) - self._ce_dead(), key=_idx)
                self.ce_log(key, f"level {lvl}, cluster {cid}: bids of the members {self._ce_fmt_bids(known)}"
                                 f"{f'; no bid from {missing}' if missing else ''}")
                if best == me:
                    st["leader"] = me
                    st["leader_bid"] = self.ce_my_bid
                    return me
                self.ce_log(key, f"level {lvl}, cluster {cid}: {best} has a better bid "
                                 f"[v{known[best][0]}, {float(known[best][1]):.3f}]: handing the cluster over to it")
                self.ft_log("ce_cluster_handover", round_id=key[0], cluster=cid, level=lvl, winner=best)
                st["leader"] = best
                st["leader_bid"] = known[best]
                self.ce_leaders[cid] = best
                self.ce_leader_bids[cid] = known[best]
                await self._ce_send(best, {"type": "ce_leader", "from": me, "round_id": key[0], "epoch": key[1],
                                           "cluster": cid, "leader": best, "bid": known[best],
                                           "members": sorted(known, key=_idx), "handover": True})
                return best
            # one message to the leader: if it is still in an older election it joins this one
            await self._ce_send(prev, {"type": "ce_bid", "from": me, "round_id": key[0], "epoch": key[1],
                                       "cluster": cid, "bids": {me: self.ce_my_bid},
                                       "candidates": sorted(st["candidates"], key=_idx),
                                       "represents": st["represents"].get(me)})
            # wait for the announcement; if meanwhile the leader is declared dead (this node may
            # have joined the election before receiving the new membership), vote instead
            t_end = time.time() + notify_wait
            while time.time() < t_end and self.ce_key == key and st["leader"] is None \
                    and prev not in self._ce_dead():
                try:
                    await asyncio.wait_for(self._ce_wait_leader(key, cid), timeout=0.2)
                except asyncio.TimeoutError:
                    pass
            if self.ce_key != key:
                return None
            if st["leader"] is not None:
                return st["leader"]
            if prev in self._ce_dead():
                st["novote"] = False
                st["candidates"] -= self._ce_dead()
                self.ce_log(key, f"level {lvl}, cluster {cid}: {prev} is now declared dead: voting", info=True)
                prev = None
            if prev is not None:
                self.ce_log(key, f"level {lvl}, cluster {cid}: {prev} did not announce itself after "
                                 f"{notify_wait:.1f}s")
                self.ft_log("ce_no_announcement", round_id=key[0], cluster=cid, expected=prev)
                if getattr(self, "ft_fault_tolerant", False) and not await self.ft_probe(prev):
                    await self.ft_declare_dead_in_election(prev, cid)
                    return None
                st["novote"] = False
                self.ce_log(key, f"level {lvl}, cluster {cid}: voting after all")

        attempt = 0
        while self.ce_key == key:
            attempt += 1
            if st["leader"] is not None:
                return st["leader"]
            others = st["candidates"] - {me}
            if others:
                # Inside a cluster every candidate sends its bids to every other one, so
                # once this node knows the bid of every alive candidate the others also
                # know it (each one sent its own to everybody): stop gossiping early.
                # gossip_rounds is only the upper bound (lost messages, late joiners).
                complete = lambda: (st["candidates"] - self._ce_dead()) <= set(st["bids"])
                for r in range(1, gossip_rounds + 1):
                    if self.ce_key != key or st["leader"] is not None:
                        break
                    await self._ce_gossip(key, cid)
                    if r == 1 and attempt == 1:
                        self.ft_hook("during_election", key[0])
                    t_end = time.time() + 0.5 + rtt
                    while time.time() < t_end and self.ce_key == key and st["leader"] is None \
                            and not complete():
                        await asyncio.sleep(0.02)
                    if complete():
                        self.ce_log(key, f"level {lvl}, cluster {cid}: bids of all "
                                         f"{len(st['candidates'] - self._ce_dead())} candidate(s) known after "
                                         f"{r} gossip round(s) of {gossip_rounds}: stopping the gossip")
                        break
                # wait a little for the bids still missing
                t_end = time.time() + bid_wait
                while time.time() < t_end and self.ce_key == key and st["leader"] is None \
                        and not st["candidates"] <= set(st["bids"]):
                    await asyncio.sleep(0.1)
            if self.ce_key != key:
                return None
            if st["leader"] is not None:
                return st["leader"]
            dead = self._ce_dead()
            st["candidates"] -= dead
            known = {n: b for n, b in st["bids"].items() if n in st["candidates"]}
            missing = sorted(st["candidates"] - set(known), key=_idx)
            winner = max(known, key=lambda n: _bid_order(n, known[n]))
            self.ce_log(key, f"level {lvl}, cluster {cid}: bids known from {len(known)}/{len(st['candidates'])} "
                             f"candidate(s) {self._ce_fmt_bids(known)}"
                             f"{f'; no bid from {missing}' if missing else ''} -> winner {winner}")
            self.ft_log("ce_cluster_decided", round_id=key[0], cluster=cid, level=lvl, winner=winner,
                        known=len(known), candidates=len(st["candidates"]), missing=missing, attempt=attempt)
            if winner == me:
                if cid == self.ce_structure.top:
                    # Fault-injection point "during_election" for role root: this node has
                    # just won the top cluster, but has not announced itself yet.
                    self.ce_about_to_be_root = True
                    self.ft_hook("during_election", key[0])
                    self.ce_about_to_be_root = False
                st["leader"] = me
                st["leader_bid"] = self.ce_my_bid
                return me
            # wait for the winner to announce itself
            self.ce_log(key, f"level {lvl}, cluster {cid}: waiting for {winner} to announce itself")
            try:
                await asyncio.wait_for(self._ce_wait_leader(key, cid), timeout=notify_wait)
            except asyncio.TimeoutError:
                pass
            if self.ce_key != key:
                return None
            if st["leader"] is not None:
                return st["leader"]
            self.ce_log(key, f"level {lvl}, cluster {cid}: no announcement from {winner} after {notify_wait:.1f}s")
            self.ft_log("ce_no_announcement", round_id=key[0], cluster=cid, expected=winner)
            if getattr(self, "ft_fault_tolerant", False):
                if not await self.ft_probe(winner):
                    # the expected winner is gone: declare it dead -> new epoch -> new election
                    await self.ft_declare_dead_in_election(winner, cid)
                    return None
                # The winner is alive but did not announce itself: with partial bid sets the
                # candidates may have decided differently. Ask it who leads the cluster and, if it
                # knows, follow that leader (and ask it to count this node as a child).
                leader, _ = await self._ce_ask_leader(key, cid, winner)
                if self.ce_key != key:
                    return None
                if leader:
                    self.ce_log(key, f"level {lvl}, cluster {cid}: {winner} says the cluster is led by {leader}")
                    self.ft_log("ce_leader_learned", round_id=key[0], cluster=cid, leader=leader, sender=winner)
                    await self._ce_on_leader(key, {"cluster": cid, "leader": leader, "bid": None,
                                                   "from": winner, "members": []})
                    return st["leader"]
            # the winner is alive (or no fault tolerance): it may have decided differently;
            # gossip again and decide again with what is known now
        return None

    async def _ce_ask_leader(self, key, cid: str, target: str) -> tuple:
        """Asks `target` which leader (and bid) it knows for cluster `cid` in this election: (None, None) if none."""
        nonce = f"ceq-{self.name}-{cid}-{time.time():.6f}"
        fut = asyncio.get_running_loop().create_future()
        self._ce_waiters[nonce] = fut
        self.ft_log("ce_query_sent", round_id=key[0], cluster=cid, to=target)
        ok = await self._ce_send(target, {"type": "ce_query", "from": self.name, "round_id": key[0],
                                          "epoch": key[1], "cluster": cid, "nonce": nonce})
        reply = None
        if ok:
            try:
                reply = await asyncio.wait_for(fut, timeout=float(self.ft_cfg["probe_timeout"])
                                               + 2.0 * self.link_latency(target))
            except asyncio.TimeoutError:
                reply = None
        self._ce_waiters.pop(nonce, None)
        if reply is None or reply.get("stale"):
            return None, None
        return reply.get("leader"), reply.get("bid")

    async def ce_check_other_root(self, key) -> bool:
        """
        Called by a root whose round did not reach the quorum. With partial bid sets, the nodes
        it does not reach may have elected another root for the same election. It asks a few of
        them who leads the top cluster: if that root has a better bid, this node steps down and
        joins it (as for a competing claim, _ce_on_leader). Returns True if it stepped down.
        """
        top = self.ce_structure.top
        dead = self._ce_dead()
        kids = set(self.children or [])
        pool = [p for p in self.peers if p not in dead and p not in kids]
        if not hasattr(self, "_ce_rng"):
            self._ce_rng = random.Random(f"{self.name}-other-root")
        self._ce_rng.shuffle(pool)
        for t in pool[:4]:
            leader, bid = await self._ce_ask_leader(key, top, t)
            if self.ce_key != key or not self.is_root:
                return True
            if leader and leader != self.name:
                if bid is not None and _bid_order(leader, bid) > _bid_order(self.name, self.ce_my_bid):
                    self.ce_log(key, f"quorum not reached: {t} follows another root, {leader}, with a better "
                                     f"bid; stepping down")
                    self.ft_log("ce_root_conflict", round_id=key[0], other=leader, via=t, step_down=True)
                    await self._ce_on_leader(key, {"cluster": top, "leader": leader, "bid": bid,
                                                   "from": t, "members": []})
                    return True
                self.ft_log("ce_root_conflict", round_id=key[0], other=leader, via=t, step_down=False)
                return False
        return False

    async def _ce_wait_leader(self, key, cid: str) -> None:
        st = self._ce_st(cid)
        while self.ce_key == key and st["leader"] is None:
            st["event"].clear()
            await st["event"].wait()

    async def _ce_gossip(self, key, cid: str) -> None:
        st = self._ce_st(cid)
        targets = sorted(st["candidates"] - {self.name}, key=_idx)
        payload = {"type": "ce_bid", "from": self.name, "round_id": key[0], "epoch": key[1],
                   "cluster": cid, "bids": dict(st["bids"]), "candidates": sorted(st["candidates"], key=_idx),
                   "represents": st["represents"].get(self.name),
                   "_tree": self.ce_tree_map}
        self.ce_log(key, f"level {self._ce_level(cid)}, cluster {cid}: sending known bids "
                         f"{self._ce_fmt_bids(st['bids'])} to {targets}")
        await asyncio.gather(*[self._ce_send(t, dict(payload)) for t in targets])

    def _ce_fmt_bids(self, bids: dict) -> str:
        return "{" + ", ".join(f"{n}: [v{b[0]}, {float(b[1]):.3f}]" for n, b in
                               sorted(bids.items(), key=lambda kv: _idx(kv[0]))) + "}"

    # ======================================================= announcements
    async def _ce_notify_subtree(self, key, cid: str) -> None:
        """The winner of `cid` tells every node below `cid` that it leads it this round."""
        s = self.ce_structure
        st = self._ce_st(cid)
        self.ce_leaders[cid] = self.name
        self.ce_leader_bids[cid] = self.ce_my_bid
        # the candidates that took part (all the expected ones when the cluster did not vote)
        dead = self._ce_dead()
        pool = st["candidates"] if st.get("novote") else set(st["bids"])
        members = sorted((n for n in pool if n not in dead), key=_idx)
        st["members"] = members
        for m in st["maps"].values():
            self.ce_tree_map.update(m)
        self.ce_tree_map[cid] = {"leader": self.name, "members": members,
                                 "represents": dict(st["represents"])}
        targets = [n for n in s.cluster(cid).nodes if n != self.name and n not in dead]
        # provisional children: the members of this cluster (and its distant nodes) already have
        # this node as parent, so it sends them heartbeats (and answers their probes as their
        # parent) while it is still running the elections of the upper clusters
        for n in members + [d for d in s.cluster(cid).contributors if d not in dead]:
            if n != self.name and n not in self.children:
                self.children.append(n)
        payload = {"type": "ce_leader", "from": self.name, "round_id": key[0], "epoch": key[1],
                   "cluster": cid, "leader": self.name, "bid": self.ce_my_bid, "members": members}
        self.ce_log(key, f"level {self._ce_level(cid)}, cluster {cid}: I am the leader; announcing it to the "
                         f"{len(targets)} node(s) of the cluster {targets}")
        self.ft_log("ce_leader_announced", round_id=key[0], cluster=cid, level=self._ce_level(cid),
                    members=members, targets=len(targets))
        await asyncio.gather(*[self._ce_send(t, dict(payload)) for t in targets])

    def _ce_lose(self, key, cid: str, leader: str) -> None:
        self.ce_lost = cid
        if cid in self.ce_won:
            self.ce_won.remove(cid)
        self.ce_log(key, f"level {self._ce_level(cid)}, cluster {cid}: lost the election, leader is {leader}")
        self._ce_finalize_roles(key)

    # ============================================================ discovery
    async def _ce_discover(self, key, siblings: list[str]) -> dict:
        if not siblings:
            return {}
        self.ce_log(key, f"looking for the leaders of the sibling cluster(s) {siblings}")
        results = await asyncio.gather(*[self._ce_find_leader(key, sid) for sid in siblings])
        if self.ce_key != key:
            return {}
        found = {sid: leader for sid, leader in zip(siblings, results) if leader is not None}
        self.ce_log(key, f"leaders found: {found}"
                         f"{'' if len(found) == len(siblings) else f'; without answer: {sorted(set(siblings) - set(found))}'}")
        return found

    async def _ce_find_leader(self, key, sid: str) -> str | None:
        """Asks nodes of cluster `sid`, one after another, who leads `sid` in this round."""
        s = self.ce_structure
        nodes = [n for n in s.candidates_of(sid) if n not in self._ce_dead() and n != self.name]
        # A cluster of level L elects its leader only after its candidates have found the leaders
        # of their own sibling clusters (levels L-1, L-2, ...), each of which may wait a full
        # search timeout when a sibling has no live node. Scale the timeout with the level so
        # that a node does not give up on `sid` while `sid` is still waiting for a lower level.
        timeout = 2.0 * float(self.ft_cfg["leader_timeout"]) * max(1, self._ce_level(sid)) + self.rtt(nodes)
        deadline = time.time() + timeout
        i = 0
        while time.time() < deadline and self.ce_key == key and nodes:
            if sid in self.ce_leaders:
                leader = self.ce_leaders[sid]
                self.ce_log(key, f"cluster {sid}: leader {leader} already known (it contacted this node)")
                return leader
            target = nodes[i % len(nodes)]
            nonce = f"ceq-{self.name}-{sid}-{time.time():.6f}"
            fut = asyncio.get_running_loop().create_future()
            self._ce_waiters[nonce] = fut
            self.ce_log(key, f"asking {target} (node of cluster {sid}) who leads {sid}")
            self.ft_log("ce_query_sent", round_id=key[0], cluster=sid, to=target)
            ask_timeout = float(self.ft_cfg["probe_timeout"]) + 2.0 * self.link_latency(target)
            ok = await self._ce_send(target, {"type": "ce_query", "from": self.name, "round_id": key[0],
                                              "epoch": key[1], "cluster": sid, "nonce": nonce})
            reply = None
            if ok:
                try:
                    reply = await asyncio.wait_for(fut, timeout=ask_timeout)
                except asyncio.TimeoutError:
                    reply = None
            self._ce_waiters.pop(nonce, None)
            if self.ce_key != key:
                return None          # a newer election started meanwhile
            if reply is not None and reply.get("stale") and reply.get("current"):
                cur = tuple(int(v) for v in reply["current"])
                if _key_order(cur) > _key_order(key):
                    # the asked node is already in a newer election (e.g. another round of the
                    # same epoch after a partial commit): join it
                    self.ce_log(key, f"{target} is already in the election r={cur[0]} e={cur[1]}: joining it")
                    self.ce_begin(cur[0], cur[1], reason=f"newer election reported by {target}")
                    return None
            if reply is not None and reply.get("leader"):
                leader = reply["leader"]
                self.ce_log(key, f"{target} answered: {sid} is led by {leader}")
                self.ft_log("ce_reply_received", round_id=key[0], cluster=sid, sender=target, leader=leader)
                self.ce_leaders.setdefault(sid, leader)
                return leader
            if reply is not None:
                self.ce_log(key, f"{target} answered: {sid} has not chosen its leader yet; asking again")
                await asyncio.sleep(0.3)
                continue
            self.ce_log(key, f"no answer from {target}; asking another node of {sid}", info=True)
            i += 1
            if not ok:
                # The message could not even be sent (crashed node: connection refused at once).
                # Without a pause this loop retries tens of thousands of times per second and
                # starves the event loop: no heartbeats, no pongs, and the node is then wrongly
                # suspected by its own children.
                await asyncio.sleep(max(0.0, min(0.5, deadline - time.time())))
        if self.ce_key != key:
            return None
        self.ce_log(key, f"cluster {sid}: no leader found in {timeout:.0f}s; it does not take part this round", info=True)
        self.ft_log("ce_cluster_missing", round_id=key[0], cluster=sid)
        return None

    # ===================================================== incoming messages
    async def ce_dispatch(self, msg: dict) -> None:
        mtype = msg.get("type")
        sender = msg.get("from")
        key = (int(msg.get("round_id", 0)), int(msg.get("epoch", 0)))

        if mtype == "ce_start":
            m = msg.get("membership")
            if m is not None and getattr(self, "ft_fault_tolerant", False):
                self.ft_adopt_membership(m, source=sender, trigger_election=False)
            scope = msg.get("scope")
            self.ce_log(key, f"election start of round {key[0]} received from {sender}"
                             f"{f' for cluster {scope}' if scope else ''}")
            if scope:
                # pass it on to the clusters below before starting (roles of the last tree still known)
                dead = set((m or {}).get("dead", self._ce_dead()))
                await self._ce_forward_start(key, scope, dict(msg), dead)
            self.ce_begin(key[0], key[1], reason=f"{msg.get('reason', 'start')} (from {sender})")
            return

        if mtype == "ce_reply":
            fut = self._ce_waiters.get(msg.get("nonce"))
            if fut is not None and not fut.done():
                fut.set_result(msg)
            return

        if sender in self._ce_dead():
            # a node declared dead does not take part in elections until it is readmitted
            self.ce_log(self.ce_key, f"ignoring {mtype} from {sender}: it is declared dead", info=True)
            if getattr(self, "ft_fault_tolerant", False):
                await self._ce_send(sender, {"type": "membership_update", "from": self.name,
                                             "membership": self._ft_membership_wire()})
            return

        # older election: tell the sender, newer: join it
        if self.ce_key is not None and _key_order(key) < _key_order(self.ce_key):
            if mtype == "ce_query":
                await self._ce_send(sender, {"type": "ce_reply", "from": self.name, "nonce": msg.get("nonce"),
                                             "round_id": key[0], "epoch": key[1], "leader": None, "stale": True,
                                             "current": list(self.ce_key)})
            if getattr(self, "ft_fault_tolerant", False):
                await self._ft_notify_stale(sender)
            return
        if self.ce_restored and key == self.ce_key and mtype == "ce_bid":
            # this node restarted while the election of this key was still running:
            # its election state was lost, so it takes part again from scratch
            self.ce_restored = False
            self.ce_key = None
        if self.ce_key is None or _key_order(key) > _key_order(self.ce_key):
            if getattr(self, "ft_fault_tolerant", False) and key[1] > self.ft_epoch:
                # our membership view is outdated: fetch it (the election starts anyway)
                self.spawn_background_task(self._ft_send_safe(sender, {"type": "membership_request",
                                                                       "from": self.name}))
            self.ce_begin(key[0], key[1], reason=f"joined after a {mtype} from {sender}")
            if self.ce_key != key:
                return

        if mtype == "ce_join":
            cid = msg.get("cluster")
            st = self._ce_st(cid)
            if st.get("leader") == self.name and sender not in self._ce_dead() \
                    and sender in self.ce_structure.cluster(cid).nodes:
                st.setdefault("members", [])
                if sender not in st["members"]:
                    st["members"] = sorted(st["members"] + [sender], key=_idx)
                if sender not in self.children:
                    self.children.append(sender)
                self.ce_log(key, f"cluster {cid}: {sender} joined late; it is now a child of this node")
                self.ft_log("ce_late_join", round_id=key[0], cluster=cid, sender=sender)
            return
        if mtype == "ce_bid":
            self._ce_on_bid(key, msg)
        elif mtype == "ce_leader":
            await self._ce_on_leader(key, msg)
        elif mtype == "ce_query":
            cid = msg.get("cluster")
            leader = self.ce_leaders.get(cid)
            bid = self.ce_my_bid if leader == self.name else self.ce_leader_bids.get(cid)
            await self._ce_send(sender, {"type": "ce_reply", "from": self.name, "nonce": msg.get("nonce"),
                                         "round_id": key[0], "epoch": key[1], "cluster": cid, "leader": leader,
                                         "bid": bid})
            self.ce_log(key, f"{sender} asked who leads {cid}: answered "
                             f"{leader if leader else 'not chosen yet'}")
            self.ft_log("ce_query_answered", round_id=key[0], cluster=cid, sender=sender, leader=leader)

    def _ce_on_bid(self, key, msg: dict) -> None:
        cid = msg["cluster"]
        st = self._ce_st(cid)
        sender = msg["from"]
        new = {n: b for n, b in (msg.get("bids") or {}).items() if n not in st["bids"]}
        st["bids"].update(new)
        st["candidates"] |= set(msg.get("candidates") or []) | {sender}
        if msg.get("represents"):
            st["represents"][sender] = msg["represents"]
            # the sender won its own cluster: we now know who leads it
            self.ce_leaders.setdefault(msg["represents"], sender)
        if msg.get("_tree"):
            st["maps"][sender] = msg["_tree"]
        if new:
            self.ce_log(key, f"level {self._ce_level(cid)}, cluster {cid}: bids received from {sender}: "
                             f"{self._ce_fmt_bids(new)}")
            self.ft_log("ce_bid_received", round_id=key[0], cluster=cid, sender=sender, bids=new)

    async def _ce_on_leader(self, key, msg: dict) -> None:
        cid = msg["cluster"]
        leader = msg["leader"]
        bid = msg.get("bid")
        st = self._ce_st(cid)
        current = st["leader"]
        if current is not None and current != leader:
            cur_bid = st["leader_bid"] if st["leader_bid"] is not None else self.ce_leader_bids.get(cid)
            if _bid_order(leader, bid) <= _bid_order(current, cur_bid):
                self.ce_log(key, f"cluster {cid}: {leader} also claimed it, but {current} has the better bid; "
                                 f"keeping {current}")
                if current == self.name:
                    # make the other claimant step down
                    await self._ce_send(leader, {"type": "ce_leader", "from": self.name, "round_id": key[0],
                                                 "epoch": key[1], "cluster": cid, "leader": self.name,
                                                 "bid": self.ce_my_bid, "members": sorted(st["bids"], key=_idx)})
                return
            self.ce_log(key, f"cluster {cid}: {leader} has a better bid than {current}; {leader} is the leader")
        st["leader"] = leader
        st["leader_bid"] = bid
        self.ce_leaders[cid] = leader
        self.ce_leader_bids[cid] = bid
        if msg.get("members"):
            st["members"] = list(msg["members"])
        st["event"].set()
        if msg.get("handover"):
            self.ce_log(key, f"level {self._ce_level(cid)}, cluster {cid}: {msg.get('from')} (previous leader) "
                             f"hands the cluster over to {leader} (better bid)")
        else:
            self.ce_log(key, f"level {self._ce_level(cid)}, cluster {cid}: {leader} announced that it leads it")
        self.ft_log("ce_leader_received", round_id=key[0], cluster=cid, leader=leader, sender=msg.get("from"))
        # a member that lost this cluster knows its parent right away (before any request of the round)
        if leader != self.name and self.name in st["candidates"] and self.ce_lost is None \
                and (cid not in self.ce_won or current == self.name):
            self._ce_lose(key, cid, leader)
        # the leader decided without this node's bid (it joined late): ask it to count this node
        # as a child, otherwise it would never send it requests nor heartbeats
        if leader != self.name and self.ce_lost == cid and msg.get("members") is not None \
                and self.name not in msg["members"]:
            self.ce_log(key, f"cluster {cid}: {leader} did not count this node among its members; "
                             f"asking it to add it")
            await self._ce_send(leader, {"type": "ce_join", "from": self.name, "round_id": key[0],
                                         "epoch": key[1], "cluster": cid})

    # ================================================================ roles
    def ce_children_of_won(self) -> list[str]:
        """Members (and attached distant nodes) of the clusters this node has won so far."""
        children: list[str] = []
        dead = self._ce_dead()
        for cid in self.ce_won:
            st = self._ce_st(cid)
            members = st.get("members") or sorted(st["bids"], key=_idx)
            # distant nodes attached to this cluster send their contribution to its leader
            distant = [n for n in self.ce_structure.cluster(cid).contributors if n not in dead]
            for n in list(members) + distant:
                if n != self.name and n not in children:
                    children.append(n)
        return children

    def ce_current_children(self) -> list[str]:
        """
        Children to keep alive. Once the roles are final, the children of the tree. While this
        node is still electing the upper levels (e.g. waiting for a sibling cluster with no live
        node), the members of the clusters it has already won: they already treat it as their
        parent and would otherwise suspect it after one detector timeout of silence.
        """
        if getattr(self, "ce_ready", True) or self.ce_key is None:
            return list(getattr(self, "children", []) or [])
        return self.ce_children_of_won()

    def _ce_finalize_roles(self, key) -> None:
        children = self.ce_children_of_won()
        level = 0
        for cid in self.ce_won:
            level = max(level, self._ce_level(cid))
        parent = self._ce_st(self.ce_lost)["leader"] if self.ce_lost else None
        self.children = children
        self.immediate_leader = parent
        self.is_root = self.ce_structure.top in self.ce_won
        self.leader_level = level
        self.last_parent_contact = time.time()
        self.ce_ready = True
        role = "ROOT" if self.is_root else ("leader" if children else "node")
        self.ce_log(key, f"roles for round {key[0]}: {role}; parent {parent}; children {children}; "
                         f"leads level(s) {[self._ce_level(c) for c in self.ce_won]}", info=True)
        self.ft_log("ce_roles", round_id=key[0], parent=parent, children=children, is_root=bool(self.is_root),
                    leader_level=level, won=list(self.ce_won), lost=self.ce_lost)
        if self.is_root:
            self.ft_log("ce_root", round_id=key[0], leader_level=level)
        self.ft_checkpoint()

    def ce_parent_of(self, name: str) -> str | None:
        """Parent of `name` in this round, as far as this node knows (used by the failure handling)."""
        if name == self.name:
            return self.immediate_leader
        chain = self.ce_structure.chain.get(self.name, [])
        # leader of the lowest cluster on this node's chain that `name` leads -> its parent is the
        # leader of the next cluster up with a different leader
        led = [c for c in chain if self.ce_leaders.get(c) == name]
        if not led:
            return None
        top = max(led, key=self._ce_level)
        for c in chain:
            if self._ce_level(c) > self._ce_level(top) and self.ce_leaders.get(c) not in (None, name):
                return self.ce_leaders[c]
        return None

    def ce_siblings_under(self, leader: str) -> list[str]:
        """The members of the cluster where this node lost (they share the same parent)."""
        if not self.ce_lost:
            return []
        st = self._ce_st(self.ce_lost)
        members = list(st.get("members") or sorted(st["bids"], key=_idx))
        members += [n for n in self.ce_structure.cluster(self.ce_lost).contributors if n not in members]
        return [n for n in members if n != leader]

    # =================================================== round of the root
    async def ce_start_round_as_root(self, key) -> None:
        round_id = key[0]
        self.ce_log(key, f"this node is the ROOT of round {round_id}: starting the aggregation")
        if round_id > self.fl_rounds:
            return
        if getattr(self, "ft_fault_tolerant", False):
            self.spawn_background_task(self.ft_root_round_cycle(key))
        else:
            self.spawn_background_task(self.run_subtree_round())

    async def ce_after_round(self, round_id: int) -> None:
        """Called by the root once round_id is complete: elect the tree of the next round."""
        nxt = int(round_id) + 1
        if nxt > self.fl_rounds:
            return
        membership = None
        if getattr(self, "ft_fault_tolerant", False) and self.ce_pending_rejoin:
            membership = self.ft_membership_with_rejoins()
        epoch = int(membership["epoch"]) if membership else int(getattr(self, "ft_epoch", 0))
        await self.ce_broadcast_start(nxt, epoch, membership=membership, reason="next_round")

    # ======================================================= tree of a round
    # Every contribution carries the parent of every node of the subtree that
    # sent it ("_tree", not counted as protocol traffic), so the root knows the
    # tree that was actually used in the round, whatever was elected and
    # whoever failed. It saves it, with the distance of every link, after
    # every committed round.
    def ce_tree_reset(self, alg_name: str) -> None:
        self.ce_round_tree[alg_name] = {self.name: {"parent": None if self.is_root else self.immediate_leader,
                                                    "cap": round(self.round_capacity(), 4),
                                                    "cap_base": round(float(self.capacity or 0.0), 4),
                                                    "samples": int(self.current_batch_size())}}

    def ce_tree_add(self, alg_name: str, msg: dict | None) -> None:
        t = (msg or {}).get("_tree")
        if isinstance(t, dict):
            self.ce_round_tree.setdefault(alg_name, {}).update(t)

    def ce_tree_of(self, alg_name: str) -> dict:
        t = self.ce_round_tree.get(alg_name)
        if not t:
            self.ce_tree_reset(alg_name)
            t = self.ce_round_tree[alg_name]
        return dict(t)

    def ce_save_round_figure(self, round_id: int, epoch: int) -> None:
        """
        The root records the tree actually used in round_id, with the distance of every link.
        """
        try:
            import json
            from settings.network import distance_km
            parents: dict = {}
            for alg_name in self.algs:
                parents.update(self.ce_round_tree.get(alg_name) or {})
            parents[self.name] = dict(parents.get(self.name) or {}, parent=None)
            parents[self.name].setdefault("cap", round(self.round_capacity(), 4))
            s = self.ce_structure
            pos = getattr(self, "net_positions", None) or {}
            leaders = {}
            for cid, c in s.clusters.items():
                lead = [n for n in s.candidates_of(cid) if n in parents
                        and (parents[n]["parent"] is None or parents[n]["parent"] not in c.nodes)]
                leaders[cid] = lead[0] if len(lead) == 1 else None
            links = []
            for n, info in sorted(parents.items(), key=lambda kv: _idx(kv[0])):
                p = info.get("parent")
                if p:
                    links.append({"child": n, "parent": p, "cluster": s.lowest_common(n, p),
                                  "distance_km": round(distance_km(pos, n, p), 3),
                                  "latency_ms": round(1000 * self._lat_between(n, p), 3)})
            out_dir = self.node_dir.parent.parent / "topology_rounds"
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = f"round_{int(round_id):03d}"
            dead = sorted(self._ce_dead(), key=_idx)
            (out_dir / f"{stem}.json").write_text(json.dumps({
                "round": int(round_id), "epoch": int(epoch), "root": self.name,
                "election_key": list(self.ce_key) if self.ce_key else None, "election_mode": self.ce_mode,
                "dead": dead, "leaders": leaders, "links": links,
                "parents": {n: v["parent"] for n, v in parents.items()},
                "capacity_of_round": {n: v.get("cap") for n, v in parents.items()},
                "capacity_base": {n: v.get("cap_base") for n, v in parents.items()},
                "samples": {n: v.get("samples") for n, v in parents.items()},
                "cluster_tree": s.as_nested()}, indent=1))
            if getattr(self, "plots_enabled", True):
                from settings.topology import plot_round_tree
                plot_round_tree(s, parents, pos, out_dir / f"{stem}.png", round_id=round_id, epoch=epoch,
                                dead=set(dead), latency_ms={(l["child"], l["parent"]): l["latency_ms"]
                                                            for l in links}
                                if getattr(self, "simulate_network_latency", False) else None)
            self.ce_log(self.ce_key, f"tree used in round {round_id} saved to {out_dir / stem}.json/.png "
                                     f"(root {self.name}, {len(links)} link(s))")
        except Exception as e:
            import traceback
            self.logger.info(f" - Node {self.name}] [ELECTION] could not save the tree of round {round_id}: "
                             f"{''.join(traceback.format_exception(type(e), e, e.__traceback__))}")

    def _lat_between(self, a: str, b: str) -> float:
        """One-way simulated latency between two nodes (any pair, from the shared positions)."""
        if not getattr(self, "simulate_network_latency", False):
            return 0.0
        from settings.network import distance_km, one_way_latency_s
        return one_way_latency_s(distance_km(getattr(self, "net_positions", None) or {}, a, b),
                                 self.base_latency_ms, self.latency_per_unit)


def _idx(name: str) -> int:
    try:
        return int(str(name)[1:])
    except ValueError:
        return 10 ** 9
