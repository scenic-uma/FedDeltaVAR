#!/usr/bin/env python3
"""
Runs a suite of fault-tolerance experiments.

    python fault_experiments/run_fault_experiments.py --suite fault_experiments/suites/fault_tolerance_experiments.yaml
    python fault_experiments/run_fault_experiments.py --suite ... --only E1_failover --parallel 2
    python fault_experiments/run_fault_experiments.py --suite ... --list
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from settings.config import load_yaml_config, CONFIG_PATH, topology_mode  # noqa: E402

# short aliases usable in a `matrix:` block
ALIASES = {
    "protocol": "fault_tolerance.protocol",
    "leader_timeout": "fault_tolerance.leader_timeout",
    "heartbeat_interval": "fault_tolerance.heartbeat_interval",
}


def deep_merge(base: dict, extra: dict, replace_keys=("dataset",)) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if k in replace_keys or not isinstance(v, dict) or not isinstance(out.get(k), dict):
            out[k] = copy.deepcopy(v)
        else:
            out[k] = deep_merge(out[k], v, replace_keys=())
    return out


def set_path(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def expand_experiments(suite: dict) -> list[dict]:
    """
    Expands `matrix:` blocks into one experiment per combination.
    """
    out = []
    for exp in suite.get("experiments", []):
        matrix = exp.get("matrix")
        if not matrix:
            out.append(dict(exp, scenario_params=exp.get("scenario_params", {})))
            continue
        keys = list(matrix)
        for combo in itertools.product(*[matrix[k] for k in keys]):
            e = copy.deepcopy(exp)
            e.pop("matrix")
            e.setdefault("overrides", {})
            e.setdefault("scenario_params", {})
            tags = []
            labels = []
            for k, v in zip(keys, combo):
                # a matrix value may be {label: short_name, value: actual_value}
                label = v
                if isinstance(v, dict) and "value" in v:
                    label, v = v.get("label", v["value"]), v["value"]
                labels.append(label)
                if k.startswith("scenario."):
                    e["scenario_params"][k.split(".", 1)[1]] = v
                elif k == "topology":
                    e["overrides"]["single_cluster"] = (v == "flat")
                else:
                    set_path(e["overrides"], ALIASES.get(k, k), v)
                tags.append(f"{k.split('.')[-1]}-{label}")
            safe = lambda t: "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(t))  # noqa: E731
            e["name"] = f"{exp['name']}__" + "__".join(safe(t) for t in tags)
            e["factors"] = {k.split(".")[-1]: lab for k, lab in zip(keys, labels)}
            out.append(e)
    return out


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex((host, port)) == 0


def render_scenario(path: str | None, params: dict, dst: Path) -> Path | None:
    if not path:
        return None
    text = (REPO / path).read_text() if not Path(path).is_absolute() else Path(path).read_text()
    for k, v in params.items():
        text = text.replace("${" + k + "}", "null" if v is None else str(v).lower() if isinstance(v, bool) else str(v))
    dst.write_text(text)
    return dst


class Progress:
    """
    Live, human-readable progress of one run, printed to the terminal.

    Every line is prefixed with a short tag (experiment + seed) so that runs
    executed in parallel can be told apart. Node events are read incrementally
    from the event log of each node, so nothing has to be parsed from the node logs.
    """

    # events worth a line on the terminal, and how to phrase them
    LABELS = {
        "crash": "CRASH {node} ({point})",
        "freeze_start": "FREEZE {node} for {duration}s ({point})",
        "freeze_end": "{node} unfrozen",
        "suspect": "{node} suspects {target}",
        "declare_dead": "{node} declares {target} dead -> new membership (epoch {new_epoch})",
        "root_takeover": "{node} is the NEW ROOT",
        "rejoined": "{node} readmits {target} at the next election",
        "round_aborted": "round {round} aborted on {node} ({reason})",
        "quorum_fail": "round {round}: no quorum on {node} ({responders}/{needed} responders)",
        "contribution_rejected": "{node} rejected a duplicated contribution from {sender}",
        "run_finished": "{node}: run finished ({reason})",
    }

    def __init__(self, tag: str, enabled: bool = True, every: float = 30.0):
        self.tag = tag
        self.enabled = enabled
        self.every = every
        self.offsets: dict[Path, int] = {}
        self.last_round_printed = 0
        self.last_print = time.time()
        self.seen_suspects: set[str] = set()
        self.failover_elections: set[tuple] = set()

    def say(self, msg: str) -> None:
        if self.enabled:
            print(f"[{time.strftime('%H:%M:%S')}] [{self.tag}] {msg}", flush=True)
            self.last_print = time.time()

    def heartbeat(self, msg: str) -> None:
        """
        Prints a status line only if nothing was printed for a while.
        """
        if time.time() - self.last_print >= self.every:
            self.say(msg)

    def poll_events(self, run_dir: Path) -> None:
        """
        Reads the lines appended to every node's event log since the last call.
        """
        d = run_dir / "ft" / "events"
        if not d.exists():
            return
        for f in sorted(d.glob("N*.csv")):
            pos = self.offsets.get(f, 0)
            try:
                with open(f, "r", newline="") as fh:
                    fh.seek(pos)
                    chunk = fh.read()
            except OSError:
                continue
            if not chunk:
                continue
            complete = chunk[:chunk.rfind("\n") + 1]   # never parse a half-written line
            self.offsets[f] = pos + len(complete.encode("utf-8"))
            for row in csv.reader(io.StringIO(complete)):
                if not row or row[0] == "t" or len(row) < 7:
                    continue
                self._handle(row)

    def _handle(self, row: list[str]) -> None:
        _t, node, event, rnd, epoch, alg, detail = row[:7]
        try:
            info = json.loads(detail) if detail else {}
        except json.JSONDecodeError:
            info = {}
        if event == "commit":
            # one line per round, when its first algorithm is committed
            r = int(rnd) if rnd else 0
            if r > self.last_round_printed:
                self.last_round_printed = r
                self.say(f"round {r} committed by {node} (state version {info.get('version')}, "
                         f"{info.get('responders')} nodes answered)")
            return
        if event == "ce_root" and epoch not in ("", "0"):
            # root elected in a new epoch, i.e. after a membership change (failure / rejoin)
            key = (rnd, epoch)
            if key not in self.failover_elections:
                self.failover_elections.add(key)
                self.seen_suspects.clear()
                self.say(f"{node} ELECTED root of round {rnd} in epoch {epoch} (after a membership change)")
            return
        if event == "suspect":
            target = info.get("target")
            if target in self.seen_suspects:
                return          # every child suspects: report the first one only
            self.seen_suspects.add(target)
        if event in ("membership_adopted",) or event not in self.LABELS:
            return
        if event == "root_takeover":
            self.seen_suspects.clear()
        fields = {"node": node, "round": rnd, **{k: v for k, v in info.items() if not isinstance(v, (dict,))}}
        if isinstance(fields.get("target"), list):
            fields["target"] = ",".join(fields["target"])
        try:
            self.say(self.LABELS[event].format_map(_Default(fields)))
        except Exception:
            self.say(f"{event} on {node}")


class _Default(dict):
    def __missing__(self, key):
        return "?"


class Run:
    def __init__(self, suite: dict, exp: dict, seed: int, slot: int, python: str):
        self.suite = suite
        self.exp = exp
        self.seed = seed
        self.slot = slot
        self.python = python
        self.root = Path(suite["results_dir"]) / exp["name"] / f"seed_{seed}"
        self.procs: dict[str, subprocess.Popen] = {}
        self.restarts: list[dict] = []
        self.progress = Progress(f"{exp['name'][:60]} seed={seed}", enabled=not suite.get("_quiet", False),
                                 every=float(suite.get("progress_every", 30)))

    # ---------------------------------------------------------------- config
    def build_overrides(self) -> dict:
        ov = deep_merge(self.suite.get("base", {}), self.exp.get("overrides", {}))
        ov["n_runs"] = int(self.suite.get("seeds", 1))
        ov["auto_start"] = True
        ov["base_port"] = 20000 + 2000 * self.slot
        ov.setdefault("fault_tolerance", {})["instrument"] = True
        return ov

    def env(self, extra: dict | None = None) -> dict:
        e = dict(os.environ)
        e.update({
            "FEDDELTA_CONFIG_OVERRIDES": str(self.root / "overrides.yaml"),
            "FEDDELTA_DATASET_PARENT": str(self.root),
            "RUN_ID": str(self.seed),
            "PYTHONUNBUFFERED": "1",
            "TF_CPP_MIN_LOG_LEVEL": "3",
            "MPLBACKEND": "Agg",
        })
        if self.scenario_path:
            e["FEDDELTA_FAULT_SCENARIO"] = str(self.scenario_path)
        else:
            e.pop("FEDDELTA_FAULT_SCENARIO", None)
        e.update(extra or {})
        return e

    def run_dir(self, cfg: dict) -> Path:
        ds = next(iter(cfg["dataset"]))
        mode = topology_mode(cfg)
        return self.root / ds / mode / f"run_{self.seed}"

    # ------------------------------------------------------------- lifecycle
    def launch_node(self, name: str, extra_env: dict | None = None) -> None:
        log = open(self.root / "logs" / f"{name}.log", "a")
        self.procs[name] = subprocess.Popen(
            [self.python, str(REPO / "node_main.py"), name],
            cwd=str(REPO), env=self.env(extra_env), stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def kill_all(self) -> None:
        for p in self.procs.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    pass
        for p in self.procs.values():
            try:
                p.wait(timeout=5)
            except Exception:
                pass

    def execute(self, force: bool = False) -> dict:
        summary_path = self.root / "run_summary.json"
        if summary_path.exists() and not force:
            prev = json.loads(summary_path.read_text())
            if prev.get("status") != "partition_failed":   # setup failures are always retried
                return prev
        if self.root.exists():
            shutil.rmtree(self.root)
        (self.root / "logs").mkdir(parents=True)

        overrides = self.build_overrides()
        (self.root / "overrides.yaml").write_text(yaml.safe_dump(overrides, sort_keys=False))
        self.scenario_path = render_scenario(self.exp.get("scenario"), self.exp.get("scenario_params", {}),
                                             self.root / "scenario.yaml")
        cfg = deep_merge(load_yaml_config(CONFIG_PATH), overrides)
        run_dir = self.run_dir(cfg)

        t0 = time.time()
        ds = next(iter(cfg["dataset"]))
        topo = topology_mode(cfg)
        proto = cfg.get("fault_tolerance", {}).get("protocol", "baseline")
        self.progress.say(f"START  dataset={ds}  nodes={cfg.get('n_nodes')}  topology={topo}  "
                          f"protocol={proto}  scenario={Path(self.exp.get('scenario') or 'none').stem}")
        self.progress.say(f"partitioning {ds} (log: {self.root / 'logs' / 'partition.log'})")

        returncode, tail = self._run_partition(t0)
        if returncode != 0:
            self._finish("partition_failed", t0, run_dir, {})
            raise SystemExit(
                f"\n[suite] Dataset partitioning failed for {self.exp['name']} (seed {self.seed}). "
                f"Nothing else will run until this is fixed.\n"
                f"Full log: {self.root / 'logs' / 'partition.log'}\n"
                f"----- last lines -----\n{tail}\n----------------------")
        n = int((run_dir / "n_nodes.txt").read_text().strip())
        self.progress.say(f"partition done in {time.time() - t0:.0f}s: {n} node(s)")

        base_port = int(overrides["base_port"])
        busy = [p for p in range(base_port, base_port + n) if port_in_use(p)]
        if busy:
            raise RuntimeError(f"Ports {busy[:5]}... are in use: kill leftover node processes "
                               f"(pkill -f node_main.py) before running experiments.")

        try:
            for i in range(1, n + 1):
                self.launch_node(f"N{i}")
            self.progress.say(f"launched {n} node processes (logs: {self.root / 'logs'}/N*.log); "
                              f"waiting for the first round")
            status = self._monitor(run_dir, n, t0, t_launch=time.time())
        finally:
            self.kill_all()
        self.progress.poll_events(run_dir)
        self.progress.say(f"END    status={status.upper()}  rounds={self.progress.last_round_printed}  "
                          f"time={time.time() - t0:.0f}s")
        return self._finish(status, t0, run_dir, {"n_nodes": n})

    @staticmethod
    def _interesting(line: str) -> bool:
        """
        Partition output lines worth echoing on the terminal (per-node split sizes are not).
        """
        if "Error" in line or "Traceback" in line:
            return True
        if " train -> " in line or " test -> " in line or "  " == line[:2]:
            return False
        return line.startswith(("[DATASET]", "[SYSTEM]"))

    def _run_partition(self, t0: float) -> tuple[int, str]:
        """
        Runs partition_dataset.py writing its output to logs/partition.log AS IT
        GOES, echoing the informative lines, and printing a status line while it
        is busy, so a slow dataset is never mistaken for a hung one.
        """
        log_path = self.root / "logs" / "partition.log"
        timeout = float(self.suite.get("partition_timeout", 3600))
        tail: list[str] = []
        with open(log_path, "w") as log:
            proc = subprocess.Popen([self.python, "-u", str(REPO / "partition_dataset.py")], cwd=str(REPO),
                                    env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            import threading
            lines: list[str] = []

            def reader():
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    lines.append(line.rstrip())

            th = threading.Thread(target=reader, daemon=True)
            th.start()
            shown = 0
            while proc.poll() is None:
                time.sleep(1.0)
                # echo the lines that tell where the partition is
                for line in lines[shown:]:
                    if self._interesting(line):
                        self.progress.say("  " + line[:160])
                shown = len(lines)
                self.progress.heartbeat(f"  still partitioning... {time.time() - t0:.0f}s elapsed")
                if time.time() - t0 > timeout:
                    proc.kill()
                    lines.append(f"[runner] partition_dataset.py killed after {timeout:.0f}s (partition_timeout)")
                    break
            th.join(timeout=5)
            for line in lines[shown:]:
                if self._interesting(line):
                    self.progress.say("  " + line[:160])
            tail = lines[-25:]
        return (proc.returncode if proc.returncode is not None else -9), "\n".join(tail)

    def _last_commit_time(self, run_dir: Path) -> float | None:
        d = run_dir / "ft" / "commits"
        if not d.exists():
            return None
        times = [f.stat().st_mtime for f in d.rglob("*.npz")]
        return max(times) if times else None

    def _monitor(self, run_dir: Path, n: int, t0: float, t_launch: float | None = None) -> str:
        global_timeout = float(self.suite.get("global_timeout", 1800))
        stall_timeout = float(self.suite.get("stall_timeout", 120))
        marker = run_dir / "experiment_complete.txt"
        handled_markers: set[str] = set()
        scheduled: list[tuple[float, str, int]] = []
        t_launch = t_launch or t0
        fl_rounds = None
        try:
            fl_rounds = int(yaml.safe_load((self.root / "overrides.yaml").read_text()).get("fl_rounds") or 0) or None
        except Exception:
            pass
        while True:
            time.sleep(0.5)
            now = time.time()
            self.progress.poll_events(run_dir)
            alive_now = sum(1 for p in self.procs.values() if p.poll() is None)
            self.progress.heartbeat(
                f"running: last committed round {self.progress.last_round_printed}"
                f"{'/' + str(fl_rounds) if fl_rounds else ''}, {alive_now}/{n} node processes alive, "
                f"{now - t0:.0f}s elapsed")
            if marker.exists():
                time.sleep(float(self.suite.get("grace_after_complete", 3)))
                return "completed"
            if now - t0 > global_timeout:
                return "timeout"
            last = self._last_commit_time(run_dir)
            if last is None:
                # nodes are still starting (imports, first election): be patient.
                # Counted from the node launch, NOT from the start of the partition.
                if now - t_launch > float(self.suite.get("startup_timeout", 300)):
                    self.progress.say(f"no round committed {now - t_launch:.0f}s after launching the nodes "
                                      f"-> marking as STALLED (see logs/N1.log)")
                    return "stalled"
            elif now - last > stall_timeout:
                self.progress.say(f"no new global state for {now - last:.0f}s -> marking as STALLED")
                return "stalled"
            # crash-recovery: relaunch nodes that asked for it
            cdir = run_dir / "ft" / "crash_markers"
            if cdir.exists():
                for f in cdir.glob("*.json"):
                    if f.name in handled_markers:
                        continue
                    handled_markers.add(f.name)
                    m = json.loads(f.read_text())
                    if m.get("restart_after") not in (None, "None", "null", ""):
                        scheduled.append((m["t"] + float(m["restart_after"]), m["node"],
                                          int(m.get("restart_count", 0)) + 1))
            for item in list(scheduled):
                t_due, node, count = item
                if now >= t_due and (node not in self.procs or self.procs[node].poll() is not None):
                    scheduled.remove(item)
                    self.launch_node(node, {"FEDDELTA_RESTART": "1", "FEDDELTA_RESTART_COUNT": str(count)})
                    self.restarts.append({"node": node, "t": now, "count": count})
                    self.progress.say(f"RESTARTING {node} (crash-recovery #{count})")
            alive = [p for p in self.procs.values() if p.poll() is None]
            if not alive and not scheduled:
                return "all_dead"

    def _finish(self, status: str, t0: float, run_dir: Path, extra: dict) -> dict:
        summary = {
            "experiment": self.exp["name"],
            "base_experiment": self.exp["name"].split("__")[0],
            "factors": self.exp.get("factors", {}),
            "seed": self.seed,
            "status": status,
            "wall_time_s": round(time.time() - t0, 2),
            "run_dir": str(run_dir),
            "scenario": self.exp.get("scenario"),
            "scenario_params": self.exp.get("scenario_params", {}),
            "overrides": self.build_overrides(),
            "restarts": self.restarts,
            **extra,
        }
        (self.root / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--only", nargs="*", help="run only experiments whose name starts with one of these")
    ap.add_argument("--seeds", help="comma-separated seed list (default: 1..suite.seeds)")
    ap.add_argument("--parallel", type=int, default=1, help="runs executed at the same time (each uses its own ports)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--force", action="store_true", help="re-run even if run_summary.json exists")
    ap.add_argument("--list", action="store_true", help="only list the expanded experiments")
    ap.add_argument("--quiet", action="store_true", help="only print one line per finished run")
    args = ap.parse_args()

    with open(args.suite) as f:
        suite = yaml.safe_load(f)
    if "results_dir" not in suite:
        # resources/<task_type>/<folder> (fault_tolerance by default), from the dataset of the suite
        base_cfg = deep_merge(load_yaml_config(CONFIG_PATH), suite.get("base", {}))
        ds_name = next(iter(base_cfg["dataset"]))
        ds_cfg = base_cfg["dataset"][ds_name]
        suite["results_dir"] = str(Path("resources") / ds_cfg["task_type"]
                                   / suite.get("folder", "fault_tolerance"))
    if not Path(suite["results_dir"]).is_absolute():
        suite["results_dir"] = str(REPO / suite["results_dir"])

    suite["_quiet"] = args.quiet
    exps = expand_experiments(suite)
    if args.only:
        exps = [e for e in exps if any(e["name"].startswith(o) for o in args.only)]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(range(1, int(suite.get("seeds", 1)) + 1))

    # an experiment may ask for fewer/more repetitions with its own `seeds:` key
    jobs = [(e, s) for e in exps
            for s in (seeds if args.seeds or "seeds" not in e else list(range(1, int(e["seeds"]) + 1)))]
    print(f"[suite] {suite.get('name')} : {len(exps)} experiment(s) x {len(seeds)} seed(s) = {len(jobs)} run(s)")
    if args.list:
        try:
            for e in exps:
                print("  -", e["name"], f"(seeds: {e.get('seeds', suite.get('seeds', 1))})")
        except BrokenPipeError:
            pass
        return

    def work(i_job):
        i, (e, s) = i_job
        slot = i % max(1, args.parallel)
        r = Run(suite, e, s, slot, args.python)
        t = time.time()
        res = r.execute(force=args.force)
        took = time.time() - t
        note = "  (already done, skipped; use --force to repeat)" if took < 1 else ""
        print(f"[{i + 1}/{len(jobs)}] {e['name']} seed={s}: {res['status']} ({took:.0f}s){note}", flush=True)
        return res

    if args.parallel <= 1:
        results = [work(j) for j in enumerate(jobs)]
    else:
        # each worker slot keeps its own port range; jobs are assigned round-robin
        results = []
        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            slots = [[(i, j) for i, j in enumerate(jobs) if i % args.parallel == k] for k in range(args.parallel)]
            futures = [pool.submit(lambda lst: [work(x) for x in lst], lst) for lst in slots]
            for f in futures:
                results.extend(f.result())

    ok = sum(1 for r in results if r["status"] == "completed")
    print(f"[suite] done: {ok}/{len(results)} completed. Results in {suite['results_dir']}")
    print(f"[suite] next: python fault_experiments/analyze_faults.py --results {suite['results_dir']}")


if __name__ == "__main__":
    main()
