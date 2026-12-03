#!/bin/bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# ---------------------------------------------------------------
# Read n_runs and the active dataset's task_type/mode
# once, up front — every run shares the same dataset config, only
# RUN_ID (and therefore the derived global_run_seed) changes between
# runs, mirroring launch_nodes.sh's own dataset lookup logic.
# ---------------------------------------------------------------
read -r N_RUNS DATASET_NAME TASK_TYPE MODE <<< "$("$PYTHON_BIN" -c "
import sys
from settings.config import load_yaml_config, CONFIG_PATH
cfg = load_yaml_config(CONFIG_PATH)
active = list(cfg['dataset'].keys())
if len(active) != 1:
    print(f'Error: expected exactly 1 active dataset, found {len(active)}: {active}', file=sys.stderr)
    sys.exit(1)
dataset_name = active[0]
d = cfg['dataset'][dataset_name]
from settings.config import topology_mode
mode = topology_mode(cfg)
n_runs = cfg.get('n_runs', 1)
print(n_runs, dataset_name, d['task_type'], mode)
")"

echo "Orchestrating $N_RUNS run(s) for dataset=$DATASET_NAME ($TASK_TYPE, $MODE)"

for i in $(seq 1 "$N_RUNS"); do
    echo ""
    echo "=== Starting run $i/$((N_RUNS)) ==="

    # Launch this run's nodes in the background (still needs --no-attach
    # so THIS script keeps control instead of tmux immediately taking over)
    RUN_ID="$i" "$DIR/launch_nodes.sh" --no-attach

    MARKER_PATH="$DIR/resources/$TASK_TYPE/default/$DATASET_NAME/$MODE/run_${i}/experiment_complete.txt"

    # Watcher: kills the tmux session as soon as the marker appears,
    # which automatically detaches the foreground `attach` below
    (
        while [ ! -f "$MARKER_PATH" ]; do
            sleep 5
        done
        echo ""
        echo "Run $i completed — closing this session automatically."
        tmux kill-session -t "FedDeltaVAR-run${i}" 2>/dev/null || true
    ) &
    WATCHER_PID=$!

    # Attach in the FOREGROUND, so the user actually sees this run live —
    # this call blocks until the session is killed (by the watcher above,
    # or manually), then control returns here automatically
    tmux attach-session -t "FedDeltaVAR-run${i}" 2>/dev/null || true

    # Make sure the watcher subshell isn't left dangling
    wait "$WATCHER_PID" 2>/dev/null || true

    pkill -9 -f "node_main.py" 2>/dev/null || true
    sleep 2
done

echo ""
echo "All $N_RUNS run(s) completed."