#!/bin/bash
set -e

RUN_ID="${RUN_ID:-1}"
SESSION="FedDeltaVAR-run${RUN_ID}"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# ---------------------------------------------------------------
# Kill any leftover session/processes from a previous run
# ---------------------------------------------------------------
tmux kill-session -t "$SESSION" 2>/dev/null || true
pkill -9 -f "node_main.py" 2>/dev/null || true
sleep 1

# ---------------------------------------------------------------
# Step 1: partition the dataset FIRST, so we know the REAL node
# count before opening any terminal — a dataset may support fewer
# clients than the n_nodes configured in config.yaml. RUN_ID is
# forwarded so partition_dataset.py derives the same global_run_seed
# and writes to the matching run_<RUN_ID> output folder.
# ---------------------------------------------------------------
RUN_ID="$RUN_ID" "$PYTHON_BIN" "$DIR/partition_dataset.py"

# ---------------------------------------------------------------
# Step 2: read back the ACTUAL number of nodes the partition
# produced — this file is the single source of truth from here on,
# not the n_nodes value in config.yaml. Its path depends on
# task_type/dataset_name/mode/run_<RUN_ID>, so we derive
# it from config.yaml itself. Fails loudly if more than one dataset
# is active at once, since only a single dataset run is supported.
# ---------------------------------------------------------------
read -r DATASET_NAME TASK_TYPE MODE <<< "$("$PYTHON_BIN" -c "
import sys
from settings.config import load_yaml_config, CONFIG_PATH
cfg = load_yaml_config(CONFIG_PATH)
active = list(cfg['dataset'].keys())
if len(active) != 1:
    print(f'Error: expected exactly 1 active dataset in config.yaml, found {len(active)}: {active}', file=sys.stderr)
    sys.exit(1)
dataset_name = active[0]
d = cfg['dataset'][dataset_name]
from settings.config import topology_mode
mode = topology_mode(cfg)
print(dataset_name, d['task_type'], mode)
")"

N_NODES_FILE="$DIR/resources/$TASK_TYPE/default/$DATASET_NAME/$MODE/run_${RUN_ID}/n_nodes.txt"
if [ ! -f "$N_NODES_FILE" ]; then
echo "Error: $N_NODES_FILE not found. partition_dataset.py must write the real node count."
exit 1
fi
N=$(cat "$N_NODES_FILE")
echo "Run $RUN_ID: dataset provided $N real node(s). Launching $N terminal(s)."

# ---------------------------------------------------------------
# Step 3: configure LD_LIBRARY_PATH so TensorFlow can find the
# CUDA/cuDNN libraries installed via pip, for GPU support
# ---------------------------------------------------------------
NVIDIA_LIB_DIR="$("$PYTHON_BIN" -c "
import sysconfig, glob, os
site_packages = sysconfig.get_paths()['purelib']
nvidia_dir = os.path.join(site_packages, 'nvidia')
print(':'.join(glob.glob(os.path.join(nvidia_dir, '*', 'lib'))))
" 2>/dev/null)"

if [ -n "$NVIDIA_LIB_DIR" ]; then
export LD_LIBRARY_PATH="$NVIDIA_LIB_DIR:$LD_LIBRARY_PATH"
echo "Configured LD_LIBRARY_PATH for GPU support"
fi

# ---------------------------------------------------------------
# Step 4: open one tmux session with one window per REAL node.
# RUN_ID is forwarded to each node so it derives the same
# global_run_seed as partition_dataset.py and reads from the matching
# run_<RUN_ID> output folder.
# ---------------------------------------------------------------
tmux new-session -d -s "$SESSION" -n "N1" \
"bash -c \"cd '$DIR' && RUN_ID='$RUN_ID' '$PYTHON_BIN' node_main.py N1; exec bash\""

tmux set-option -t "$SESSION" mouse on
tmux set-option -t "$SESSION" status-left-length 30

for i in $(seq 2 "$N"); do
NAME="N$i"
tmux new-window -t "$SESSION" -n "$NAME" \
"bash -c \"cd '$DIR' && RUN_ID='$RUN_ID' '$PYTHON_BIN' node_main.py $NAME; exec bash\""
done

# ---------------------------------------------------------------
# Step 5: attach interactively, unless launched by the orchestrator
# (run_default_experiments.sh), which passes --no-attach so this script
# returns control immediately instead of blocking on the tmux session.
# ---------------------------------------------------------------
if [[ "$1" != "--no-attach" ]]; then
    tmux attach-session -t "$SESSION"
fi