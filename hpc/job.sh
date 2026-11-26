#!/bin/bash
# One arm from the run's pinned source, in an environment synced to that source's lockfile.
set -euo pipefail
stage=$1 root=$2 device=$3 task=${SLURM_ARRAY_TASK_ID:-0}
trap '(( $? == 0 )) || touch "$root/run/.failed/$stage-$task"' EXIT
module load uv/0.13.5
export UV_PROJECT_ENVIRONMENT=$SLURM_SUBMIT_DIR/.venv UV_CACHE_DIR=$SLURM_SUBMIT_DIR/cache/uv
cd "$root/src"
uv run --locked python -u run.py "$stage" --task "$task" --out "$root" --data-dir data --device "$device"
