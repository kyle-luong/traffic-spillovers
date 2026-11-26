#!/bin/bash
# One arm, from the study's pinned source, in the submitting checkout's locked environment.
set -euo pipefail
stage=$1 out=$2 data=$3 device=$4
module load uv/0.13.5
export UV_PROJECT_ENVIRONMENT=$SLURM_SUBMIT_DIR/.venv UV_CACHE_DIR=$SLURM_SUBMIT_DIR/cache/uv
cd "$out/src"
uv run --locked python -u run.py "$stage" --task "${SLURM_ARRAY_TASK_ID:-0}" --out "$out" --data-dir "$data" --device "$device"
