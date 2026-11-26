#!/bin/bash
# One arm, run from the run's source snapshot with the submit directory's locked
# environment. A nonzero exit leaves a .failed marker; run.py leaves .done.
set -euo pipefail
stage=$1 root=$2 device=$3 data=$4
task=${SLURM_ARRAY_TASK_ID:-0}
trap '(( $? == 0 )) || touch "$root/run/.failed/$stage-$task"' EXIT
module load uv/0.13.5
export UV_CACHE_DIR="$SLURM_SUBMIT_DIR/cache/uv" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cmp -s "$root/src/uv.lock" "$SLURM_SUBMIT_DIR/uv.lock" || { echo "uv.lock changed since submission" >&2; exit 1; }
cd "$root/src"
srun uv run --no-sync --project "$SLURM_SUBMIT_DIR" python run.py "$stage" \
    --task "$task" --out "$root" --data-dir "$data" --device "$device"
