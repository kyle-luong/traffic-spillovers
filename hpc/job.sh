#!/bin/bash
# Run one arm from the submitted source snapshot and mark it done or failed.
set -euo pipefail
: "${SLURM_JOB_ID:?submit through hpc/submit.sh}"
stage=$1 root=$2 device=$3 data_dir=$4
task=${SLURM_ARRAY_TASK_ID:-0}
meta=$root/logs/meta/$SLURM_JOB_ID-$task
mkdir -p "$meta"
trap 'code=$?; echo $code > "$meta/exit-code.txt"
      if (( code == 0 )); then touch "$root/run/.done/$stage-$task"; rm -f "$root/run/.failed/$stage-$task"
      else touch "$root/run/.failed/$stage-$task"; fi' EXIT

module load uv/0.13.5
export UV_CACHE_DIR="$SLURM_SUBMIT_DIR/cache/uv" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
date -u +%FT%TZ > "$meta/started-utc.txt"
hostname > "$meta/hostname.txt"
scontrol show job "$SLURM_JOB_ID" > "$meta/slurm.txt"
[[ -z ${SLURM_JOB_GPUS:-} ]] || nvidia-smi > "$meta/nvidia-smi.txt"

# The snapshot's code, the submit directory's locked environment.
cd "$root/src"
srun uv run --no-sync --project "$SLURM_SUBMIT_DIR" python run.py "$stage" \
    --task "$task" --out "$root" --data-dir "$data_dir" --device "$device"
