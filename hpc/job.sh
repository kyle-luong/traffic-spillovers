#!/bin/bash
# Run one stage, record what it ran, and mark it done. Submitted by hpc/submit.sh.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this with sbatch, through hpc/submit.sh}"
cd "${SLURM_SUBMIT_DIR:?}"
stage=$1
root=$2
meta_root=$3
device=$4
data_dir=$5
task=${SLURM_ARRAY_TASK_ID:-0}

marker="$root/run/.done/$stage-$task"
# `report` re-reads every other stage, so it must never be skipped or marked.
if [[ "$stage" != report && -f "$marker" ]]; then
    echo "skip $stage task $task: $marker exists"
    exit 0
fi

meta="$meta_root/$SLURM_JOB_ID-$task"
mkdir -p "$meta" "$root/run/.done"
meta=$(realpath "$meta")
trap 'printf "%s\n" "$?" > "$meta/exit-code.txt"' EXIT

module load uv/0.13.5
export UV_CACHE_DIR="$PWD/cache/uv" UV_NO_SYNC=1
export MPLBACKEND=Agg MPLCONFIGDIR="$meta/matplotlib" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

date -u +%FT%TZ > "$meta/started-utc.txt"
hostname > "$meta/hostname.txt"
git rev-parse HEAD > "$meta/commit.txt"
git status --short > "$meta/git-status.txt"
git diff HEAD > "$meta/changes.patch"
sha256sum uv.lock > "$meta/lock.sha256"
tar -czf "$meta/source.tar.gz" ./*.py hpc pyproject.toml uv.lock README.md
uv pip freeze > "$meta/packages.txt"
scontrol show job "$SLURM_JOB_ID" > "$meta/slurm.txt"
[[ -z "${SLURM_JOB_GPUS:-}" ]] || nvidia-smi > "$meta/nvidia-smi.txt"

srun uv run --no-sync python run.py "$stage" \
    --task "$task" --out "$root" --data-dir "$data_dir" --device "$device"
touch "$marker"
