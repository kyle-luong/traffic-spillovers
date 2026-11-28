#!/bin/bash
set -euo pipefail
stage=$1 out=$2 data=$3 device=$4
cd "$out/src"
.venv/bin/python -u run.py "$stage" --task "${SLURM_ARRAY_TASK_ID:-0}" --out "$out" --data-dir "$data" --device "$device"
