#!/bin/bash
# Queue the study on Rivanna from a clean commit:  bash hpc/submit.sh [--preflight | --resume]
#   (nothing)    every arm, into an OUT_DIR that does not exist yet
#   --preflight  preparation and the first arm of each PREFLIGHT stage, nothing else
#   --resume     every arm not complete, so it also follows a preflight
# DATA_DIR holds the fetched archives, OUT_DIR everything the study writes.
set -euo pipefail
mode=${1:-}
case $mode in "" | --preflight | --resume) ;; *) echo "usage: $0 [--preflight | --resume]" >&2; exit 1 ;; esac
DATA_DIR=${DATA_DIR:-/scratch/$USER/traffic-spillovers/data}
OUT_DIR=${OUT_DIR:-/scratch/$USER/traffic-spillovers/outputs}
[[ $DATA_DIR == /* ]] || DATA_DIR=$PWD/$DATA_DIR   # jobs start in another directory
[[ $OUT_DIR == /* ]] || OUT_DIR=$PWD/$OUT_DIR
ACCOUNT=ml_at_uva
CPU="--partition=standard --cpus-per-task=4 --time=04:00:00"               # default memory, 9 GB a core
PREPARE="--partition=standard --cpus-per-task=4 --mem=32G --time=48:00:00"   # mostly day-sized downloads
GPU="--partition=interactive --gres=gpu:rtx_3090:1 --cpus-per-task=4 --mem=32G --time=12:00:00"
REPORT="--partition=standard --cpus-per-task=1 --time=00:30:00"
# The costliest arm of each is listed first, so the preflight measures it at full size.
PREFLIGHT="prepare forecast expansion event report"

command -v uv > /dev/null || module load uv/0.13.5
[[ -z $(git status --porcelain) ]] || { echo "commit first: a run is one clean revision" >&2; exit 1; }
revision=$(git rev-parse --short HEAD)
if [[ -e $OUT_DIR ]]; then
    [[ -n $mode ]] || { echo "$OUT_DIR exists; pass --resume" >&2; exit 1; }
    [[ $(cat "$OUT_DIR/src/REVISION") == "$revision" ]] || { echo "$OUT_DIR was run at $(cat "$OUT_DIR/src/REVISION"); use another OUT_DIR" >&2; exit 1; }
    (( $(squeue --me --noheader --format=%j | grep -c '^spill-') == 0 )) || { echo "jobs are still queued or running" >&2; exit 1; }
else
    [[ $mode != --resume ]] || { echo "$OUT_DIR does not exist; nothing to resume" >&2; exit 1; }
    mkdir -p "$OUT_DIR/src" "$OUT_DIR/logs" "$OUT_DIR/.done" "$DATA_DIR"
    git -C "$(git rev-parse --show-toplevel)" archive "HEAD:$(git rev-parse --show-prefix)" | tar -x -C "$OUT_DIR/src"
    echo "$revision" > "$OUT_DIR/src/REVISION"
fi
# The snapshot's own environment from its lockfile; a no-op once complete, so an
# interrupted first sync is finished here and jobs never touch uv.
uv sync --locked --project "$OUT_DIR/src"

# One line per stage in study order, report last: its shape and the tasks the study's
# own completion check does not accept. Every stage runs as an array of those tasks.
# Everything waits for preparation to succeed. Each GPU stage also waits for the one
# before it to end, however it ended, and runs two tasks at a time, so the study never
# holds more than two GPUs. The report waits for everything else to end.
prepare="" gpu="" every=""
while read -r stage shape tasks; do
    if [[ $mode == --preflight ]]; then
        [[ " $PREFLIGHT " == *" $stage "* && ,$tasks, == *,0,* ]] && tasks=0 || tasks=-
    fi
    [[ $tasks != - ]] || continue
    case $stage in
        prepare) resources=$PREPARE after="" ;;
        report) resources=$REPORT after=${every:+afterany$every} ;;
        *) resources=$CPU after=${prepare:+afterok:$prepare} ;;
    esac
    device=cpu
    if [[ $shape == gpu ]]; then
        resources=$GPU device=cuda tasks+=%2
        [[ -z $gpu ]] || after+=${after:+,}afterany:$gpu
    fi
    # shellcheck disable=SC2086
    job=$(sbatch --parsable --account=$ACCOUNT $resources --array="$tasks" \
        ${after:+--dependency=$after --kill-on-invalid-dep=yes} \
        --job-name="spill-$stage" --output="$OUT_DIR/logs/$stage-%A_%a.log" \
        "$OUT_DIR/src/hpc/job.sh" "$stage" "$OUT_DIR" "$DATA_DIR" "$device" | cut -d';' -f1)
    echo "spill-$stage $job"
    case $stage in prepare) prepare=$job ;; report) ;; *) every+=:$job ;; esac
    [[ $shape != gpu ]] || gpu=$job
done <<<"$("$OUT_DIR/src/.venv/bin/python" "$OUT_DIR/src/run.py" pending --out "$OUT_DIR")"
echo "queued $revision${mode:+ ($mode)} -> $OUT_DIR"
