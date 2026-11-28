#!/bin/bash
# Queue the study on Rivanna from a clean commit:  bash hpc/submit.sh [--preflight | --resume]
#   (nothing)    every arm, into an OUT_DIR that does not exist yet
#   --preflight  preparation and the first arm of each PREFLIGHT stage, nothing else
#   --resume     every arm without a completion marker, so it also follows a preflight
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
GPU_CONCURRENCY=2
# At full size: the event study, the largest recent-only arm and the largest expanded arm.
PREFLIGHT="prepare event forecast expansion report"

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
matrix=$("$OUT_DIR/src/.venv/bin/python" "$OUT_DIR/src/run.py" stages)   # stage, shape, arms

submit() {  # stage dependency -> job id; nothing when no arm of it is wanted
    read -r shape arms <<<"$(awk -v s="$1" '$1 == s {print $2, $3}' <<<"$matrix")"
    local pending="" t wanted=$arms
    if [[ $mode == --preflight ]]; then
        [[ " $PREFLIGHT " == *" $1 "* ]] || return 0
        wanted=1
    fi
    for (( t = 0; t < wanted; t++ )); do [[ -f $OUT_DIR/.done/$1-$t ]] || pending+=",$t"; done
    [[ -n $pending ]] || return 0
    local resources=$CPU device=cpu array=""
    [[ $shape != gpu ]] || { resources=$GPU; device=cuda; }
    [[ $1 != prepare ]] || resources=$PREPARE
    [[ $1 != report ]] || resources=$REPORT
    (( arms == 1 )) || array="--array=${pending#,}$([[ $shape == gpu ]] && echo "%$GPU_CONCURRENCY")"
    # shellcheck disable=SC2086
    sbatch --parsable --account=$ACCOUNT $resources $array ${2:+--dependency=$2 --kill-on-invalid-dep=yes} \
        --job-name="spill-$1" --output="$OUT_DIR/logs/$1-%j.log" \
        "$OUT_DIR/src/hpc/job.sh" "$1" "$OUT_DIR" "$DATA_DIR" "$device" | cut -d';' -f1
}

prepare=$(submit prepare "")
echo "spill-prepare ${prepare:-already done}"
every=""
for stage in $(awk '$1 != "prepare" && $1 != "report" {print $1}' <<<"$matrix"); do
    job=$(submit "$stage" "${prepare:+afterok:$prepare}")
    [[ -z $job ]] || { every+=:$job; echo "spill-$stage $job"; }
done
rm -f "$OUT_DIR/.done/report-0"   # the report always reruns and says how much it rests on
echo "spill-report $(submit report "${every:+afterany$every}")"
echo "queued $revision${mode:+ ($mode)} -> $OUT_DIR"
