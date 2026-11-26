#!/bin/bash
# Queue the fixed matrix on Rivanna from one clean revision.
#
#   bash hpc/submit.sh runA             # the whole matrix
#   bash hpc/submit.sh runA --resume    # retry the arms without a .done marker
#
# The matrix comes from `run.py stages`. The committed source is archived once
# into <run>/src and never rewritten: every job of a run executes that revision,
# a different revision needs a new name, and a resume is refused while any job
# of the run is still queued or running.
set -euo pipefail
ACCOUNT=${ACCOUNT:-nssac_students}
GPU_GRES=${GPU_GRES:-gpu:rtx_3090:1}
CPU="--partition=standard --mem=128G --time=04:00:00"
PREPARE="--partition=standard --mem=128G --time=12:00:00"
GPU="--partition=interactive --gres=$GPU_GRES --mem=64G --time=12:00:00"  # interactive caps at 12 h
SMALL="--partition=standard --mem=8G --time=00:30:00"
GPU_CONCURRENCY=2

name=${1:?usage: hpc/submit.sh NAME [--resume]}
resume=${2:-}
root=$PWD/outputs/hpc/$name
data=$PWD/${DATA_DIR:-data}
test -f "$data/chicago_road_network.graphml" || { echo "$data/chicago_road_network.graphml (frozen graph) missing" >&2; exit 1; }
[[ -z $(git status --porcelain) ]] || { echo "commit first: a run is one clean revision" >&2; exit 1; }
revision=$(git rev-parse --short HEAD)

if [[ -d $root ]]; then
    [[ $resume == --resume ]] || { echo "$root exists; pass --resume or choose another name" >&2; exit 1; }
    [[ $(cat "$root/src/REVISION") == "$revision" ]] || {
        echo "$name ran $(cat "$root/src/REVISION"); a different revision needs a new name" >&2; exit 1; }
    active=$(squeue --me --noheader --format=%j | grep -c "^spill-$name-" || true)
    (( active == 0 )) || { echo "$active jobs of $name are still queued or running" >&2; exit 1; }
else
    mkdir -p "$root/run/.done" "$root/run/.failed" "$root/logs" "$root/src"
    git archive HEAD run.py traffic_spillovers hpc pyproject.toml uv.lock | tar -x -C "$root/src"
    echo "$revision" > "$root/src/REVISION"
fi

matrix=$(uv run --no-sync python run.py stages)   # stage<TAB>shape<TAB>arms
submit() {  # stage dependency -> job id, or nothing when every arm is done
    local stage=$1 dependency=$2 shape arms pending="" t
    read -r shape arms <<<"$(awk -F'\t' -v s="$stage" '$1 == s {print $2, $3}' <<<"$matrix")"
    for (( t = 0; t < arms; t++ )); do [[ -f $root/run/.done/$stage-$t ]] || pending+=",$t"; done
    [[ -n $pending ]] || return 0
    local resources=$CPU device=cpu array=""
    [[ $shape != gpu ]] || { resources=$GPU; device=cuda; }
    [[ $shape != small ]] || resources=$SMALL
    [[ $stage != prepare ]] || resources=$PREPARE
    (( arms == 1 )) || array="--array=${pending#,}$([[ $shape == gpu ]] && echo "%$GPU_CONCURRENCY")"
    # shellcheck disable=SC2086  # the resource strings are flag lists
    sbatch --parsable --account="$ACCOUNT" --nodes=1 --ntasks=1 --cpus-per-task=4 $resources $array \
        ${dependency:+--dependency=$dependency --kill-on-invalid-dep=yes} \
        --job-name="spill-$name-$stage" --output="$root/logs/$stage-%A_%a.log" \
        hpc/job.sh "$stage" "$root" "$device" "$data" | cut -d';' -f1
}

prepare=$(submit prepare "")
every=""
for stage in $(awk -F'\t' '$1 != "prepare" && $1 != "report" {print $1}' <<<"$matrix"); do
    job=$(submit "$stage" "${prepare:+afterok:$prepare}")
    every+=${job:+:$job}
done
rm -f "$root/run/.done/report-0"   # the report always reruns; it reads every other stage
submit report "${every:+afterany$every}" > /dev/null
echo "queued $name at $revision; outputs in $root/run, logs in $root/logs"
