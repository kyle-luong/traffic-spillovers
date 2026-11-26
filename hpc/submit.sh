#!/bin/bash
# Queue the fixed matrix on Rivanna from one clean, committed revision.
#   bash hpc/submit.sh runA            # the whole matrix
#   bash hpc/submit.sh runA --resume   # retry arms without a .done marker; same revision, no active jobs
set -euo pipefail
ACCOUNT=ml_at_uva
CPU="--partition=standard --mem=128G --time=04:00:00"
PREPARE="--partition=standard --mem=128G --time=12:00:00"
GPU="--partition=interactive --gres=gpu:rtx_3090:1 --mem=64G --time=12:00:00"  # interactive caps at 12 h
SMALL="--partition=standard --mem=8G --time=00:30:00"
GPU_CONCURRENCY=2

name=${1:?usage: hpc/submit.sh NAME [--resume]}
root=$PWD/outputs/hpc/$name
[[ -z $(git status --porcelain) ]] || { echo "commit first: a run is one clean revision" >&2; exit 1; }
revision=$(git rev-parse --short HEAD)
uv sync --locked
if [[ ${2:-} == --resume ]]; then
    [[ $(cat "$root/src/REVISION") == "$revision" ]] || { echo "$name is $(cat "$root/src/REVISION"); use a new name" >&2; exit 1; }
    (( $(squeue --me --noheader --format=%j | grep -c "^spill-$name-") == 0 )) || { echo "$name has jobs queued or running" >&2; exit 1; }
else
    [[ ! -e $root ]] || { echo "$root exists; pass --resume" >&2; exit 1; }
    mkdir -p "$root/run/.done" "$root/run/.failed" "$root/logs" "$root/src" data/parquet
    git archive HEAD run.py traffic_spillovers hpc pyproject.toml uv.lock data/chicago-traffic-segments.json | tar -x -C "$root/src"
    ln -s "$PWD/data/chicago_road_network.graphml" "$PWD/data/parquet" "$root/src/data/"   # large inputs, not copied
    echo "$revision" > "$root/src/REVISION"
fi

matrix=$(uv run --locked python run.py stages)   # stage<TAB>shape<TAB>arms
submit() {  # stage dependency -> job id, or nothing when every arm is done
    read -r shape arms <<<"$(awk -F'\t' -v s="$1" '$1 == s {print $2, $3}' <<<"$matrix")"
    local pending="" t
    for (( t = 0; t < arms; t++ )); do [[ -f $root/run/.done/$1-$t ]] || pending+=",$t"; done
    [[ -n $pending ]] || return 0
    local resources=$CPU device=cpu array=""
    [[ $shape != gpu ]] || { resources=$GPU; device=cuda; }
    [[ $shape != small ]] || resources=$SMALL
    [[ $1 != prepare ]] || resources=$PREPARE
    (( arms == 1 )) || array="--array=${pending#,}$([[ $shape == gpu ]] && echo "%$GPU_CONCURRENCY")"
    # shellcheck disable=SC2086
    sbatch --parsable --account=$ACCOUNT --cpus-per-task=4 $resources $array ${2:+--dependency=$2 --kill-on-invalid-dep=yes} \
        --job-name="spill-$name-$1" --output="$root/logs/$1-%A_%a.log" hpc/job.sh "$1" "$root" "$device" | cut -d';' -f1
}

prepare=$(submit prepare "")
every=""
for stage in $(awk -F'\t' '$1 != "prepare" && $1 != "report" {print $1}' <<<"$matrix"); do
    job=$(submit "$stage" "${prepare:+afterok:$prepare}"); every+=${job:+:$job}
done
rm -f "$root/run/.done/report-0"   # the report always reruns
submit report "${every:+afterany$every}" > /dev/null
echo "queued $name at $revision -> $root/run"
