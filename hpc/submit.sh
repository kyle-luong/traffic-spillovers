#!/bin/bash
# Queue the Run A matrix on Slurm.
#
#   bash hpc/submit.sh --name runA            # the whole matrix
#   bash hpc/submit.sh --name runA --resume   # only the arms with no .done marker
#   bash hpc/submit.sh --name runA --smoke    # the pipeline on mock data
#
# The matrix comes from `run.py stages`, so Bash schedules and never defines the
# science. The source is snapshotted into <run>/src at submission and every job
# runs from that snapshot, so a later edit to the checkout cannot reach a queued
# job. Cluster settings come from the environment.
set -euo pipefail
ACCOUNT=${ACCOUNT:-nssac_students}
CPU_PARTITION=${CPU_PARTITION:-standard}
GPU_PARTITION=${GPU_PARTITION:-interactive}
GPU_GRES=${GPU_GRES:-gpu:rtx_3090:1}
GPU_CONCURRENCY=${GPU_CONCURRENCY:-2}
CPU_MEM=${CPU_MEM:-128G}
GPU_MEM=${GPU_MEM:-64G}
SMALL_MEM=${SMALL_MEM:-8G}
CPU_TIME=${CPU_TIME:-04:00:00}
GPU_TIME=${GPU_TIME:-12:00:00}      # interactive caps wall time at 12 h
PREPARE_TIME=${PREPARE_TIME:-12:00:00}
MIN_FREE_GB=${MIN_FREE_GB:-200}
DATA_DIR=${DATA_DIR:-data}
PYTHON=${PYTHON:-uv run --no-sync python}

name=run-$(date -u +%Y%m%dT%H%M%SZ) resume=no smoke=no
while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) name=$2; shift 2 ;;
        --resume) resume=yes; shift ;;
        --smoke) smoke=yes; shift ;;
        *) echo "usage: $0 [--name NAME] [--resume] [--smoke]" >&2; exit 2 ;;
    esac
done
root=$PWD/outputs/hpc/$name
if [[ -e "$root" && $resume == no ]]; then
    echo "$root exists; pass --resume, or --name for a separate run" >&2
    exit 1
fi

for tool in sbatch squeue sacct; do
    command -v "$tool" >/dev/null || { echo "$tool not found; run this on the cluster" >&2; exit 1; }
done
test -f uv.lock || { echo "run from the project root" >&2; exit 1; }
test -f "$DATA_DIR/chicago-traffic-segments.json" || { echo "$DATA_DIR/chicago-traffic-segments.json missing" >&2; exit 1; }
test -f "$DATA_DIR/chicago_road_network.graphml" || { echo "$DATA_DIR/chicago_road_network.graphml (frozen graph) missing" >&2; exit 1; }
# Ask Slurm whether it would accept each shape rather than reimplementing its limits.
for shape in "cpu $CPU_PARTITION $CPU_MEM $PREPARE_TIME" "gpu $GPU_PARTITION $GPU_MEM $GPU_TIME"; do
    read -r kind partition memory duration <<<"$shape"
    gres=(); [[ $kind != gpu ]] || gres=(--gres="$GPU_GRES")
    sbatch --test-only --account="$ACCOUNT" --partition="$partition" --nodes=1 --ntasks=1 \
        --cpus-per-task=4 --mem="$memory" --time="$duration" ${gres[@]+"${gres[@]}"} --wrap=true \
        || { echo "Slurm would reject the $kind shape ($partition $memory $duration)" >&2; exit 1; }
done
free_gb=$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')
(( free_gb >= MIN_FREE_GB )) || { echo "only ${free_gb}G free; Run A needs about ${MIN_FREE_GB}G" >&2; exit 1; }

# Snapshot the source. A resume re-snapshots and logs it, so each job's
# summary.json names the revision it ran, even when a fix was resumed with.
mkdir -p "$root/run/.done" "$root/run/.failed" "$root/logs/meta"
rm -rf "$root/src"; mkdir "$root/src"
cp -R run.py traffic_spillovers hpc pyproject.toml uv.lock "$root/src/"
rm -rf "$root/src/traffic_spillovers/__pycache__"
revision=$(git describe --always --dirty 2>/dev/null || echo unknown)
printf '%s\n' "$revision" > "$root/src/REVISION"
git diff HEAD > "$root/src/changes.patch" 2>/dev/null || true
printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$revision" "$(sha256sum uv.lock | cut -c1-16)" >> "$root/revisions.log"
data_dir=$(cd "$DATA_DIR" && pwd)

matrix=$($PYTHON run.py stages)
field() { printf '%s\n' "$matrix" | awk -F'\t' -v s="$1" -v c="$2" '$1 == s {print $c}'; }
manifest=$root/manifest-$(date -u +%Y%m%dT%H%M%SZ).tsv
printf 'stage\tjob_id\tarray\tdependency\n' > "$manifest"

submit() {  # stage dependency -> job id, or nothing when every arm is done
    local stage=$1 dependency=$2 shape arms pending="" t
    shape=$(field "$stage" 2); arms=$(field "$stage" 3)
    [[ -n $shape ]] || { echo "unknown stage $stage" >&2; exit 1; }
    for (( t = 0; t < arms; t++ )); do
        [[ -f "$root/run/.done/$stage-$t" && $stage != report ]] || pending="$pending,$t"
    done
    pending=${pending#,}
    [[ -n $pending ]] || { echo "done   $stage" >&2; return 0; }
    local partition=$CPU_PARTITION memory=$CPU_MEM duration=$CPU_TIME device=cpu extra=()
    case $shape in
        gpu) partition=$GPU_PARTITION memory=$GPU_MEM duration=$GPU_TIME device=cuda; extra+=(--gres="$GPU_GRES") ;;
        small) memory=$SMALL_MEM duration=00:30:00 ;;
    esac
    [[ $stage != prepare ]] || duration=$PREPARE_TIME
    if (( arms > 1 )); then
        [[ $shape != gpu ]] || pending="$pending%$GPU_CONCURRENCY"   # cap only the scarce resource
        extra+=(--array="$pending")
    fi
    [[ -z $dependency ]] || extra+=(--dependency="$dependency" --kill-on-invalid-dep=yes)
    local job
    job=$(sbatch --parsable --account="$ACCOUNT" --partition="$partition" --nodes=1 --ntasks=1 \
        --cpus-per-task=4 --mem="$memory" --time="$duration" --job-name="spill-$stage" \
        --output="$root/logs/$stage-%A_%a.log" ${extra[@]+"${extra[@]}"} \
        hpc/job.sh "$stage" "$root" "$device" "$data_dir")
    job=${job%%;*}
    printf '%s\t%s\t%s\t%s\n' "$stage" "$job" "$pending" "$dependency" >> "$manifest"
    echo "queued $stage $job [$pending]" >&2
    printf '%s' "$job"
}

if [[ $smoke == yes ]]; then
    submit smoke "" > /dev/null
    exit 0
fi
prepare=$(submit prepare "")
after=""; [[ -z $prepare ]] || after="afterok:$prepare"
every=""
for stage in main event event-nozero benchmark graph-ablation treatment matching synthetic-scenarios; do
    job=$(submit "$stage" "$after")
    [[ -z $job ]] || every="$every:$job"
done
# One report, after everything, in any state: it marks what is missing or failed.
submit report "${every:+afterany$every}" > /dev/null
cp "$manifest" "$root/manifest-latest.tsv"
echo "manifest $manifest; outputs $root/run; resume: bash hpc/submit.sh --name $name --resume"
