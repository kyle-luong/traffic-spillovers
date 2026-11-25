#!/bin/bash
# The one command that queues the whole Run A matrix.
#
#   bash hpc/submit.sh --name runA
#   bash hpc/submit.sh --name runA --resume     # after a failure
#   bash hpc/submit.sh --name smoke --smoke     # pipeline check only
#
# The matrix itself comes from `run.py stages`, so Bash schedules experiments
# and never defines their methodology. Submitting from the login node is
# deliberate: preflight then fails in a second instead of after a queue wait,
# and one batch job cannot hold the matrix anyway.
#
# Cluster settings come from the environment, so nothing here assumes an
# allocation.
set -euo pipefail
ACCOUNT=${ACCOUNT:-nssac_students}
CPU_PARTITION=${CPU_PARTITION:-standard}
GPU_PARTITION=${GPU_PARTITION:-interactive}
GPU_GRES=${GPU_GRES:-gpu:rtx_3090:1}
GPU_CONCURRENCY=${GPU_CONCURRENCY:-2}
CPU_MEM=${CPU_MEM:-128G}
# Stages that only read CSVs and Slurm records. Asking those for the data-sized
# allocation left them queued behind the whole partition backlog.
SMALL_MEM=${SMALL_MEM:-8G}
GPU_MEM=${GPU_MEM:-64G}
# interactive caps wall time at 12 hours. A stage killed at the limit leaves no
# marker, so --resume simply runs it again.
GPU_TIME=${GPU_TIME:-12:00:00}
CPU_TIME=${CPU_TIME:-04:00:00}
PREPARE_TIME=${PREPARE_TIME:-12:00:00}
SMALL_TIME=${SMALL_TIME:-00:30:00}
MIN_FREE_GB=${MIN_FREE_GB:-200}
DATA_DIR=${DATA_DIR:-data}

name=run-$(date -u +%Y%m%dT%H%M%SZ)
resume=no
smoke=no
while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) name=$2; shift 2 ;;
        --resume) resume=yes; shift ;;
        --smoke) smoke=yes; shift ;;
        *) echo "usage: $0 [--name NAME] [--resume] [--smoke]" >&2; exit 2 ;;
    esac
done

root=outputs/hpc/$name
logs=$root/logs
if [[ -e "$root" && "$resume" == no ]]; then
    echo "$root exists. Pass --resume to queue only the stages that have not" >&2
    echo "finished, or --name NAME for a separate run." >&2
    exit 1
fi

echo "== preflight =="
for tool in sbatch squeue sacct; do
    command -v "$tool" >/dev/null || { echo "$tool not found; run this on the cluster" >&2; exit 1; }
done
test -f uv.lock || { echo "run from the project root" >&2; exit 1; }
test -f "$DATA_DIR/chicago-traffic-segments.json" || {
    echo "$DATA_DIR/chicago-traffic-segments.json missing; copy it over first" >&2; exit 1
}
# Ask Slurm whether it would accept each shape rather than reimplementing its
# limits. A rejection mid-submission would leave half a dependency graph queued.
for shape in "cpu $CPU_PARTITION $CPU_MEM $PREPARE_TIME" "gpu $GPU_PARTITION $GPU_MEM $GPU_TIME"; do
    read -r kind partition memory duration <<<"$shape"
    gres=()
    [[ "$kind" != gpu ]] || gres=(--gres="$GPU_GRES")
    if ! sbatch --test-only --account="$ACCOUNT" --partition="$partition" \
        --nodes=1 --ntasks=1 --cpus-per-task=4 --mem="$memory" --time="$duration" \
        ${gres[@]+"${gres[@]}"} --wrap=true >/dev/null 2>"${TMPDIR:-/tmp}/spillover-preflight.$$"; then
        echo "Slurm would reject the $kind shape:" >&2
        sed 's/^/  /' "${TMPDIR:-/tmp}/spillover-preflight.$$" >&2
        echo "  account=$ACCOUNT partition=$partition mem=$memory time=$duration" >&2
        rm -f "${TMPDIR:-/tmp}/spillover-preflight.$$"
        exit 1
    fi
    rm -f "${TMPDIR:-/tmp}/spillover-preflight.$$"
done
free_gb=$(df -Pk . | awk 'NR == 2 {print int($4 / 1048576)}')
(( free_gb >= MIN_FREE_GB )) || {
    echo "only ${free_gb}G free here; Run A needs about ${MIN_FREE_GB}G." >&2
    exit 1
}
mkdir -p "$root/run/.done" "$logs/meta"
echo "account=$ACCOUNT  cpu=$CPU_PARTITION  gpu=$GPU_PARTITION/$GPU_GRES  free=${free_gb}G"

# The matrix, read from the one place that defines it.
declare -A shape_of arms_of
while IFS=$'\t' read -r stage shape arms; do
    shape_of[$stage]=$shape
    arms_of[$stage]=$arms
done < <(uv run --no-sync python run.py stages)

manifest=$root/manifest-$(date -u +%Y%m%dT%H%M%SZ).tsv
printf 'stage\tjob_id\tdependency\tlog\n' > "$manifest"

submit() {
    local stage=$1 dependencies=$2
    local shape=${shape_of[$stage]:?unknown stage $stage}
    local arms=${arms_of[$stage]}
    local extra=() partition=$CPU_PARTITION memory=$CPU_MEM duration=$CPU_TIME device=cpu job
    case "$shape" in
        gpu)
            partition=$GPU_PARTITION
            memory=$GPU_MEM
            duration=$GPU_TIME
            device=cuda
            extra+=(--gres="$GPU_GRES")
            ;;
        small) memory=$SMALL_MEM; duration=$SMALL_TIME ;;
    esac
    [[ "$stage" != prepare ]] || duration=$PREPARE_TIME
    if (( arms > 1 )); then
        local array="0-$((arms - 1))"
        # Cap only GPU arrays; that is the scarce resource.
        [[ "$shape" != gpu ]] || array="$array%$GPU_CONCURRENCY"
        extra+=(--array="$array")
    fi
    [[ -z "$dependencies" ]] || extra+=(--dependency="$dependencies" --kill-on-invalid-dep=yes)
    job=$(sbatch --parsable --account="$ACCOUNT" --partition="$partition" \
        --nodes=1 --ntasks=1 --cpus-per-task=4 --mem="$memory" --time="$duration" \
        --job-name="spill-$stage" --output="$logs/$stage-%A_%a.log" \
        ${extra[@]+"${extra[@]}"} \
        hpc/job.sh "$stage" "$root" "$logs/meta" "$device" "$DATA_DIR")
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    printf '%s\t%s\t%s\t%s/%s-%s_%%a.log\n' "$stage" "$job" "$dependencies" "$logs" "$stage" "$job" \
        >> "$manifest"
    printf 'queued %-22s %s (%s arms)\n' "$stage" "$job" "$arms" >&2
    printf '%s\n' "$job"
}

if [[ "$smoke" == yes ]]; then
    submit smoke "" > /dev/null
    cp "$manifest" "$root/manifest-latest.tsv"
    printf '\nSmoke test queued. Status: squeue -u $USER\n'
    exit 0
fi

prepare=$(submit prepare "")
# Every experiment stage needs only the joined tables, so all of them hang off
# prepare and the scheduler decides the order; GPU_CONCURRENCY caps the arrays.
every=""
for stage in main event benchmark treatment graph-ablation matching \
    synthetic-scenarios forecast-seeds main-nozero event-nozero benchmark-nozero; do
    job=$(submit "$stage" "afterok:$prepare")
    every="$every:$job"
    case "$stage" in
        main|event|benchmark) primary="${primary:-}:$job" ;;
    esac
done

# `report` is the only stage that reads other stages' outputs. It runs once the
# three primary stages are in, and again after everything, so an incomplete
# matrix still produces a result index that names what is missing.
report=$(submit report "afterok${primary}")
submit report "afterany${every}:$report" > /dev/null

cp "$manifest" "$root/manifest-latest.tsv"
cat <<EOF

Queued the Run A matrix.
  manifest  $manifest
  outputs   $root/run
  logs      $logs
  status    sacct --name=\$(awk -F'\t' 'NR>1{print "spill-"\$1}' "$manifest" | paste -sd, -)
  resume    bash hpc/submit.sh --name $name --resume
EOF
