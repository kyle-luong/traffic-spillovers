# Graph Learning for Counterfactual Estimation of Traffic Accident Spillovers

How much do crashes slow the affected road and the roads connected to it, and
does graph learning improve those estimates? A matched event study and a
no-accident forecaster with matched-control correction answer it on Chicago
arterial speeds, both scored on known effects injected into real held-out
windows. `paper/` carries the methodology; `traffic_spillovers/experiments.py`
holds every fixed setting (`FROZEN`) and the 28-arm matrix (`STAGES`).

## Install

Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

## Inputs

| | |
| --- | --- |
| [Traffic Tracker segment speeds](https://data.cityofchicago.org/d/4g9f-3jbs) | fetched one month at a time into `DATA_DIR/parquet`; study window `[2024-07-01, 2026-04-01)` |
| [Traffic crashes](https://data.cityofchicago.org/d/85ca-t3if) | fetched once into `DATA_DIR/parquet`; `[2024-06-30, 2026-04-01)` |
| `data/chicago-traffic-segments.json` | segment geometry, committed |
| `data/chicago_road_network.graphml.gz` | the frozen OSM street network, committed (© OpenStreetMap contributors, ODbL); sha256 of the decompressed file `08cd229161a9efd196bab5d9abf5c98a90d624aea723e1c7b1dc2106643e8f1e` |

The network is never rebuilt (a fresh download renumbers its nodes). The portal
archives can change, so `provenance.json` records the rows converted per month;
a rerun reproduces the study only while the portal serves the same rows. Set
`CHICAGO_DATA_APP_TOKEN` to use a portal token.

## Reproduce

On Rivanna, from a clean commit:

```bash
bash hpc/submit.sh             # the whole matrix: prepare -> 26 arms -> report
bash hpc/submit.sh --resume    # requeue the arms without a .done marker
```

Inputs go to `DATA_DIR` and everything written to `OUT_DIR`, both defaulting
under `/scratch/$USER/traffic-spillovers`; set either independently:

```bash
OUT_DIR=/home/$USER/traffic-results bash hpc/submit.sh
```

`OUT_DIR` holds one source revision, archived into `OUT_DIR/src` once; a resume
from another revision or while jobs are queued is refused. Account, partitions
and resources are fixed at the top of `hpc/submit.sh`. Locally, one arm at a time:

```bash
uv run python run.py prepare --out outputs --data-dir data
uv run python run.py event   --out outputs
uv run python run.py forecast --task 0 --out outputs --device cuda
uv run python run.py report  --out outputs
```

`run.py stages` lists the stages, their Slurm shape and arm counts.

## Outputs

Under `OUT_DIR`: `processed/` and `provenance.json`; one directory per arm
(`audit`, `forecast/seed42`, `event`, `event-nozero`, `graph-ablation/...`,
`treatment/...`, `matching/...`) with its CSV tables, `summary.json` (settings,
code revision, data provenance) and `event/hop_effects.png`; `paper/` with
`result_index.csv` (each manuscript artifact: ready, partial or missing), the
stacked `forecast.csv`, `graph-ablation.csv`, `treatment.csv`, `matching.csv`
and `fig_ablation.png`; `.done/` markers and `logs/`. The report never fills a gap.

## Tests

```bash
uv run pytest -q                                    # the invariants, a mock-data run, stub Slurm
uv run python run.py smoke --out outputs/smoke      # every stage's first arm on mock tables
```

Intentional differences from the baseline commit `60c62f8`: the residual
estimate is paired within crash, and pre-event running sums are accumulated in
float64 (the float32 sums moved baselines by up to 0.06 mph over a year).
