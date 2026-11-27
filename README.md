# Graph Learning for Counterfactual Estimation of Traffic Accident Spillovers

How much do crashes slow the affected road and the roads connected to it, and
does the physical road graph improve those estimates? A matched event study and
a no-accident forecaster corrected by matched controls answer this on Chicago
arterial speeds. The forecasters are scored on known effects injected into real
held-out windows, on the road graph and on controlled perturbations of it. The
fixed settings and the arm matrix live in `traffic_spillovers/experiments.py`.

## Install

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/), then `uv sync --locked`.

## Inputs

| | |
| --- | --- |
| [Traffic Tracker segment speeds](https://data.cityofchicago.org/d/4g9f-3jbs) | fetched one month at a time, `[2024-07-01, 2026-04-01)` |
| [Traffic crashes](https://data.cityofchicago.org/d/85ca-t3if) | fetched once, `[2024-06-30, 2026-04-01)` |
| `data/chicago-traffic-segments.json` | segment geometry, committed |
| `data/chicago_road_network.graphml.gz` | the frozen OSM street network, committed (© OpenStreetMap contributors, ODbL) |

The street network is never rebuilt because a fresh download renumbers its
nodes. The portal archives are live, so a rerun fetches whatever the city serves
that day. The code and settings are fixed, and `provenance.json` records the row
counts and checksums of every fetched file, so two runs can be told apart.

## Reproduce

The portal throttles anonymous downloads. A free app token from your
[data.cityofchicago.org](https://data.cityofchicago.org/profile/edit/developer_settings)
profile avoids that. Export it before submitting and the jobs inherit it.

On Rivanna, from a clean commit:

```bash
export CHICAGO_DATA_APP_TOKEN=...   # optional but recommended
bash hpc/submit.sh                  # the whole matrix
bash hpc/submit.sh --resume         # requeue the arms without a .done marker
squeue --me                         # progress; logs are in OUT_DIR/logs
# wall time and peak memory once jobs finish; MaxRSS is on each job's .batch line
sacct -S now-14days -o JobID%22,JobName%22,State,Elapsed,MaxRSS | grep -A1 spill-
```

Fetched data goes to `DATA_DIR` and results to `OUT_DIR`. Both default to
`/scratch/$USER/traffic-spillovers/` and either can be set on its own:

```bash
OUT_DIR=/home/$USER/traffic-results bash hpc/submit.sh
```

The tracked source is archived into `OUT_DIR/src` with its own environment, and
every job runs from there. Preparation runs first, every other arm depends only
on it, and the report runs last and marks each table and figure `ready`,
`partial` or `missing` in `OUT_DIR/paper/result_index.csv`.

## The matrix

| stage | arms | |
| --- | --- | --- |
| `forecast` | 3 | seven forecasters at three seeds, and the residual estimate on real crashes |
| `graph-ablation` | 12 | GCN (three seeds) and STGCN on the road graph, no edges, one relabelled graph |
| `relabelling` | 31 | nine more relabelled graphs at the three seeds, road graph and no edges at two more |
| `topology` | 9 | GCN passing messages along travel, against it, and over the five nearest segments |
| `treatment` | 3 | exposure-conditioned MLP and GCN beside the residual GCN |
| `treatment-balanced` | 3 | exploratory: that pair with exposure states weighted equally in the loss |
| `event`, `event-nozero` | 2 | the matched event study, with and without zero speeds |
| `matching` | 6 | random controls, neighbourhood matching, target-road matching |
| `sensitivity` | 2 | matching that never reads the last three pre-crash bins, crashes within 25 m |

That is 82 neural fits. A model arm fits each model once, saves its
`state_dict`, and scores scenarios B0 to B3 with the raw residual, the residual
corrected by random controls, the residual corrected by pre-event-matched
controls, and where it applies the exposure-head contrast. `cells.parquet` keeps
every per-cell estimate beside its true effect, and `effect_recovery.csv`
summarises it on each estimator's own cells and on the cells all of them share.
Only the message-passing graph changes between graph arms. Exposure rings,
injected effects and targets always use the undirected road graph.

The directed graph links segment A to B when a matched OSM edge of A ends where
one of B begins and the turn is under 150 degrees. The frozen network has no
turn restrictions, so it approximates feasible rather than legal movements.

Locally, one arm at a time (a rerun reuses the arm's saved checkpoints; delete
its `*.pt` to refit):

```bash
uv run python run.py prepare --out outputs --data-dir data
uv run python run.py event --out outputs
uv run python run.py forecast --task 0 --out outputs --device cuda
uv run python run.py report --out outputs
```

`run.py stages` lists every stage and its arm count.
