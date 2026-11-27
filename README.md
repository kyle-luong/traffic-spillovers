# Graph Learning for Counterfactual Estimation of Traffic Accident Spillovers

How much do crashes slow the affected road and the roads connected to it, and
does the physical road graph improve those estimates? A matched event study and
a no-accident forecaster corrected by matched controls answer this on Chicago
arterial speeds. Forecasters train on the recent archive alone or with the
2018-2023 archive added, and are always scored on known effects injected into
the same held-out recent windows, on the road graph and on controlled
perturbations of it. The settings and the arm matrix live in
`traffic_spillovers/experiments.py`; `run.py stages` lists every stage.

## Install

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/), then `uv sync --locked`.

## Inputs

| | |
| --- | --- |
| [Traffic Tracker speeds 2018-2023](https://data.cityofchicago.org/d/sxs8-h27x) | three eras inside `[2018-03-01, 2023-09-01)`, one request a day |
| [Traffic Tracker speeds 2024-2026](https://data.cityofchicago.org/d/4g9f-3jbs) | the recent era `[2024-07-01, 2026-04-01)`, one request a day |
| [Traffic crashes](https://data.cityofchicago.org/d/85ca-t3if) | fetched once, `[2018-02-28, 2026-04-01)` |
| `data/chicago-traffic-segments.json` | segment geometry, committed |
| `data/chicago_road_network.graphml.gz` | the frozen OSM street network, committed (© OpenStreetMap contributors, ODbL) |

The two speed archives share segment ids, schema and Chicago local timestamps,
and nothing was published between them. Each era is gridded on its own, so no
window, crash or control spans that gap. The street network is never rebuilt
because a fresh download renumbers its nodes. Every day's row count is checked
against the portal's own count, each era's segment ids are checked against the
committed geometry, and `provenance.json` records the row counts and
checksums of every fetched file.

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
`/scratch/$USER/traffic-spillovers/` and either can be set on its own. The
tracked source is archived into `OUT_DIR/src` with its own environment, and
every job runs from there. Preparation runs first, every other arm depends only
on it, and the report runs last and marks each stage, table and figure `ready`,
`partial` or `missing` in `OUT_DIR/paper/result_index.csv`.

To measure one CPU and one GPU arm at full size before the rest, submit, cancel
everything but `spill-prepare`, `spill-event`, task 0 of `spill-expansion` and
`spill-report`, read `sacct`, then `--resume`.

Locally, one arm at a time:

```bash
uv run python run.py prepare --out outputs --data-dir data
uv run python run.py event --out outputs
uv run python run.py forecast --task 0 --out outputs --device cuda
uv run python run.py report --out outputs
```

## Limits

The directed graph links segment A to B when a matched OSM edge of A ends where
one of B begins and the turn is under 150 degrees. The frozen network has no
turn restrictions, so these are feasible transitions, not legal movements, and
the directed graphs are far sparser than the undirected one. Injected effects
are a controlled benchmark, not a traffic simulation. The matched event study
measures associations and does not identify causal spillovers on its own.
