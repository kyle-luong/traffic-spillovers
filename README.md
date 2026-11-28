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
| [Traffic crashes](https://data.cityofchicago.org/d/85ca-t3if) | `[2018-02-28, 2026-04-01)`, one request a calendar month |
| `data/chicago-traffic-segments.json` | segment geometry, committed |
| `data/chicago_road_network.graphml.gz` | the frozen OSM street network, committed (© OpenStreetMap contributors, ODbL) |

The two speed archives share segment ids, schema and Chicago local timestamps,
and nothing was published between them. Each era is gridded on its own, so no
window, crash or control spans that gap. The street network is never rebuilt
because a fresh download renumbers its nodes.

Every request covers a half-open span and is kept only if it holds exactly the
rows the portal counts for the same query. A short or stale file is fetched
again, and preparation stops if it still disagrees. `provenance.json` records
the row count and checksum of every fetched file. Each era's segment
descriptions are compared with the committed geometry at the era's ends and at
every quarter start. A segment described as another road stops preparation, and
`audit/era_audit.csv` reports how many segments each era verified and what the
source repeated.

## Reproduce

The portal throttles anonymous downloads. A free app token from your
[data.cityofchicago.org](https://data.cityofchicago.org/profile/edit/developer_settings)
profile avoids that. Export it before submitting and the jobs inherit it.

On Rivanna, from a clean commit:

```bash
export CHICAGO_DATA_APP_TOKEN=...   # optional but recommended
bash hpc/submit.sh --preflight      # preparation, the event study, one recent and one expanded GPU arm
bash hpc/submit.sh --resume         # every arm that has no .done marker yet
squeue --me                         # progress; logs are in OUT_DIR/logs
# wall time and peak memory once jobs finish; MaxRSS is on each job's .batch line
sacct -S now-14days -o JobID%22,JobName%22,State,Elapsed,MaxRSS | grep -A1 spill-
```

Fetched data goes to `DATA_DIR` and results to `OUT_DIR`. Both default to
`/scratch/$USER/traffic-spillovers/` and either can be set on its own. The
tracked source is archived into `OUT_DIR/src` with its own environment, and
every job runs from there. Preparation runs first and every other arm depends
only on it.

The preflight queues five jobs and nothing else. They run at full size, so
their logs and `sacct` give the time, memory, updates and epoch times the rest
of the matrix will need. `--resume` then queues the remaining arms and reuses
the finished ones. `bash hpc/submit.sh` without a flag queues everything at
once into a new `OUT_DIR`.

The report runs last. `OUT_DIR/paper/result_index.csv` marks the study and each
stage, table and figure `ready`, `partial` or `missing`, so a preflight report
reads as partial. Arms from two revisions or two preparations are listed as
`incompatible` and nothing is built from them.

Locally, one arm at a time:

```bash
uv run python run.py prepare --out outputs --data-dir data
uv run python run.py event --out outputs
uv run python run.py forecast --task 0 --out outputs --device cuda
uv run python run.py report --out outputs
```

## What the comparisons support

Expanded training tests whether older observations help forecasts of the
recent held-out period. `expansion` keeps the epoch limit, so more windows also
mean more optimiser updates. `equal-updates` gives recent-only and expanded
training the same number of updates. No model is scored on held-out historical
periods, so nothing here measures forecasting within an older era.

The event study matches every crash to controls from its own era and reports
each era apart. It replicates associations across traffic regimes and does not
identify causal spillovers on its own.

Each graph arm answers its own question. Self-only removes message passing.
Ten relabellings keep the structure and assign it to the wrong roads. Proximity
links geographic neighbours with no regard to connectivity. Downstream against
upstream reverses direction on one set of arcs. The directed graphs hold under
a third of the undirected graph's arcs, so directed against undirected is not a
test of direction alone. A directed arc joins segment A to B when a matched OSM
edge of A ends where one of B begins and the turn is under 150 degrees. The
frozen network has no turn restrictions, so these are feasible transitions and
not legal movements.

Injected effects are a controlled benchmark and not a traffic simulation. A raw
residual's effect error equals the forecast error on the same cells. B0, B1 and
B2 place the same events, so a residual estimator scores the same on all three
and they count as one result. B1 is the test of effects reported where none
was injected.
