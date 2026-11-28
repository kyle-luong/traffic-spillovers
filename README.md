# Graph Learning for Counterfactual Estimation of Traffic Accident Spillovers

How much do crashes slow the affected road and the roads connected to it, and
does the physical road graph improve those estimates? A matched event study and
a no-accident forecaster corrected by matched controls answer this on Chicago
arterial speeds. Forecasters train on the recent archive alone or with the
2018-2023 archive added, and are always scored on known effects injected into
the same held-out recent windows, on the road graph and on controlled
perturbations of it. The settings and the arm matrix live in
`traffic_spillovers/experiments.py`.

## Study

| Stage | Arms | What it answers |
| --- | --- | --- |
| `forecast` | 12 GPU | MLP, GCN, GRU and GRU-GCN at three seeds. The MLP and GRU are the GCN and GRU-GCN on the empty graph, where a GCN layer is a linear map |
| `baselines` | 2 CPU | persistence and the historical mean, no training |
| `topology` | 15 GPU | ten relabellings of the road graph at one seed, the proximity graph at three, downstream and upstream at one |
| `expansion` | 6 GPU | GRU and GCN with 2018-2023 added to training, at the fixed epoch limit |
| `equal-updates` | 12 GPU | the same pair, recent-only and expanded, at one shared number of updates |
| `treatment` | 6 GPU | exposure-conditioned heads on the road and empty graphs |
| `event` | 5 CPU | the matched event study, with a held-out pre-event placebo, random controls, controls within eight weeks, and zero speeds removed |

Every GPU arm fits one model, 51 in all, and none fits a model another arm
already fits. The GCN arms of `forecast` serve as the road and self-only arms
of `topology` and as the residual baseline of `treatment`. All learned models
read speeds, their mask, time of day and week, and segment length, and nothing
derived from the road graph. Every condition is normalised with the recent
training period's crash-free cells, so recent-only and expanded training differ
in their training windows alone.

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
bash hpc/submit.sh --resume         # every arm not complete
squeue --me                         # progress; logs are in OUT_DIR/logs
# wall time and peak memory once jobs finish; MaxRSS is on each job's .batch line
sacct -S now-14days -o JobID%22,JobName%22,State,Elapsed,MaxRSS | grep -A1 spill-
```

Fetched data goes to `DATA_DIR` and results to `OUT_DIR`. Both default to
`/scratch/$USER/traffic-spillovers/` and either can be set on its own. The
tracked source is archived into `OUT_DIR/src` with its own environment, and
every job runs from there. Preparation runs first and every other arm depends
only on it.

The preflight queues five jobs and nothing else: preparation, the matched event
study, the GRU-GCN (the costliest recent-only fit), the expanded GRU (the
costliest expanded fit) and the report. They run at full size, so their logs
and `sacct` give the time, memory, updates and epoch times the rest of the
matrix will need. `--resume` then queues the remaining arms. `bash
hpc/submit.sh` without a flag queues everything at once into a new `OUT_DIR`.

An arm is complete when it has its marker and a summary written at this
revision on this preparation, and every file the summary lists holds the rows
it recorded. `--resume` and the report use this one check
(`python run.py pending --out OUT_DIR` prints its verdict), so an arm the
report rejects is always resubmitted. The report runs last and swaps in whole,
or not at all. `OUT_DIR/paper/result_index.csv` marks the study and each stage,
table and figure `ready`, `partial` or `missing`, so a preflight report reads as
partial.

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
identify causal spillovers on its own. Where pre-event placebo differences are
as large as the neighbouring roads' post-event estimates, the neighbouring
estimates are not distinguishable from the matching's own error.

Each graph arm answers its own question. Self-only removes message passing.
Ten relabellings keep the structure and assign it to the wrong roads; their
spread is over graph draws at one training seed and is reported apart from the
spread over seeds, and ten draws cannot support a 5% permutation test. Proximity
links geographic neighbours with no regard to connectivity. Downstream against
upstream reverses direction on one set of arcs. The directed graphs hold under
a third of the undirected graph's arcs, so directed against undirected is not a
test of direction alone. A directed arc joins segment A to B when a matched OSM
edge of A ends where one of B begins and the turn is under 150 degrees. The
frozen network has no turn restrictions, so these are feasible transitions and
not legal movements.

The exposure heads learn from crash-affected outcomes too and the residual
GCN from crash-free ones only, so comparing them compares estimators and their
supervision, not graphs. Injected effects are a controlled benchmark and not a
traffic simulation. A raw
residual's effect error equals the forecast error on the same cells. B0, B1 and
B2 place the same events, so a residual estimator scores the same on all three
and they count as one result. B1 is the test of effects reported where none
was injected.
