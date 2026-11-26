# Graph Learning for Counterfactual Estimation of Traffic Accident Spillovers

How much do crashes slow the affected road and the roads connected to it, and
does graph learning improve those estimates? A matched event study and a
no-accident forecaster corrected by matched controls answer this on Chicago
arterial speeds. Both are scored on known effects injected into real held-out
windows. The fixed settings live in `traffic_spillovers/experiments.py`.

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
```

Fetched data goes to `DATA_DIR` and results to `OUT_DIR`. Both default to
`/scratch/$USER/traffic-spillovers/` and either can be set on its own:

```bash
OUT_DIR=/home/$USER/traffic-results bash hpc/submit.sh
```

The tracked source is archived into `OUT_DIR/src` with its own environment, and
every job runs from there. Locally, one arm at a time:

```bash
uv run python run.py prepare --out outputs --data-dir data
uv run python run.py event --out outputs
uv run python run.py forecast --task 0 --out outputs --device cuda
uv run python run.py report --out outputs
```

`run.py stages` lists every stage and its arm count.
