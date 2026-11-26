# Graph Learning for Counterfactual Estimation of Traffic Accident Spillovers

How much do crashes change traffic speed on the affected road and on connected
roads, and does graph learning improve estimates of those spillovers? Two
estimators answer it on Chicago arterial speeds: a matched event study that
fits nothing, and a forecaster of no-accident speed whose residual is corrected
by matched accident-free controls. Both are scored against known effects
injected into real held-out windows, because recovering a known effect is the
evidence an estimator works and a low forecast error is not. The manuscript in
`paper/` carries the methodology and limitations.

## Install

Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/): `uv sync --locked`.

## Data

| Source | What it gives |
| --- | --- |
| [Traffic Tracker segment speeds](https://data.cityofchicago.org/d/4g9f-3jbs) | speed per segment per 10 minutes; bulk coverage 2024-06-11 to 2026-04-30 |
| [Traffic crashes](https://data.cityofchicago.org/d/85ca-t3if) | crash times and coordinates |
| `data/chicago-traffic-segments.json` | segment geometry (committed) |
| `data/chicago_road_network.graphml` | the **frozen** OSM street network; copy it in, never rebuild it |

The speed series estimates arterial speeds from bus GPS, so a crash on an
unmonitored street has no outcome: the 79% of crashes lost at segment matching
is scope, not error. A missing interval means no estimate was published, never
a zero. One wide request truncates silently at its row limit, so `prepare`
fetches one month at a time and refuses a conversion that is missing any month
of the window. Set `CHICAGO_DATA_APP_TOKEN` to use a portal token.

## Reproduce

```bash
uv run python run.py prepare  --out outputs/runA               # fetch, graph, join, audit
uv run python run.py event    --out outputs/runA               # matched event study (RQ1)
uv run python run.py forecast --out outputs/runA --device cuda # forecasters, residual estimate, Benchmarks 0-3
uv run python run.py report   --out outputs/runA               # result index and paper tables
```

A stage with several arms takes `--task N`; `run.py stages` lists each stage's
shape and arm count. Every setting lives in `FROZEN` in
`traffic_spillovers/experiments.py`; every output carries a `summary.json` with
the effective settings, the code revision and the processed-table digests, and
a `.done` marker. The report marks each stage ready, partial, failed or missing
and never fills a gap.

| Stage | Arms | Adds |
| --- | ---: | --- |
| `forecast` | 3 | seven forecasters fitted once per seed; the paired residual estimate on real crashes (seed 42); known-effect recovery for Benchmark 0 (seed 42) and Benchmarks 1-3 null / plateau / congested (three seeds) on the same fitted models |
| `event`, `event-nozero` | 1 | 0/1/2-hop effects, placebo, balance, availability, duration |
| `graph-ablation` | 12 | real / no-edge / permuted topology, gcn at three seeds, stgcn at one |
| `treatment` | 3 | exposure-conditioned MLP and GNN beside the residual method |
| `matching` | 6 | control-rule sensitivity: random ×3, 1-hop, 2-hop, target road |

Twenty-eight arms, 42 model fits. `uv run python run.py smoke --out outputs/smoke`
runs every stage's first arm on mock tables; `uv run pytest -q` runs the checks.

### Rivanna

```bash
bash hpc/submit.sh runA            # the whole matrix, from a clean commit
bash hpc/submit.sh runA --resume   # retry the arms without a .done marker
```

A run is one committed revision: `submit.sh` archives the tracked source and
the segment geometry into `outputs/hpc/runA/src` once, links the frozen graph
and the parquet datasets beside it, and every job runs from that snapshot with
the submit directory's locked environment. A resume is refused while any job of
the run is queued or running, or from a different revision; it skips completed
arms, retries failed or unfinished ones, and requeues the single report. The
account (`ml_at_uva`) and resources are fixed at the top of the script.

## Fixed settings

| | |
| --- | --- |
| Speeds / crashes | `[2024-07-01, 2026-04-01)` / `[2024-06-30, 2026-04-01)`, 10-minute bins |
| History / horizon / stride | 12 / 6 / 1 bins |
| Masking | 2 hops, 6 bins forward, undirected, on inputs and targets |
| Splits | chronological 70/15/15, embargo of history + horizon windows |
| Features | `length_m degree betweenness`; `length_m` only in ablation arms |
| Training | AdamW 1e-3, weight decay 1e-4, masked L1, 20 epochs, patience 4, hidden 64, 2 layers, dropout 0.1, batch 64 |
| Controls | 5 per crash, matched on pre-event level and trend |
| Event study | 2 rings, 3 placebo leads |
| Injection | 200 events, 4–12 mph, 2 rings decaying 0.45, half-life 2 bins |
| Seeds | 42; 43 and 44 for the seed-spread arms |

## Read these with every number

- A crash is assumed to contaminate for 6 bins; that is not measured. Officers
  round crash times, so the window is misaligned with the true onset by up to a
  bin in either direction. That most plausibly attenuates the measured
  slowdown, but the direction is not guaranteed and is not corrected.
- `effect_against_placebo.csv` first. `placebo_share` is `|placebo|/|effect|`,
  not a probability. On the March–April 2025 pilot the crash-road effect
  survived (share 0.17–0.27) and the 1- and 2-hop rows did not (0.59–0.66)
  under every matching rule: the spillover is inconclusive, not zero.
- Never pick a matching rule because it shrinks the placebo. New rules are
  stated before they run and reported beside the default.
- Forecast error and effect error are different quantities. Only `gcn`–`mlp`
  and `stgcn`–`tgru` isolate the graph.
- Differencing treated and untreated synthetic arms is an identity, not a
  result; the exposure-conditioned heads do not identify a counterfactual.
- Observed 0 mph stays separate from missing; `event-nozero` changes the inputs
  and sample as well as the outcome convention.
