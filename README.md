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
| [Traffic Tracker, segment speeds](https://data.cityofchicago.org/d/4g9f-3jbs) | speed per segment per 10 minutes, 2024-06-11 to 2026-04-30 |
| [Traffic Tracker, historical](https://data.cityofchicago.org/d/sxs8-h27x) | the same series, 2018-02-28 to 2023-09-06 |
| [Traffic crashes](https://data.cityofchicago.org/d/85ca-t3if) | crash times and coordinates |
| `data/chicago-traffic-segments.json` | segment geometry (committed) |
| `data/chicago_road_network.graphml` | the **frozen** OSM street network; copy it in, never rebuild it |

The speed series estimates arterial speeds from bus GPS, so a crash on an
unmonitored street has no outcome: the 79% of crashes lost at segment matching
is scope, not error. A missing interval means no estimate was published, never
a zero. No dataset covers 2023-09-07 to 2024-06-11, so the two archives are
separate runs. One wide request truncates silently at its row limit, so
`prepare` fetches one month at a time and checks the converted span against the
study window. Set `CHICAGO_DATA_APP_TOKEN` to use a portal token.

## Reproduce

```bash
uv run python run.py prepare   --out outputs/runA               # fetch, graph, join, audit
uv run python run.py event     --out outputs/runA               # matched event study (RQ1)
uv run python run.py main      --out outputs/runA --device cuda # seven forecasters (RQ2)
uv run python run.py benchmark --out outputs/runA --device cuda # known effects (RQ3)
uv run python run.py report    --out outputs/runA               # paper tables and the index
```

A stage with several arms takes `--task N`; `run.py stages` lists each stage's
shape and arm count. Every setting lives in `FROZEN` in
`traffic_spillovers/experiments.py`, and every output carries a `summary.json`
with the effective settings, the code revision and the data digests.

| Stage | Arms | Adds |
| --- | ---: | --- |
| `main` | 1 | seven forecasters; the residual effect estimate on real crashes |
| `event`, `event-nozero` | 1 | 0/1/2-hop effects, placebo, balance, availability, duration |
| `benchmark` | 1 | known-effect recovery, Benchmark 0 |
| `graph-ablation` | 12 | real / no-edge / permuted topology, gcn at three seeds, stgcn at one |
| `treatment` | 3 | exposure-conditioned MLP and GNN beside the residual method |
| `matching` | 6 | control-rule sensitivity: random ×3, 1-hop, 2-hop, target road |
| `synthetic-scenarios` | 9 | Benchmark 1 null, 2 plateau, 3 congested placement, three seeds each |

`uv run python run.py smoke --out outputs/smoke` rehearses every action on mock
tables; `uv run pytest -q` runs the checks.

### Rivanna

```bash
bash hpc/submit.sh --name runA            # the whole matrix
bash hpc/submit.sh --name runA --resume   # only the arms without a .done marker
```

`submit.sh` reads the matrix from `run.py stages`, snapshots the source into
`outputs/hpc/runA/src` so every job runs the submitted revision, and queues
`prepare → every experiment stage → one report`. `job.sh` records host, Slurm
record and exit code per task and writes a `.done` or `.failed` marker; the
report marks each artifact ready, failed or missing. Cluster settings come from
the environment (`ACCOUNT`, `GPU_PARTITION`, `GPU_GRES`, `GPU_CONCURRENCY`, …).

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
  round crash times, which puts post-crash congestion in the last input bin of
  the crash road itself, so the measured slowdown is a lower bound.
- `effect_against_placebo.csv` first. `placebo_share` is `|placebo|/|effect|`,
  not a probability. On the March–April pilot the crash-road effect survived
  (share 0.17–0.27) and the 1- and 2-hop rows did not (0.59–0.66) under every
  matching rule: the spillover is inconclusive, not zero.
- Never pick a matching rule because it shrinks the placebo. New rules are
  stated before they run and reported beside the default.
- Forecast error and effect error are different quantities. Only `gcn`–`mlp`
  and `stgcn`–`tgru` isolate the graph.
- Differencing treated and untreated synthetic arms is an identity, not a
  result; the exposure-conditioned heads do not identify a counterfactual.
- Observed 0 mph stays separate from missing; `event-nozero` changes the inputs
  and sample as well as the outcome convention.
