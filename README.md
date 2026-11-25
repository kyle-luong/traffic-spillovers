# Graph Learning for Counterfactual Estimation of Traffic Accident Spillovers

How much do crashes change traffic speed on the affected road and on connected
roads, and does graph learning improve estimates of those spillovers? Two
estimators answer it on Chicago arterial speeds: a matched event study that
fits nothing, and a forecaster of no-accident speed whose residual is corrected
by matched accident-free controls. Both are scored against known effects
injected into real held-out windows, because recovering a known effect is the
evidence an estimator works and a low forecast error is not.

`run.py` is the only entry point and `FROZEN` inside it is the only place a
reported setting lives. The manuscript in `paper/` carries the full methodology
and limitations.

## Install

Python 3.11–3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

## Data

| Source | What it gives |
| --- | --- |
| [Traffic Tracker, segment speeds](https://data.cityofchicago.org/d/4g9f-3jbs) | speed per segment per 10 minutes, 2024-06-11 to 2026-04-30 |
| [Traffic Tracker, historical](https://data.cityofchicago.org/d/sxs8-h27x) | the same series, 2018-02-28 to 2023-09-06 |
| [Traffic crashes](https://data.cityofchicago.org/d/85ca-t3if) | crash times and coordinates |
| `data/chicago-traffic-segments.json` | segment geometry (committed) |
| OpenStreetMap via OSMnx | the street network the segments are matched onto |

Constraints that bound the study, all verified against the portal on
2026-11-22. The speed series estimates **arterial** speeds from bus GPS traces,
so a crash on an unmonitored street has no outcome to measure — the 79% of
crashes lost at segment matching is scope, not error. A missing 10-minute
interval means no estimate was published: it is not a stopped road and never a
zero. No segment-level dataset covers **2023-09-07 to 2024-06-11**, so no event
window may straddle that hole and the two archives are separate runs. Crash
reporting only reaches citywide coverage in 2018. A single wide request
truncates silently at its row limit, so `data.fetch_speeds` asks one month at a
time and a rerun reuses the months already on disk.

`data/` and `outputs/` are not committed. Set `CHICAGO_DATA_APP_TOKEN` to use a
portal app token.

## Reproduce

```bash
uv run python run.py prepare --out outputs/runA     # fetch, graph, join, audit
uv run python run.py event   --out outputs/runA     # matched event study (RQ1)
uv run python run.py main    --out outputs/runA --device cuda   # forecasters (RQ2)
uv run python run.py benchmark --out outputs/runA --device cuda # known effects (RQ3)
uv run python run.py report  --out outputs/runA     # paper tables and the index
```

`prepare` writes the four contract tables to `outputs/runA/processed` and never
downloads over a valid dataset. Every other stage reads them. A stage with more
than one arm takes `--task N`; `uv run python run.py stages` lists each stage's
shape and arm count.

| Stage | Arms | What it adds |
| --- | --- | --- |
| `main`, `main-nozero` | 1 | seven forecasters, and the residual effect estimate |
| `event`, `event-nozero` | 1 | 0/1/2-hop effects, placebo, balance, availability, duration |
| `benchmark`, `benchmark-nozero` | 1 | known-effect recovery, Benchmark 0 |
| `forecast-seeds` | 8 | `mlp`/`gcn`/`tgru`/`stgcn` at seeds 43 and 44 |
| `graph-ablation` | 12 | real / no-edge / permuted topology, three seeds |
| `treatment` | 3 | exposure-conditioned MLP and GNN against the residual method |
| `matching` | 6 | the control-matching sensitivity: random, 1-hop, 2-hop, target |
| `synthetic-scenarios` | 9 | Benchmark 1 null, 2 plateau, 3 congested placement |

Check the pipeline without real data at any time:

```bash
uv run python run.py smoke --out outputs/smoke
uv run pytest -q
```

### On Rivanna

```bash
bash hpc/submit.sh --name runA              # queues the whole matrix
bash hpc/submit.sh --name runA --resume     # requeues only unfinished stages
```

`submit.sh` reads the matrix from `run.py stages`, so Bash schedules
experiments and never defines their methodology. Cluster settings come from the
environment (`ACCOUNT`, `GPU_PARTITION`, `GPU_GRES`, `GPU_CONCURRENCY`, …);
preflight asks Slurm whether it would accept each shape before anything is
queued. `hpc/job.sh` records the commit, working-tree diff, lockfile digest,
installed packages, Slurm record and exit code beside every job, and touches a
marker under `run/.done` so `--resume` skips finished work.

## Where the paper's numbers come from

`report` copies each table into `outputs/runA/run/paper/` and writes
`result_index.csv`, mapping every manuscript label (`tab:forecast`,
`fig:eventcurves`, `tab:diagnostics`, `tab:synthetic`, `tab:causalmodels`,
`fig:ablation`) to the file holding it and whether it is `ready` or `missing`. A
stage that has not run is reported missing and never substituted. Every output
directory carries a `summary.json` with the effective settings, the code
revision and the data digests it rests on.

## Fixed settings

| Setting | Value |
| --- | --- |
| Study window | 2024-07-01 to 2026-04-01, 10-minute bins |
| History / horizon / stride | 12 bins (2 h) / 6 bins (1 h) / 1 bin |
| Crash masking | 2 graph hops, 6 bins forward, undirected, on `x` **and** `y` |
| Splits | chronological 70/15/15, embargo `history + horizon` windows |
| Zero speeds | kept (switch with the `-nozero` stages) |
| Static features | `length_m degree betweenness` |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4, masked L1 |
| Budget / capacity | 20 epochs, patience 4, hidden 64, 2 layers, dropout 0.1, batch 64 |
| Controls per crash | 5 requested, matched on pre-event level and trend |
| Event-study rings / placebo leads | 2 / 3 |
| Injection | 200 events, 4–12 mph, 2 rings decaying 0.45, `decay` half-life 2 bins |
| Seed | 42 (43 and 44 for the seed-spread arms) |

## Research assumptions

These are observational estimates and are assumption-dependent. Read them with
every number this code produces.

- **A crash is assumed to contaminate for 6 bins.** That is an assumption, not a
  measurement. Officers round: 39.3% of matched crash stamps fall on a quarter
  hour. A crash rounded *up* puts post-crash congestion in the last pre-crash
  input bin, which no masking rule can detect because every rule reads the same
  rounded stamp. This pulls the estimate toward zero, so the measured slowdown
  is a lower bound.
- **Read the placebo before quoting any effect.** `effect_against_placebo.csv`
  puts each estimate beside a pre-trend placebo the crash cannot have caused.
  On the frozen March–April pilot the crash-road effect survived (placebo share
  0.17–0.27) and the 1- and 2-hop rows did not (0.59–0.66). `placebo_share` is
  `|placebo| / |effect|`, nothing more: unbounded, above 1 when the placebo is
  larger, and **not** a probability. Read it beside the interval.
- **The spillover rows are inconclusive, not zero.** Four matching rules were
  tried and none brings a spillover row's placebo share under 0.59 on the same
  events. That is a statement about the controls, not about traffic: a real
  effect could be present and still be unidentifiable this way.
- **Stopping rule for matching.** Do not keep searching for a specification
  that shrinks the placebo. With one control draw per rule, the smallest
  placebo across enough rules is a selection on noise, and the rule that most
  helps the spillover is the one that most spoils the direct effect. A new rule
  needs a reason stated before it is run, and is reported beside the default.
  Never choose a rule because it makes an effect larger.
- **Forecast error and effect error are different quantities** and are always
  reported separately. Lower MAE is not evidence of lower causal bias. Only
  `gcn` against `mlp` and `stgcn` against `tgru` isolate the graph: each pair
  shares a trunk and parameter count and differs only in having edges.
- **The permuted ablation isolates the edges, not the road network.** `degree`
  and `betweenness` are graph-derived and are not permuted, so those arms run
  with `length_m` only. Contamination masking stays on the real graph so the
  arms share their samples, which means `x_mask` carries real adjacency into the
  permuted arm — a weak leak, and the reason the arm is not a perfect null.
- **The control draw is a source of uncertainty the intervals do not cover.**
  Redrawing controls moved per-bin estimates by up to 0.16 mph. Control supply
  is the binding constraint, so a longer span buys more than a larger
  `controls`.
- **Differencing the treated and untreated synthetic arms is an identity, not a
  result.** Injection leaves `x` identical in both, so the prediction cancels
  and the effect MAE is exactly 0.000 for every model, including an untrained
  one. What is scored instead is the estimator available for a real crash.
- **The exposure-conditioned heads do not identify a counterfactual.** Nothing
  in the data says what an exposed road would have done unexposed, so their
  difference is a contrast between two of the model's own heads. They also train
  on a relaxed cohort, so their forecast MAE belongs in its own table.
- **Observed 0 mph stays separate from an unavailable reading** throughout. At
  the midpoint, 164 rows of exactly 0.0 carried 31% of the pooled effect; the
  `-nozero` stages are the sensitivity check, and they change the inputs,
  normalisation and sample as well as the outcome convention.
