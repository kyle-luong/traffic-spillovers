# Reimplementation report

Against the directive in `REQUIREMENTS.md`. Both files are temporary and should
be deleted once the reimplementation replaces the original tree.

Branch `traffic-spillovers`, in a separate git worktree. The original checkout
was left on the branch its owner was using, untouched; the Run A baseline is
tagged `runA-baseline` (`60c62f8`) with its lockfile.

## 1. Final tree

```
traffic-spillovers/
├── README.md              reproduction, fixed settings, research assumptions
├── pyproject.toml  uv.lock  .gitignore
├── run.py                 CLI, FROZEN settings, STAGES matrix, execution
├── data.py                acquisition, conversion, loading, alignment, fixture
├── graph.py               OSM prep, segment identity, crash matching, topology
├── events.py              windows, masks, splits, exposure, matched controls
├── models.py              forecasters, shared training, metrics, residuals
├── causal.py              event study, diagnostics, corrected estimates, recovery
├── synthetic.py           known-effect injection, realised truth, controls
├── results.py             coverage, figures, paper tables, result index
├── hpc/submit.sh          dependency-managed Slurm matrix and resume
├── hpc/job.sh             run one stage, record provenance
├── test_research.py       34 tests
├── data/chicago-traffic-segments.json
├── paper/                 main.tex, references.bib, figures/, template/
└── outputs/               git-ignored
```

Eight implementation files, two HPC scripts, one test file. No `src/`,
`scripts/`, `docs/`, `utils/`, `config/`, registries, trainer framework or
compatibility layer.

## 2. Physical LOC, and the budget

| File | Lines | Code | Prose | Target | |
| --- | ---: | ---: | ---: | --- | --- |
| `run.py` | 666 | 548 | 70 | 200–300 | over, see below |
| `test_research.py` | 634 | 456 | 76 | 350–550 | over |
| `events.py` | 567 | 356 | 138 | 350–550 | code in budget |
| `causal.py` | 548 | 308 | 180 | 280–420 | code in budget |
| `results.py` | 516 | 385 | 74 | 180–300 | over |
| `data.py` | 447 | 331 | 56 | 250–400 | code in budget |
| `models.py` | 417 | 286 | 66 | 240–380 | code in budget |
| `synthetic.py` | 351 | 196 | 113 | 180–320 | code in budget |
| `graph.py` | 346 | 216 | 86 | 350–550 | under |
| `README.md` | 173 | | | 100–180 | in budget |
| `hpc/submit.sh` | 169 | | | 130–210 | in budget |
| `hpc/job.sh` | 44 | | | 30–60 | in budget |
| `pyproject.toml` + `.gitignore` | 57 | | | 50–80 | in budget |
| **Python total** | **4,492** | **3,082** | **859** | | |

**Executable code is 3,082 lines, inside the 3,000–4,000 target.** The other
1,410 lines of the Python files are 859 of docstring and comment and 551 blank.
That prose is where `docs/` went: the directive required deleting the
documentation directory only after its unique scientific content was preserved,
and 1,280 lines of technical docs became ~860 lines of caveats attached to the
code they constrain, plus the README. Measuring prose against a code budget
would push that information back out of the repository.

Three files exceed their target on code as well:

- **`run.py`, 548 code lines against 200–300.** 138 of those are the declarative
  `FROZEN` and `STAGES` blocks, which the directive requires to live in one
  Python location and names `run.py` as that location. The remaining ~410 are
  six stage bodies plus the CLI — against 1,505 lines in the four scripts and
  three shell scripts they replace. It could be brought to ~410 by moving the
  matrix to a ninth file, which I judged to be LOC accounting rather than a
  comprehension gain; say the word and I will.
- **`results.py`, 385 against 180–300.** It absorbed `aggregate.py` (231) plus
  the coverage, funnel, monthly-supply and neighbour-observability tables that
  were in `evaluate.py` (751). All of them are required by `tab:funnel` and
  `tab:diagnostics`.
- **`test_research.py`, 456 against 350–550 total** — within the file budget;
  only the comment-inclusive count is above it.

## 3. Original against new

| | Lines |
| --- | ---: |
| `src/traffic_gml/` (14 modules) | 4,398 |
| `scripts/` (13 scripts + 6 HPC) | 2,307 |
| `tests/` (10 files) | 2,584 |
| `docs/` (5 documents) | 1,280 |
| `README`, `AGENTS`, `PROJECT_ROADMAP`, config | 433 |
| **Original maintained** | **11,002** |
| **New maintained** | **4,935** |
| **Reduction** | **55%** |

Excludes the paper, the lockfile and the committed reference data on both sides.

## 4. Files and public commands removed

Thirteen public commands became one. Everything below is gone, with no shim,
alias or compatibility wrapper.

| Removed | Was | Now |
| --- | --- | --- |
| `scripts/setup.sh` | interactive venv + token prompt + optional download | `uv sync --locked`; the token is read from `CHICAGO_DATA_APP_TOKEN` |
| `scripts/fetch_data.sh` | one fixed-window CSV request per source | `data.fetch_speeds` / `fetch_crashes`, called by `run.py prepare` |
| `scripts/fetch_speeds_history.sh` | month-by-month archive fetch in Bash | `data.fetch_speeds`, same monthly chunking and resume, in Python |
| `scripts/fetch_window.py` | wrapper pointing the shell fetchers at a directory | `data.ensure_datasets` |
| `scripts/convert_to_parquet.py` | CSV → partitioned Parquet | `data.csv_to_parquet`, now accepting the monthly chunks directly |
| `scripts/download_street_graph.py` | OSM download, plus an offline XML rebuild | `graph.download_street_graph`; the offline rebuild is deleted (§7) |
| `scripts/prepare_roads.py` | speed-road reference | `graph.match_roads` |
| `scripts/build_graph.py` | graph + segment analysis + map | `graph.build_road_graph` |
| `scripts/check_dataset.py` | manifest validation | `data.dataset_manifest` |
| `scripts/experiment.py` | join, train seven models, effect estimate, audit | `run.py prepare` and `run.py main` |
| `scripts/event_study.py` | matched event study | `run.py event` |
| `scripts/benchmark.py` | injection and known-effect scoring | `run.py benchmark` |
| `scripts/aggregate.py` | paper tables and result index | `run.py report` |
| `scripts/hpc/experiments.sh` | 156 lines of Bash defining every arm | `STAGES` in `run.py` |
| `scripts/hpc/prepare.sh` | data + graph + audit orchestration in Bash | `run.py prepare` |
| `scripts/hpc/smoke.sh` | rehearsal of the matrix in Bash | `run.py smoke` |
| `scripts/hpc/status.sh` | squeue/sacct/marker report | ordinary `squeue`/`sacct`; `submit.sh` prints the command |
| `scripts/hpc/run.sh` | provenance wrapper | `hpc/job.sh` |
| `src/traffic_gml/plot.py` | congestion PNG of a window graph | deleted, no paper figure uses it |
| `src/traffic_gml/segments.py` | segment graph, centrality, **Folium map** | graph construction kept in `graph.py`; the map deleted |
| `src/traffic_gml/osm_extract.py` | build OSMnx graph from a local OSM XML | deleted (§7) |
| `src/traffic_gml/roads.py` | provisioning, coverage scan, Windows/Git-Bash handling | acquisition in `data.py`, matching in `graph.py`; the rest deleted (§7) |
| `src/traffic_gml/mock.py` | development fixture + its own CLI | `data.mock_tables`, no CLI |
| `src/traffic_gml/train.py` | training **and a second CLI** | `models.fit`; the CLI is gone |
| `docs/` (5 files) | architecture, data, experiments, methodology, hpc-run | README + docstrings + the manuscript |
| `PROJECT_ROADMAP.md`, `AGENTS.md` | roadmap, agent rules | preserved on `main` and in tag `runA-baseline` |

## 5. Behaviour deleted, not moved

The directive's first enforced decision. These are capability reductions, each
one deliberate:

1. **The second and third data-acquisition paths.** `setup.sh` →
   `fetch_data.sh` → `convert_to_parquet.py`, `fetch_window.py` →
   `fetch_speeds_history.sh`, and `roads.ensure_data`'s convert-a-local-CSV
   branch were three ways to get the same two datasets. One remains. The
   interactive token prompt, the Git-Bash/CRLF handling and `_find_bash` are
   gone with them.
2. **The coverage scan.** `prepare_roads` streamed every speed row to build a
   per-segment-day bitmask for `coverage_fraction` and `max_speed_mph`. Those
   fed only the 80%-coverage subset and the congestion colour of the deleted
   map. Run A used neither. This was the expensive part of `prepare`.
3. **All visualization.** The Folium map, the heatmap, the congestion PNG, the
   coverage figure, the model-comparison figure, the per-crash trajectory
   figure and the crash-effect figure. Only `hop_effects.png`
   (`fig:eventcurves`) and `fig_ablation.png` (`fig:ablation`) are produced,
   because those are the two generated figures the manuscript uses.
4. **The offline OSM rebuild** (`osm_extract.py`, 131 lines + 111 of tests). It
   existed as an Overpass fallback. Reproducing the frozen graph needs the
   frozen `chicago_road_network.graphml`, not a fresh extract — a rebuild
   renumbers the nodes, which `graph.build_road_graph` now warns about loudly.
5. **The GraphML round trip.** `build_graph` wrote a GraphML, `segments.analyze`
   read it and wrote another, and `processed_tables` read that one. `prepare`
   now goes from inputs to the four contract tables in one pass.
6. **Repeated validation of validated data.** Every one of 12 cluster stages ran
   `sha256sum -c` over the multi-GB processed tables, and a separate `audit`
   stage existed to write that checksum. `prepare` records the table digests
   once in `provenance.json`, and every `summary.json` carries them.
7. **`untreated_windows`.** The oracle-control arm that must never be
   differenced. The guarantee it protected — that injection cannot reach a
   window's inputs — is now asserted directly on the grid, which is a stronger
   check and needs no function.
8. **Two model CLIs and two sets of argparse defaults.** `train.py` and
   `experiment.py` each had their own; `test_config.py` existed to detect drift
   between them and `experiments.sh`. There is now one `FROZEN` dict and no
   scientific argparse default to drift from.
9. **The 80%-coverage subset, `dense_80pct_segments.csv`, betweenness
   sampling,** and the `speed_available` column (null `speed` says the same
   thing).
10. **`align_grid`'s negative-speed guard**, which was redundant with the
    converter. The sentinel check now sits once, at the `load_tables` trust
    boundary.

## 6. Dependencies removed

`folium` and `branca`, whose only callers were the deleted map. Locked packages
80 → 78. Every other dependency has a live caller: `osmnx` (street network,
nearest-edge matching, projection), `geopandas`/`shapely` (segment geometry,
STRtree corridor matching), `pyproj` (crash coordinate transform), `networkx`
(segment graph, weighted betweenness), `matplotlib` (the two paper figures),
`torch`/`torch-geometric`, `numpy`/`pandas`/`pyarrow`/`scipy`.

## 7. Scientific equivalence

Both implementations were run over the same fixture and compared on every
deterministic quantity the directive lists. **61 of 61 checks agree exactly.**

| Checked | Result |
| --- | --- |
| Road identifiers, `edge_index`, neighbourhood matrices, hop rings | identical |
| `real` / `permuted` / `none` ablations at a fixed seed | identical |
| Crash `(bin, road, on_grid)` indexing | identical |
| Contamination mask (2,233 dirty cells) | identical |
| Exposure labels, all four states | identical |
| Split membership, 4,002 / 843 / 862 windows | identical |
| Usable target cells, 58,464 / 12,437 / 13,120 | identical |
| Normalisation statistics | identical to 6 dp |
| `x`, `x_mask`, `y`, `y_mask` tensors | identical |
| Fitted cells | identical |
| Event sample and matched controls, 3 held-out/matching combinations | identical |
| Neighbourhood-matched controls, `match_hops` 1 and 2 | identical |
| Per-cell difference-in-differences, with and without `match_target` | identical |
| Effect by hop and step, duration, placebo, placebo share, fixed cohort, balance | identical |
| Synthetic placement, realised truth and treated grid, Benchmarks 0–3 | identical |
| Synthetic matched controls, exposure labels, treated window set | identical |

Run it with `scripts/equivalence_check.py` at the branch root while both trees
exist. It is a transition artifact and should be deleted with the original.

**Stochastic training is not bit-compared.** Model configurations, parameter
counts, optimiser, loss, budget, evaluation cohorts and the frozen matched pairs
are identical; GPU training is not reproducible to the bit and is not claimed to
be. The 34 offline tests include a constructed five-road fixture where the
event study must return the injected shock exactly, and it does (−8.00 / −3.60 /
0.00 mph at 0 / 1 / 2 hops with the 0.7-per-bin decay).

### Intentional differences, for approval

1. **`segments` gains a `betweenness` column in the mock fixture.** The old
   fixture omitted it, so a test of the balance table could not exercise it.
   No real-data effect.
2. **The negative-speed guard moved** from `align_grid` to `load_tables` (§5.10).
   Same coercion, once, at the boundary. No behaviour change for converted data.
3. **`effect_recovery` now merges with `validate="1:1"`.** It previously fanned
   out silently on a duplicated `(event_id, road, minutes)` key, inflating `n`
   and reweighting the pooled row. Both sides are 1:1 by construction, so this
   raises only on a regression. Found by a test written during the rewrite.
4. **No GraphML intermediate** (§5.5), so a run is identified by the digests of
   its four contract tables rather than by a graph filename and its sha256.

## 8. Settings and stage dependencies

Every frozen value is preserved: the 2024-07-01 to 2026-04-01 window, 10-minute
bins, 12-bin history, 6-bin horizon, stride 1, 2-hop exposure radius,
chronological 70/15/15 with an embargo of `history + horizon` windows, zeros
kept, `length_m degree betweenness`, AdamW at 1e-3 / 1e-4 with masked L1, 20
epochs, patience 4, hidden 64, 2 layers, dropout 0.1, batch 64, 5 controls
matched on pre-event level and trend, 2 event-study rings, 3 placebo leads, 200
injected events at 4–12 mph over 2 rings decaying 0.45 with a `decay` half-life
of 2 bins and uniform placement, seed 42, and seeds 43/44 for the spread arms.
`test_research.py` pins all of them.

Stage shape is unchanged — same 11 experiment stages, same arm counts (12
ablation, 9 synthetic scenarios, 8 forecast seeds, 6 matching, 3 treatment) —
with two structural changes:

- The `audit` stage is gone; `prepare` writes the audit tables itself. The
  dependency graph is `prepare → everything → report`, where it was
  `prepare → audit → everything → report → aggregate`.
- `report` is queued twice: once `afterok` the three primary stages, once
  `afterany` everything. An incomplete matrix still yields a result index naming
  what is missing, which is what the old `aggregate` stage did.

Preserved: one-command submission, independent CPU/GPU allocation, correct
dependencies, GPU array concurrency capping, resume via `run/.done` markers,
exit statuses and logs, the commit / diff / lock digest / package list / Slurm
record per job, dataset and output provenance, and missing-output detection.
`submit.sh` now reads the stage list and arm counts from `run.py stages`, so
Bash cannot disagree with Python about the matrix.

## 9. Reproduction

```bash
uv sync --locked
uv run python run.py prepare --out outputs/runA
uv run python run.py event   --out outputs/runA
uv run python run.py main    --out outputs/runA --device cuda
uv run python run.py benchmark --out outputs/runA --device cuda
uv run python run.py report  --out outputs/runA
```

On the cluster, `bash hpc/submit.sh --name runA` queues all of it, and
`--resume` requeues only what did not finish. Without the data,
`uv run python run.py smoke --out outputs/smoke` rehearses every stage on mock
tables and `uv run pytest -q` runs the 34 tests.

## 10. Verification performed

- `uv run ruff check .` and `ruff format --check .` clean.
- `uv run pytest -q`: 34 passed.
- `run.py smoke`: all six rehearsal arms ran, `result_index.csv` marked 13
  artifacts ready and the two stages smoke does not run as missing.
- `equivalence_check.py`: 61/61 exact.
- **Not run:** the real-data pipeline. `prepare` needs the Chicago archives and
  the frozen `chicago_road_network.graphml`, which are not in this worktree, so
  `match_roads`, `match_crashes` and `fetch_*` are exercised only by review and
  not by execution. That is the one gap in this report.
- **Not run:** Slurm. `submit.sh` and `job.sh` are checked by review and by the
  tests that assert they carry no scientific settings, read the matrix from
  `run.py`, and keep dependencies, arrays, resume and provenance.

## Known gap

`fig:design` — the exposure-ring schematic — has no generator here, and had none
in the original either. `paper/figures/road_network.png` is the existing asset
the roadmap pairs it with. Writing a schematic generator would be new scope, so
it is reported rather than silently added.
