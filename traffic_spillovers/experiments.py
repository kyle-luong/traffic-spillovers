"""The study: every frozen setting, the arm matrix, and what each stage computes."""

import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from traffic_spillovers import causal, results
from traffic_spillovers.data import (
    TABLES,
    ensure_datasets,
    load_crash_dataset,
    load_speed_dataset,
    load_tables,
    mock_tables,
    write_tables,
)
from traffic_spillovers.events import (
    build_windows,
    event_datasets,
    fitted_cells,
    pre_event_stats,
    processed_tables,
    views,
)
from traffic_spillovers.graph import GRAPH_FEATURES, ablate_edges, build_road_graph
from traffic_spillovers.models import (
    CAPACITY,
    MODELS,
    TREATMENT,
    build_model,
    effects,
    evaluate,
    exposure_effects,
    fit,
)
from traffic_spillovers.synthetic import exposure_labels, inject, matched_controls, treated_windows

FROZEN = {
    "speed_window": ("2024-07-01", "2026-04-01"),
    "crash_window": ("2024-06-30", "2026-04-01"),  # a day earlier: a boundary crash contaminates
    "history": 12,
    "horizon": 6,
    "stride": 1,
    "exposure_hops": 2,
    "static_features": ("length_m", "degree", "betweenness"),
    "neighbour_hops": 0,
    "drop_zero_speed": False,
    "graph_ablation": "real",
    "graph_seed": 42,
    "seed": 42,
    "controls": 5,
    "hops": 2,
    "leads": 3,
    "random_controls": False,
    "match_hops": 0,
    "match_target": False,
    "models": MODELS,
    "effect_model": "gcn",
    "epochs": 20,
    "patience": 4,
    "events": 200,
    "magnitude": (4.0, 12.0),
    "hop_decay": 0.45,
    "shape": "decay",
    "duration": 2.0,
    "placement": "uniform",
    "injections": ("B0",),
}
SEEDS = (42, 43, 44)
#: Benchmark 0 is the frozen injection; 1 a true zero on the outer rings; 2 the
#: plateau shape; 3 confounded placement. (Not "null": pandas reads it back as NaN.)
SCENARIOS = {
    "B0": {},
    "B1-null": {"hop_decay": 0.0},
    "B2-plateau": {"shape": "plateau", "duration": 3.0},
    "B3-congested": {"placement": "congested"},
}

#: stage -> (action, Slurm shape, arms); an arm lists only what it changes. One seed's
#: fitted models serve the forecast table, the residual estimate and every injection.
STAGES = {
    "prepare": ("prepare", "cpu", [{"name": "audit"}]),
    "forecast": (
        "forecast",
        "gpu",
        [
            {"name": "forecast/seed42", "injections": tuple(SCENARIOS)},
            *[
                {
                    "name": f"forecast/seed{s}",
                    "seed": s,
                    "effect_model": None,
                    "injections": tuple(SCENARIOS)[1:],
                }
                for s in SEEDS[1:]
            ],
        ],
    ),
    "event": ("event", "cpu", [{"name": "event"}]),
    "event-nozero": ("event", "cpu", [{"name": "event-nozero", "drop_zero_speed": True}]),
    # RQ2: real / none / permuted topology at matched capacity, graph-derived
    # features off, one topology draw; gcn at three seeds, stgcn at one.
    "graph-ablation": (
        "forecast",
        "gpu",
        [
            {
                "name": f"graph-ablation/{model}-{topology}-seed{seed}",
                "models": (model,),
                "static_features": ("length_m",),
                "graph_ablation": topology,
                "seed": seed,
                "effect_model": None,
            }
            for model, seeds in (("gcn", SEEDS), ("stgcn", (42,)))
            for seed in seeds
            for topology in ("real", "none", "permuted")
        ],
    ),
    # RQ3: the exposure-conditioned pair beside the residual method, one injection per seed.
    "treatment": (
        "forecast",
        "gpu",
        [
            {
                "name": f"treatment/seed{seed}",
                "models": ("treatment_mlp", "treatment_gcn", "gcn"),
                "neighbour_hops": 1,
                "seed": seed,
                "effect_model": None,
            }
            for seed in SEEDS
        ],
    ),
    "matching": (
        "event",
        "cpu",
        [
            *[
                {"name": f"matching/random-seed{seed}", "random_controls": True, "seed": seed}
                for seed in SEEDS
            ],
            *[{"name": f"matching/matched-hop{hops}", "match_hops": hops} for hops in (1, 2)],
            {"name": "matching/matched-target", "match_target": True},
        ],
    ),
    "report": ("report", "cpu", [{"name": "paper"}]),
}


def settings(stage, task, **override):
    """One arm's effective settings; an ablation arm may not carry graph-derived inputs."""
    action, _, arms = STAGES[stage]
    cfg = {**FROZEN, **override, **arms[task]}
    if cfg["graph_ablation"] != "real" and (
        set(cfg["static_features"]) & set(GRAPH_FEATURES) or cfg["neighbour_hops"]
    ):
        raise ValueError(f"{cfg['name']}: an ablation arm must not use graph-derived inputs")
    return action, cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)


def code_version():
    """`REVISION` beside `run.py` in a submitted snapshot, else the checkout's."""
    revision = Path(__file__).resolve().parents[1] / "REVISION"
    if revision.is_file():
        return revision.read_text().strip()
    describe = ["git", "describe", "--always", "--dirty"]
    return subprocess.run(
        describe, cwd=revision.parent, capture_output=True, text=True, check=True
    ).stdout.strip()


def write_summary(root, out, cfg, extra):
    record = {
        "settings": cfg,
        "capacity": CAPACITY,
        "code": code_version(),
        "data": json.loads((root / "provenance.json").read_text()),
        **extra,
    }
    (out / "summary.json").write_text(json.dumps(record, indent=2, default=str) + "\n")


def existing_tables(root, window):
    """An earlier preparation's tables, or None; another window or a short file is refused."""
    record = root / "provenance.json"
    if not record.is_file():
        return None
    provenance = json.loads(record.read_text())
    if provenance["window"] != window:
        raise ValueError(f"{root} holds tables for {provenance['window']}, not {window}")
    if set(provenance["rows"]) != {*TABLES, "crash_audit"}:
        raise ValueError(f"{root} lists {sorted(provenance['rows'])}, not the five tables")
    for name, rows in provenance["rows"].items():
        found = pq.read_metadata(root / "processed" / f"{name}.parquet").num_rows
        if found != rows:
            raise ValueError(f"{name}.parquet has {found} rows; provenance says {rows}")
    return {
        name: pd.read_parquet(root / "processed" / f"{name}.parquet") for name in provenance["rows"]
    }


def prepare(cfg, root, out, data_dir):
    """Acquire, match the frozen graph to the observed roads, write the contract tables
    and their provenance unless already prepared; then the eligibility audit."""
    window = [list(cfg["speed_window"]), list(cfg["crash_window"])]
    tables = existing_tables(root, window)
    if tables is None:
        speeds_dir, crashes_dir = ensure_datasets(
            cfg["speed_window"], cfg["crash_window"], data_dir
        )
        speeds = load_speed_dataset(speeds_dir, cfg["speed_window"])
        observed = np.unique(speeds.loc[speeds["speed"].notna(), "segment_id"])
        crashes = load_crash_dataset(crashes_dir, cfg["crash_window"])
        segments, edges, audit, street_graph = build_road_graph(observed, crashes)
        tables = processed_tables(speeds, audit, segments, edges, cfg["speed_window"])
        tables["crash_audit"] = audit
        write_tables(tables, root / "processed")
        provenance = {
            "window": window,
            "speeds": json.loads((speeds_dir / "_conversion.json").read_text()),
            "crashes": json.loads((crashes_dir / "_conversion.json").read_text()),
            "street_graph_sha256": street_graph,
            "rows": {name: len(table) for name, table in tables.items()},
        }
        (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    audit = tables.pop("crash_audit")
    sets, edge_index = build_windows(tables, cfg)
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    stats = pre_event_stats(train.values.numpy(), train.history)
    events, controls = event_datasets(
        train, tables["crashes"], segment_ids, cfg["controls"], cfg["seed"], stats
    )
    funnel = results.coverage_funnel(audit, train, segment_ids, edge_index, events)
    funnel.to_csv(out / "coverage_funnel.csv", index=False)
    monthly = results.monthly_coverage(train, tables["crashes"], events, controls)
    monthly.to_csv(out / "monthly_coverage.csv", index=False)
    events.to_csv(out / "events.csv", index=False)
    controls.to_csv(out / "controls.csv", index=False)
    print(funnel.to_string(index=False))
    write_summary(root, out, cfg, {"windows": {name: len(data) for name, data in sets.items()}})


def forecast(cfg, root, out, device):
    """Fit the arm's models once; then the forecast table, with an `effect_model` the
    paired residual estimate on real crashes, and known-effect recovery for every
    injection (`corrected` subtracts the bias on matched controls, `raw` does not)."""
    tables = load_tables(root / "processed")
    conditioned = any(name in TREATMENT for name in cfg["models"])
    sets, edge_index = build_windows(tables, cfg, label_exposure=conditioned)
    train, test = sets["train"], sets["test"]
    edges = ablate_edges(edge_index, train.num_roads, cfg["graph_ablation"], cfg["graph_seed"])
    factual = {name: data.factual() for name, data in sets.items()} if conditioned else None
    fitted, metrics = {}, {}
    for name in cfg["models"]:
        set_seed(cfg["seed"])  # per model, so a subset reproduces the full list
        print(f"training {name}", flush=True)
        supervision = factual if name in TREATMENT else sets
        model = build_model(name, supervision["train"])
        fitted[name] = fit(model, supervision, edges, cfg["epochs"], cfg["patience"], device)
        metrics[name] = evaluate(fitted[name], test, edges, device)
        print(f"  {name:16s} test MAE {metrics[name]['mae']:6.3f}")
    results.forecast_table(metrics).to_csv(out / "results.csv", index=False)

    if cfg["effect_model"]:
        segment_ids = np.sort(tables["segments"]["segment_id"].unique())
        stats = pre_event_stats(train.values.numpy(), train.history)
        events, controls = event_datasets(
            train, tables["crashes"], segment_ids, cfg["controls"], cfg["seed"], stats
        )
        keys = ["origin", "road", "crash_record_id", "segment_id"]
        arms = [
            effects(fitted[cfg["effect_model"]], views(train, frame), edges, device).merge(
                frame[keys].drop_duplicates(subset=["origin", "road"]),
                on=["origin", "road"],
                validate="m:1",
            )
            for frame in (events, controls)
        ]
        estimate = causal.placebo_corrected(*arms)
        estimate.to_csv(out / "effect_estimate.csv", index=False)
        print(estimate.to_string(index=False))

    recovery = []
    trained_cells = fitted_cells(train)
    for scenario in cfg["injections"]:
        values, events, truth = inject(test, edge_index, {**cfg, **SCENARIOS[scenario]})
        pairs, control_windows = matched_controls(
            test, events, truth, trained_cells, cfg["controls"], cfg["seed"]
        )
        treated = treated_windows(test, values, events, truth)
        if conditioned:
            treated.exposure = torch.from_numpy(exposure_labels(truth, values.shape)).long()
        identity = events[["event_id", "origin"]]
        for name, model in fitted.items():
            if name in TREATMENT:
                contrast = exposure_effects(model, treated, edges, device).merge(
                    identity, on="origin"
                )
                scored = {"exposure-head": contrast.rename(columns={"effect": "estimated"})}
            else:
                event_arm = effects(model, treated, edges, device).merge(identity, on="origin")
                corrected = causal.control_corrected(
                    event_arm, effects(model, control_windows, edges, device), pairs
                )
                scored = {
                    "corrected": corrected,
                    "raw": corrected.assign(estimated=corrected.effect),
                }
            for estimator, frame in scored.items():
                recovery.append(
                    causal.effect_recovery(frame, truth).assign(
                        scenario=scenario, model=name, estimator=estimator
                    )
                )
        truth.to_csv(out / f"truth_{scenario}.csv", index=False)
        print(f"{scenario}: {len(events)} of {cfg['events']} events, {len(truth):,} cells")
    if recovery:
        pd.concat(recovery, ignore_index=True).to_csv(out / "effect_recovery.csv", index=False)
    write_summary(root, out, cfg, {"windows": {name: len(data) for name, data in sets.items()}})


def event(cfg, root, out):
    """The matched event study and its diagnostics; no forecaster, so no held-out rule."""
    tables = load_tables(root / "processed")
    sets, edge_index = build_windows(tables, cfg)
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    stats = pre_event_stats(train.values.numpy(), train.history)
    table, pairs = event_datasets(
        train,
        tables["crashes"],
        segment_ids,
        cfg["controls"],
        cfg["seed"],
        stats,
        held_out=False,
        match_pre_event=not cfg["random_controls"],
        match_hops=cfg["match_hops"],
        edge_index=edge_index,
    )
    events = table.rename(columns={"crash_record_id": "event_id"})
    controls = pairs.rename(columns={"crash_record_id": "event_id"})
    print(f"{len(events):,} events, {len(controls):,} control pairs, {train.num_roads} roads")

    reported = causal.reported_cells(tables["crashes"], train.times, segment_ids)
    did, availability, dropped = causal.event_study(
        train, events, controls, edge_index, cfg["hops"], stats, reported, cfg["match_target"]
    )
    available = causal.summarise(did)
    cohort = causal.fixed_cohort(did)
    placebo = causal.pre_trends(train, events, controls, edge_index, cfg["hops"], cfg["leads"])
    checked = causal.against_placebo(available, placebo)
    written = {
        "effect_by_hop": available,
        "effect_excluding_overlaps": causal.summarise(did[~did["other_crash"]]),
        "effect_fixed_cohort": causal.summarise(cohort) if len(cohort) else pd.DataFrame(),
        "effect_duration": causal.effect_duration(available),
        "effect_against_placebo": checked,
        "pre_trends": placebo,
        "covariate_balance": causal.covariate_balance(
            train, events, controls, tables["segments"], segment_ids, stats
        ),
        "availability": availability,
        "attrition": pd.DataFrame(
            sorted(dropped.items()), columns=["hop", "cells_without_a_control"]
        ),
    }
    for name, frame in written.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    results.hop_effect_figure(available, out / "hop_effects.png")
    print(available.to_string(index=False))
    print("\nAGAINST THE PLACEBO -- a share near 1 means the arms were already diverging:")
    print(checked.to_string(index=False))
    write_summary(root, out, cfg, {"windows": {name: len(data) for name, data in sets.items()}})


def run(stage, task, root, data_dir, device, **override):
    action, cfg = settings(stage, task, **override)
    set_seed(cfg["seed"])
    out = root / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    marker = root / ".done" / f"{stage}-{task}"
    marker.unlink(missing_ok=True)  # a rerun that fails must not keep the old success
    if action == "prepare":
        prepare(cfg, root, out, data_dir)
    elif action == "forecast":
        forecast(cfg, root, out, device)
    elif action == "event":
        event(cfg, root, out)
    else:
        print(results.collect(root, out, STAGES).to_string(index=False))
    marker.parent.mkdir(exist_ok=True)
    marker.touch()  # last, so a failed arm leaves no marker
    print(f"wrote {out}")


def smoke(root, device):
    """Every stage but prepare, first arm, on mock tables at one epoch."""
    tables = mock_tables(rows=3, cols=3, days=90, crashes=60, seed=42)
    write_tables(tables, root / "processed")
    provenance = {"window": "mock", "rows": {name: len(t) for name, t in tables.items()}}
    (root / "provenance.json").write_text(json.dumps(provenance) + "\n")
    for stage in STAGES:
        if stage != "prepare":
            print(f"\n=== smoke {stage} ===", flush=True)
            run(stage, 0, root, None, device, epochs=1, patience=1, events=8)
