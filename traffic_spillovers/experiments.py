"""The frozen experiment matrix and the execution of each stage.

`FROZEN` is the only place a reported setting lives; an arm lists only what it
changes. Every output directory gets a `summary.json` with the effective
settings, the code revision and the processed-table digests it rests on, and a
`.done` marker that the submitter and the report read.
"""

import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from traffic_spillovers import causal, results
from traffic_spillovers.data import (
    TABLES,
    ensure_datasets,
    file_digest,
    load_crash_dataset,
    load_speed_dataset,
    load_tables,
    mock_tables,
    write_tables,
)
from traffic_spillovers.events import build_windows, event_datasets, fitted_cells, processed_tables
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
    # Crashes start a day earlier, so a boundary crash still contaminates the first bins.
    "crash_window": ("2024-06-30", "2026-04-01"),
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
}
SEEDS = (42, 43, 44)

#: stage -> (action, Slurm shape, arms). Each arm names its output directory.
STAGES = {
    "prepare": ("prepare", "cpu", [{"name": "audit"}]),
    "main": ("forecast", "gpu", [{"name": "main"}]),
    "event": ("event", "cpu", [{"name": "event"}]),
    "event-nozero": ("event", "cpu", [{"name": "event-nozero", "drop_zero_speed": True}]),
    "benchmark": ("benchmark", "gpu", [{"name": "benchmark"}]),
    # RQ2 / Workstream B. Both error kinds from one arm on one injection, so the
    # benchmark rather than a bare forecast. One topology draw (`graph_seed`).
    "graph-ablation": (
        "benchmark",
        "gpu",
        [
            {
                "name": f"graph-ablation/{model}-{topology}-seed{seed}",
                "models": (model,),
                "static_features": ("length_m",),
                "graph_ablation": topology,
                "seed": seed,
            }
            for model, seeds in (("gcn", SEEDS), ("stgcn", (42,)))
            for seed in seeds
            for topology in ("real", "none", "permuted")
        ],
    ),
    # RQ3 / Workstream C. Both arms in one job per seed share an injection; both
    # get the neighbourhood summary, so only message passing differs.
    "treatment": (
        "benchmark",
        "gpu",
        [
            {
                "name": f"treatment/seed{seed}",
                "models": ("treatment_mlp", "treatment_gcn", "gcn"),
                "neighbour_hops": 1,
                "seed": seed,
            }
            for seed in SEEDS
        ],
    ),
    # Workstream A matching-rule sensitivity, reported beside the default.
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
    # Workstream D: Benchmark 1 is the null, 2 the plateau shape, 3 confounded placement.
    "synthetic-scenarios": (
        "benchmark",
        "gpu",
        [
            {"name": f"synthetic-scenarios/{label}-seed{seed}", "seed": seed, **override}
            for label, override in (
                ("null", {"hop_decay": 0.0}),
                ("plateau", {"shape": "plateau", "duration": 3.0}),
                ("congested", {"placement": "congested"}),
            )
            for seed in SEEDS
        ],
    ),
    "report": ("report", "small", [{"name": "paper"}]),
}


def settings(stage, task, **override):
    """One arm's effective settings. An ablation arm may not carry graph-derived
    inputs: `degree`, `betweenness` and the neighbour-mean channel are built from
    the real graph and are not permuted, so they would describe a graph the
    model no longer has."""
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
    """`REVISION`, written beside `run.py` by `hpc/submit.sh`, else the checkout."""
    revision = Path(__file__).resolve().parents[1] / "REVISION"
    if revision.is_file():
        return revision.read_text().strip()
    try:
        describe = ["git", "describe", "--always", "--dirty"]
        return subprocess.run(
            describe, cwd=revision.parent, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_summary(root, out, cfg, extra):
    provenance = root / "provenance.json"
    record = {
        "settings": cfg,
        "capacity": CAPACITY,
        "code": code_version(),
        "data": json.loads(provenance.read_text()) if provenance.is_file() else None,
        **extra,
    }
    (out / "summary.json").write_text(json.dumps(record, indent=2, default=str) + "\n")


def prepared(root, cfg):
    """The processed tables exist, match the digests provenance recorded, and
    were built for this study's windows. An empty or altered file fails."""
    record = root / "provenance.json"
    if not record.is_file():
        return False
    provenance = json.loads(record.read_text())
    tables = provenance.get("tables", {})
    return (
        provenance.get("window") == [list(cfg["speed_window"]), list(cfg["crash_window"])]
        and set(tables) == {*TABLES, "crash_audit"}
        and all(
            (root / "processed" / f"{name}.parquet").is_file()
            and file_digest(root / "processed" / f"{name}.parquet") == digest
            for name, digest in tables.items()
        )
    )


def prepare(cfg, root, out, data_dir):
    """Acquire what is missing, load the study speeds once, build the frozen road
    graph over the roads they observe, join the contract tables and record
    provenance last; a complete preparation touches neither the network nor the
    raw data again. Then the eligibility audit."""
    processed = root / "processed"
    if not prepared(root, cfg):
        speeds_dir, crashes_dir = ensure_datasets(
            cfg["speed_window"], cfg["crash_window"], data_dir
        )
        speeds = load_speed_dataset(speeds_dir, cfg["speed_window"])
        observed = np.unique(speeds.loc[speeds["speed"].notna(), "segment_id"])
        crashes = load_crash_dataset(crashes_dir, cfg["crash_window"])
        segments, edges, audit = build_road_graph(data_dir, observed, crashes)
        tables = processed_tables(speeds, audit, segments, edges, cfg["speed_window"])
        write_tables(tables | {"crash_audit": audit}, processed)
        provenance = {
            "window": [list(cfg["speed_window"]), list(cfg["crash_window"])],
            "speeds": json.loads((speeds_dir / "_conversion.json").read_text()),
            "crashes": json.loads((crashes_dir / "_conversion.json").read_text()),
            "street_graph": file_digest(data_dir / "chicago_road_network.graphml"),
            "tables": {
                n: file_digest(processed / f"{n}.parquet") for n in (*tables, "crash_audit")
            },
        }
        (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    tables = load_tables(processed)
    sets, edge_index = build_windows(tables, cfg)
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    events, controls, _, _ = event_datasets(
        train, tables["crashes"], segment_ids, cfg["controls"], cfg["seed"]
    )
    audit = pd.read_parquet(processed / "crash_audit.parquet")
    funnel = results.coverage_funnel(audit, train, segment_ids, edge_index, events)
    funnel.to_csv(out / "coverage_funnel.csv", index=False)
    monthly = results.monthly_coverage(train, tables["crashes"], events, controls)
    monthly.to_csv(out / "monthly_coverage.csv", index=False)
    events.to_csv(out / "events.csv", index=False)
    controls.to_csv(out / "controls.csv", index=False)
    print(funnel.to_string(index=False))
    write_summary(
        root,
        out,
        cfg,
        {
            "roads": train.num_roads,
            "arcs": int(edge_index.size(1)),
            "grid_coverage": round(float(np.isfinite(train.values.numpy()).mean()), 4),
            "windows": {name: len(data) for name, data in sets.items()},
            "events": len(events),
            "control_pairs": len(controls),
        },
    )


def forecast(cfg, root, out, device):
    """Train the required forecasters on identical splits; with an `effect_model`,
    its paired crash-minus-matched-control residual estimate on real crashes."""
    tables = load_tables(root / "processed")
    sets, edge_index = build_windows(tables, cfg)
    train = sets["train"]
    edges = ablate_edges(edge_index, train.num_roads, cfg["graph_ablation"], cfg["graph_seed"])
    metrics, fitted = {}, {}
    for name in cfg["models"]:
        set_seed(cfg["seed"])  # per model, so a subset reproduces the full list
        print(f"training {name}", flush=True)
        fitted[name] = fit(
            build_model(name, train), sets, edges, cfg["epochs"], cfg["patience"], device
        )
        metrics[name] = evaluate(fitted[name], sets["test"], edges, device)
        print(f"  {name:16s} test MAE {metrics[name]['mae']:6.3f}")
    results.forecast_table(metrics).to_csv(out / "results.csv", index=False)

    estimate = None
    if cfg["effect_model"]:
        segment_ids = np.sort(tables["segments"]["segment_id"].unique())
        events, controls, event_set, control_set = event_datasets(
            train, tables["crashes"], segment_ids, cfg["controls"], cfg["seed"]
        )
        keys = ["origin", "road", "crash_record_id", "segment_id"]
        arms = [
            effects(fitted[cfg["effect_model"]], data_set, edges, device).merge(
                frame[keys].drop_duplicates(subset=["origin", "road"]),
                on=["origin", "road"],
                validate="m:1",
            )
            for data_set, frame in ((event_set, events), (control_set, controls))
        ]
        estimate = causal.placebo_corrected(*arms)
        estimate.to_csv(out / "effect_estimate.csv", index=False)
        print(estimate.to_string(index=False))
    write_summary(
        root,
        out,
        cfg,
        {
            "windows": {name: len(data) for name, data in sets.items()},
            "metrics": metrics,
            "effect_mph": None
            if estimate is None
            else estimate.set_index("minutes").effect.to_dict(),
        },
    )


def event(cfg, root, out):
    """The matched event study and its diagnostics; no forecaster, so `held_out=False`."""
    tables = load_tables(root / "processed")
    sets, edge_index = build_windows(tables, cfg)
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    table, pairs, _, _ = event_datasets(
        train,
        tables["crashes"],
        segment_ids,
        cfg["controls"],
        cfg["seed"],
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
        train, events, controls, edge_index, cfg["hops"], reported, cfg["match_target"]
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
            train, events, controls, tables["segments"], segment_ids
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
    write_summary(
        root,
        out,
        cfg,
        {
            "events": int(did.event_id.nunique()),
            "cells": int(len(did)),
            "controls_per_event": round(len(controls) / len(events), 2),
            "share_with_second_crash": round(float(did["other_crash"].mean()), 4),
            "dropped_for_no_control_by_hop": {str(k): int(v) for k, v in dropped.items()},
            "fixed_cohort_events": int(cohort.event_id.nunique()) if len(cohort) else 0,
        },
    )


def benchmark(cfg, root, out, device):
    """Known-effect recovery. `corrected` subtracts the forecaster's bias on
    matched untreated controls -- the estimator available for a real crash; `raw`
    is the bare residual, whose error is the forecast error algebraically. Both
    are scored on the same cells. Injection stays on the real graph."""
    tables = load_tables(root / "processed")
    conditioned = [name for name in cfg["models"] if name in TREATMENT]
    sets, edge_index = build_windows(tables, cfg, label_exposure=bool(conditioned))
    train, test = sets["train"], sets["test"]
    edges = ablate_edges(edge_index, train.num_roads, cfg["graph_ablation"], cfg["graph_seed"])

    values, events, truth, injected = inject(
        test,
        edge_index,
        cfg["events"],
        cfg["magnitude"],
        cfg["hops"],
        cfg["hop_decay"],
        cfg["shape"],
        cfg["duration"],
        cfg["placement"],
        cfg["seed"],
    )
    pairs, control_windows = matched_controls(
        test, events, truth, fitted_cells(train), cfg["controls"], cfg["seed"]
    )
    treated = treated_windows(test, values, events, truth)
    identity = events[["event_id", "origin"]]
    if conditioned:
        treated.exposure = torch.from_numpy(exposure_labels(truth, values.shape)).long()
        factual = {name: data.factual() for name, data in sets.items()}
    print(
        f"injected {injected['events']} of {cfg['events']}; "
        f"{len(truth):,} labelled cells, {len(pairs):,} control pairs"
    )

    recovery, forecast_metrics = [], {}
    for name in cfg["models"]:
        set_seed(cfg["seed"])
        supervision = factual if name in TREATMENT else sets
        model = fit(
            build_model(name, supervision["train"]),
            supervision,
            edges,
            cfg["epochs"],
            cfg["patience"],
            device,
        )
        forecast_metrics[name] = evaluate(model, test, edges, device)
        if name in TREATMENT:
            contrast = exposure_effects(model, treated, edges, device).merge(identity, on="origin")
            scored = {"exposure-head": contrast.rename(columns={"effect": "estimated"})}
        else:
            event_arm = effects(model, treated, edges, device).merge(identity, on="origin")
            corrected = causal.control_corrected(
                event_arm, effects(model, control_windows, edges, device), pairs
            )
            scored = {"corrected": corrected, "raw": corrected.assign(estimated=corrected.effect)}
        for estimator, frame in scored.items():
            recovery.append(
                causal.effect_recovery(frame, truth).assign(model=name, estimator=estimator)
            )
        pooled = recovery[-1].iloc[0]
        print(
            f"{name:16s} forecast MAE {forecast_metrics[name]['mae']:6.3f}  "
            f"effect MAE {pooled.effect_mae:6.3f}  bias {pooled.bias_mph:+.3f}"
        )

    table = pd.concat(recovery, ignore_index=True)
    order = ["model", "estimator", "group", "value"]
    table[order + [c for c in table.columns if c not in order]].to_csv(
        out / "effect_recovery.csv", index=False
    )
    pd.DataFrame(
        [
            {"model": n, **{k: v for k, v in m.items() if k != "mae_by_minutes"}}
            for n, m in forecast_metrics.items()
        ]
    ).to_csv(out / "forecast.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    events.to_csv(out / "events.csv", index=False)
    pairs.to_csv(out / "controls.csv", index=False)
    write_summary(
        root,
        out,
        cfg,
        {
            "benchmark": injected,
            "labelled_cells": int(len(truth)),
            "control_windows": int(len(control_windows)),
            "forecast": forecast_metrics,
        },
    )


def run(stage, task, root, data_dir, device, **override):
    """One arm, then its `.done` marker. A failed arm never reaches the marker."""
    action, cfg = settings(stage, task, **override)
    set_seed(cfg["seed"])
    out = root / "run" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    if action == "prepare":
        prepare(cfg, root, out, data_dir)
    elif action == "forecast":
        forecast(cfg, root, out, device)
    elif action == "event":
        event(cfg, root, out)
    elif action == "benchmark":
        benchmark(cfg, root, out, device)
    else:
        print(results.collect(root / "run", out, STAGES).to_string(index=False))
    (root / "run" / ".done").mkdir(exist_ok=True)
    (root / "run" / ".done" / f"{stage}-{task}").touch()
    (root / "run" / ".failed" / f"{stage}-{task}").unlink(missing_ok=True)
    print(f"wrote {out}")


def smoke(root, device):
    """Every stage's first arm on mock tables at one epoch, then the report, which
    then shows each multi-arm stage as partial. Rehearses the matrix itself."""
    if device == "cuda":
        assert torch.cuda.is_available(), "CUDA unavailable; refusing a CPU fallback"
    write_tables(mock_tables(rows=3, cols=3, days=90, crashes=60, seed=42), root / "processed")
    for stage in STAGES:
        if stage != "prepare":
            print(f"\n=== smoke {stage} ===", flush=True)
            run(stage, 0, root, None, device, epochs=1, patience=1, events=8)
