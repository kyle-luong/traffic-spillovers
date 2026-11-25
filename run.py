"""The single entry point. `FROZEN` and `STAGES` are the paper's experiments.

    python run.py prepare  --out outputs/runA
    python run.py event    --out outputs/runA
    python run.py main     --out outputs/runA --device cuda
    python run.py graph-ablation --task 3 --out outputs/runA
    python run.py report   --out outputs/runA
    python run.py smoke    --out outputs/smoke

Every setting a reported run uses is in `FROZEN`; a stage's arm records only
what it changes. Nothing is read from an argparse default, so no result depends
on a forgotten flag, and `summary.json` beside every output records the
effective settings. The operational flags select a stage, a dataset, an output
location and an array variant -- nothing scientific.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import causal
import results
from data import (
    dataset_manifest,
    ensure_datasets,
    load_crash_dataset,
    load_tables,
    mock_tables,
    write_tables,
)
from events import build_windows, event_datasets, fitted_cells, processed_tables
from graph import GRAPH_FEATURES, ablate_edges, build_road_graph
from models import MODELS, TREATMENT, build_model, effects, evaluate, exposure_effects, fit
from synthetic import exposure_labels as synthetic_exposure_labels
from synthetic import inject, matched_controls, treated_windows

#: Run A. No scientific setting may change silently; see README.
FROZEN = {
    "speed_window": ("2024-07-01", "2026-04-01"),
    # One day earlier, so a boundary crash can still contaminate the history.
    "crash_window": ("2024-06-30", "2026-04-01"),
    "history": 12,
    "horizon": 6,
    "stride": 1,
    "exposure_hops": 2,
    "static_features": ("length_m", "degree", "betweenness"),
    "neighbour_hops": 0,
    "drop_zero_speed": False,
    "graph_ablation": "real",
    "graph_seed": None,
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
    "hidden": 64,
    "layers": 2,
    "dropout": 0.1,
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "loss": "mae",
    "events": 200,
    "magnitude": (4.0, 12.0),
    "hop_decay": 0.45,
    "shape": "decay",
    "duration": 2.0,
    "placement": "uniform",
}

_SEEDS = (42, 43, 44)
#: stage -> (action, Slurm shape, arms). An arm names its output directory and
#: lists only what it changes from FROZEN.
STAGES = {
    "prepare": ("prepare", "cpu", [{"name": "audit"}]),
    "main": ("forecast", "gpu", [{"name": "main"}]),
    "main-nozero": ("forecast", "gpu", [{"name": "main-nozero", "drop_zero_speed": True}]),
    "event": ("event", "cpu", [{"name": "event"}]),
    "event-nozero": ("event", "cpu", [{"name": "event-nozero", "drop_zero_speed": True}]),
    "benchmark": ("benchmark", "gpu", [{"name": "benchmark"}]),
    "benchmark-nozero": (
        "benchmark",
        "gpu",
        [{"name": "benchmark-nozero", "drop_zero_speed": True}],
    ),
    "forecast-seeds": (
        "forecast",
        "gpu",
        [
            {
                "name": f"forecast-seeds/{model}-seed{seed}",
                "models": (model,),
                "effect_model": None,
                "seed": seed,
            }
            for seed in (43, 44)
            for model in ("mlp", "gcn", "tgru", "stgcn")
        ],
    ),
    # Three topologies on one architecture at three seeds is the principal
    # comparison; stgcn repeats it once for the spatiotemporal pair. Both error
    # kinds must come from the same arm on the same interventions, so this runs
    # the benchmark rather than a bare forecast. Graph-derived static features
    # stay off: they are not permuted, so they would describe a graph the model
    # no longer has. `graph_seed` is fixed, so the arms differ only in topology.
    "graph-ablation": (
        "benchmark",
        "gpu",
        [
            {
                "name": f"graph-ablation/{model}-{topology}-seed{seed}",
                "models": (model,),
                "static_features": ("length_m",),
                "graph_ablation": topology,
                "graph_seed": 42,
                "seed": seed,
            }
            for model, seeds in (("gcn", _SEEDS), ("stgcn", (42,)))
            for seed in seeds
            for topology in ("real", "none", "permuted")
        ],
    ),
    # Both arms in one job per seed, so they share an injection: that is what
    # makes it paired. Both get the same neighbourhood summary, so the only
    # difference is message passing.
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
            for seed in _SEEDS
        ],
    ),
    # The matching-rule sensitivity. Reported beside the default, never instead
    # of it, and never chosen because it makes an effect larger.
    "matching": (
        "event",
        "cpu",
        [
            *[
                {"name": f"matching/random-seed{seed}", "random_controls": True, "seed": seed}
                for seed in _SEEDS
            ],
            *[{"name": f"matching/matched-hop{hops}", "match_hops": hops} for hops in (1, 2)],
            {"name": "matching/matched-target", "match_target": True},
        ],
    ),
    # Benchmark 1 is `hop_decay 0`: a real crash-road effect and a true zero on
    # both outer rings, so any neighbour estimate there is spurious.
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
            for seed in _SEEDS
        ],
    ),
    "report": ("report", "small", [{"name": "paper"}]),
    "smoke": ("smoke", "gpu", [{"name": "smoke"}]),
}


def settings(stage: str, task: int) -> dict:
    action, _, arms = STAGES[stage]
    if not 0 <= task < len(arms):
        raise SystemExit(f"{stage} has {len(arms)} arms; task {task} is out of range")
    return {"stage": stage, "action": action, **FROZEN, **arms[task]}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- legacy global seed, on purpose
    torch.manual_seed(seed)


def code_version() -> str:
    """Git description of the code behind a run; `-dirty` if uncommitted."""
    try:
        done = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip()


def write_summary(out: Path, config: dict, extra: dict) -> None:
    """The effective settings, the code, and the data this output rests on."""
    provenance = out.parent.parent / "provenance.json"
    (out / "summary.json").write_text(
        json.dumps(
            {
                "settings": config,
                "code": code_version(),
                "data": json.loads(provenance.read_text()) if provenance.is_file() else None,
                **extra,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )


def windows(tables: dict, config: dict, label_exposure: bool = False):
    return build_windows(
        tables,
        history=config["history"],
        horizon=config["horizon"],
        exposure_hops=config["exposure_hops"],
        stride=config["stride"],
        static_features=config["static_features"],
        drop_zero_speed=config["drop_zero_speed"],
        neighbour_hops=config["neighbour_hops"],
        label_exposure=label_exposure,
    )


def model_edges(edge_index, num_roads: int, config: dict):
    """The topology the model sees. Contamination masking, the window sample and
    the coverage tables stay on the real graph, so the arms share their samples."""
    seed = config["seed"] if config["graph_seed"] is None else config["graph_seed"]
    if config["graph_ablation"] != "real":
        leaked = [c for c in config["static_features"] if c in GRAPH_FEATURES]
        if config["neighbour_hops"]:
            leaked.append("the neighbour-mean channel")
        if leaked:
            print(
                f"WARNING: {leaked} are graph-derived and are NOT permuted, so they describe "
                "a graph this run does not have. Part of any gap against the real arm is that "
                "inconsistency. Use static_features ('length_m',) and neighbour_hops 0."
            )
    return ablate_edges(edge_index, num_roads, config["graph_ablation"], seed)


# --- stages --------------------------------------------------------------


def prepare(config: dict, root: Path, data_dir: Path) -> None:
    """Acquire what is missing, build the frozen road graph, join the contract
    tables, and write the eligibility audit. Reruns reuse completed inputs."""
    speeds_dir, crashes_dir = ensure_datasets(
        config["speed_window"], config["crash_window"], data_dir
    )
    processed = root / "processed"
    if not (processed / "speeds.parquet").is_file():
        segments, edges, audit = build_road_graph(
            data_dir, speeds_dir, load_crash_dataset(crashes_dir, config["crash_window"])
        )
        tables = processed_tables(speeds_dir, audit, segments, edges, config["speed_window"])
        write_tables(tables, processed)
        audit.to_parquet(processed / "crash_audit.parquet", index=False)
        digest = {
            name: hashlib.sha256((processed / f"{name}.parquet").read_bytes()).hexdigest()[:16]
            for name in tables
        }
        (root / "provenance.json").write_text(
            json.dumps(
                {
                    "speeds": dataset_manifest(speeds_dir, "speeds"),
                    "crashes": dataset_manifest(crashes_dir, "crashes"),
                    "tables": digest,
                },
                indent=2,
            )
            + "\n"
        )
    audit_tables(config, root)


def audit_tables(config: dict, root: Path) -> None:
    """Coverage, the selection funnel and neighbour observability."""
    out = root / "run" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    tables = load_tables(root / "processed")
    sets, edge_index = windows(tables, config)
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    events, controls, _, _ = event_datasets(
        train, tables["crashes"], segment_ids, config["controls"], config["seed"]
    )
    audit = pd.read_parquet(root / "processed" / "crash_audit.parquet")
    written = {
        "coverage_funnel": results.coverage_funnel(audit, train, segment_ids, edge_index, events),
        "monthly_coverage": results.monthly_coverage(train, tables["crashes"], events, controls),
        "neighbour_coverage": results.neighbour_coverage(
            train, edge_index, events, config["exposure_hops"]
        ),
        "events": events,
        "controls": controls,
    }
    for name, frame in written.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    print(written["coverage_funnel"].to_string(index=False))
    write_summary(
        out,
        config,
        {
            "roads": train.num_roads,
            "arcs": int(edge_index.size(1)),
            "grid_coverage": round(float(np.isfinite(train.values.numpy()).mean()), 4),
            "windows": {name: len(data) for name, data in sets.items()},
            "events": len(events),
            "control_pairs": len(controls),
        },
    )


def forecast(config: dict, data: Path, out: Path, device: str) -> None:
    """Train the required forecasters on identical splits, and -- when an
    `effect_model` is named -- its crash-minus-matched-control estimate."""
    tables = load_tables(data)
    sets, edge_index = windows(tables, config)
    train = sets["train"]
    edges = model_edges(edge_index, train.num_roads, config)
    metrics, fitted = {}, {}
    for name in config["models"]:
        # Re-seed per model, or each model's initialisation would depend on what
        # ran before it and `--models gcn` would disagree with the full list.
        set_seed(config["seed"])
        model = build_model(name, train, config["hidden"], config["layers"], config["dropout"])
        print(f"training {name}", flush=True)
        fit(
            model, sets, edges,
            loss_name=config["loss"], epochs=config["epochs"], lr=config["lr"],
            weight_decay=config["weight_decay"], batch_size=config["batch_size"],
            patience=config["patience"], device=device,
        )  # fmt: skip
        metrics[name] = evaluate(model, sets["test"], edges, config["batch_size"], device)
        fitted[name] = model
        print(f"  {name:16s} test MAE {metrics[name]['mae']:6.3f}")
    results.forecast_table(metrics).to_csv(out / "results.csv", index=False)

    estimate = None
    if config["effect_model"]:
        segment_ids = np.sort(tables["segments"]["segment_id"].unique())
        events, controls, event_set, control_set = event_datasets(
            train, tables["crashes"], segment_ids, config["controls"], config["seed"]
        )
        keys = ["origin", "road", "crash_record_id", "segment_id"]
        model = fitted[config["effect_model"]]
        arms = [
            effects(model, data_set, edges, config["batch_size"], device).merge(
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
        out,
        config,
        {
            "windows": {name: len(data) for name, data in sets.items()},
            "metrics": metrics,
            "effect_mph": (
                estimate.set_index("minutes").effect.to_dict() if estimate is not None else None
            ),
        },
    )


def event(config: dict, data: Path, out: Path) -> None:
    """The matched event study and its diagnostics. No forecaster is involved,
    so `held_out=False`: that rule keeps controls out of cells a forecaster was
    fitted on, and leaving it on here pushed every control into the weeks after
    its event and cut supply to 1.9 per crash."""
    if config["hops"] > config["exposure_hops"]:
        raise SystemExit("hops beyond the masking radius are filtered differently")
    tables = load_tables(data)
    sets, edge_index = windows(tables, config)
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    table, controls, _, _ = event_datasets(
        train,
        tables["crashes"],
        segment_ids,
        config["controls"],
        config["seed"],
        held_out=False,
        match_pre_event=not config["random_controls"],
        match_hops=config["match_hops"],
        edge_index=edge_index if config["match_hops"] else None,
    )
    events = table.rename(columns={"crash_record_id": "event_id"})
    control = controls.rename(columns={"crash_record_id": "event_id"})
    print(f"{len(events):,} events, {len(control):,} control pairs, {train.num_roads} roads")

    did = causal.event_study(
        train,
        events,
        control,
        edge_index,
        config["hops"],
        reported=causal.reported_cells(tables["crashes"], train.times, segment_ids),
        match_target=config["match_target"],
    )
    available = causal.summarise(did)
    cohort = causal.fixed_cohort(did)
    placebo = causal.pre_trends(train, events, control, edge_index, config["hops"], config["leads"])
    checked = causal.against_placebo(available, placebo)
    dropped = did.attrs.get("dropped_by_hop", {})
    written = {
        "effect_by_hop": available,
        "effect_excluding_overlaps": causal.summarise(did[~did["other_crash"]]),
        "effect_fixed_cohort": causal.summarise(cohort) if len(cohort) else pd.DataFrame(),
        "effect_duration": causal.effect_duration(available),
        "effect_against_placebo": checked,
        "pre_trends": placebo,
        "covariate_balance": causal.covariate_balance(
            train, events, control, tables["segments"], segment_ids
        ),
        "availability": pd.DataFrame(did.attrs["availability"]),
        "attrition": pd.DataFrame(
            sorted(dropped.items()), columns=["hop", "cells_without_a_control"]
        ),
    }
    results.write_event_tables(out, written)

    print(available.to_string(index=False))
    print(
        "\nAGAINST THE PLACEBO -- read this before quoting any row above. The placebo "
        "estimates\nsomething the crash cannot have caused, so a share near 1 means the arms "
        "were\nalready diverging and the row is not a crash effect:"
    )
    print(checked.to_string(index=False))
    worst = checked.loc[checked["placebo_share"].idxmax()] if len(checked) else None
    if worst is not None and worst["placebo_share"] >= 0.33:
        print(
            f"  -> hop {int(worst['hop'])} at {int(worst['minutes'])} min has a placebo "
            f"{worst['placebo_share']:.0%} of its effect. Do not report it as spillover."
        )
    write_summary(
        out,
        config,
        {
            "events": int(did.event_id.nunique()),
            "cells": int(len(did)),
            "controls_per_event": round(len(control) / max(len(events), 1), 2),
            "share_with_second_crash": round(float(did["other_crash"].mean()), 4),
            "dropped_for_no_control_by_hop": {str(k): int(v) for k, v in dropped.items()},
            "fixed_cohort_events": int(cohort.event_id.nunique()) if len(cohort) else 0,
            "effect_against_placebo": checked.to_dict("records"),
        },
    )


def benchmark(config: dict, data: Path, out: Path, device: str) -> None:
    """Known-effect recovery on injected disruptions.

    Two estimators are scored on the same cells: `corrected` subtracts the
    forecaster's bias measured on matched untreated controls, which is the
    estimator available for a real crash, and `raw` is the bare residual, whose
    error is the untreated forecast error algebraically -- a diagnostic, not
    independent causal validation. Injection stays on the real graph, so every
    arm scores the same interventions.
    """
    tables = load_tables(data)
    conditioned = [name for name in config["models"] if name in TREATMENT]
    sets, edge_index = windows(tables, config, label_exposure=bool(conditioned))
    train, test = sets["train"], sets["test"]
    edges = model_edges(edge_index, train.num_roads, config)

    disruptions = inject(
        test,
        edge_index,
        events=config["events"],
        magnitude=tuple(config["magnitude"]),
        hops=config["hops"],
        hop_decay=config["hop_decay"],
        shape=config["shape"],
        duration=config["duration"],
        placement=config["placement"],
        seed=config["seed"],
    )
    pairs, control_windows = matched_controls(
        test, disruptions, fitted_cells(train), config["controls"], config["seed"]
    )
    treated = treated_windows(test, disruptions)
    identity = disruptions.events[["event_id", "origin"]]
    if conditioned:
        exposed = treated_windows(test, disruptions)
        exposed.exposure = torch.from_numpy(synthetic_exposure_labels(disruptions)).long()
        factual = {name: data_set.factual() for name, data_set in sets.items()}
    print(
        f"injected {disruptions.settings['events']} of {config['events']} requested; "
        f"{len(disruptions.truth):,} labelled cells, {len(pairs):,} control pairs"
    )

    recovery, forecast_metrics = [], {}
    for name in config["models"]:
        set_seed(config["seed"])
        supervision = factual if name in TREATMENT else sets
        model = build_model(
            name, supervision["train"], config["hidden"], config["layers"], config["dropout"]
        )
        fit(
            model, supervision, edges,
            loss_name=config["loss"], epochs=config["epochs"], lr=config["lr"],
            weight_decay=config["weight_decay"], batch_size=config["batch_size"],
            patience=config["patience"], device=device, verbose=False,
        )  # fmt: skip
        forecast_metrics[name] = evaluate(model, test, edges, config["batch_size"], device)

        if name in TREATMENT:
            # The model's own two heads, asked for the injected exposure and for
            # none. Nothing taught it the counterfactual, so this is a model
            # contrast scored against a known answer, not an identified effect.
            contrast = exposure_effects(model, exposed, edges, config["batch_size"], device)
            estimate = contrast.merge(identity, on="origin").rename(columns={"effect": "estimated"})
            scored = {"exposure-head": estimate}
        else:
            event_arm = effects(model, treated, edges, config["batch_size"], device).merge(
                identity, on="origin"
            )
            control_arm = effects(model, control_windows, edges, config["batch_size"], device)
            corrected = causal.control_corrected(event_arm, control_arm, pairs)
            # Both estimators on the *same* cells: `control_corrected` drops a
            # cell whose matched control is missing, and that loss is
            # hop-dependent, so deriving `raw` from the full event frame would
            # compare the correction against a differently populated sample.
            scored = {"corrected": corrected, "raw": corrected.assign(estimated=corrected.effect)}
        for estimator, frame in scored.items():
            recovery.append(
                causal.effect_recovery(frame, disruptions.truth).assign(
                    model=name, estimator=estimator
                )
            )
        pooled = recovery[-1].query("group == 'pooled'").iloc[0]
        print(
            f"{name:16s} forecast MAE {forecast_metrics[name]['mae']:6.3f} mph   "
            f"effect MAE {pooled.effect_mae:6.3f}  bias {pooled.bias_mph:+.3f}"
        )

    results.write_benchmark_tables(
        out, recovery, forecast_metrics, disruptions.truth, disruptions.events, pairs
    )
    write_summary(
        out,
        config,
        {
            "benchmark": disruptions.settings,
            "labelled_cells": int(len(disruptions.truth)),
            "control_windows": int(len(control_windows)),
            "forecast": forecast_metrics,
        },
    )


def smoke(config: dict, root: Path, device: str) -> None:
    """Every stage once, on mock tables, at one epoch. Rehearses the matrix."""
    if device == "cuda":
        assert torch.cuda.is_available(), "CUDA unavailable; refusing a CPU fallback"
        x = torch.ones((64, 64), device="cuda", requires_grad=True)
        (x @ x).sum().backward()
        print("CUDA verified:", torch.__version__, torch.cuda.get_device_name(0))
    data = write_tables(mock_tables(rows=3, cols=3, days=90, crashes=60, seed=42), root / "data")
    quick = {
        **config,
        "static_features": ("length_m", "degree"),
        "epochs": 1,
        "patience": 1,
        "events": 8,
    }
    run = root / "run"
    rehearsal = (
        ("forecast", "main", {}),
        ("event", "event", {}),
        ("benchmark", "benchmark", {}),
        (
            "benchmark",
            "graph-ablation/gcn-permuted-seed42",
            {"models": ("gcn",), "graph_ablation": "permuted", "static_features": ("length_m",)},
        ),
        (
            "benchmark",
            "treatment/seed42",
            {"models": ("treatment_mlp", "treatment_gcn", "gcn"), "neighbour_hops": 1},
        ),
        ("event", "matching/matched-target", {"match_target": True}),
    )
    for action, stage, override in rehearsal:
        out = run / stage
        out.mkdir(parents=True, exist_ok=True)
        arm = {**quick, **override, "name": stage}
        print(f"\n=== smoke {stage} ({action}) ===", flush=True)
        if action == "forecast":
            forecast(arm, data, out, device)
        elif action == "event":
            event(arm, data, out)
        else:
            benchmark(arm, data, out, device)
    print(results.collect(run, run / "paper").to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "stages"])
    parser.add_argument("--out", type=Path, default=Path("outputs/run"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--task", type=int, default=0, help="array index into the stage's arms")
    parser.add_argument("--device", default="cpu", choices=["cpu", "auto", "cuda", "mps"])
    args = parser.parse_args(argv)

    if args.stage == "stages":
        # `stage<TAB>shape<TAB>arms`, so hpc/submit.sh reads the matrix from here
        # rather than defining a second copy of it in Bash.
        for stage, (_, shape, arms) in STAGES.items():
            print(f"{stage}\t{shape}\t{len(arms)}")
        return

    config = settings(args.stage, args.task)
    set_seed(config["seed"])
    data = args.out / "processed"
    action = config.pop("action")
    out = args.out / "run" / config["name"]
    if action not in {"prepare", "smoke"}:
        out.mkdir(parents=True, exist_ok=True)
    if action == "prepare":
        prepare(config, args.out, args.data_dir)
    elif action == "forecast":
        forecast(config, data, out, args.device)
    elif action == "event":
        event(config, data, out)
    elif action == "benchmark":
        benchmark(config, data, out, args.device)
    elif action == "report":
        print(results.collect(args.out / "run", out).to_string(index=False))
    else:
        smoke(config, args.out, args.device)
    print(f"wrote {args.out if action in {'prepare', 'smoke'} else out}")


if __name__ == "__main__":
    main()
