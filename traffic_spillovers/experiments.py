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
from traffic_spillovers.graph import (
    GRAPH_FEATURES,
    MATCH_LIMIT_M,
    build_edge_index,
    build_road_graph,
    message_edges,
)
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
from traffic_spillovers.synthetic import (
    control_windows,
    exposure_labels,
    inject,
    matched_controls,
    treated_windows,
)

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
    # Chosen before any training: on the frozen inputs k=5 gives the symmetrised arc
    # count nearest the road graph's (5,896 against 5,428).
    "proximity_k": 5,
    "seed": 42,
    "controls": 5,
    "hops": 2,
    "leads": 3,
    "random_controls": False,
    "match_hops": 0,
    "match_target": False,
    "holdout_pretrend": False,
    "crash_distance_m": MATCH_LIMIT_M,
    "bootstrap_draws": 1000,
    "models": MODELS,
    "effect_model": "gcn",
    "epochs": 20,
    "patience": 4,
    "balance_exposure": False,
    "events": 200,
    "magnitude": (4.0, 12.0),
    "hop_decay": 0.45,
    "shape": "decay",
    "duration": 2.0,
    "placement": "uniform",
}
SEEDS = (42, 43, 44)
GRAPH_SEEDS = tuple(range(42, 52))  # ten relabellings; 42 is the original draw
#: Benchmark 0 is the frozen injection; 1 a true zero on the outer rings; 2 the
#: plateau shape; 3 confounded placement. (Not "null": pandas reads it back as NaN.)
SCENARIOS = {
    "B0": {},
    "B1-null": {"hop_decay": 0.0},
    "B2-plateau": {"shape": "plateau", "duration": 3.0},
    "B3-congested": {"placement": "congested"},
}


def graph_arm(name, topology, seed, model="gcn", graph_seed=FROZEN["graph_seed"]):
    """One model on one message-passing graph at matched capacity, graph-derived inputs off."""
    return {
        "name": name,
        "models": (model,),
        "static_features": ("length_m",),
        "graph_ablation": topology,
        "graph_seed": graph_seed,
        "seed": seed,
        "effect_model": None,
    }


#: stage -> (action, Slurm shape, arms); an arm lists only what it changes. An arm fits
#: each model once and scores it on every scenario with every estimator and control rule.
STAGES = {
    "prepare": ("prepare", "cpu", [{"name": "audit"}]),
    "forecast": (
        "forecast",
        "gpu",
        [
            {"name": "forecast/seed42"},
            *[{"name": f"forecast/seed{s}", "seed": s, "effect_model": None} for s in SEEDS[1:]],
        ],
    ),
    "event": ("event", "cpu", [{"name": "event"}]),
    "event-nozero": ("event", "cpu", [{"name": "event-nozero", "drop_zero_speed": True}]),
    # The original ablation: real / none / one relabelling; gcn at three seeds, stgcn at one.
    "graph-ablation": (
        "forecast",
        "gpu",
        [
            graph_arm(f"graph-ablation/{model}-{topology}-seed{seed}", topology, seed, model)
            for model, seeds in (("gcn", SEEDS), ("stgcn", (42,)))
            for seed in seeds
            for topology in ("real", "none", "permuted")
        ],
    ),
    # Nine more relabellings crossed with the three seeds, so graph-draw and training
    # variability separate; real and self-only at two more seeds for five paired ones.
    "relabelling": (
        "forecast",
        "gpu",
        [
            *[
                graph_arm(f"relabelling/gcn-permuted{g}-seed{seed}", "permuted", seed, graph_seed=g)
                for g in GRAPH_SEEDS[1:]
                for seed in SEEDS
            ],
            *[
                graph_arm(f"relabelling/gcn-{topology}-seed{seed}", topology, seed)
                for seed in (45, 46)
                for topology in ("real", "none")
            ],
        ],
    ),
    # Message passing along travel, against it, and over geographic neighbours. Exposure
    # rings, injection and targets stay on the undirected road graph in every arm.
    "topology": (
        "forecast",
        "gpu",
        [
            graph_arm(f"topology/gcn-{topology}-seed{seed}", topology, seed)
            for topology in ("downstream", "upstream", "proximity")
            for seed in SEEDS
        ],
    ),
    # The exposure-conditioned pair beside the residual method.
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
    # Exploratory: the same pair with every exposure state weighted equally in the loss,
    # to test whether rare exposed cells explain attenuated head contrasts.
    "treatment-balanced": (
        "forecast",
        "gpu",
        [
            {
                "name": f"treatment-balanced/seed{seed}",
                "models": ("treatment_mlp", "treatment_gcn"),
                "neighbour_hops": 1,
                "balance_exposure": True,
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
    "sensitivity": (
        "event",
        "cpu",
        [
            {"name": "sensitivity/holdout-pretrend", "holdout_pretrend": True},
            {"name": "sensitivity/within-25m", "crash_distance_m": 25},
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
        raise ValueError(f"{root} lists {sorted(provenance['rows'])}, not the six tables")
    for name, rows in provenance["rows"].items():
        found = pq.read_metadata(root / "processed" / f"{name}.parquet").num_rows
        if found != rows:
            raise ValueError(f"{name}.parquet has {found} rows; provenance says {rows}")
    return {
        name: pd.read_parquet(root / "processed" / f"{name}.parquet") for name in provenance["rows"]
    }


def message_graph(tables, segment_ids, edge_index, topology, graph_seed, k):
    points = tables["segments"].set_index("segment_id").loc[segment_ids, ["x_m", "y_m"]].to_numpy()
    directed = build_edge_index(tables["directed_edges"], segment_ids)
    return message_edges(topology, graph_seed, edge_index, directed, points, k)


def prepare(cfg, root, out, data_dir):
    """Acquire, match the frozen graph to the observed roads, write the contract tables
    and their provenance unless already prepared; then the eligibility, graph and
    exposure-support audits."""
    window = [list(cfg["speed_window"]), list(cfg["crash_window"])]
    tables = existing_tables(root, window)
    if tables is None:
        speeds_dir, crashes_dir = ensure_datasets(
            cfg["speed_window"], cfg["crash_window"], data_dir
        )
        speeds = load_speed_dataset(speeds_dir, cfg["speed_window"])
        observed = np.unique(speeds.loc[speeds["speed"].notna(), "segment_id"])
        crashes = load_crash_dataset(crashes_dir, cfg["crash_window"])
        segments, edges, directed, audit, street_graph = build_road_graph(observed, crashes)
        tables = processed_tables(speeds, audit, segments, edges, directed, cfg["speed_window"])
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
    sets, edge_index = build_windows(tables, cfg, label_exposure=True)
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
    graphs = [(t, cfg["graph_seed"]) for t in ("real", "downstream", "upstream", "proximity")]
    graphs += [("permuted", graph_seed) for graph_seed in GRAPH_SEEDS]
    drawn = {
        f"{topology}-{graph_seed}" if topology == "permuted" else topology: message_graph(
            tables, segment_ids, edge_index, topology, graph_seed, cfg["proximity_k"]
        )
        for topology, graph_seed in graphs
    }
    graph_audit = results.graph_audit(drawn, train.num_roads)
    graph_audit.to_csv(out / "graph_audit.csv", index=False)
    results.exposure_support(train, stats[0]).to_csv(out / "exposure_support.csv", index=False)
    print(funnel.to_string(index=False))
    print(graph_audit.to_string(index=False))
    write_summary(root, out, cfg, {"windows": {name: len(data) for name, data in sets.items()}})


def forecast(cfg, root, out, device):
    """Fit the arm's models once, reusing this arm's checkpoint from an interrupted run;
    then the forecast table, with an `effect_model` the paired residual estimate on real
    crashes, and every scenario's per-cell estimates. `corrected` subtracts the residual
    on random eligible controls and `corrected-matched` on the controls nearest in
    pre-event level and trend; `raw` does not correct; `exposure-head` contrasts two heads."""
    tables = load_tables(root / "processed")
    conditioned = any(name in TREATMENT for name in cfg["models"])
    sets, edge_index = build_windows(tables, cfg, label_exposure=conditioned)
    train, test = sets["train"], sets["test"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    edges = message_graph(
        tables,
        segment_ids,
        edge_index,
        cfg["graph_ablation"],
        cfg["graph_seed"],
        cfg["proximity_k"],
    )
    factual = {name: data.factual() for name, data in sets.items()} if conditioned else None
    fitted, metrics = {}, {}
    for name in cfg["models"]:
        set_seed(cfg["seed"])  # per model, so a subset reproduces the full list
        supervision = factual if name in TREATMENT else sets
        model = build_model(name, supervision["train"])
        checkpoint = out / f"{name}.pt"
        if checkpoint.is_file():
            model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        else:
            print(f"training {name}", flush=True)
            model = fit(
                model,
                supervision,
                edges,
                cfg["epochs"],
                cfg["patience"],
                device,
                cfg["balance_exposure"],
            )
            if isinstance(model, torch.nn.Module):  # renamed whole, so a killed job leaves none
                torch.save(model.state_dict(), checkpoint.with_suffix(".part"))
                checkpoint.with_suffix(".part").replace(checkpoint)
        fitted[name] = model
        metrics[name] = evaluate(model, test, edges, device)
        print(f"  {name:16s} test MAE {metrics[name]['mae']:6.3f}")
    results.forecast_table(metrics).to_csv(out / "results.csv", index=False)

    stats = pre_event_stats(train.values.numpy(), train.history)  # one grid under every split
    if cfg["effect_model"]:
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

    cells, truths, balance = [], [], []
    trained_cells = fitted_cells(train)
    chosen, control_arm = None, {}
    for scenario, change in SCENARIOS.items():
        values, events, truth = inject(test, edge_index, {**cfg, **change})
        # One set of events, truth and eligible origins; the two rules differ only in
        # which eligible origins they keep, and one forward pass serves both.
        pairs = {
            estimator: matched_controls(
                test, events, truth, trained_cells, cfg["controls"], cfg["seed"], stats, nearest
            )
            for estimator, nearest in (("corrected", False), ("corrected-matched", True))
        }
        drawn = pd.concat(pairs.values())
        if not drawn.equals(chosen):  # B0 to B2 place the same events
            chosen, control_arm = drawn, {}
            untreated = control_windows(test, chosen)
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
                if name not in control_arm:  # untreated, so scored once per set of controls
                    control_arm[name] = effects(model, untreated, edges, device)
                scored = {
                    estimator: causal.control_corrected(event_arm, control_arm[name], rule)
                    for estimator, rule in pairs.items()
                }
                # On the corrected cells, where its error is the untreated forecast error.
                scored["raw"] = scored["corrected"].assign(estimated=scored["corrected"].effect)
            cells += [
                frame[["event_id", "road", "minutes", "estimated"]].assign(
                    scenario=scenario, model=name, estimator=estimator
                )
                for estimator, frame in scored.items()
            ]
        event_roads = truth[["event_id", "road"]].drop_duplicates()
        balance += [
            {
                "scenario": scenario,
                "seed": cfg["seed"],
                "estimator": estimator,
                "events": len(events),
                "events_with_controls": rule["event_id"].nunique(),
                "event_roads": len(event_roads),
                "event_roads_with_controls": len(rule.drop_duplicates(["event_id", "road"])),
                "controls": len(rule),
                "level_gap_mph": round(float(rule["level_gap"].abs().mean()), 3),
                "trend_gap_mph": round(float(rule["trend_gap"].abs().mean()), 3),
            }
            for estimator, rule in pairs.items()
        ]
        truths.append(truth.assign(scenario=scenario, seed=cfg["seed"]))
        truth.to_csv(out / f"truth_{scenario}.csv", index=False)
        print(f"{scenario}: {len(events)} of {cfg['events']} events, {len(truth):,} cells")
    cell = ["scenario", "seed", "event_id", "origin", "road", "hop", "minutes", "true_effect"]
    truth = pd.concat(truths, ignore_index=True)[cell]
    cells = pd.concat(cells, ignore_index=True).merge(
        truth, on=["scenario", "event_id", "road", "minutes"], validate="m:1"
    )
    cells = cells.rename(columns={"estimated": "estimated_effect"}).assign(
        graph=cfg["graph_ablation"], graph_seed=cfg["graph_seed"]
    )
    cells = cells[["model", "estimator", *cell, "estimated_effect", "graph", "graph_seed"]]
    cells.to_parquet(out / "cells.parquet", index=False)
    causal.recovery_table(cells, truth).to_csv(out / "effect_recovery.csv", index=False)
    pd.DataFrame(balance).to_csv(out / "control_balance.csv", index=False)
    write_summary(root, out, cfg, {"windows": {name: len(data) for name, data in sets.items()}})


def event(cfg, root, out):
    """The matched event study and its diagnostics; no forecaster, so no held-out rule."""
    tables = load_tables(root / "processed")
    sets, edge_index = build_windows(tables, cfg)
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    stats = pre_event_stats(train.values.numpy(), train.history)
    match_stats = stats
    if cfg["holdout_pretrend"]:
        # Controls are chosen on the history before the last `leads` bins, so the placebo
        # on those bins tests observations the matching never read.
        match_stats = pre_event_stats(
            train.values.numpy(), train.history - cfg["leads"], cfg["leads"]
        )
    table, pairs = event_datasets(
        train,
        tables["crashes"],
        segment_ids,
        cfg["controls"],
        cfg["seed"],
        match_stats,
        held_out=False,
        match_pre_event=not cfg["random_controls"],
        match_hops=cfg["match_hops"],
        edge_index=edge_index,
    )
    crashes = tables[
        "crashes"
    ]  # a stricter location match keeps the event, its segment and controls
    near = crashes.loc[crashes["distance_m"] <= cfg["crash_distance_m"], "crash_record_id"]
    events = table[table["crash_record_id"].isin(near)].rename(
        columns={"crash_record_id": "event_id"}
    )
    controls = pairs[pairs["crash_record_id"].isin(near)].rename(
        columns={"crash_record_id": "event_id"}
    )
    print(f"{len(events):,} events, {len(controls):,} control pairs, {train.num_roads} roads")

    reported = causal.reported_cells(crashes, train.times, segment_ids)
    did, availability, dropped = causal.event_study(
        train, events, controls, edge_index, cfg["hops"], stats, reported, cfg["match_target"]
    )
    before, _, _ = causal.event_study(
        train,
        events,
        controls,
        edge_index,
        cfg["hops"],
        stats,
        match_target=cfg["match_target"],
        steps=np.arange(1 - train.history, 1),
    )
    available = causal.summarise(did)
    cohort = causal.fixed_cohort(did)
    placebo = causal.pre_trends(train, events, controls, edge_index, cfg["hops"], cfg["leads"])
    checked = causal.against_placebo(available, placebo)
    third = did.groupby("hop")["baseline"].transform(
        lambda level: pd.qcut(level.rank(method="first"), 3, labels=["slow", "middle", "fast"])
    )
    written = {
        "effect_by_hop": available,
        "effect_excluding_overlaps": causal.summarise(did[~did["other_crash"]]),
        "effect_fixed_cohort": causal.summarise(cohort) if len(cohort) else pd.DataFrame(),
        "effect_duration": causal.effect_duration(available),
        "effect_against_placebo": checked,
        "effect_uncertainty": causal.interval_sensitivity(
            did, events, cfg["bootstrap_draws"], cfg["seed"]
        ),
        "effect_by_pre_speed": pd.concat(
            causal.summarise(cells, ["hop"]).assign(pre_speed=name)
            for name, cells in did.groupby(third, observed=True)
        ),
        "pre_trends": placebo,
        # Descriptive: the level is taken over these same twelve bins, and unless
        # `holdout_pretrend` the matching read them too.
        "pre_trajectory": causal.summarise(pd.concat([before, did])),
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
