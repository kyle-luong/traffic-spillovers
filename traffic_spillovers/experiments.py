"""The study: every frozen setting, the arm matrix, and what each stage computes."""

import json
import random
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import ConcatDataset

from traffic_spillovers import causal, results
from traffic_spillovers.data import (
    BIN_MINUTES,
    TABLES,
    align_grid,
    archive,
    ensure_datasets,
    fetch_identity,
    load_crash_dataset,
    load_speed_dataset,
    load_tables,
    mock_tables,
    source_audit,
    write_tables,
)
from traffic_spillovers.events import (
    WEEK_SLOTS,
    build_windows,
    event_datasets,
    fitted_cells,
    matching_scales,
    pre_event_stats,
    processed_tables,
    views,
)
from traffic_spillovers.graph import (
    build_edge_index,
    build_road_graph,
    identity_mismatches,
    message_edges,
)
from traffic_spillovers.models import CAPACITY, MODELS, effects, evaluate, exposure_effects, fit
from traffic_spillovers.results import code_version, data_version
from traffic_spillovers.synthetic import (
    control_windows,
    exposure_labels,
    inject,
    matched_controls,
    treated_windows,
)

HISTORY = ("2018-2019", "2020-2021", "2022-2023")
FROZEN = {
    # one contiguous span of one archive each; `recent` holds the validation and test windows
    "eras": {
        "2018-2019": ("2018-03-01", "2020-01-01"),
        "2020-2021": ("2020-01-01", "2022-01-01"),
        "2022-2023": ("2022-01-01", "2023-09-01"),
        "recent": ("2024-07-01", "2026-04-01"),
    },
    "crash_window": ("2018-02-28", "2026-04-01"),
    "extra_eras": (),  # eras added to the recent training windows
    "history": 12,
    "horizon": 6,
    "stride": 1,
    "exposure_hops": 2,
    "static_features": ("length_m",),
    "drop_zero_speed": False,
    "graph_ablation": "real",
    "graph_seed": 42,
    "proximity_k": 4,
    "seed": 42,
    "controls": 5,
    "hops": 2,
    "leads": 3,
    "random_controls": False,
    "holdout_pretrend": False,
    "control_weeks": None,  # None: controls from the whole era
    "bootstrap_draws": 1000,
    "epochs": 20,
    "patience": 4,
    "equal_updates": False,
    "real_crash_estimate": False,
    "events": 200,
    "magnitude": (4.0, 12.0),
    "hop_decay": 0.45,
    "shape": "decay",
    "duration": 2.0,
    "placement": "uniform",
}
SEEDS = (42, 43, 44)
GRAPH_SEEDS = tuple(range(42, 52))
NEAR_M = 25  # metres, the stricter crash-to-road match
#: B0 the frozen injection, B1 zero effect on the outer rings, B2 a plateau shape, B3
#: placement on congested roads; "B1-null" because pandas reads "null" back as NaN
SCENARIOS = {
    "B0": {},
    "B1-null": {"hop_decay": 0.0},
    "B2-plateau": {"shape": "plateau", "duration": 3.0},
    "B3-congested": {"placement": "congested"},
}
EXPANDED = {"extra_eras": HISTORY}
#: (model, message graph) of the historical comparisons
EXPANSION_PAIR = (("stgcn", "none"), ("gcn", "real"))


def one_fit(stage, model, graph="real", seed=42, **change):
    name = f"{stage}/{model}-{graph}-seed{seed}"
    return {"name": name, "model": model, "graph_ablation": graph, "seed": seed, **change}


#: stage -> (action, Slurm shape, arms); an arm lists only what it changes, and each
#: stage lists its costliest arm first, the one the preflight runs
STAGES = {
    "prepare": ("prepare", "cpu", [{"name": "audit"}]),
    "baselines": (
        "forecast",
        "cpu",
        [{"name": f"baselines/{m}", "model": m} for m in ("persistence", "historical_mean")],
    ),
    "forecast": (
        "forecast",
        "gpu",
        [
            one_fit(
                "forecast",
                model,
                graph,
                seed,
                real_crash_estimate=(model, graph, seed) == ("gcn", "real", 42),
            )
            for model in ("stgcn", "gcn")
            for graph in ("real", "none")
            for seed in SEEDS
        ],
    ),
    "topology": (
        "forecast",
        "gpu",
        [
            *[
                {
                    **one_fit("topology", "gcn", "permuted"),
                    "name": f"topology/gcn-permuted{g}-seed42",
                    "graph_seed": g,
                }
                for g in GRAPH_SEEDS
            ],
            *[one_fit("topology", "gcn", "proximity", seed) for seed in SEEDS],
            *[one_fit("topology", "gcn", graph) for graph in ("downstream", "upstream")],
        ],
    ),
    "expansion": (
        "forecast",
        "gpu",
        [
            one_fit("expansion", model, graph, seed, **EXPANDED)
            for model, graph in EXPANSION_PAIR
            for seed in SEEDS
        ],
    ),
    "equal-updates": (
        "forecast",
        "gpu",
        [
            {
                **one_fit("equal-updates", model, graph, seed, equal_updates=True, **extra),
                "name": f"equal-updates/{model}-{graph}-{training}-seed{seed}",
            }
            for model, graph in EXPANSION_PAIR
            for training, extra in (("expanded", EXPANDED), ("recent", {}))
            for seed in SEEDS
        ],
    ),
    "treatment": (
        "forecast",
        "gpu",
        [
            one_fit("treatment", "treatment", graph, seed)
            for graph in ("real", "none")
            for seed in SEEDS
        ],
    ),
    "event": (
        "event",
        "cpu",
        [
            {"name": "event/matched"},
            {"name": "event/holdout-pretrend", "holdout_pretrend": True},
            {"name": "event/random-controls", "random_controls": True},
            {"name": "event/within-8-weeks", "control_weeks": 8},
            {"name": "event/nonzero-speeds", "drop_zero_speed": True},
        ],
    ),
    "report": ("report", "cpu", [{"name": "paper"}]),
}


def settings(stage, task, **override):
    action, _, arms = STAGES[stage]
    return action, {**FROZEN, **override, **arms[task]}


def pending(root):
    """Per stage, the tasks `results.complete` does not accept; the report always."""
    return {
        stage: [
            task
            for task in range(len(arms))
            if action == "report" or not results.complete(root, stage, task, STAGES)
        ]
        for stage, (action, _, arms) in STAGES.items()
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)


def write_summary(root, out, cfg, frames, sets):
    """Write each frame by its suffix, then `summary.json`: settings, identity, each file's
    rows and the windows used."""
    for name, frame in frames.items():
        if name.endswith(".parquet"):
            frame.to_parquet(out / name, index=False)
        else:
            frame.to_csv(out / name, index=False)
    record = {
        "settings": cfg,
        "capacity": CAPACITY,
        "code": code_version(),
        "data": data_version(root),
        "rows": {name: len(frame) for name, frame in frames.items()},
        "windows": {name: len(data) for name, data in sets.items()},
    }
    (out / "summary.json").write_text(json.dumps(record, indent=2, default=str) + "\n")


def existing_tables(root, window, names):
    """An earlier preparation's tables, or None; other eras or a short file is refused."""
    record = root / "provenance.json"
    if not record.is_file():
        return None
    provenance = json.loads(record.read_text())
    if provenance["window"] != window:
        raise ValueError(f"{root} holds tables for {provenance['window']}, not {window}")
    if set(provenance["rows"]) != set(names):
        raise ValueError(f"{root} lists {sorted(provenance['rows'])}, not {sorted(names)}")
    for name, rows in provenance["rows"].items():
        found = pq.read_metadata(root / "processed" / f"{name}.parquet").num_rows
        if found != rows:
            raise ValueError(f"{name}.parquet has {found} rows; provenance says {rows}")
    return {name: pd.read_parquet(root / "processed" / f"{name}.parquet") for name in names}


def message_graph(tables, segment_ids, edge_index, topology, graph_seed, k):
    points = tables["segments"].set_index("segment_id").loc[segment_ids, ["x_m", "y_m"]].to_numpy()
    directed = build_edge_index(tables["directed_edges"], segment_ids)
    return message_edges(topology, graph_seed, edge_index, directed, points, k)


def prepare(cfg, root, out, data_dir):
    """Acquire, match and grid every era unless already prepared, then write the audits."""
    eras = cfg["eras"]
    window = [{era: list(span) for era, span in eras.items()}, list(cfg["crash_window"])]
    grids = [f"{kind}-{era}" for kind in ("speeds", "buses") for era in eras]
    audits = ["crash_audit", "source_audit", "era_audit"]
    tables = existing_tables(root, window, [*TABLES, *grids, *audits])
    if tables is None:
        parquet, manifests = ensure_datasets(eras, cfg["crash_window"], data_dir)
        recent = load_speed_dataset(parquet / "speeds-recent", eras["recent"])
        observed = np.unique(recent.loc[recent["speed"].notna(), "segment_id"])
        del recent
        crashes = load_crash_dataset(parquet / "crashes", cfg["crash_window"])
        if crashes["crash_record_id"].duplicated().any():
            raise ValueError("the crash source repeats a crash_record_id")
        segments, edges, directed, audit, facts = build_road_graph(observed, crashes)
        tables = processed_tables(audit, segments, edges, directed, cfg["crash_window"][1])
        tables["crash_audit"] = audit
        segment_ids = np.sort(segments["segment_id"].unique())
        source, described = [], []
        for era, span in eras.items():
            identity = fetch_identity(*span, data_dir)
            renamed = identity_mismatches(identity.drop(columns="time"), segment_ids)
            if len(renamed):
                raise ValueError(f"{era}: segment ids {renamed.tolist()} denote other roads")
            rows = load_speed_dataset(parquet / f"speeds-{era}", span)
            if rows.empty:
                raise ValueError(f"{era}: the source holds no speeds in {span}")
            speeds, buses, repeats = align_grid(rows, segment_ids, span)
            tables[f"speeds-{era}"], tables[f"buses-{era}"] = speeds, buses
            source.append(source_audit(rows).assign(era=era, dataset=archive(*span)))
            unseen = np.setdiff1d(segment_ids, identity["segment_id"]).astype(str)
            cells = speeds.iloc[:, 1:].notna().sum()
            described.append(
                {
                    "era": era,
                    "dataset": archive(*span),
                    "identity_days_sampled": identity["time"].str[:10].nunique(),
                    "segments": len(segment_ids),
                    "segments_matching_reference": len(segment_ids) - len(unseen),
                    "segments_unverified": len(unseen),
                    "unverified_share_of_cells": float(cells[unseen].sum() / cells.sum()),
                    **repeats,
                }
            )
        tables["source_audit"] = pd.concat(source, ignore_index=True)
        tables["era_audit"] = pd.DataFrame(described)
        write_tables(tables, root / "processed")
        provenance = {
            "window": window,
            "datasets": manifests,
            **facts,
            "rows": {name: len(table) for name, table in tables.items()},
        }
        (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

    audit = tables.pop("crash_audit")
    written = {f"{name}.csv": tables.pop(name) for name in audits[1:]}
    print(written["era_audit.csv"].T.to_string(header=False))
    sets, edge_index = build_windows(tables, {**cfg, "extra_eras": HISTORY}, label_exposure=True)
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    funnel, monthly = [], []
    for era in eras:
        data = sets["train" if era == "recent" else era]
        stats = pre_event_stats(data.values.numpy(), data.history)
        events, controls = event_datasets(
            data,
            tables["crashes"],
            segment_ids,
            cfg["controls"],
            cfg["seed"],
            stats,
            held_out=False,
        )
        inside = pd.to_datetime(audit["crash_time"]).between(data.times[0], data.times[-1])
        funnel.append(
            results.coverage_funnel(audit[inside], data, segment_ids, edge_index, events).assign(
                era=era
            )
        )
        monthly.append(
            results.monthly_coverage(data, tables["crashes"], events, controls).assign(era=era)
        )
    train = sets["train"]
    level = pre_event_stats(train.values.numpy(), train.history)[0]
    graphs = [(t, cfg["graph_seed"]) for t in ("real", "downstream", "upstream", "proximity")]
    graphs += [("permuted", graph_seed) for graph_seed in GRAPH_SEEDS]
    drawn = {
        f"{topology}-{graph_seed}" if topology == "permuted" else topology: message_graph(
            tables, segment_ids, edge_index, topology, graph_seed, cfg["proximity_k"]
        )
        for topology, graph_seed in graphs
    }
    written |= {
        "coverage_funnel.csv": pd.concat(funnel, ignore_index=True),
        "monthly_coverage.csv": pd.concat(monthly, ignore_index=True),
        "exposure_support.csv": results.exposure_support(train, level),
        "graph_audit.csv": results.graph_audit(drawn, len(segment_ids)),
    }
    print(written["coverage_funnel.csv"].to_string(index=False))
    print(written["graph_audit.csv"].to_string(index=False))
    write_summary(root, out, cfg, written, sets)


def synthetic_recovery(cfg, sets, model, edge_index, edges, device):
    """Per-cell estimates of B0 to B3 injected into the recent test windows: `raw` residuals,
    `corrected` and `corrected-matched` residuals minus random or nearest controls' mean
    residual, or the `exposure-head` contrast."""
    train, test = sets["train"], sets["test"]
    stats = pre_event_stats(test.values.numpy(), test.history)
    scales = matching_scales(stats, int(train.origins[-1]) + 1)
    trained_cells = fitted_cells(train) | fitted_cells(sets["val"])
    cells, truths, audit = [], [], []
    placed = None
    for scenario, change in SCENARIOS.items():
        values, events, truth = inject(test, edge_index, {**cfg, **change})
        if not events.equals(placed):
            placed, control_arm = events, None
            pairs = {
                estimator: matched_controls(
                    test, events, truth, trained_cells, cfg["controls"], cfg["seed"], stats, rule
                )
                for estimator, rule in (("corrected", None), ("corrected-matched", scales))
            }
        treated = treated_windows(test, values, events, truth)
        identity = events[["event_id", "origin"]]
        if cfg["model"] == "treatment":
            treated.exposure = torch.from_numpy(exposure_labels(truth, values.shape)).long()
            contrast = exposure_effects(model, treated, edges, device).merge(identity, on="origin")
            scored = {"exposure-head": contrast.rename(columns={"effect": "estimated"})}
        else:
            if control_arm is None:
                untreated = control_windows(test, pd.concat(pairs.values()))
                control_arm = effects(model, untreated, edges, device)
            event_arm = effects(model, treated, edges, device).merge(identity, on="origin")
            scored = {
                estimator: causal.control_corrected(event_arm, control_arm, rule)
                for estimator, rule in pairs.items()
            }
            scored["raw"] = scored["corrected"].assign(estimated=scored["corrected"].effect)
        cells += [
            frame[["event_id", "road", "minutes", "estimated"]].assign(
                scenario=scenario, estimator=estimator
            )
            for estimator, frame in scored.items()
        ]
        at = (events["origin"].to_numpy(), events["road"].to_numpy())
        audit += [
            {
                "scenario": scenario,
                "seed": cfg["seed"],
                "estimator": estimator,
                "events": len(events),
                "events_with_controls": rule["event_id"].nunique(),
                "event_roads": len(truth[["event_id", "road"]].drop_duplicates()),
                "event_roads_with_controls": len(rule.drop_duplicates(["event_id", "road"])),
                "controls": len(rule),
                "level_gap_mph": float(rule["level_gap"].abs().mean()),
                "trend_gap_mph": float(rule["trend_gap"].abs().mean()),
                "event_pre_level_mph": float(np.nanmean(stats[0][at])),
                "requested_mph": float(truth["requested_effect"].mean()),
                "realised_mph": float(truth["true_effect"].mean()),
                "floored_share": float((truth.true_effect > truth.requested_effect + 1e-3).mean()),
                "nonzero_share": float((truth["true_effect"] != 0).mean()),
            }
            for estimator, rule in pairs.items()
        ]
        truths.append(truth.assign(scenario=scenario, seed=cfg["seed"]))
        print(f"{scenario}: {len(events)} of {cfg['events']} events, {len(truth):,} cells")
    cell = ["scenario", "seed", "event_id", "origin", "road", "hop", "minutes", "true_effect"]
    truth = pd.concat(truths, ignore_index=True)[cell]
    cells = pd.concat(cells, ignore_index=True).merge(
        truth, on=["scenario", "event_id", "road", "minutes"], validate="m:1"
    )
    cells = cells.rename(columns={"estimated": "estimated_effect"}).assign(
        model=cfg["model"], graph=cfg["graph_ablation"], graph_seed=cfg["graph_seed"]
    )
    cells = cells[["model", "estimator", *cell, "estimated_effect", "graph", "graph_seed"]]
    return cells, truth, pd.DataFrame(audit)


def forecast(cfg, root, out, device):
    """Fit the arm's model, or reload the checkpoint the same arm, code and data wrote; then
    its forecast error, the real-crash residual estimate if asked, and synthetic recovery."""
    tables = load_tables(root / "processed", ("recent", *cfg["extra_eras"]))
    treatment = cfg["model"] == "treatment"
    sets, edge_index = build_windows(tables, cfg, label_exposure=treatment)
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
    source = {name: data.factual() for name, data in sets.items()} if treatment else sets
    eras = [source[era] for era in ("train", *cfg["extra_eras"])]
    fitting = {"train": ConcatDataset(eras) if cfg["extra_eras"] else eras[0], "val": source["val"]}
    # one pass over the recent training windows
    steps = -(-len(train) // CAPACITY["batch_size"]) if cfg["equal_updates"] else None
    set_seed(cfg["seed"])
    model = MODELS[cfg["model"]](source["train"])
    checkpoint = out / "model.pt"
    identity = json.dumps([cfg, code_version(), data_version(root)], default=str)
    saved = torch.load(checkpoint, map_location="cpu") if checkpoint.is_file() else {}
    if saved.get("identity") == identity:
        model.load_state_dict(saved["state"])
        spent = saved["spent"]
    else:
        print(f"training {cfg['model']} on the {cfg['graph_ablation']} graph", flush=True)
        started = time.time()
        model, spent = fit(model, fitting, edges, cfg["epochs"], cfg["patience"], device, steps)
        spent["fit_seconds"] = round(time.time() - started)
        if isinstance(model, torch.nn.Module):
            state = {"identity": identity, "spent": spent, "state": model.state_dict()}
            torch.save(state, checkpoint.with_suffix(".part"))
            checkpoint.with_suffix(".part").replace(checkpoint)
    scores = evaluate(model, test, edges, device)
    row = {
        "model": cfg["model"],
        "graph": cfg["graph_ablation"],
        "mae": scores["mae"],
        "rmse": scores["rmse"],
        **{f"mae_{k}min": v for k, v in scores["mae_by_minutes"].items()},
        "val_mae": evaluate(model, sets["val"], edges, device)["mae"],
        "train_windows": len(fitting["train"]),
        **spent,
    }
    print(f"  test MAE {scores['mae']:6.3f}")
    written = {"results.csv": pd.DataFrame([row])}

    if cfg["real_crash_estimate"]:
        stats = pre_event_stats(train.values.numpy(), train.history)
        events, controls = event_datasets(
            train, tables["crashes"], segment_ids, cfg["controls"], cfg["seed"], stats
        )
        arms = [effects(model, views(train, frame), edges, device) for frame in (events, controls)]
        written["effect_estimate.csv"] = causal.placebo_corrected(*arms, events, controls)
        print(written["effect_estimate.csv"].to_string(index=False))

    started = time.time()
    cells, truth, audit = synthetic_recovery(cfg, sets, model, edge_index, edges, device)
    print(f"scored {len(cells):,} cells in {time.time() - started:.0f} s")
    written |= {
        "cells.parquet": cells,
        "effect_recovery.csv": causal.recovery_table(cells, truth),
        "synthetic_audit.csv": audit,
    }
    write_summary(root, out, cfg, written, sets)


def era_study(cfg, data, buses, crashes, segment_ids, edge_index):
    """One era's matched event study, every control from the era itself."""
    hops, leads = cfg["hops"], cfg["leads"]
    stats = pre_event_stats(data.values.numpy(), data.history)
    match_stats = stats
    if cfg["holdout_pretrend"]:
        match_stats = pre_event_stats(data.values.numpy(), data.history - leads, leads)
    events, controls = (
        frame.rename(columns={"crash_record_id": "event_id"})
        for frame in event_datasets(
            data,
            crashes,
            segment_ids,
            cfg["controls"],
            cfg["seed"],
            match_stats,
            held_out=False,
            match_pre_event=not cfg["random_controls"],
            max_gap=cfg["control_weeks"] and cfg["control_weeks"] * WEEK_SLOTS,
        )
    )
    study = (events, controls, edge_index, hops)
    reported = causal.reported_cells(crashes, data.times, segment_ids)
    bus_grid = buses.iloc[:, 1:].to_numpy("float32")
    did, seen, lost = causal.event_study(data, *study, stats, reported, buses=bus_grid)
    before = np.arange(1 - data.history, 1)
    apart = controls.merge(events[["event_id", "origin"]], on="event_id", suffixes=("", "_crash"))
    days = (apart["origin"] - apart["origin_crash"]).abs() * BIN_MINUTES / 1440
    return {
        "events": events,
        "did": did,
        "before": causal.event_study(data, *study, stats, steps=before)[0],
        "placebo": causal.pre_trends(data, *study, leads),
        "availability": seen,
        "balance": causal.pre_event_balance(events, controls, stats),
        "attrition": pd.DataFrame(sorted(lost.items()), columns=["hop", "cells_without_a_control"]),
        "apart": pd.DataFrame({"days": days}),
    }


def event(cfg, root, out):
    """The matched event study of every era's crashes, pooled and by era."""
    eras = ("recent", *HISTORY)
    tables = load_tables(root / "processed", eras, ("speeds", "buses"))
    sets, edge_index = build_windows(tables, {**cfg, "extra_eras": HISTORY})
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    crashes = tables["crashes"]
    studies = [
        era_study(
            cfg,
            sets["train" if era == "recent" else era],
            tables[f"buses-{era}"],
            crashes,
            segment_ids,
            edge_index,
        )
        for era in eras
    ]
    events, did, before, placebo, availability, balance, attrition, apart = (
        pd.concat([study[name].assign(era=era) for era, study in zip(eras, studies, strict=True)])
        for name in studies[0]
    )
    print(events.groupby("era").size().rename("events").to_string())

    cohort = causal.fixed_cohort(did)
    by_era = causal.summarise(did, ["era", "hop"]).merge(
        causal.summarise(placebo, ["era", "hop"])[["era", "hop", "effect"]],
        on=["era", "hop"],
        suffixes=("", "_placebo"),
    )
    near = crashes.loc[crashes["distance_m"] <= NEAR_M, "crash_record_id"]
    written = {
        "effect_by_hop.csv": causal.summarise(did),
        "effect_by_era.csv": by_era,
        "effect_excluding_overlaps.csv": causal.summarise(did[~did["other_crash"]]),
        "effect_fixed_cohort.csv": causal.summarise(cohort) if len(cohort) else pd.DataFrame(),
        "effect_after_first_bin.csv": causal.summarise(did[did["minutes"] > BIN_MINUTES], ["hop"]),
        "effect_within_25m.csv": causal.summarise(did[did["event_id"].isin(near)], ["hop"]),
        "effect_uncertainty.csv": causal.interval_sensitivity(
            did, events, cfg["bootstrap_draws"], cfg["seed"]
        ),
        "pre_trends.csv": causal.summarise(placebo),
        "pre_trajectory.csv": causal.summarise(pd.concat([before, did])),
        "covariate_balance.csv": causal.covariate_balance(balance),
        "availability.csv": availability,
        "attrition.csv": attrition,
        "control_distance.csv": apart.groupby("era")["days"]
        .agg(
            pairs="size",
            median_days="median",
            p90_days=lambda days: days.quantile(0.9),
            share_over_90_days=lambda days: (days > 90).mean(),
        )
        .reset_index(),
    }
    print(written["effect_by_hop.csv"].to_string(index=False))
    print(by_era.to_string(index=False))
    write_summary(root, out, cfg, written, sets)


def run(stage, task, root, data_dir, device, **override):
    action, cfg = settings(stage, task, **override)
    set_seed(cfg["seed"])
    out = root / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    marker = root / ".done" / f"{stage}-{task}"
    marker.unlink(missing_ok=True)
    if action == "prepare":
        prepare(cfg, root, out, data_dir)
    elif action == "forecast":
        forecast(cfg, root, out, device)
    elif action == "event":
        event(cfg, root, out)
    else:
        print(results.collect(root, out, STAGES).to_string(index=False))
    marker.parent.mkdir(exist_ok=True)
    marker.touch()
    print(f"wrote {out}")


def smoke(root, device):
    """Every stage but prepare, first arm, on mock tables at one epoch."""
    tables = mock_tables(rows=3, cols=3, days=90, crashes=60, seed=42, extra_eras=HISTORY)
    write_tables(tables, root / "processed")
    provenance = {"window": "mock", "rows": {name: len(t) for name, t in tables.items()}}
    (root / "provenance.json").write_text(json.dumps(provenance) + "\n")
    for stage in STAGES:
        if stage != "prepare":
            print(f"\n=== smoke {stage} ===", flush=True)
            run(stage, 0, root, None, device, epochs=1, patience=1, events=8)
