"""The study: every frozen setting, the arm matrix, and what each stage computes."""

import copy
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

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
    GRAPH_FEATURES,
    MATCH_LIMIT_M,
    build_edge_index,
    build_road_graph,
    identity_mismatches,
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

HISTORY = ("2018-2019", "2020-2021", "2022-2023")
FROZEN = {
    # Each era is one contiguous span of one archive. `recent` is the original study and
    # holds every validation and test window; the others are traffic regimes of the
    # 2018-2023 archive, which ends nine months before the recent one begins.
    "eras": {
        "2018-2019": ("2018-03-01", "2020-01-01"),
        "2020-2021": ("2020-01-01", "2022-01-01"),
        "2022-2023": ("2022-01-01", "2023-09-01"),
        "recent": ("2024-07-01", "2026-04-01"),
    },
    "crash_window": ("2018-02-28", "2026-04-01"),  # a day early: a boundary crash contaminates
    "extra_eras": (),  # eras whose windows are added to the recent training windows
    "history": 12,
    "horizon": 6,
    "stride": 1,
    "exposure_hops": 2,
    "static_features": ("length_m", "degree", "betweenness"),
    "neighbour_hops": 0,
    "drop_zero_speed": False,
    "graph_ablation": "real",
    "graph_seed": 42,
    # Fixed before any training on a four-month sample: on its 881 segments k=4 gives
    # 4,420 symmetrised arcs against the road graph's 4,744 and k=5 overshoots by more.
    # `graph_audit.csv` holds the counts on the roads a preparation really observes.
    "proximity_k": 4,
    "seed": 42,
    "controls": 5,
    "hops": 2,
    "leads": 3,
    "random_controls": False,
    "match_hops": 0,
    "match_target": False,
    "holdout_pretrend": False,
    "control_weeks": None,  # controls from the whole era, however far from the crash
    "crash_distance_m": MATCH_LIMIT_M,
    "bootstrap_draws": 1000,
    "models": MODELS,
    "effect_model": "gcn",
    "epochs": 20,
    "patience": 4,
    "equal_updates": False,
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
#: B0 to B2 place the same events, so a residual estimator scores the same on all three.
SCENARIOS = {
    "B0": {},
    "B1-null": {"hop_decay": 0.0},
    "B2-plateau": {"shape": "plateau", "duration": 3.0},
    "B3-congested": {"placement": "congested"},
}
EXPANDED = {"extra_eras": HISTORY}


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


#: stage -> (action, Slurm shape, arms); an arm lists only what it changes. A model arm
#: fits each model once and scores every scenario with every estimator on the recent
#: test windows, whatever it trained on. Event arms study the crashes of every era.
#: Training windows of all eras are shuffled into one pool.
STAGES = {
    "prepare": ("prepare", "cpu", [{"name": "audit"}]),
    # Recent-only training, as first published. Its mlp and tgru read degree and
    # betweenness, so only the graph arms below isolate message passing.
    "forecast": (
        "forecast",
        "gpu",
        [
            {"name": "forecast/seed42"},
            *[{"name": f"forecast/seed{s}", "seed": s, "effect_model": None} for s in SEEDS[1:]],
        ],
    ),
    # The same two models with 2018-2023 added to training; `forecast` holds their pairs.
    # Both train for up to the same number of epochs, so more data is also more updates.
    "expansion": (
        "forecast",
        "gpu",
        [
            {
                "name": f"expansion/seed{seed}",
                "models": ("tgru", "gcn"),
                "seed": seed,
                "effect_model": None,
                **EXPANDED,
            }
            for seed in SEEDS
        ],
    ),
    # That pair under one compute budget: early stopping off and every epoch cut to the
    # minibatches of one pass over the recent training windows, so both conditions take
    # the same number of optimiser updates. The budget follows from the recent training
    # set's size alone; the expanded arm draws its minibatches from all eras' windows.
    "equal-updates": (
        "forecast",
        "gpu",
        [
            {
                "name": f"equal-updates/{training}-seed{seed}",
                "models": ("tgru", "gcn"),
                "seed": seed,
                "effect_model": None,
                "equal_updates": True,
                **extra,
            }
            for seed in SEEDS
            for training, extra in (("recent", {}), ("expanded", EXPANDED))
        ],
    ),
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
    # rings, injection and targets stay on the undirected road graph in every arm. The
    # directed graphs hold under a third of the road graph's arcs, so only downstream
    # against upstream compares direction on one edge support.
    "topology": (
        "forecast",
        "gpu",
        [
            graph_arm(f"topology/gcn-{topology}-seed{seed}", topology, seed)
            for topology in ("downstream", "upstream", "proximity")
            for seed in SEEDS
        ],
    ),
    # The graph comparisons again under expanded training: five graphs at three seeds and
    # the ten relabellings at one.
    "expanded-graphs": (
        "forecast",
        "gpu",
        [
            *[
                {
                    **graph_arm(f"expanded-graphs/gcn-{topology}-seed{seed}", topology, seed),
                    **EXPANDED,
                }
                for topology in ("real", "none", "downstream", "upstream", "proximity")
                for seed in SEEDS
            ],
            *[
                {
                    **graph_arm(
                        f"expanded-graphs/gcn-permuted{g}-seed42", "permuted", 42, graph_seed=g
                    ),
                    **EXPANDED,
                }
                for g in GRAPH_SEEDS
            ],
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
    # Exploratory: the pair with each minibatch's loss averaged over exposure states, to
    # test whether rare exposed cells explain attenuated contrasts. It changes the
    # weighting of observed outcomes and nothing about what is identified.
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
    "expanded-treatment": (
        "forecast",
        "gpu",
        [
            {
                "name": f"expanded-treatment/seed{seed}",
                "models": ("treatment_mlp", "treatment_gcn"),
                "neighbour_hops": 1,
                "seed": seed,
                "effect_model": None,
                **EXPANDED,
            }
            for seed in SEEDS
        ],
    ),
    "event": ("event", "cpu", [{"name": "event"}]),
    "event-nozero": ("event", "cpu", [{"name": "event-nozero", "drop_zero_speed": True}]),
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
            # Fixed before any effect was read: a control may otherwise lie two years away.
            {"name": "sensitivity/within-8-weeks", "control_weeks": 8},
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


def data_version(root):
    """The digest of `provenance.json`, which lists every fetched file's rows and checksum."""
    return hashlib.sha256((root / "provenance.json").read_bytes()).hexdigest()


def write_summary(root, out, cfg, extra):
    record = {
        "settings": cfg,
        "capacity": CAPACITY,
        "code": code_version(),
        "data": data_version(root),
        **extra,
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
    """Acquire every era, match the frozen graph to the roads the recent era observes,
    grid each era onto those nodes and write the tables with their provenance, unless
    already prepared; then the source, eligibility, graph and exposure-support audits."""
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
        if crashes["crash_record_id"].duplicated().any():  # the source had none in 2026
            raise ValueError("the crash source repeats a crash_record_id")
        segments, edges, directed, audit, facts = build_road_graph(observed, crashes)
        tables = processed_tables(audit, segments, edges, directed, cfg["crash_window"][1])
        tables["crash_audit"] = audit
        segment_ids = np.sort(segments["segment_id"].unique())
        source, described = [], []
        for era, span in eras.items():  # one era's rows in memory at a time
            identity = fetch_identity(*span, data_dir)
            renamed = identity_mismatches(identity.drop(columns="time"), segment_ids)
            if len(renamed):
                raise ValueError(f"{era}: segment ids {renamed.tolist()} denote other roads")
            rows = load_speed_dataset(parquet / f"speeds-{era}", span)
            tables[f"speeds-{era}"], tables[f"buses-{era}"], repeats = align_grid(rows, segment_ids)
            source.append(source_audit(rows).assign(era=era, dataset=archive(*span)))
            # A segment no sampled hour described is not contradicted, and not verified.
            unseen = np.setdiff1d(segment_ids, identity["segment_id"]).astype(str)
            cells = tables[f"speeds-{era}"].iloc[:, 1:].notna().sum()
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
    for name in audits[1:]:
        tables.pop(name).to_csv(out / f"{name}.csv", index=False)
    print(pd.read_csv(out / "era_audit.csv").T.to_string(header=False))
    history = [era for era in eras if era != "recent"]
    sets, edge_index = build_windows(tables, {**cfg, "extra_eras": history}, label_exposure=True)
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    written = {name: [] for name in ("coverage_funnel", "monthly_coverage", "exposure_support")}
    written["segment_coverage"] = []
    for era in eras:  # the event-study sample of each era, on its own grid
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
        written["coverage_funnel"].append(
            results.coverage_funnel(audit[inside], data, segment_ids, edge_index, events)
        )
        written["monthly_coverage"].append(
            results.monthly_coverage(data, tables["crashes"], events, controls)
        )
        written["exposure_support"].append(results.exposure_support(data, stats[0]))
        values = data.values.numpy()
        written["segment_coverage"].append(
            pd.DataFrame(
                {
                    "segment_id": segment_ids,
                    "observed_share": np.isfinite(values).mean(axis=0).round(4),
                    "zero_share": (values == 0).mean(axis=0).round(4),
                }
            )
        )
    for name, frames in written.items():
        frames = [frame.assign(era=era) for era, frame in zip(eras, frames, strict=True)]
        pd.concat(frames, ignore_index=True).to_csv(out / f"{name}.csv", index=False)
    graphs = [(t, cfg["graph_seed"]) for t in ("real", "downstream", "upstream", "proximity")]
    graphs += [("permuted", graph_seed) for graph_seed in GRAPH_SEEDS]
    drawn = {
        f"{topology}-{graph_seed}" if topology == "permuted" else topology: message_graph(
            tables, segment_ids, edge_index, topology, graph_seed, cfg["proximity_k"]
        )
        for topology, graph_seed in graphs
    }
    graph_audit = results.graph_audit(drawn, len(segment_ids))
    graph_audit.to_csv(out / "graph_audit.csv", index=False)
    print(pd.read_csv(out / "coverage_funnel.csv").to_string(index=False))
    print(graph_audit.to_string(index=False))
    write_summary(root, out, cfg, {"windows": {name: len(data) for name, data in sets.items()}})


def synthetic_recovery(cfg, train, test, fitted, edge_index, edges, device):
    """Every fitted model's per-cell estimate of B0 to B3 injected into the held-out
    recent windows, and what each scenario realised. `corrected` subtracts the residual
    on random eligible controls and `corrected-matched` on the controls nearest in
    pre-event level and trend; `raw` does not correct; `exposure-head` contrasts two heads."""
    stats = pre_event_stats(test.values.numpy(), test.history)
    scales = matching_scales(stats, int(train.origins[-1]) + 1)
    trained_cells = fitted_cells(train)
    cells, truths, audit = [], [], []
    chosen, control_arm = None, {}
    for scenario, change in SCENARIOS.items():
        values, events, truth = inject(test, edge_index, {**cfg, **change})
        # One set of events, truth and eligible origins; the rules differ only in which
        # eligible origins they keep, and one forward pass serves both.
        pairs = {
            estimator: matched_controls(
                test, events, truth, trained_cells, cfg["controls"], cfg["seed"], stats, rule
            )
            for estimator, rule in (("corrected", None), ("corrected-matched", scales))
        }
        drawn = pd.concat(pairs.values())
        if not drawn.equals(chosen):  # B0 to B2 place the same events
            chosen, control_arm = drawn, {}
            untreated = control_windows(test, chosen)
        treated = treated_windows(test, values, events, truth)
        if test.exposure is not None:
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
        at = (events["origin"].to_numpy(), events["road"].to_numpy())
        audit += [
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
                "event_pre_level_mph": round(float(np.nanmean(stats[0][at])), 3),
                "requested_mph": round(float(truth["requested_effect"].mean()), 3),
                "realised_mph": round(float(truth["true_effect"].mean()), 3),
                "floored_share": round(
                    float((truth.true_effect > truth.requested_effect + 1e-3).mean()), 4
                ),
                "nonzero_share": round(float((truth["true_effect"] != 0).mean()), 4),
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
        graph=cfg["graph_ablation"], graph_seed=cfg["graph_seed"]
    )
    cells = cells[["model", "estimator", *cell, "estimated_effect", "graph", "graph_seed"]]
    return cells, truth, pd.DataFrame(audit)


def forecast(cfg, root, out, device):
    """Fit the arm's models once on the recent training windows and any extra eras; then
    the forecast table, with an `effect_model` the paired residual estimate on real
    crashes, and synthetic recovery. A checkpoint is reused only by the arm, code and
    data that wrote it."""
    tables = load_tables(root / "processed", ("recent", *cfg["extra_eras"]))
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
    identity = json.dumps([cfg, code_version(), data_version(root)], default=str)
    # One pass over the recent training windows, whatever else is trained on.
    steps = -(-len(train) // CAPACITY["batch_size"]) if cfg["equal_updates"] else None
    fitted, table = {}, []
    for name in cfg["models"]:
        set_seed(cfg["seed"])  # per model, so a subset reproduces the full list
        source = factual if name in TREATMENT else sets
        eras = [source[era] for era in ("train", *cfg["extra_eras"])]
        fitting = {
            "train": ConcatDataset(eras) if cfg["extra_eras"] else eras[0],
            "val": source["val"],
        }
        model = build_model(name, source["train"])
        checkpoint = out / f"{name}.pt"
        saved = torch.load(checkpoint, map_location="cpu") if checkpoint.is_file() else {}
        if saved.get("identity") == identity:
            model.load_state_dict(saved["state"])
        else:
            print(f"training {name}", flush=True)
            started = time.time()
            model, spent = fit(
                model,
                fitting,
                edges,
                cfg["epochs"],
                cfg["patience"],
                device,
                cfg["balance_exposure"],
                steps,
            )
            saved = {"identity": identity, **spent, "fit_seconds": round(time.time() - started)}
            if isinstance(model, torch.nn.Module):  # renamed whole, so a killed job leaves none
                torch.save({**saved, "state": model.state_dict()}, checkpoint.with_suffix(".part"))
                checkpoint.with_suffix(".part").replace(checkpoint)
        fitted[name] = model
        scores = evaluate(model, test, edges, device)
        table.append(
            {
                "model": name,
                "mae": scores["mae"],
                "rmse": scores["rmse"],
                **{f"mae_{k}min": v for k, v in scores["mae_by_minutes"].items()},
                "val_mae": evaluate(model, sets["val"], edges, device)["mae"],
                "train_windows": len(fitting["train"]),
                **{k: saved[k] for k in ("epochs", "updates", "examples", "fit_seconds")},
            }
        )
        print(f"  {name:16s} test MAE {scores['mae']:6.3f}")
    pd.DataFrame(table).sort_values("mae").to_csv(out / "results.csv", index=False)

    if cfg["effect_model"]:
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

    started = time.time()
    cells, truth, audit = synthetic_recovery(cfg, train, test, fitted, edge_index, edges, device)
    cells.to_parquet(out / "cells.parquet", index=False)
    causal.recovery_table(cells, truth).to_csv(out / "effect_recovery.csv", index=False)
    audit.to_csv(out / "synthetic_audit.csv", index=False)
    print(f"scored {len(cells):,} cells in {time.time() - started:.0f} s")
    windows = {name: len(data) for name, data in sets.items()}
    write_summary(root, out, cfg, {"windows": windows, "cells": len(cells)})


def era_study(cfg, data, buses, crashes, segment_ids, edge_index):
    """One era's matched study, every control drawn from the era itself: its events, the
    DiD cells after and before the crash, the placebo cells, the same contrast on how many
    buses reported, availability and measurement support by arm, pre-event balance, the
    cells left without a control and how many days each control lies from its crash."""
    hops, leads = cfg["hops"], cfg["leads"]
    stats = pre_event_stats(data.values.numpy(), data.history)
    match_stats = stats
    if cfg["holdout_pretrend"]:
        # Controls are chosen on the history before the last `leads` bins, so the
        # placebo on those bins tests observations the matching never read.
        match_stats = pre_event_stats(data.values.numpy(), data.history - leads, leads)
    table, pairs = event_datasets(
        data,
        crashes,
        segment_ids,
        cfg["controls"],
        cfg["seed"],
        match_stats,
        held_out=False,
        match_pre_event=not cfg["random_controls"],
        match_hops=cfg["match_hops"],
        edge_index=edge_index,
        max_gap=cfg["control_weeks"] and cfg["control_weeks"] * WEEK_SLOTS,
    )
    # A stricter location match keeps the event, its segment and its controls.
    near = crashes.loc[crashes["distance_m"] <= cfg["crash_distance_m"], "crash_record_id"]
    events, controls = (
        frame[frame["crash_record_id"].isin(near)].rename(columns={"crash_record_id": "event_id"})
        for frame in (table, pairs)
    )
    study = (events, controls, edge_index, hops)
    reported = causal.reported_cells(crashes, data.times, segment_ids)
    bus_grid = buses.iloc[:, 1:].to_numpy("float32")
    did, seen, lost = causal.event_study(
        data, *study, stats, reported, cfg["match_target"], buses=bus_grid
    )
    before = np.arange(1 - data.history, 1)
    counted = copy.copy(data)
    counted.values = torch.from_numpy(bus_grid)
    bus_stats = pre_event_stats(bus_grid, data.history)
    apart = controls.merge(events[["event_id", "origin"]], on="event_id", suffixes=("", "_crash"))
    apart = (apart["origin"] - apart["origin_crash"]).abs() * BIN_MINUTES / 1440
    return {
        "events": events,
        "did": did,
        "before": causal.event_study(
            data, *study, stats, match_target=cfg["match_target"], steps=before
        )[0],
        "placebo": causal.pre_trends(data, *study, leads),
        "buses": causal.event_study(counted, *study, bus_stats)[0],
        "availability": seen,
        "balance": causal.pre_event_balance(events, controls, stats),
        "attrition": pd.DataFrame(sorted(lost.items()), columns=["hop", "cells_without_a_control"]),
        "apart": pd.DataFrame({"days": apart}),
    }


def event(cfg, root, out):
    """The matched event study of the crashes of every era, pooled over all events and by
    era, with its diagnostics. No forecaster, so no held-out rule."""
    eras = ("recent", *HISTORY)
    tables = load_tables(root / "processed", eras, ("speeds", "buses"))
    sets, edge_index = build_windows(tables, {**cfg, "extra_eras": HISTORY})
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    studies = [
        era_study(
            cfg,
            sets["train" if era == "recent" else era],
            tables[f"buses-{era}"],
            tables["crashes"],
            segment_ids,
            edge_index,
        )
        for era in eras
    ]
    events, did, before, placebo, buses, availability, balance, attrition, apart = (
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
    thirds = ["slow", "middle", "fast"]  # of the road's pre-event level, within a ring
    did["pre_speed"] = did.groupby("hop")["baseline"].transform(
        lambda level: pd.qcut(level.rank(method="first"), 3, labels=thirds).astype(str)
    )
    cell = ["event_id", "road", "minutes"]
    buses = buses.merge(did[[*cell, "pre_speed"]], on=cell)  # the cells both studies hold
    written = {
        "effect_by_hop": causal.summarise(did),
        "effect_by_era": by_era,
        "effect_excluding_overlaps": causal.summarise(did[~did["other_crash"]]),
        "effect_fixed_cohort": causal.summarise(cohort) if len(cohort) else pd.DataFrame(),
        # The crash bin itself can hold a report from before the crash.
        "effect_after_first_bin": causal.summarise(did[did["minutes"] > BIN_MINUTES], ["hop"]),
        "effect_uncertainty": causal.interval_sensitivity(
            did, events, cfg["bootstrap_draws"], cfg["seed"]
        ),
        "effect_by_pre_speed": causal.summarise(did, ["pre_speed", "hop"]),
        "pre_trends": causal.summarise(placebo),
        # Descriptive: the level is taken over these same twelve bins, and unless
        # `holdout_pretrend` the matching read them too.
        "pre_trajectory": causal.summarise(pd.concat([before, did])),
        # Probe support may itself respond to a crash, so this is a measurement check.
        "probe_support": pd.concat(
            [causal.summarise(buses), causal.summarise(buses, ["pre_speed", "hop"])]
        ),
        "covariate_balance": causal.covariate_balance(balance),
        "availability": availability,
        "attrition": attrition,
        # How far in the calendar a crash lies from its controls, which share its era.
        "control_distance": apart.groupby("era")["days"]
        .agg(
            pairs="size",
            median_days="median",
            p90_days=lambda days: days.quantile(0.9),
            share_over_90_days=lambda days: (days > 90).mean(),
        )
        .round(3)
        .reset_index(),
    }
    for name, frame in written.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    print(written["effect_by_hop"].to_string(index=False))
    print(by_era.to_string(index=False))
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
    tables = mock_tables(rows=3, cols=3, days=90, crashes=60, seed=42, extra_eras=HISTORY)
    write_tables(tables, root / "processed")
    provenance = {"window": "mock", "rows": {name: len(t) for name, t in tables.items()}}
    (root / "provenance.json").write_text(json.dumps(provenance) + "\n")
    for stage in STAGES:
        if stage != "prepare":
            print(f"\n=== smoke {stage} ===", flush=True)
            run(stage, 0, root, None, device, epochs=1, patience=1, events=8)
