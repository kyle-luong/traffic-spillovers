"""Coverage, graph and support audits, the paired tables, the figures and the result index."""

import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from traffic_spillovers import causal
from traffic_spillovers.data import BIN_MINUTES
from traffic_spillovers.events import EXPOSURES, crash_index
from traffic_spillovers.graph import neighbourhood

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
MARKERS = ("o", "s", "^", "D", "v")
GREY = "#8a8984"
#: what an arm must have written to count as done
FILES = {
    "prepare": ("summary.json", "source_audit.csv", "coverage_funnel.csv", "graph_audit.csv"),
    "forecast": ("summary.json", "results.csv", "effect_recovery.csv", "cells.parquet"),
    "event": ("summary.json", "effect_by_hop.csv", "effect_by_era.csv", "effect_uncertainty.csv"),
}
#: the stages each paired table and figure is built from
EXPANSION = ("forecast", "expansion", "equal-updates")
GRAPHS = ("graph-ablation", "relabelling", "topology", "expanded-graphs")
HEADS = ("treatment", "treatment-balanced", "expanded-treatment")
CARRIED = (
    "seed",
    "graph_ablation",
    "graph_seed",
    "equal_updates",
    "random_controls",
    "match_hops",
    "match_target",
    "holdout_pretrend",
    "control_weeks",
    "crash_distance_m",
)
#: what paired arms are compared on, all MAE in mph on the cells an arm's estimators share
METRICS = (
    "forecast_mae",
    "raw_mae_all",
    "corrected_mae_all",
    "corrected_mae_hop0",
    "corrected_mae_hop1",
    "corrected_mae_hop2",
)


def graph_audit(graphs, num_roads):
    """Each message-passing graph against the road graph `real`: size, reciprocity,
    degrees, weak components, and how its arcs and the undirected road links overlap."""
    links = {tuple(sorted(arc)) for arc in zip(*graphs["real"].tolist(), strict=True)}
    rows = []
    for name, edges in graphs.items():
        arcs = set(zip(*edges.tolist(), strict=True))
        out_degree = np.bincount(edges[0].numpy(), minlength=num_roads)
        in_degree = np.bincount(edges[1].numpy(), minlength=num_roads)
        adjacency = sp.csr_matrix(
            (np.ones(edges.size(1)), edges.numpy()), shape=(num_roads, num_roads)
        )
        ways = np.array([((a, b) in arcs) + ((b, a) in arcs) for a, b in links])
        rows.append(
            {
                "graph": name,
                "nodes": num_roads,
                "arcs": len(arcs),
                "reciprocity": np.mean([(b, a) in arcs for a, b in arcs]),
                "mean_out_degree": len(arcs) / num_roads,
                "max_in_degree": int(in_degree.max()),
                "max_out_degree": int(out_degree.max()),
                "no_in": int((in_degree == 0).sum()),
                "no_out": int((out_degree == 0).sum()),
                "isolated": int(((in_degree + out_degree) == 0).sum()),
                "weak_components": connected_components(adjacency, connection="weak")[0],
                "arcs_on_road_links": np.mean([tuple(sorted(arc)) in links for arc in arcs]),
                "road_links_both_ways": (ways == 2).mean(),
                "road_links_one_way": (ways == 1).mean(),
                "road_links_absent": (ways == 0).mean(),
            }
        )
    return pd.DataFrame(rows).round(3)


def exposure_support(data, level):
    """Cells that supervise an exposure-conditioned head (every observed target of every
    training window) by exposure state, step, six-hour block and whether the road's
    pre-event `level` is below its own training median; `share` is of all such cells."""
    values, labels, origins = data.values.numpy(), data.exposure.numpy(), data.origins.numpy()
    typical = np.nanmedian(values[: origins[-1] + 1], axis=0)
    speed = np.where(np.isfinite(level[origins]), level[origins] < typical, 2)
    hour = np.asarray(data.times.hour)
    rows = []
    for step in range(1, data.horizon + 1):
        seen, state = np.isfinite(values[origins + step]), labels[origins + step]
        block = hour[origins + step] // 6
        for quarter in range(4):
            at = block == quarter
            for exposure, name in enumerate(EXPOSURES):
                for code, pre_speed in ((1, "slow"), (0, "fast"), (2, "unobserved")):
                    cells = seen[at] & (state[at] == exposure) & (speed[at] == code)
                    rows.append(
                        {
                            "exposure": name,
                            "minutes": step * BIN_MINUTES,
                            "hours": f"{6 * quarter:02d}-{6 * quarter + 6:02d}",
                            "pre_speed": pre_speed,
                            "cells": int(cells.sum()),
                            "windows": int(cells.any(axis=1).sum()),
                            "roads": int(cells.any(axis=0).sum()),
                        }
                    )
    table = pd.DataFrame(rows)
    table["share"] = table["cells"] / table["cells"].sum()
    return table


def coverage_funnel(audit, data, segment_ids, edge_index, events):
    """Crashes surviving each filter; the last two rows are nested within the analysis sample."""
    matched = audit.loc[audit["match_status"] == "matched"].copy()
    matched["crash_time"] = pd.to_datetime(matched["crash_time"])
    matched["segment_id"] = matched["segment_id"].astype("int64")
    observed = np.isfinite(data.values.numpy())
    history, horizon = data.history, data.horizon
    reach = neighbourhood(edge_index, len(segment_ids), 1)

    bins, _, on_grid = crash_index(matched, data.times, segment_ids)
    origins = bins - 1
    in_grid = int(
        (on_grid & (origins - history + 1 >= 0) & (origins + horizon < len(data.times))).sum()
    )
    complete = with_neighbours = 0
    for origin, road in zip(events["origin"], events["road"], strict=True):
        origin, road = int(origin), int(road)
        if not observed[origin - history + 1 : origin + 1 + horizon, road].all():
            continue
        complete += 1
        others = [n for n in reach[road].indices if n != road]
        with_neighbours += (
            bool(others) and observed[origin + 1 : origin + 1 + horizon, others].any()
        )

    stages = [
        ("crashes in the study period", len(audit)),
        ("with usable coordinates", int((audit.match_status != "invalid_coordinates").sum())),
        ("matched to a monitored segment", len(matched)),
        ("on a segment with speed data, window fits", in_grid),
        ("crash-free history and a control (analysis sample)", len(events)),
        ("of those, every pre and post bin observed", complete),
        ("and a connected road observed too", int(with_neighbours)),
    ]
    first = stages[0][1] or 1
    return pd.DataFrame(
        [
            {
                "stage": name,
                "crashes": count,
                "retained_pct": round(100 * count / first, 1),
                "step_pct": round(100 * count / (stages[i - 1][1] or 1), 1) if i else 100.0,
            }
            for i, (name, count) in enumerate(stages)
        ]
    )


def monthly_coverage(data, crashes, events, controls):
    """Coverage, matched crashes and control supply by calendar month."""
    observed = np.isfinite(data.values.numpy())
    month = pd.PeriodIndex(data.times, freq="M")
    table = pd.DataFrame(
        [
            {
                "month": period,
                "bins": int((month == period).sum()),
                "observed_pct": round(100 * float(observed[month == period].mean()), 1),
                "roads_observed": int(observed[month == period].any(axis=0).sum()),
            }
            for period in month.unique()
        ]
    ).set_index("month")
    per_event = events["crash_record_id"].map(controls.groupby("crash_record_id").size())
    supply = (
        pd.DataFrame(
            {
                "month": pd.PeriodIndex(pd.DatetimeIndex(events["crash_time"]), freq="M"),
                "controls": per_event.to_numpy(),
            }
        )
        .groupby("month", observed=True)
        .agg(analysis_events=("controls", "size"), total_controls=("controls", "sum"))
    )
    stamps = pd.DatetimeIndex(pd.to_datetime(crashes["crash_time"]))
    inside = stamps[(stamps >= data.times[0]) & (stamps <= data.times[-1])]
    table = table.join(supply, how="left")
    table["matched_crashes"] = (
        pd.PeriodIndex(inside, freq="M").value_counts().reindex(table.index).fillna(0)
    )
    table["analysis_events"] = table["analysis_events"].fillna(0)
    table["controls_per_event"] = (
        table["total_controls"] / table["analysis_events"].replace(0, np.nan)
    ).round(2)
    table = table.astype({"matched_crashes": "int64", "analysis_events": "int64"})
    order = [
        "bins",
        "observed_pct",
        "roads_observed",
        "matched_crashes",
        "analysis_events",
        "controls_per_event",
    ]
    return table[order].reset_index().astype({"month": "string"})


def stacked(root, arms, name):
    """One per-arm table over the arms given; the arm, its settings and whether it trained
    on the recent era alone or on every era become columns."""
    frames = []
    for arm in arms:
        settings = json.loads((root / arm / "summary.json").read_text())["settings"]
        carried = {key: settings[key] for key in CARRIED}
        carried["training"] = "expanded" if settings["extra_eras"] else "recent"
        frames.append(pd.read_csv(root / arm / name).assign(arm=arm, **carried))
    return pd.concat(frames, ignore_index=True)


def arm_metrics(recovery):
    """One row per arm, model and scenario on the cells its estimators share: held-out
    forecast error; `raw_*`, the forecaster's error on the effect cells, which is exactly
    the raw residual's error; `corrected_*`, the matched-corrected effect error overall
    and per ring. `keys` signs those cells."""
    keys = ["arm", "training", "equal_updates", "model", "graph_ablation", "graph_seed"]
    keys += ["seed", "scenario"]
    rows = recovery[
        (recovery["support"] == "common")
        & recovery["estimator"].isin(["raw", "corrected"])
        & recovery["group"].isin(["pooled", "hop"])
    ]
    ring = np.where(rows["group"] == "hop", "hop" + rows["value"].astype(str), "all")
    table = (
        rows.assign(metric=rows["estimator"] + "_mae_" + ring)
        .pivot(index=[*keys, "forecast_mae"], columns="metric", values="mae_cell")
        .reset_index()
        .reindex(columns=[*keys, *METRICS])
    )
    pooled = rows[(rows["group"] == "pooled") & (rows["estimator"] == "corrected")]
    return table.merge(pooled[[*keys, "cells", "events", "keys", "bias_cell"]], on=keys)


def paired(table, reference, on, name):
    """Each row beside the `reference` row sharing `on`; `_vs_{name}` is the row minus it.
    A pair is refused unless both were scored on exactly the same cells: as many, with
    the same signature."""
    other = table.loc[reference, [*on, "keys", "cells", *METRICS]]
    table = table.merge(other, on=on, how="left", suffixes=("", f"_{name}"), validate="m:1")
    keys, cells = table[f"keys_{name}"], table[f"cells_{name}"]
    if (keys.notna() & ((keys != table["keys"]) | (cells != table["cells"]))).any():
        raise ValueError(f"an arm and its {name} pair were scored on different cells")
    for metric in METRICS:
        table[f"{metric}_vs_{name}"] = table[metric] - table[f"{metric}_{name}"]
    return table.drop(columns=[f"keys_{name}", f"cells_{name}"])


def topology_summary(table):
    """Per training condition, model, topology, scenario and metric. `sd_training` is the
    spread over training seeds on one graph, averaged over graph draws; `sd_graph` the
    spread over graph draws at one training seed, averaged over seeds, which only
    relabellings have. The runs are crossed, not independent, so neither is a standard
    error, and ten relabellings cannot reach a rank p-value under 1/11."""
    rows = []
    by = ["training", "model", "graph_ablation", "scenario"]
    for key, runs in table.groupby(by):
        for metric in METRICS:
            gap = runs[f"{metric}_vs_real"]
            rows.append(
                {
                    **dict(zip(by, key, strict=True)),
                    "metric": metric,
                    "runs": len(runs),
                    "graphs": runs["graph_seed"].nunique(),
                    "seeds": runs["seed"].nunique(),
                    "mean": runs[metric].mean(),
                    "sd_training": runs.groupby("graph_seed")[metric].std().mean(),
                    "sd_graph": runs.groupby("seed")[metric].std().mean(),
                    "paired_runs": int(gap.notna().sum()),
                    "mean_vs_real": gap.mean(),
                    "pct_vs_real": 100 * (gap / runs[f"{metric}_real"]).mean(),
                    "runs_worse_than_real": int((gap > 0).sum()),
                }
            )
    return pd.DataFrame(rows).round(4)


def topology_figure(table, path):
    """GCN error on each message-passing graph minus the road graph's at the same training
    seed, B0, same cells; one row of panels per training condition. A marker is one graph
    (ten relabellings), its bar the spread over training seeds. The directed graphs are
    sparser than the road graph, so read downstream against upstream for direction."""
    runs = table[(table["model"] == "gcn") & (table["scenario"] == "B0")]
    graphs = {
        "none": "self-only",
        "permuted": "relabelled",
        "downstream": "downstream",
        "upstream": "upstream",
        "proximity": "proximity",
    }
    panels = {"forecast_mae": "Held-out forecast MAE", "corrected_mae_all": "Corrected effect MAE"}
    conditions = [name for name in ("expanded", "recent") if (runs["training"] == name).any()]
    figure, axes = plt.subplots(
        len(conditions), 2, figsize=(7.5, 3.3 * len(conditions)), squeeze=False
    )
    for row, condition in zip(axes, conditions, strict=True):
        trained = runs[runs["training"] == condition]
        for axis, (metric, label) in zip(row, panels.items(), strict=True):
            axis.axhline(0, color=GREY, linewidth=1)
            for x, topology in enumerate(graphs):
                draws = trained[trained["graph_ablation"] == topology].groupby("graph_seed")
                draws = draws[f"{metric}_vs_real"].agg(["mean", "std"])
                axis.errorbar(
                    x + np.linspace(-0.3, 0.3, len(draws)) * (len(draws) > 1),
                    draws["mean"],
                    yerr=draws["std"].fillna(0.0),
                    fmt="o",
                    color=COLOURS[0],
                    markersize=4,
                    capsize=2,
                    linewidth=1,
                )
            road = trained.loc[trained["graph_ablation"] == "real", metric].mean()
            title = f"{label}, {condition} training\nroad graph: {road:.2f} mph"
            axis.set_title(title, fontsize=8)
            axis.set_ylabel("difference from the road graph (mph)")
            axis.set_xticks(range(len(graphs)), graphs.values(), rotation=20)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def calibration_table(root, arms):
    """The exposure heads (recent training, per-minibatch exposure-balanced loss, expanded
    training) beside the residual estimators and a zero-effect predictor, on the cells all
    of them share at each seed and scenario."""
    suffix = {"treatment-balanced": "-balanced", "expanded-treatment": "-expanded"}
    frames = []
    for arm in arms:
        cells = pd.read_parquet(root / arm / "cells.parquet")
        cells["model"] += suffix.get(arm.split("/")[0], "")
        frames.append(cells)
    cells = pd.concat(frames, ignore_index=True)
    truth = cells.drop_duplicates(causal.CELL).drop(columns=["model", "estimator"])
    return causal.recovery_table(cells, truth.drop(columns="estimated_effect"))


def calibration_figure(table, path):
    """Left: mean estimated against mean realised effect per size bin under B0. Right: the
    estimate on rings whose true effect is zero under B1. Shared cells, mean over seeds,
    bars the spread over seeds; dashed is the exposure-balanced loss, dotted expanded
    training."""
    rows = table[table["support"] == "common"]
    series = (
        ("treatment_mlp", "exposure-head"),
        ("treatment_gcn", "exposure-head"),
        ("gcn", "corrected"),
        ("gcn", "corrected-matched"),
    )
    variants = {"": "-", "-balanced": "--", "-expanded": ":"}
    figure, (sizes, null) = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for position, (model, estimator) in enumerate(series):
        for shift, (variant, style) in enumerate(variants.items()):
            chosen = rows[(rows["model"] == model + variant) & (rows["estimator"] == estimator)]
            if chosen.empty:
                continue
            look = dict(color=COLOURS[position], marker=MARKERS[position], markersize=4)
            by_size = chosen[(chosen["scenario"] == "B0") & (chosen["group"] == "magnitude")]
            by_size = by_size.groupby("value")[["true_event", "estimated_event"]].mean()
            by_size = by_size.sort_values("true_event")
            sizes.plot(
                by_size["true_event"],
                by_size["estimated_event"],
                style,
                label=f"{model}{variant} {estimator}",
                **look,
            )
            rings = chosen[(chosen["scenario"] == "B1-null") & (chosen["group"] == "hop")]
            rings = rings[rings["value"].astype(str) != "0"]
            rings = rings.groupby(rings["value"].astype(int))["estimated_event"]
            null.errorbar(
                rings.mean().index + (position + 0.3 * shift - 1.8) * 0.1,
                rings.mean(),
                yerr=rings.std().fillna(0.0),
                linestyle="none",
                capsize=2,
                markerfacecolor="none" if variant else None,
                **look,
            )
    low = min(sizes.get_xlim()[0], sizes.get_ylim()[0])
    sizes.plot([low, 0], [low, 0], color=GREY, linewidth=1, label="calibrated")
    sizes.axhline(0, color=GREY, linewidth=1, linestyle=":", label="zero-effect predictor")
    sizes.set_xlabel("realised effect (mph)")
    sizes.set_ylabel("estimated effect (mph)")
    sizes.set_title("B0: recovery by effect size", fontsize=9)
    sizes.legend(frameon=False, fontsize=6, loc="lower right")
    null.axhline(0, color=GREY, linewidth=1)
    null.set_xticks([1, 2], ["ring 1", "ring 2"])
    null.set_xlim(0.5, 2.5)
    null.set_ylabel("estimated effect (mph), truth is zero")
    null.set_title("B1: effects estimated where none was injected", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def event_study_figure(trajectory, cohort, placebo, path):
    """Per ring of the undirected road graph: crash-minus-control speed change over the two
    hours before and the hour after. Before zero the curve is descriptive, since each
    window's level is those bins' own mean and the matching read them; the squares are the
    placebo of the arm whose matching never read the last three bins."""
    hops = sorted(trajectory["hop"].unique())
    figure, axes = plt.subplots(1, len(hops), figsize=(3.2 * len(hops), 3.2), squeeze=False)
    for axis, hop in zip(axes[0], hops, strict=True):
        axis.axhline(0, color=GREY, linewidth=1)
        axis.axvline(0, color=GREY, linewidth=1, linestyle=":")
        line = trajectory[trajectory["hop"] == hop].sort_values("minutes")
        axis.plot(line["minutes"], line["effect"], color=COLOURS[0], label="all events")
        axis.fill_between(
            line["minutes"],
            line["low"].astype(float),
            line["high"].astype(float),
            color=COLOURS[0],
            alpha=0.15,
            linewidth=0,
        )
        if cohort is not None:
            fixed = cohort[cohort["hop"] == hop].sort_values("minutes")
            axis.plot(
                fixed["minutes"], fixed["effect"], "--", color=COLOURS[1], label="fixed cohort"
            )
        held = placebo[placebo["hop"] == hop]
        axis.errorbar(
            held["minutes"] - held["minutes"].max(),
            held["effect"],
            yerr=[held["effect"] - held["low"], held["high"] - held["effect"]],
            fmt="s",
            markerfacecolor="none",
            color=COLOURS[2],
            capsize=2,
            label="held-out placebo",
        )
        axis.set_title("crash road" if hop == 0 else f"ring {hop}", fontsize=9)
        axis.set_xlabel("minutes from the crash (bin end)")
    axes[0][0].set_ylabel("speed change vs matched control (mph)")
    axes[0][0].legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def robustness_table(root, arms):
    """Whole-hour effect per ring for each event-study arm: the nominal event-level
    interval, block-bootstrap intervals by crash road and by week (two separate
    sensitivities), the effect without the crash bin, and the arm's mean placebo."""
    rows = []
    for arm in arms:
        hour = pd.read_csv(root / arm / "effect_uncertainty.csv")
        hour = hour[hour["minutes"].isna()]
        wide = hour.pivot(
            index=["hop", "effect"], columns="block", values=["blocks", "low", "high"]
        )
        wide.columns = [f"{stat}_{block}" for stat, block in wide.columns]
        later = pd.read_csv(root / arm / "effect_after_first_bin.csv").set_index("hop")["effect"]
        placebo = pd.read_csv(root / arm / "pre_trends.csv").groupby("hop")["effect"].mean()
        wide = wide.reset_index().join(later.rename("effect_after_first_bin"), on="hop")
        wide = wide.join(placebo.rename("placebo").round(3), on="hop")
        wide.insert(0, "arm", arm)
        rows.append(wide)
    return pd.concat(rows, ignore_index=True)


def collect(root, out, stages):
    """The result index, stacked tables and figures, built beside `out` and swapped in
    whole; if the swap fails the report that was there stays. An arm counts once its
    `.done` marker and its files exist and its cell table holds the rows it recorded. A
    table built from some of its arms is `partial`; a figure is drawn only from complete
    stages. Arms from two revisions or two preparations are never stacked or compared:
    the index then only says which arms carry which."""
    root, out = Path(root), Path(out)
    done = {p.name for p in (root / ".done").glob("*")}
    have, version = {}, {}
    for stage, (action, _, arms) in stages.items():
        have[stage] = []
        for task, arm in enumerate(arms if action != "report" else []):  # never itself
            folder = root / arm["name"]
            if f"{stage}-{task}" in done and all((folder / f).is_file() for f in FILES[action]):
                record = json.loads((folder / "summary.json").read_text())
                scored = folder / "cells.parquet"
                if scored.is_file() and pq.read_metadata(scored).num_rows != record["cells"]:
                    continue
                have[stage].append(arm["name"])
                version[arm["name"]] = f"code {record['code']}, data {record['data'][:12]}"

    building = out.with_name(out.name + ".building")
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir(parents=True)

    def publish(index):
        table = pd.DataFrame(index)
        table.to_csv(building / "result_index.csv", index=False)
        absent = [
            row["artifact"]
            for row in index
            if row["status"] in ("ready", "partial")
            and "." in row["artifact"]  # a file, not a count of arms
            and not (building / row["artifact"]).is_file()
        ]
        if absent:
            raise FileNotFoundError(f"the report lists {absent} and did not write them")
        previous = out.with_name(out.name + ".previous")
        shutil.rmtree(previous, ignore_errors=True)
        if out.exists():
            out.rename(previous)
        try:
            building.rename(out)
        except OSError:  # the last report stays published
            if previous.exists():
                previous.rename(out)
            raise
        shutil.rmtree(previous, ignore_errors=True)
        return table

    if len(set(version.values())) > 1:
        return publish(
            [
                {
                    "artifact": found,
                    "status": "incompatible",
                    "arms": " ".join(arm for arm, its in version.items() if its == found),
                }
                for found in sorted(set(version.values()))
            ]
        )

    index = []

    def finished(needed):
        names = [arm for stage in needed for arm in have[stage]]
        return names, sum(len(stages[stage][2]) for stage in needed)

    def note(artifact, names, total, figure=False):
        status = (
            "ready" if len(names) == total else "partial" if names and not figure else "missing"
        )
        index.append({"artifact": artifact, "status": status, "arms": f"{len(names)}/{total}"})

    studied = [stage for stage, (action, _, _) in stages.items() if action != "report"]
    note("study", *finished(studied))
    by_action = {}
    for stage in studied:
        by_action.setdefault(stages[stage][0], []).append(stage)
        note(f"{stage} arms", *finished([stage]))

    names, total = finished(by_action["forecast"])
    for name in ("forecast.csv", "recovery.csv", "synthetic_audit.csv"):
        note(name, names, total)
    if names:
        forecast = stacked(root, names, "results.csv")
        forecast.to_csv(building / "forecast.csv", index=False)
        error = forecast[["arm", "model", "mae"]].rename(columns={"mae": "forecast_mae"})
        recovery = stacked(root, names, "effect_recovery.csv").merge(
            error, on=["arm", "model"], how="left"
        )
        recovery.to_csv(building / "recovery.csv", index=False)
        metrics = arm_metrics(recovery)
        # every arm of one seed draws the same events and controls
        injected = stacked(root, names, "synthetic_audit.csv")
        injected = injected.drop_duplicates(["scenario", "seed", "estimator"])
        injected = injected.drop(columns=["arm", "training", *CARRIED[1:]])
        injected.to_csv(building / "synthetic_audit.csv", index=False)

    # Expanded against recent-only training at the same seed, once under the fixed-epoch
    # protocol, where more windows are also more updates, and once at equal updates.
    names, total = finished(EXPANSION)
    note("expansion.csv", names, total)
    if names:
        table = metrics[metrics["arm"].isin(names)]
        table = table[table["model"].isin(table.loc[table["training"] == "expanded", "model"])]
        pair = ["equal_updates", "model", "seed", "scenario"]
        table = paired(table, table["training"] == "recent", pair, "recent")
        spent = ["val_mae", "train_windows", "epochs", "updates", "examples", "fit_seconds"]
        cost = forecast[["arm", "model", *spent]]
        table.merge(cost, on=["arm", "model"]).to_csv(building / "expansion.csv", index=False)

    names, total = finished(GRAPHS)
    note("topology.csv", names, total)
    note("topology_summary.csv", names, total)
    note("fig_topology.png", names, total, figure=True)
    if names:
        table = metrics[metrics["arm"].isin(names)]
        pair = ["training", "model", "seed", "scenario"]
        table = paired(table, table["graph_ablation"] == "real", pair, "real")
        table.to_csv(building / "topology.csv", index=False)
        topology_summary(table).to_csv(building / "topology_summary.csv", index=False)
        if len(names) == total:
            topology_figure(table, building / "fig_topology.png")

    names, total = finished(HEADS)
    note("calibration.csv", names, total)
    note("fig_calibration.png", names, total, figure=True)
    if names:
        table = calibration_table(root, names)
        table.to_csv(building / "calibration.csv", index=False)
        if len(names) == total:
            calibration_figure(table, building / "fig_calibration.png")

    names, total = finished(by_action["event"])
    note("robustness.csv", names, total)
    note("effect_by_era.csv", names, total)
    if names:
        robustness_table(root, names).to_csv(building / "robustness.csv", index=False)
        by_era = stacked(root, names, "effect_by_era.csv")
        by_era.to_csv(building / "effect_by_era.csv", index=False)
    names, total = finished(["event", "sensitivity"])
    note("fig_event_study.png", names, total, figure=True)
    if len(names) == total:
        cohort = root / "event/effect_fixed_cohort.csv"
        event_study_figure(
            pd.read_csv(root / "event/pre_trajectory.csv"),
            pd.read_csv(cohort) if cohort.stat().st_size > 1 else None,  # empty: no fixed cohort
            pd.read_csv(root / "sensitivity/holdout-pretrend/pre_trends.csv"),
            building / "fig_event_study.png",
        )
    return publish(index)
