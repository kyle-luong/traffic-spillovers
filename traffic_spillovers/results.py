"""Coverage, graph and support audits, the figures, and the result index."""

import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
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
#: what the manuscript reads from single arms, under the arm's directory
ARTIFACTS = (
    "audit/coverage_funnel.csv",
    "audit/monthly_coverage.csv",
    "audit/graph_audit.csv",
    "audit/exposure_support.csv",
    "forecast/seed42/results.csv",
    "forecast/seed42/effect_estimate.csv",
    "event/effect_by_hop.csv",
    "event/effect_fixed_cohort.csv",
    "event/effect_against_placebo.csv",
    "event/effect_uncertainty.csv",
    "event/effect_by_pre_speed.csv",
    "event/pre_trajectory.csv",
    "event/covariate_balance.csv",
    "event/availability.csv",
    "event/attrition.csv",
    "event/effect_duration.csv",
    "event/effect_excluding_overlaps.csv",
    "event/hop_effects.png",
    "event-nozero/effect_by_hop.csv",
    "sensitivity/holdout-pretrend/pre_trends.csv",
    "sensitivity/holdout-pretrend/covariate_balance.csv",
    "sensitivity/within-25m/availability.csv",
    "sensitivity/within-25m/effect_fixed_cohort.csv",
)
#: the stages each stacked table and figure is built from
MODEL = ("forecast", "graph-ablation", "relabelling", "topology", "treatment", "treatment-balanced")
GRAPHS = ("graph-ablation", "relabelling", "topology")
HEADS = ("treatment", "treatment-balanced")
EVENT = ("event", "event-nozero", "matching", "sensitivity")
CARRIED = (
    "seed",
    "graph_ablation",
    "graph_seed",
    "balance_exposure",
    "random_controls",
    "match_hops",
    "match_target",
    "holdout_pretrend",
    "crash_distance_m",
)
#: graph arms are compared with the road graph on these, all MAE in mph on common cells
COMPARED = (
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


def forecast_table(metrics):
    return pd.DataFrame(
        [
            {
                "model": name,
                "mae": m["mae"],
                "rmse": m["rmse"],
                **{f"mae_{k}min": v for k, v in m["mae_by_minutes"].items()},
            }
            for name, m in metrics.items()
        ]
    ).sort_values("mae")


def hop_effect_figure(summary, path):
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.axhline(0, color="#b9b8b2", linewidth=1)
    for i, (hop, group) in enumerate(summary.groupby("hop")):
        group = group.sort_values("minutes")
        axis.plot(
            group["minutes"],
            group["effect"],
            label=f"{int(hop)} hop" + ("s" if hop != 1 else ""),
            color=COLOURS[i],
            marker=MARKERS[i],
            markersize=5,
            linewidth=2,
        )
        if group[["low", "high"]].notna().all().all():
            axis.fill_between(
                group["minutes"],
                group["low"].astype(float),
                group["high"].astype(float),
                color=COLOURS[i],
                alpha=0.15,
                linewidth=0,
            )
    axis.set_xlabel("minutes after the crash (bin end)")
    axis.set_ylabel("speed change vs matched control (mph)")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def stacked(root, arms, name):
    """One per-arm table over the arms given, the arm and its settings as columns."""
    frames = []
    for arm in arms:
        settings = json.loads((root / arm / "summary.json").read_text())["settings"]
        frame = pd.read_csv(root / arm / name)
        frames.append(frame.assign(arm=arm, **{key: settings[key] for key in CARRIED}))
    return pd.concat(frames, ignore_index=True)


def topology_table(recovery):
    """One row per graph arm and scenario on the cells every estimator shares: held-out
    forecast error; `raw_*`, the forecaster's error on the effect cells (the raw
    residual's error is exactly that); `corrected_*`, the matched-corrected effect error
    overall and per ring. `_vs_real` subtracts the road graph's value at the same model,
    training seed and scenario, which is scored on the same cells."""
    keys = ["model", "graph_ablation", "graph_seed", "seed", "scenario"]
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
        .reindex(columns=[*keys, *COMPARED])
    )
    pooled = rows[(rows["group"] == "pooled") & (rows["estimator"] == "corrected")]
    table = table.merge(pooled[[*keys, "cells", "bias_cell"]], on=keys)
    pair = ["model", "seed", "scenario"]
    real = table.loc[table["graph_ablation"] == "real", [*pair, "cells", *COMPARED]]
    table = table.merge(real, on=pair, how="left", suffixes=("", "_real"))
    if (table["cells_real"].notna() & (table["cells"] != table["cells_real"])).any():
        raise ValueError("a graph arm and its road-graph pair were scored on different cells")
    for metric in COMPARED:
        table[f"{metric}_vs_real"] = table[metric] - table[f"{metric}_real"]
    return table.drop(columns="cells_real")


def topology_summary(table):
    """Per model, topology, scenario and metric. `sd_training` is the spread over training
    seeds on one graph, averaged over graph draws; `sd_graph` the spread over graph draws
    at one training seed, averaged over seeds, which only relabellings have. The runs are
    crossed, not independent, so neither is a standard error."""
    rows = []
    for (model, topology, scenario), runs in table.groupby(["model", "graph_ablation", "scenario"]):
        for metric in COMPARED:
            gap = runs[f"{metric}_vs_real"]
            rows.append(
                {
                    "model": model,
                    "graph_ablation": topology,
                    "scenario": scenario,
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
    seed, B0, same cells. A marker is one graph (ten relabellings), its bar the spread
    over training seeds, so the two sources of variation read separately."""
    runs = table[(table["model"] == "gcn") & (table["scenario"] == "B0")]
    graphs = {
        "none": "self-only",
        "permuted": "relabelled",
        "downstream": "downstream",
        "upstream": "upstream",
        "proximity": "proximity",
    }
    figure, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for axis, metric, label in zip(
        axes,
        ("forecast_mae", "corrected_mae_all"),
        ("Held-out forecast MAE", "Corrected effect MAE"),
        strict=True,
    ):
        axis.axhline(0, color=GREY, linewidth=1)
        for x, topology in enumerate(graphs):
            draws = runs[runs["graph_ablation"] == topology].groupby("graph_seed")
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
        road = runs.loc[runs["graph_ablation"] == "real", metric].mean()
        axis.set_title(f"{label} (road graph: {road:.2f} mph)", fontsize=9)
        axis.set_ylabel("difference from the road graph (mph)")
        axis.set_xticks(range(len(graphs)), graphs.values(), rotation=20)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def calibration_table(root, arms):
    """The exposure heads, original and exposure-balanced, beside the residual estimators
    and a zero-effect predictor, on the cells all of them share at each seed and scenario."""
    frames = []
    for arm in arms:
        cells = pd.read_parquet(root / arm / "cells.parquet")
        if arm.startswith("treatment-balanced"):
            cells["model"] += "-balanced"
        frames.append(cells)
    cells = pd.concat(frames, ignore_index=True)
    truth = cells.drop_duplicates(causal.CELL).drop(columns=["model", "estimator"])
    return causal.recovery_table(cells, truth.drop(columns="estimated_effect"))


def calibration_figure(table, path):
    """Left: mean estimated against mean realised effect per size bin under B0. Right: the
    estimate on rings whose true effect is zero under B1. Shared cells, mean over seeds,
    bars the spread over seeds; dashed is the exposure-balanced variant."""
    rows = table[table["support"] == "common"]
    series = (
        ("treatment_mlp", "exposure-head"),
        ("treatment_gcn", "exposure-head"),
        ("gcn", "corrected"),
        ("gcn", "corrected-matched"),
    )
    figure, (sizes, null) = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for position, (model, estimator) in enumerate(series):
        for balanced, style in (("", "-"), ("-balanced", "--")):
            chosen = rows[(rows["model"] == model + balanced) & (rows["estimator"] == estimator)]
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
                label=f"{model}{balanced} {estimator}",
                **look,
            )
            rings = chosen[(chosen["scenario"] == "B1-null") & (chosen["group"] == "hop")]
            rings = rings[rings["value"].astype(str) != "0"]
            rings = rings.groupby(rings["value"].astype(int))["estimated_event"]
            null.errorbar(
                rings.mean().index + (position + 0.5 * bool(balanced) - 1.75) * 0.1,
                rings.mean(),
                yerr=rings.std().fillna(0.0),
                linestyle="none",
                capsize=2,
                markerfacecolor="none" if balanced else None,
                **look,
            )
    low = min(sizes.get_xlim()[0], sizes.get_ylim()[0])
    sizes.plot([low, 0], [low, 0], color=GREY, linewidth=1, label="calibrated")
    sizes.axhline(0, color=GREY, linewidth=1, linestyle=":", label="zero-effect predictor")
    sizes.set_xlabel("realised effect (mph)")
    sizes.set_ylabel("estimated effect (mph)")
    sizes.set_title("B0: recovery by effect size", fontsize=9)
    sizes.legend(frameon=False, fontsize=6, loc="upper left")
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
    interval, block-bootstrap intervals by crash road and by week, and the arm's mean
    placebo over its pre-event lead bins."""
    rows = []
    for arm in arms:
        hour = pd.read_csv(root / arm / "effect_uncertainty.csv")
        hour = hour[hour["minutes"].isna()]
        wide = hour.pivot(
            index=["hop", "effect"], columns="block", values=["blocks", "low", "high"]
        )
        wide.columns = [f"{stat}_{block}" for stat, block in wide.columns]
        placebo = pd.read_csv(root / arm / "pre_trends.csv").groupby("hop")["effect"].mean()
        wide = wide.reset_index().join(placebo.rename("placebo").round(3), on="hop")
        wide.insert(0, "arm", arm)
        rows.append(wide)
    return pd.concat(rows, ignore_index=True)


def collect(root, out, stages):
    """The result index, stacked tables and figures, built beside `out` and swapped in
    whole. An arm counts once its `.done` marker and summary exist; a file a counted arm
    lacks is missing; a figure is drawn only from complete stages; summaries from two
    revisions or two preparations make everything incompatible."""
    root, out = Path(root), Path(out)
    done = {p.name for p in (root / ".done").glob("*")}
    good, provenance = set(), set()
    for stage, (_, _, arms) in stages.items():
        for task, arm in enumerate(arms):
            summary = root / arm["name"] / "summary.json"
            if f"{stage}-{task}" in done and summary.is_file():
                good.add(arm["name"])
                record = json.loads(summary.read_text())
                provenance.add(json.dumps([record["code"], record["data"]], sort_keys=True))

    index = []

    def note(artifact, ready, total):
        status = "ready" if ready == total else "partial" if ready else "missing"
        if len(provenance) > 1:
            status = "incompatible"
        index.append({"artifact": artifact, "status": status, "arms": f"{ready}/{total}"})

    def arms_with(needed, *files):
        names = [arm["name"] for stage in needed for arm in stages[stage][2]]
        have = [n for n in names if n in good and all((root / n / f).is_file() for f in files)]
        return have, len(names)

    building = out.with_name(out.name + ".building")
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir(parents=True)
    for relative in ARTIFACTS:
        note(relative, int(str(Path(relative).parent) in good and (root / relative).is_file()), 1)
    for stage in stages:
        if stage == "report":  # this stage, never done while it runs
            continue
        have, total = arms_with([stage])
        note(f"{stage} arms", len(have), total)

    scored = ("results.csv", "effect_recovery.csv", "control_balance.csv")
    have, total = arms_with(MODEL, *scored)
    if have:
        forecast = stacked(root, have, "results.csv")
        forecast.to_csv(building / "forecast.csv", index=False)
        error = forecast[["arm", "model", "mae"]].rename(columns={"mae": "forecast_mae"})
        recovery = stacked(root, have, "effect_recovery.csv").merge(
            error, on=["arm", "model"], how="left"
        )
        recovery.to_csv(building / "recovery.csv", index=False)
        controls = stacked(root, have, "control_balance.csv").drop(columns=["arm", *CARRIED[1:]])
        # every arm of one seed draws the same events and controls
        controls = controls.drop_duplicates(["scenario", "seed", "estimator"])
        controls.to_csv(building / "synthetic_controls.csv", index=False)
    for name in ("forecast.csv", "recovery.csv", "synthetic_controls.csv"):
        note(f"{out.name}/{name}", len(have), total)

    graphs, total = arms_with(GRAPHS, *scored)
    if graphs:
        table = topology_table(recovery[recovery["arm"].isin(graphs)])
        table.to_csv(building / "topology.csv", index=False)
        topology_summary(table).to_csv(building / "topology_summary.csv", index=False)
        if len(graphs) == total:
            topology_figure(table, building / "fig_topology.png")
    for name in ("topology.csv", "topology_summary.csv"):
        note(f"{out.name}/{name}", len(graphs), total)
    note(f"{out.name}/fig_topology.png", int(len(graphs) == total), 1)

    heads, total = arms_with(HEADS, "cells.parquet")
    if heads:
        table = calibration_table(root, heads)
        table.to_csv(building / "calibration.csv", index=False)
        if len(heads) == total:
            calibration_figure(table, building / "fig_calibration.png")
    note(f"{out.name}/calibration.csv", len(heads), total)
    note(f"{out.name}/fig_calibration.png", int(len(heads) == total), 1)

    have, total = arms_with(
        EVENT, "effect_against_placebo.csv", "effect_uncertainty.csv", "pre_trends.csv"
    )
    if have:
        placebo = stacked(root, have, "effect_against_placebo.csv")
        placebo.to_csv(building / "matching.csv", index=False)
        robustness_table(root, have).to_csv(building / "robustness.csv", index=False)
    for name in ("matching.csv", "robustness.csv"):
        note(f"{out.name}/{name}", len(have), total)
    pieces = [
        root / "event/pre_trajectory.csv",
        root / "event/effect_fixed_cohort.csv",
        root / "sensitivity/holdout-pretrend/pre_trends.csv",
    ]
    drawn = all(str(f.parent.relative_to(root)) in good and f.is_file() for f in pieces)
    if drawn:
        trajectory, cohort, placebo = pieces
        event_study_figure(
            pd.read_csv(trajectory),
            pd.read_csv(cohort) if cohort.stat().st_size > 1 else None,  # empty: no fixed cohort
            pd.read_csv(placebo),
            building / "fig_event_study.png",
        )
    note(f"{out.name}/fig_event_study.png", int(drawn), 1)

    table = pd.DataFrame(index)
    table.to_csv(building / "result_index.csv", index=False)
    shutil.rmtree(out, ignore_errors=True)
    building.rename(out)
    return table
