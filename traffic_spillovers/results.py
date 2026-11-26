"""Coverage tables, the two paper figures, and the result index."""

import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from traffic_spillovers.data import file_digest, local_time
from traffic_spillovers.events import crash_index
from traffic_spillovers.graph import neighbourhood

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
MARKERS = ("o", "s", "^", "D", "v")
TOPOLOGIES = ("real", "none", "permuted")

#: manuscript label, description, and the file one arm writes.
ARTIFACTS = (
    ("tab:funnel", "crash-to-road selection funnel", "audit/coverage_funnel.csv"),
    ("tab:funnel", "monthly coverage and control supply", "audit/monthly_coverage.csv"),
    ("tab:forecast", "seven-model held-out forecast error", "forecast/seed42/results.csv"),
    (
        "tab:diagnostics",
        "paired residual effect on real crashes",
        "forecast/seed42/effect_estimate.csv",
    ),
    ("fig:eventcurves", "0/1/2-hop effects, available case", "event/effect_by_hop.csv"),
    ("fig:eventcurves", "fixed-event cohort", "event/effect_fixed_cohort.csv"),
    ("tab:diagnostics", "effect beside the pre-trend placebo", "event/effect_against_placebo.csv"),
    ("tab:diagnostics", "pre-event covariate balance", "event/covariate_balance.csv"),
    ("tab:diagnostics", "speed availability by arm, hop and step", "event/availability.csv"),
    ("tab:diagnostics", "cells dropped for want of a control", "event/attrition.csv"),
    ("tab:diagnostics", "how long each ring stays negative", "event/effect_duration.csv"),
    (
        "tab:diagnostics",
        "effect excluding overlapping crashes",
        "event/effect_excluding_overlaps.csv",
    ),
    ("tab:diagnostics", "zero-speed sensitivity, event study", "event-nozero/effect_by_hop.csv"),
)
#: manuscript label, description, and the multi-arm stage stacked into one table.
STACKED = (
    ("tab:synthetic", "known-effect recovery, Benchmarks 0-3 by seed", "forecast"),
    ("tab:causalmodels", "real/self-only/rewired arms", "graph-ablation"),
    ("tab:causalmodels", "exposure-conditioned arms", "treatment"),
    ("fig:eventcurves", "matching-rule sensitivity", "matching"),
)
CARRIED = ("seed", "graph_ablation", "random_controls", "match_hops", "match_target")


def coverage_funnel(audit, data, segment_ids, edge_index, events):
    """Crashes surviving each filter; the two rows below the analysis sample are a
    stricter subset within it, nested so the percentages compose."""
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
    """Coverage, matched crashes and control supply by local calendar month."""
    observed = np.isfinite(data.values.numpy())
    month = pd.PeriodIndex(local_time(data.times), freq="M")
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
                "month": pd.PeriodIndex(
                    local_time(pd.DatetimeIndex(events["crash_time"])), freq="M"
                ),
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
        pd.PeriodIndex(local_time(inside), freq="M").value_counts().reindex(table.index).fillna(0)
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


def _save(figure, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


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
    return _save(figure, path)


def ablation_figure(table, path):
    """Forecast error beside known-effect recovery across topologies; error bars
    are training-seed spread, not sampling uncertainty."""
    figure, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    for axis, column, label in zip(
        axes,
        ("forecast_mae", "effect_mae"),
        ("Forecast MAE (mph)", "Effect MAE (mph)"),
        strict=True,
    ):
        for marker, (model, group) in zip(MARKERS, table.groupby("model"), strict=False):
            spread = group.groupby("graph_ablation")[column].agg(["mean", "std", "size"])
            spread = spread.reindex([t for t in TOPOLOGIES if t in spread.index])
            axis.errorbar(
                range(len(spread)),
                spread["mean"],
                yerr=spread["std"].fillna(0.0),
                marker=marker,
                capsize=3,
                label=f"{model} (n={int(spread['size'].max())})",
            )
            axis.set_xticks(range(len(spread)), spread.index)
        axis.set_ylabel(label)
        axis.set_xlabel("message-passing topology")
    axes[0].legend(frameon=False, fontsize=7)
    return _save(figure, path)


def stack(run, stage, arms):
    """One table over a stage's finished arms: the placebo check for matching arms,
    otherwise pooled recovery joined to forecast error, with arm settings as columns."""
    rows = []
    for arm in arms:
        folder = run / arm
        settings = json.loads((folder / "summary.json").read_text())["settings"]
        carried = {k: settings[k] for k in CARRIED if k in settings}
        if stage == "matching":
            rows.append(
                pd.read_csv(folder / "effect_against_placebo.csv").assign(**carried, arm=arm)
            )
            continue
        recovery = pd.read_csv(folder / "effect_recovery.csv")
        forecast = pd.read_csv(folder / "results.csv").set_index("model")["mae"]
        pooled = recovery[
            (recovery.group == "pooled") & recovery.estimator.isin(["corrected", "exposure-head"])
        ]
        rows.append(pooled.assign(forecast_mae=pooled.model.map(forecast), **carried, arm=arm))
    return pd.concat(rows, ignore_index=True)


def collect(run, out, stages):
    """Result index and stacked paper tables, built beside `out` and swapped in whole.
    An arm is good when `.done`, not `.failed`, with a summary; an artifact is ready
    when its arm is good and the file exists; mixed provenance marks all incompatible."""
    run, out = Path(run), Path(out)
    done = {p.name for p in (run / ".done").glob("*")}
    failed = {p.name for p in (run / ".failed").glob("*")}
    arm_status, good, provenance = {}, {}, set()
    for stage, (_, _, arms) in stages.items():
        good[stage] = []
        for task, arm in enumerate(arms):
            marker, summary = f"{stage}-{task}", run / arm["name"] / "summary.json"
            if marker in failed:
                arm_status[arm["name"]] = "failed"
            elif marker in done and summary.is_file():
                arm_status[arm["name"]] = "ready"
                good[stage].append(arm["name"])
                record = json.loads(summary.read_text())
                provenance.add((record["code"], json.dumps(record["data"]["tables"])))
            else:
                arm_status[arm["name"]] = "missing"
    if len(provenance) > 1:
        arm_status = dict.fromkeys(arm_status, "incompatible")

    def stage_status(stage):
        statuses = {arm_status[a["name"]] for a in stages[stage][2]}
        if statuses == {"ready"}:
            return "ready"
        if "incompatible" in statuses:
            return "incompatible"
        if "failed" in statuses:
            return "failed"
        return "partial" if "ready" in statuses else "missing"

    building = out.with_name(out.name + ".building")
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir(parents=True)
    index = []
    for label, description, relative in ARTIFACTS:
        source = run / relative
        status = arm_status[str(Path(relative).parent)]
        if status == "ready" and not source.is_file():
            status = "missing"  # a marker without its output is not a result
        index.append(
            {
                "manuscript": label,
                "description": description,
                "status": status,
                "source": str(source),
                "rows": len(pd.read_csv(source)) if status == "ready" else 0,
                "sha256": file_digest(source) if status == "ready" else "",
            }
        )
    for label, description, stage in STACKED:
        status = stage_status(stage)
        frame = stack(run, stage, good[stage]) if good[stage] else pd.DataFrame()
        target = building / f"{stage.replace('-', '_')}.csv"
        if len(frame):
            frame.to_csv(target, index=False)
        if stage == "graph-ablation" and status == "ready":
            ablation_figure(frame, building / "fig_ablation.png")
        index.append(
            {
                "manuscript": label,
                "description": description,
                "status": status,
                "source": str(out / target.name),
                "rows": len(frame),
                "sha256": file_digest(target) if len(frame) else "",
            }
        )
    table = pd.DataFrame(index)
    table.to_csv(building / "result_index.csv", index=False)
    shutil.rmtree(out, ignore_errors=True)
    building.rename(out)
    return table
