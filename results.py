"""Coverage diagnostics, the paper's figures, and the result index.

Nothing here computes an effect. It reports eligibility, joins the array stages
into one table per comparison, and records which file populates which
manuscript label. A stage that has not run is reported as **missing**, never
filled in: the paper reads its numbers from saved outputs only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from torch import Tensor

from data import local_time
from events import Windows, crash_index
from graph import hop_rings, neighbourhood

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  -- after the Agg backend is set

#: Validated categorical slots; markers carry identity too, so the low-contrast
#: hues are never colour-alone.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
MARKERS = ("o", "s", "^", "D", "v")
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
#: real first: it is the reference arm the other two are read against.
TOPOLOGIES = ("real", "none", "permuted")

#: manuscript label, what it is, and the file a stage writes it to.
ARTIFACTS = (
    ("tab:funnel", "crash-to-road selection funnel", "audit/coverage_funnel.csv"),
    ("tab:funnel", "monthly coverage and control supply", "audit/monthly_coverage.csv"),
    ("tab:forecast", "seven-model held-out forecast error", "main/results.csv"),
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
    ("tab:synthetic", "known-effect recovery, Benchmark 0", "benchmark/effect_recovery.csv"),
)


# --- coverage and eligibility -------------------------------------------


def coverage_funnel(
    audit: pd.DataFrame,
    data: Windows,
    segment_ids: np.ndarray,
    edge_index: Tensor,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """How many crashes survive each filter, with retention at every stage.

    The row that matters for sample size is the analysis sample. The two rows
    below it describe a stricter reference subset *within* it, so every stage is
    nested and the percentages compose. Reading the last row as the sample size
    is the mistake this layout exists to prevent: requiring every bin observed
    is far stricter than the estimator is, because a masked target simply
    contributes nothing to that bin.

    Stages one to four are counted from `audit`, the full crash table with a
    `match_status` per row. Counting them from the joined `crashes` table would
    mix two populations and report more survivors than the stage above.
    """
    matched = audit.loc[audit["match_status"] == "matched"].copy()
    matched["crash_time"] = pd.to_datetime(matched["crash_time"])
    matched = matched.loc[matched["segment_id"].notna()]
    matched["segment_id"] = matched["segment_id"].astype("int64")

    observed = np.isfinite(data.values.numpy())
    history, horizon = data.history, data.horizon
    reach = neighbourhood(edge_index, len(segment_ids), 1)

    bins, _, on_grid = crash_index(matched, data.times, segment_ids)
    in_grid = sum(
        1
        for crash_bin, known in zip(bins, on_grid, strict=True)
        if known
        and int(crash_bin) - 1 - history + 1 >= 0
        and int(crash_bin) - 1 + horizon < len(data.times)
    )

    # Counted over the analysis sample, so these stages nest inside it.
    complete = with_neighbours = 0
    for origin, road in zip(events["origin"], events["road"], strict=True):
        origin, road = int(origin), int(road)
        pre = observed[origin - history + 1 : origin + 1, road]
        post = observed[origin + 1 : origin + 1 + horizon, road]
        if not (pre.all() and post.all()):
            continue
        complete += 1
        others = [n for n in reach[road].indices if n != road]
        if others and observed[origin + 1 : origin + 1 + horizon, others].any():
            with_neighbours += 1

    stages = [
        ("crashes in the study period", len(audit)),
        ("with usable coordinates", int((audit.match_status != "invalid_coordinates").sum())),
        ("matched to a monitored segment", len(matched)),
        ("on a segment with speed data, window fits", in_grid),
        ("crash-free history and a control (analysis sample)", len(events)),
        ("of those, every pre and post bin observed", complete),
        ("and a connected road observed too", with_neighbours),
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


def neighbour_coverage(
    data: Windows, edge_index: Tensor, events: pd.DataFrame, hops: int = 2
) -> pd.DataFrame:
    """Can spillover be measured? Neighbour observability per hop, per event.

    Estimating how congestion spreads needs the neighbour observed across the
    bins the disruption would travel through, with a history to forecast it
    from. `full_trajectory` is the column that gates a spillover study. Rings
    are exclusive, so the 2-hop row describes roads two hops away and no nearer.
    """
    observed = np.isfinite(data.values.numpy())
    history, horizon = data.history, data.horizon
    reach = hop_rings(edge_index, data.num_roads, hops)

    rows = []
    for hop in range(1, hops + 1):
        counts = dict.fromkeys(("any", "half", "full", "trajectory", "in_graph", "usable"), 0)
        for origin, road in zip(events["origin"], events["road"], strict=True):
            origin, road = int(origin), int(road)
            ring = np.setdiff1d(reach[hop][road], reach[hop - 1][road])
            if not len(ring):
                continue
            counts["in_graph"] += 1
            post = observed[origin + 1 : origin + 1 + horizon][:, ring].sum(axis=0)
            has_history = observed[origin - history + 1 : origin + 1][:, ring].any(axis=0)
            counts["any"] += bool((post >= 1).any())
            counts["half"] += bool((post >= horizon / 2).any())
            counts["full"] += bool((post == horizon).any())
            usable = (post == horizon) & has_history
            counts["trajectory"] += bool(usable.any())
            counts["usable"] += int(usable.sum())
        rows.append(
            {
                "hop": hop,
                "events": len(events),
                "with_neighbour_in_graph": counts["in_graph"],
                "any_post_bin": counts["any"],
                "half_post_bins": counts["half"],
                "all_post_bins": counts["full"],
                "full_trajectory": counts["trajectory"],
                "usable_per_event": round(counts["usable"] / max(len(events), 1), 2),
            }
        )
    return pd.DataFrame(rows)


def monthly_coverage(
    data: Windows, crashes: pd.DataFrame, events: pd.DataFrame, controls: pd.DataFrame
) -> pd.DataFrame:
    """Coverage, crash matches and control supply, month by month.

    A study period is not uniformly usable, and control supply is the binding
    constraint on every matched estimate here: a month that cannot supply
    controls contributes crashes but no effects. `controls_per_event` is the
    column to read for that. Both crash columns are keyed on the crash time, so
    a row's crashes and its events are the same population, and crashes from
    before the grid's own span are excluded -- `processed_tables` keeps those
    deliberately so their wake can mask the first bins.
    """
    observed = np.isfinite(data.values.numpy())
    month = pd.PeriodIndex(local_time(data.times), freq="M")
    rows = []
    for period in month.unique():
        seen = observed[month == period]
        rows.append(
            {
                "month": period,
                "bins": int((month == period).sum()),
                "observed_pct": round(100 * float(seen.mean()), 1),
                "roads_observed": int(seen.any(axis=0).sum()),
            }
        )
    table = pd.DataFrame(rows).set_index("month").sort_index()

    # Every event has at least one control by construction, so a missing count
    # means the tables do not line up. Reporting it as zero control supply --
    # the one number this table exists for -- would be worse than raising.
    per_event = controls.groupby("crash_record_id").size()
    counts = events["crash_record_id"].map(per_event)
    if counts.isna().any():
        raise ValueError(
            f"{int(counts.isna().sum())} of {len(events)} events have no row in the control "
            "table; the crash ids do not line up, so control supply cannot be reported"
        )
    supply = (
        pd.DataFrame(
            {
                "month": pd.PeriodIndex(
                    local_time(pd.DatetimeIndex(events["crash_time"])), freq="M"
                ),
                "controls": counts.to_numpy(),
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
        "bins", "observed_pct", "roads_observed",
        "matched_crashes", "analysis_events", "controls_per_event",
    ]  # fmt: skip
    return table[order].reset_index().astype({"month": "string"})


def forecast_table(metrics: dict[str, dict]) -> pd.DataFrame:
    """The forecast leaderboard. It sorts by MAE, which is forecast accuracy on
    crash-free windows and says nothing about which model estimates crash
    effects better: lower prediction error is not evidence of lower causal bias.
    Only `gcn` against `mlp` and `stgcn` against `tgru` isolate the graph."""
    return pd.DataFrame(
        [
            {
                "model": name,
                "mae": values["mae"],
                "rmse": values["rmse"],
                **{f"mae_{k}min": v for k, v in values["mae_by_minutes"].items()},
            }
            for name, values in metrics.items()
        ]
    ).sort_values("mae")


# --- figures -------------------------------------------------------------


def _axes(width: float = 7.0, height: float = 4.0, columns: int = 1):
    figure, axes = plt.subplots(1, columns, figsize=(width, height), facecolor=SURFACE)
    for axis in np.atleast_1d(axes):
        axis.set_facecolor(SURFACE)
        axis.grid(True, color="#e6e5e1", linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(colors=MUTED, labelsize=9)
    return figure, axes


def _save(figure, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(figure)
    return path


def hop_effect_figure(summary: pd.DataFrame, path: Path) -> Path:
    """The figure the spillover question is answered with: if connectivity
    matters, hop 1 sits between hop 0 and zero, and hop 2 nearer still. Bands
    are event-clustered intervals, so they reflect the number of events and not
    the number of road-time cells."""
    figure, axis = _axes()
    axis.axhline(0, color="#b9b8b2", linewidth=1)
    for i, (hop, group) in enumerate(summary.groupby("hop")):
        group = group.sort_values("minutes")
        axis.plot(
            group["minutes"],
            group["effect"],
            label=f"{int(hop)} hop" + ("s" if hop != 1 else ""),
            color=SERIES[i % len(SERIES)],
            marker=MARKERS[i % len(MARKERS)],
            markersize=5,
            linewidth=2,
        )
        if {"low", "high"} <= set(group.columns) and group[["low", "high"]].notna().all().all():
            axis.fill_between(
                group["minutes"],
                group["low"].astype(float),
                group["high"].astype(float),
                color=SERIES[i % len(SERIES)],
                alpha=0.15,
                linewidth=0,
            )
    axis.set_title(
        "Matched event-study effect by road distance", color=INK, fontsize=11, loc="left"
    )
    axis.set_xlabel("minutes after the crash (bin end)", color=MUTED, fontsize=9)
    axis.set_ylabel("speed change vs matched control (mph)", color=MUTED, fontsize=9)
    axis.legend(frameon=False, labelcolor=INK, fontsize=9)
    return _save(figure, path)


def ablation_figure(table: pd.DataFrame, path: Path) -> Path:
    """Forecast error beside known-effect recovery: the pair RQ2 turns on.

    A model can win one and lose the other, which is why they are two panels
    and not one ranking. Error bars are the spread across training seeds, which
    is not sampling uncertainty.
    """
    figure, axes = _axes(width=7.0, height=3.2, columns=2)
    for axis, column, label in zip(
        axes,
        ("forecast_mae", "effect_mae"),
        ("Forecast MAE (mph)", "Effect MAE (mph)"),
        strict=True,
    ):
        shown = table.dropna(subset=[column])
        for marker, (model, group) in zip(MARKERS, shown.groupby("model"), strict=False):
            spread = group.groupby("topology")[column].agg(["mean", "std", "size"])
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
        axis.set_ylabel(label, color=MUTED, fontsize=9)
        axis.set_xlabel("message-passing topology", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, labelcolor=INK, fontsize=7)
    return _save(figure, path)


# --- aggregation ---------------------------------------------------------


def ablation_table(run: Path) -> pd.DataFrame:
    """One row per (architecture, topology, seed) with both error kinds."""
    rows = []
    for arm in sorted(Path(run).glob("graph-ablation/*/summary.json")):
        settings = json.loads(arm.read_text())["settings"]
        forecast = pd.read_csv(arm.parent / "forecast.csv")
        recovery = pd.read_csv(arm.parent / "effect_recovery.csv")
        pooled = recovery.loc[(recovery.estimator == "corrected") & (recovery.group == "pooled")]
        for model in forecast.model:
            hit = pooled.loc[pooled.model == model]
            rows.append(
                {
                    "model": model,
                    "topology": settings["graph_ablation"],
                    "seed": int(settings["seed"]),
                    "forecast_mae": float(forecast.loc[forecast.model == model, "mae"].iloc[0]),
                    "effect_mae": float(hit.effect_mae.iloc[0]) if len(hit) else None,
                    "effect_bias": float(hit.bias_mph.iloc[0]) if len(hit) else None,
                }
            )
    frame = pd.DataFrame(rows)
    if not len(frame):
        return frame
    return frame.sort_values(["model", "topology", "seed"], ignore_index=True)


def treatment_table(run: Path) -> pd.DataFrame:
    """Exposure-conditioned arms beside the residual estimator they are tested
    against, scored on the same injected interventions."""
    rows = []
    for arm in sorted(Path(run).glob("treatment/*/effect_recovery.csv")):
        recovery = pd.read_csv(arm)
        forecast = pd.read_csv(arm.parent / "forecast.csv")
        seed = json.loads((arm.parent / "summary.json").read_text())["settings"]["seed"]
        pooled = recovery.loc[recovery.group == "pooled"]
        for model in forecast.model:
            hit = pooled.loc[pooled.model == model]
            rows.append(
                {
                    "model": model,
                    "estimator": hit.estimator.iloc[0] if len(hit) else None,
                    "seed": int(seed),
                    "forecast_mae": float(forecast.loc[forecast.model == model, "mae"].iloc[0]),
                    "effect_mae": float(hit.effect_mae.iloc[0]) if len(hit) else None,
                }
            )
    frame = pd.DataFrame(rows)
    return frame.sort_values(["model", "seed"], ignore_index=True) if len(frame) else frame


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def collect(run: Path, out: Path) -> pd.DataFrame:
    """Copy the paper's tables into `out` and index them by manuscript label.

    An absent or empty source is indexed as `missing`. Never substitute, never
    fill a pending table with expected values.
    """
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for label, description, relative in ARTIFACTS:
        source = run / relative
        present = source.is_file() and source.stat().st_size > 0
        rows = 0
        if present:
            frame = pd.read_csv(source)
            rows = len(frame)
            frame.to_csv(out / relative.replace("/", "__"), index=False)
        index.append(
            {
                "manuscript": label,
                "description": description,
                "source": str(source),
                "status": "ready" if present else "missing",
                "rows": rows,
                "sha256": _digest(source) if present else "",
            }
        )

    for name, builder, label, description in (
        ("graph_ablation.csv", ablation_table, "tab:causalmodels", "real/self-only/rewired arms"),
        ("treatment.csv", treatment_table, "tab:causalmodels", "exposure-conditioned arms"),
    ):
        frame = builder(run)
        target = out / name
        if len(frame):
            frame.to_csv(target, index=False)
            if name == "graph_ablation.csv":
                ablation_figure(frame, out / "fig_ablation.png")
        index.append(
            {
                "manuscript": label,
                "description": description,
                "source": str(target),
                "status": "ready" if len(frame) else "missing",
                "rows": len(frame),
                "sha256": _digest(target) if len(frame) else "",
            }
        )

    table = pd.DataFrame(index)
    table.to_csv(out / "result_index.csv", index=False)
    done = sorted(p.name for p in (run / ".done").glob("*")) if (run / ".done").is_dir() else []
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": pd.Timestamp.now("UTC").isoformat(),
                "run": str(run),
                "completed_stages": done,
                "ready": int((table.status == "ready").sum()),
                "missing": sorted(table.loc[table.status == "missing", "source"]),
            },
            indent=2,
        )
        + "\n"
    )
    return table


def write_event_tables(out: Path, frames: dict[str, pd.DataFrame]) -> None:
    """Every table the event study contributes to the paper, plus its figure."""
    out = Path(out)
    for name, frame in frames.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    hop_effect_figure(frames["effect_by_hop"], out / "hop_effects.png")


def write_benchmark_tables(
    out: Path,
    recovery: list[pd.DataFrame],
    forecast: dict[str, dict],
    truth: pd.DataFrame,
    events: pd.DataFrame,
    pairs: pd.DataFrame,
) -> None:
    """Known-effect recovery, forecast error in its own table, and the truth."""
    out = Path(out)
    table = pd.concat(recovery, ignore_index=True)
    order = ["model", "estimator", "group", "value"]
    table[order + [c for c in table.columns if c not in order]].to_csv(
        out / "effect_recovery.csv", index=False
    )
    pd.DataFrame(
        [
            {"model": name, **{k: v for k, v in metrics.items() if k != "mae_by_minutes"}}
            for name, metrics in forecast.items()
        ]
    ).sort_values("mae").to_csv(out / "forecast.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    events.to_csv(out / "events.csv", index=False)
    pairs.to_csv(out / "controls.csv", index=False)
