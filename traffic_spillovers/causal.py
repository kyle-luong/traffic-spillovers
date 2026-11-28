"""Effect estimators; hop rings are exclusive.
did = (crash road after - its pre level) - (control road after - its pre level)."""

import copy
import hashlib

import numpy as np
import pandas as pd

from traffic_spillovers.data import BIN_MINUTES
from traffic_spillovers.events import crash_index, pre_event_stats
from traffic_spillovers.graph import hop_rings, neighbourhood

CELL = ["scenario", "seed", "event_id", "road", "minutes"]


def reported_cells(crashes, times, segment_ids):
    bins, roads, on_grid = crash_index(crashes, times, segment_ids)
    cells = np.zeros((len(times), len(segment_ids)), dtype=bool)
    inside = on_grid & (bins >= 0)
    cells[bins[inside], roads[inside]] = True
    return cells


def arm_table(
    reference,
    frame,
    edge_index,
    hops,
    stats,
    reported=None,
    require_clean_post=False,
    steps=None,
    buses=None,
):
    """Speed minus the window's own pre-event level per ring road and step, for roads with
    a crash-free observed pre span; `other_crash` flags a second report within one hop.
    `steps` are bins relative to the origin, the horizon by default; zero and below are
    the pre-event bins the level itself was taken over. Beside it, per ring and step, how
    many eligible cells were observed, how many of those read exactly zero and, given the
    `[bins, roads]` bus counts, how many rested on one bus and the buses behind them all."""
    values, clean = reference.values.numpy(), reference.clean.numpy()
    history, horizon = reference.history, reference.horizon
    steps = np.arange(1, horizon + 1) if steps is None else steps
    rings = hop_rings(edge_index, reference.num_roads, hops)
    levels, trends = stats
    near_reports = None
    if reported is not None:
        near_reports = reported.astype(np.int32) @ neighbourhood(edge_index, reference.num_roads, 1)

    rows = []
    for event_id, road, origin in zip(
        frame["event_id"], frame["road"], frame["origin"], strict=True
    ):
        origin, road = int(origin), int(road)
        pre = slice(origin - history + 1, origin + 1)
        post = slice(origin + 1, origin + 1 + horizon)
        for hop in range(hops + 1):
            ring = rings[hop][road]
            if hop:
                ring = np.setdiff1d(ring, rings[hop - 1][road])
            for other in ring:
                other = int(other)
                if not clean[pre, other].all() or (
                    require_clean_post and not clean[post, other].all()
                ):
                    continue
                level = levels[origin, other]
                if not np.isfinite(level):
                    continue
                second = False
                if near_reports is not None:
                    hits = near_reports[post, other].copy()
                    if hop <= 1:  # the index crash's own report is the treatment
                        hits[0] -= 1
                    second = bool((hits > 0).any())
                rows.append((event_id, origin, other, hop, second))
    table = pd.DataFrame(rows, columns=["event_id", "origin", "road", "hop", "other_crash"])
    table = table.loc[table.index.repeat(len(steps))].reset_index(drop=True)
    step = np.tile(steps, len(rows))
    at = (table["origin"].to_numpy(np.int64), table["road"].to_numpy(np.int64))
    table["minutes"] = step * BIN_MINUTES
    table["observed"] = values[at[0] + step, at[1]].astype("float64")
    table["baseline"] = levels[at]
    table["trend"] = trends[at]
    table["delta"] = table["observed"] - table["baseline"]
    seen = np.isfinite(table["observed"])
    support = pd.DataFrame({"observed": seen, "zero_speed": table["observed"] == 0})
    if buses is not None:
        behind = buses[at[0] + step, at[1]]
        support["one_bus"] = seen & (behind == 1)
        support["buses"] = np.where(seen, behind, 0.0)
    counted = support.groupby([table["hop"], table["minutes"]])
    availability = counted.sum().assign(eligible=counted.size()).reset_index()
    table = table[seen].reset_index(drop=True)
    if table.empty:
        raise ValueError("no window has a ring road with a crash-free, observed pre-event span")
    return table, availability


def nearest_on_target(crash_arm, control_arm):
    """Per (event, ring road), the one control nearest on that road's own level and trend."""
    keys, stats = ["event_id", "road"], ["baseline", "trend"]
    target = crash_arm.groupby(keys, as_index=False)[stats].first()
    candidates = control_arm.groupby([*keys, "origin"], as_index=False)[stats].first()
    gap = candidates.merge(target, on=keys, suffixes=("", "_crash"))
    gap["distance"] = abs(gap.baseline - gap.baseline_crash) / max(
        float(crash_arm.baseline.std()), 1e-6
    )
    gap["distance"] += abs(gap.trend - gap.trend_crash) / max(float(crash_arm.trend.std()), 1e-6)
    best = gap.loc[gap.groupby(keys).distance.idxmin(), [*keys, "origin"]]
    return control_arm.merge(best, on=[*keys, "origin"])


def event_study(
    reference,
    events,
    controls,
    edge_index,
    hops,
    stats,
    reported=None,
    match_target=False,
    steps=None,
    buses=None,
):
    """DiD cells (controls averaged within the cell), availability by arm, drops per hop."""
    crash_arm, crash_seen = arm_table(
        reference, events, edge_index, hops, stats, reported, steps=steps, buses=buses
    )
    control_arm, control_seen = arm_table(
        reference,
        controls,
        edge_index,
        hops,
        stats,
        require_clean_post=True,
        steps=steps,
        buses=buses,
    )
    if match_target:
        control_arm = nearest_on_target(crash_arm, control_arm)
    keys = ["event_id", "road", "hop", "minutes"]
    pooled = control_arm.groupby(keys, as_index=False).agg(
        control_delta=("delta", "mean"), n_controls=("delta", "size")
    )
    merged = crash_arm.merge(pooled, on=keys, how="left", indicator=True)
    dropped = merged.loc[merged["_merge"] == "left_only"].groupby("hop").size().to_dict()
    merged = merged.loc[merged["_merge"] == "both"].drop(columns="_merge")
    merged["did"] = merged["delta"] - merged["control_delta"]
    availability = pd.concat(
        [crash_seen.assign(arm="crash"), control_seen.assign(arm="control")], ignore_index=True
    )
    return merged, availability, dropped


def summarise(did, by=("hop", "minutes")):
    """Per `by` group with event-clustered 95% intervals: cells are averaged within an
    event first, so `events` is the sample size, not `n`. `by=("hop",)` is the whole hour."""
    by = list(by)
    per_event = did.groupby([*by, "event_id"], as_index=False)["did"].mean()
    rows = []
    for key, group in per_event.groupby(by):
        mean = float(group["did"].mean())
        half = 1.96 * float(group["did"].sem()) if len(group) > 1 else float("nan")
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "events": int(len(group)),
                "effect": round(mean, 3),
                "low": round(mean - half, 3) if np.isfinite(half) else None,
                "high": round(mean + half, 3) if np.isfinite(half) else None,
            }
        )
    cells = did.groupby(by, as_index=False).agg(roads=("road", "nunique"), n=("did", "size"))
    table = pd.DataFrame(rows).merge(cells, on=by)
    return table[[*by, "events", "roads", "n", "effect", "low", "high"]]


def interval_sensitivity(did, events, draws, seed):
    """`summarise`'s nominal intervals (block `event`) beside percentile intervals from
    resampling whole blocks of events: every crash on one crash road, or every crash in
    one calendar week. Rows without `minutes` are the whole hour. The two are separate
    sensitivities to repeated-road and to shared-week dependence, not a joint two-way
    clustering, and neither identifies anything."""
    crash = events.set_index("event_id")
    blocks = {"road": crash["road"], "week": crash["crash_time"].dt.to_period("W")}
    rng = np.random.default_rng(seed)
    frames = []
    for by in (["hop"], ["hop", "minutes"]):
        nominal = summarise(did, by)
        frames.append(nominal.assign(block="event", blocks=nominal["events"]))
        per_event = did.groupby([*by, "event_id"], as_index=False)["did"].mean()
        for name, block in blocks.items():
            per_event["block"] = per_event["event_id"].map(block).to_numpy()
            rows = []
            for key, group in per_event.groupby(by):
                total = group.groupby("block")["did"].agg(["sum", "size"]).to_numpy()
                pick = rng.integers(0, len(total), (draws, len(total)))
                means = total[pick, 0].sum(axis=1) / total[pick, 1].sum(axis=1)
                low, high = np.percentile(means, [2.5, 97.5])
                rows.append(
                    {
                        **dict(zip(by, key, strict=True)),
                        "block": name,
                        "blocks": len(total),
                        "low": round(float(low), 3),
                        "high": round(float(high), 3),
                    }
                )
            frames.append(pd.DataFrame(rows).merge(nominal[[*by, "effect"]], on=by))
    table = pd.concat(frames, ignore_index=True)
    return table[["hop", "minutes", "block", "blocks", "effect", "low", "high"]]


def fixed_cohort(did):
    """Events observed at every (hop, step), so a distance profile is read on one event set."""
    wanted = did.groupby(["hop", "minutes"]).ngroups
    seen = did.groupby("event_id")[["hop", "minutes"]].apply(
        lambda g: len(g.drop_duplicates()), include_groups=False
    )
    return did[did.event_id.isin(seen[seen == wanted].index)]


def pre_trends(reference, events, controls, edge_index, hops, leads):
    """Placebo DiD cells on the `leads` bins before each event, from a shortened history."""
    shifted = copy.copy(reference)
    shifted.history, shifted.horizon = reference.history - leads, leads
    stats = pre_event_stats(reference.values.numpy(), shifted.history)
    return event_study(
        shifted,
        events.assign(origin=events["origin"] - leads),
        controls.assign(origin=controls["origin"] - leads),
        edge_index,
        hops,
        stats,
    )[0]


def pre_event_balance(events, controls, stats):
    """Per event: the crash road's pre-event level and trend, and its controls' means. The
    controls are the same road at other times, so static road attributes cannot differ."""
    frames = []
    for arm, frame in (("crash", events), ("control", controls)):
        at = (frame["origin"].to_numpy(), frame["road"].to_numpy())
        described = pd.DataFrame(
            {"event_id": frame["event_id"], "pre_level": stats[0][at], "pre_trend": stats[1][at]}
        )
        frames.append(described.groupby("event_id").mean().add_suffix(f"_{arm}"))
    return frames[0].join(frames[1]).reset_index()


def covariate_balance(balance):
    """Arm differences over events; read `gap` in mph against the effect, not `std_diff`
    against 0.1."""
    rows = []
    for name in ("pre_level", "pre_trend"):
        a, b = balance[f"{name}_crash"].dropna(), balance[f"{name}_control"].dropna()
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        rows.append(
            {
                "feature": name,
                "crash_mean": round(float(a.mean()), 3),
                "control_mean": round(float(b.mean()), 3),
                "gap": round(float(a.mean() - b.mean()), 3),
                "std_diff": round(float((a.mean() - b.mean()) / pooled), 3) if pooled else None,
                "n_crash": int(a.size),
                "n_control": int(b.size),
            }
        )
    return pd.DataFrame(rows)


def placebo_corrected(event, control):
    """Per step: each crash's mean residual minus its own controls' mean residual, over
    crashes observed in both arms; the interval is over those pairs."""
    rows = []
    for minutes in sorted(event.minutes.unique()):
        crash = event[event.minutes == minutes].groupby("crash_record_id")["effect"].mean()
        matched = control[control.minutes == minutes].groupby("crash_record_id")["effect"].mean()
        common = crash.index.intersection(matched.index)
        contrast = crash[common] - matched[common]
        half = 1.96 * float(contrast.sem()) if len(contrast) > 1 else float("nan")
        rows.append(
            {
                "minutes": int(minutes),
                "crash": round(float(crash[common].mean()), 3),
                "control": round(float(matched[common].mean()), 3),
                "effect": round(float(contrast.mean()), 3),
                "low": round(float(contrast.mean() - half), 3) if np.isfinite(half) else None,
                "high": round(float(contrast.mean() + half), 3) if np.isfinite(half) else None,
                "events": int(len(common)),
                "n": int((event.minutes == minutes).sum()),
            }
        )
    return pd.DataFrame(rows)


def control_corrected(event, control, pairs):
    """Per-cell residual minus its matched controls' mean residual; no control, no cell."""
    bias = (
        pairs.merge(control, on=["origin", "road"])
        .groupby(["event_id", "road", "minutes"], as_index=False)["effect"]
        .mean()
        .rename(columns={"effect": "bias"})
    )
    merged = event.merge(bias, on=["event_id", "road", "minutes"])
    merged["estimated"] = merged["effect"] - merged["bias"]
    return merged


def cell_signature(cells):
    """SHA-256 of the cells' identifying rows in sorted order: two tables give the same
    one exactly when they hold the same cells, whatever their row order."""
    rows = cells[[*CELL, "origin"]].sort_values([*CELL, "origin"])
    return hashlib.sha256(rows.to_csv(index=False, header=False).encode()).hexdigest()


def common_cells(cells, by):
    """The cells every `by` variant estimated, per scenario and seed: the exact intersection
    of event-road-step cells, so the variants are compared on one support."""
    variant = cells.groupby(by, sort=False).ngroup()
    have = variant.groupby([cells[name] for name in CELL]).transform("nunique")
    want = variant.groupby([cells["scenario"], cells["seed"]]).transform("nunique")
    return cells[have == want]


def recovery(cells, by):
    """Effect recovery per `by` group, which must hold one scenario and seed so an event is
    one event. `_cell` columns weight every cell equally; `_event` columns average within
    an event first, so an event with many ring roads counts once. `slope` regresses the
    estimate on the truth over cells: 1 is calibrated, 0 ignores the realised size.
    `keys` is the cells' signature, so two rows are comparable only when it agrees."""
    error = cells["estimated_effect"] - cells["true_effect"]
    cells = cells.assign(error=error, absolute=error.abs(), square=error**2)
    columns = ["true_effect", "estimated_effect", "error", "absolute"]
    events = cells.groupby([*by, "event_id"], observed=True)[columns].mean()
    rows = []
    for key, frame in cells.groupby(by, observed=True):
        event = events.loc[key]
        half = 1.96 * float(event["error"].sem()) if len(event) > 1 else float("nan")
        bias = float(event["error"].mean())
        spread = float(frame["true_effect"].var())
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "cells": len(frame),
                "events": len(event),
                "keys": cell_signature(frame),
                "true_event": round(float(event["true_effect"].mean()), 3),
                "estimated_event": round(float(event["estimated_effect"].mean()), 3),
                "bias_event": round(bias, 3),
                "bias_event_low": round(bias - half, 3) if np.isfinite(half) else None,
                "bias_event_high": round(bias + half, 3) if np.isfinite(half) else None,
                "mae_event": round(float(event["absolute"].mean()), 3),
                "bias_cell": round(float(frame["error"].mean()), 3),
                "mae_cell": round(float(frame["absolute"].mean()), 3),
                "rmse_cell": round(float(np.sqrt(frame["square"].mean())), 3),
                "slope": round(
                    float(frame["true_effect"].cov(frame["estimated_effect"])) / spread, 3
                )
                if spread > 0
                else None,
            }
        )
    return pd.DataFrame(rows)


def recovery_table(cells, truth):
    """Recovery of every (model, estimator) and of a zero-effect predictor, pooled and by
    ring, step and realised size, on each estimator's own cells (`native`) and on the
    cells all of them share (`common`)."""
    zero = truth.assign(model="zero", estimator="zero", estimated_effect=0.0)
    scored = pd.concat([cells, zero], ignore_index=True)
    scored["magnitude"] = pd.cut(
        -scored["true_effect"],
        [-np.inf, 0, 2, 5, np.inf],
        labels=["none", "0-2 mph", "2-5 mph", "over 5 mph"],
    )
    keys = ["scenario", "seed", "model", "estimator"]
    supports = {"native": scored, "common": common_cells(scored, ["model", "estimator"])}
    tables = []
    for support, frame in supports.items():
        tables.append(recovery(frame, keys).assign(group="pooled", value="all", support=support))
        for group in ("hop", "minutes", "magnitude"):
            table = recovery(frame, [*keys, group]).rename(columns={group: "value"})
            tables.append(table.assign(group=group, support=support))
    table = pd.concat(tables, ignore_index=True)
    lead = [*keys, "support", "group", "value"]
    return table[[*lead, *table.columns.drop(lead)]]
