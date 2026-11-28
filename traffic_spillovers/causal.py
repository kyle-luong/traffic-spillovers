"""Effect estimators. Hop rings are exclusive, and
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
    """Per ring road and step, speed minus the window's pre-event level; `other_crash` marks
    another crash reported within `hops` in the post bins. `steps` are relative to the origin."""
    values, clean = reference.values.numpy(), reference.clean.numpy()
    history, horizon = reference.history, reference.horizon
    steps = np.arange(1, horizon + 1) if steps is None else steps
    rings = hop_rings(edge_index, reference.num_roads, hops)
    levels = stats[0]
    near_reports = None
    if reported is not None:
        near_reports = reported.astype(np.int32) @ neighbourhood(
            edge_index, reference.num_roads, hops
        )

    rows = []
    for event_id, road, origin in zip(
        frame["event_id"], frame["road"], frame["origin"], strict=True
    ):
        origin, road = int(origin), int(road)
        pre = slice(origin - history + 1, origin + 1)
        post = slice(origin + 1, origin + 1 + horizon)
        for hop in range(hops + 1):
            for other in rings[hop][road]:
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
                    hits[0] -= 1  # the index crash, reported in the first post bin
                    second = bool((hits > 0).any())
                rows.append((event_id, origin, other, hop, second))
    table = pd.DataFrame(rows, columns=["event_id", "origin", "road", "hop", "other_crash"])
    table = table.loc[table.index.repeat(len(steps))].reset_index(drop=True)
    step = np.tile(steps, len(rows))
    at = (table["origin"].to_numpy(np.int64), table["road"].to_numpy(np.int64))
    table["minutes"] = step * BIN_MINUTES
    table["observed"] = values[at[0] + step, at[1]].astype("float64")
    table["delta"] = table["observed"] - levels[at]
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


def event_study(
    reference,
    events,
    controls,
    edge_index,
    hops,
    stats,
    reported=None,
    steps=None,
    buses=None,
    placebo=False,
):
    """DiD cells, availability by arm, and cells without a control per hop. In a `placebo`
    the post bins precede the crash, so crash-arm roads must be clean there too."""
    crash_arm, crash_seen = arm_table(
        reference, events, edge_index, hops, stats, reported, placebo, steps, buses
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
    keys = ["event_id", "road", "hop", "minutes"]
    pooled = control_arm.groupby(keys, as_index=False).agg(control_delta=("delta", "mean"))
    merged = crash_arm.merge(pooled, on=keys, how="left", indicator=True)
    dropped = merged.loc[merged["_merge"] == "left_only"].groupby("hop").size().to_dict()
    merged = merged.loc[merged["_merge"] == "both"].drop(columns="_merge")
    merged["did"] = merged["delta"] - merged["control_delta"]
    availability = pd.concat(
        [crash_seen.assign(arm="crash"), control_seen.assign(arm="control")], ignore_index=True
    )
    return merged, availability, dropped


def summarise(did, by=("hop", "minutes")):
    """Event-clustered 95% intervals: cells are averaged within an event first."""
    by = list(by)
    per_event = did.groupby([*by, "event_id"], as_index=False)["did"].mean()
    rows = []
    for key, group in per_event.groupby(by):
        mean = float(group["did"].mean())
        half = 1.96 * float(group["did"].sem())
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "events": int(len(group)),
                "effect": mean,
                "low": mean - half,
                "high": mean + half,
            }
        )
    cells = did.groupby(by, as_index=False).agg(roads=("road", "nunique"), n=("did", "size"))
    table = pd.DataFrame(rows).merge(cells, on=by)
    return table[[*by, "events", "roads", "n", "effect", "low", "high"]]


def interval_sensitivity(did, events, draws, seed):
    """Nominal intervals beside block-bootstrap intervals resampling crash roads or
    calendar weeks. Rows without `minutes` are the whole hour."""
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
                        "low": float(low),
                        "high": float(high),
                    }
                )
            frames.append(pd.DataFrame(rows).merge(nominal[[*by, "effect"]], on=by))
    table = pd.concat(frames, ignore_index=True)
    return table[["hop", "minutes", "block", "blocks", "effect", "low", "high"]]


def fixed_cohort(did):
    """Events observed at every (hop, step)."""
    wanted = did.groupby(["hop", "minutes"]).ngroups
    seen = did.groupby("event_id")[["hop", "minutes"]].apply(
        lambda g: len(g.drop_duplicates()), include_groups=False
    )
    return did[did.event_id.isin(seen[seen == wanted].index)]


def pre_trends(reference, events, controls, edge_index, hops, leads):
    """Placebo DiD cells on the `leads` bins before each event."""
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
        placebo=True,
    )[0]


def pre_event_balance(events, controls, stats):
    """Per event, the crash road's pre-event level and trend and its controls' means."""
    frames = []
    for arm, frame in (("crash", events), ("control", controls)):
        at = (frame["origin"].to_numpy(), frame["road"].to_numpy())
        described = pd.DataFrame(
            {"event_id": frame["event_id"], "pre_level": stats[0][at], "pre_trend": stats[1][at]}
        )
        frames.append(described.groupby("event_id").mean().add_suffix(f"_{arm}"))
    return frames[0].join(frames[1]).reset_index()


def covariate_balance(balance):
    rows = []
    for name in ("pre_level", "pre_trend"):
        pairs = balance[[f"{name}_crash", f"{name}_control"]].dropna()
        a, b = pairs.iloc[:, 0], pairs.iloc[:, 1]
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        rows.append(
            {
                "feature": name,
                "crash_mean": float(a.mean()),
                "control_mean": float(b.mean()),
                "gap": float(a.mean() - b.mean()),
                "std_diff": float((a.mean() - b.mean()) / pooled) if pooled else None,
                "events": len(pairs),
            }
        )
    return pd.DataFrame(rows)


def placebo_corrected(event, control, events, controls):
    """Per step, each crash's mean residual minus its controls' mean residual, over crashes
    observed in both arms. Residual cells are by window; a control window may serve two crashes."""
    keys = ["origin", "road"]
    event = event.merge(events[[*keys, "crash_record_id"]], on=keys)
    control = control.merge(controls[[*keys, "crash_record_id"]], on=keys)
    rows = []
    for minutes in sorted(event.minutes.unique()):
        crash = event[event.minutes == minutes].groupby("crash_record_id")["effect"].mean()
        matched = control[control.minutes == minutes].groupby("crash_record_id")["effect"].mean()
        common = crash.index.intersection(matched.index)
        contrast = crash[common] - matched[common]
        half = 1.96 * float(contrast.sem())
        rows.append(
            {
                "minutes": int(minutes),
                "crash": float(crash[common].mean()),
                "control": float(matched[common].mean()),
                "effect": float(contrast.mean()),
                "low": float(contrast.mean() - half),
                "high": float(contrast.mean() + half),
                "events": int(len(common)),
                "n": int((event.minutes == minutes).sum()),
            }
        )
    return pd.DataFrame(rows)


def control_corrected(event, control, pairs):
    """Per-cell residual minus its matched controls' mean residual."""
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
    """SHA-256 of the sorted cells with their origin, ring and true effect."""
    rows = cells[[*CELL, "origin", "hop", "true_effect"]].sort_values([*CELL, "origin"])
    return hashlib.sha256(rows.to_csv(index=False, header=False).encode()).hexdigest()


def common_cells(cells, by):
    """The cells every `by` variant estimated, per scenario and seed."""
    variant = cells.groupby(by, sort=False).ngroup()
    have = variant.groupby([cells[name] for name in CELL]).transform("nunique")
    want = variant.groupby([cells["scenario"], cells["seed"]]).transform("nunique")
    return cells[have == want]


def recovery(cells, by):
    """Recovery per `by` group, which must fix scenario and seed. `_cell` weights cells
    equally, `_event` averages within an event first; `slope` regresses estimate on truth."""
    error = cells["estimated_effect"] - cells["true_effect"]
    cells = cells.assign(error=error, absolute=error.abs(), square=error**2)
    columns = ["true_effect", "estimated_effect", "error", "absolute"]
    events = cells.groupby([*by, "event_id"], observed=True)[columns].mean()
    rows = []
    for key, frame in cells.groupby(by, observed=True):
        event = events.loc[key]
        half = 1.96 * float(event["error"].sem())
        bias = float(event["error"].mean())
        spread = float(frame["true_effect"].var())
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "cells": len(frame),
                "events": len(event),
                "keys": cell_signature(frame),
                "true_event": float(event["true_effect"].mean()),
                "estimated_event": float(event["estimated_effect"].mean()),
                "bias_event": bias,
                "bias_event_low": bias - half,
                "bias_event_high": bias + half,
                "mae_event": float(event["absolute"].mean()),
                "bias_cell": float(frame["error"].mean()),
                "mae_cell": float(frame["absolute"].mean()),
                "rmse_cell": float(np.sqrt(frame["square"].mean())),
                "slope": float(frame["true_effect"].cov(frame["estimated_effect"])) / spread
                if spread > 0
                else None,
            }
        )
    return pd.DataFrame(rows)


def recovery_table(cells, truth):
    """Recovery of each (model, estimator) and a zero-effect predictor, pooled and by ring,
    step and size, on each estimator's own cells (`native`) and on the shared cells (`common`)."""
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
