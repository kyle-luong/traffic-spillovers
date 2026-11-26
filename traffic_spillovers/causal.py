"""Effect estimators and their diagnostics.

The matched event study fits nothing:

    did = (crash road after - its pre-crash level) - (control after - its pre level)

The first difference removes each road's speed level, the second whatever the
slot of the week does to every road alike. The residual estimator corrects a
forecaster's crash residual with the same forecaster's residual on matched
controls. Neither controls for weather, for why this road had a crash this hour,
or for a second crash on a neighbour, which is counted and reported instead.
Hop rings are exclusive: hop 0 is the crash road, hop 1 its neighbours.
"""

import copy

import numpy as np
import pandas as pd

from traffic_spillovers.data import BIN_MINUTES
from traffic_spillovers.events import crash_index, pre_event_stats
from traffic_spillovers.graph import hop_rings, neighbourhood

BALANCE_FEATURES = ("length_m", "degree", "betweenness")


def reported_cells(crashes, times, segment_ids):
    """`[bins, roads]` bool: where a crash was *reported*, no hop spread. `clean`
    cannot tell the index crash's wake from another crash; this can."""
    bins, roads, on_grid = crash_index(crashes, times, segment_ids)
    cells = np.zeros((len(times), len(segment_ids)), dtype=bool)
    inside = on_grid & (bins >= 0)
    cells[bins[inside], roads[inside]] = True
    return cells


def arm_table(reference, frame, edge_index, hops, reported=None, require_clean_post=False):
    """Observed speed minus each window's own pre-event level, per ring road.

    `frame` has `event_id`, `road` (the crash road, from which rings expand) and
    `origin`. A ring road needs a crash-free, observed pre-event span, or the
    first difference is meaningless. `require_clean_post` is for the control arm
    only: a control is vetted on the crash road, so a neighbour may carry a real
    crash; the event arm dirties its own post span by construction. That filter
    is one-sided and keeps the calmer control weeks, worth up to 0.02 mph.
    `other_crash` flags a second report within one hop of the ring road inside
    the post span, excluding the index crash, so both the available-case and the
    clean-cohort estimate can be reported. Also returns, by hop and step,
    eligible ring roads against observed targets: the missingness audit.
    """
    values, clean = reference.values.numpy(), reference.clean.numpy()
    history, horizon = reference.history, reference.horizon
    rings = hop_rings(edge_index, reference.num_roads, hops)
    levels, trends = pre_event_stats(values, history)
    near_reports = None
    if reported is not None:
        near_reports = reported.astype(np.int32) @ neighbourhood(edge_index, reference.num_roads, 1)

    rows = []
    eligible = np.zeros(hops + 1, dtype=np.int64)
    observed = np.zeros((hops + 1, horizon), dtype=np.int64)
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
                eligible[hop] += 1
                observed[hop] += np.isfinite(values[post, other])
                second = False
                if near_reports is not None:
                    hits = near_reports[post, other].copy()
                    if hop <= 1:  # the index crash's own report is the treatment, not a confound
                        hits[0] -= 1
                    second = bool((hits > 0).any())
                for step in range(horizon):
                    speed = values[origin + 1 + step, other]
                    if np.isfinite(speed):
                        rows.append(
                            {
                                "event_id": event_id,
                                "origin": origin,
                                "road": other,
                                "hop": hop,
                                "minutes": (step + 1) * BIN_MINUTES,
                                "observed": float(speed),
                                "baseline": float(level),
                                "trend": float(trends[origin, other]),
                                "delta": float(speed) - float(level),
                                "other_crash": second,
                            }
                        )
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError("no window has a ring road with a crash-free, observed pre-event span")
    availability = pd.DataFrame(
        {
            "hop": np.repeat(np.arange(hops + 1), horizon),
            "minutes": np.tile((np.arange(horizon) + 1) * BIN_MINUTES, hops + 1),
            "eligible": np.repeat(eligible, horizon),
            "observed": observed.ravel(),
        }
    )
    return table, availability


def nearest_on_target(crash_arm, control_arm):
    """Per (event, ring road), the one control closest on that road's own
    pre-event level and trend. The draw matches the crash road, so ring roads
    are matched on nothing; one control week cannot be closest for all of them."""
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


def event_study(reference, events, controls, edge_index, hops, reported=None, match_target=False):
    """Matched difference-in-differences per (event, road, step). Controls are
    averaged within each cell first, so an event with five controls does not
    outweigh one with two. Returns the cell table, the missingness audit by arm,
    and the crash cells dropped per hop for want of a surviving control."""
    crash_arm, crash_seen = arm_table(reference, events, edge_index, hops, reported)
    control_arm, control_seen = arm_table(
        reference, controls, edge_index, hops, require_clean_post=True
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


def summarise(did):
    """By hop and step with event-clustered 95% intervals: cells inside one event
    are correlated and numerous, so cells are averaged within an event first and
    `events`, not `n`, is the sample size."""
    per_event = did.groupby(["hop", "minutes", "event_id"], as_index=False)["did"].mean()
    rows = []
    for (hop, minutes), group in per_event.groupby(["hop", "minutes"]):
        cells = did[(did.hop == hop) & (did.minutes == minutes)]
        mean = float(group["did"].mean())
        half = 1.96 * float(group["did"].sem()) if len(group) > 1 else float("nan")
        rows.append(
            {
                "hop": int(hop),
                "minutes": int(minutes),
                "events": int(len(group)),
                "roads": int(cells.road.nunique()),
                "n": int(len(cells)),
                "effect": round(mean, 3),
                "low": round(mean - half, 3) if np.isfinite(half) else None,
                "high": round(mean + half, 3) if np.isfinite(half) else None,
            }
        )
    return pd.DataFrame(rows)


def effect_duration(summary):
    """Per hop, how many steps have an interval wholly below zero and whether the
    ring is still negative at the last step (censored). Read only after the
    placebo: a duration taken from intervals the placebo cannot clear describes
    the arms, not the crash."""
    rows = []
    for hop, group in summary.groupby("hop"):
        negative = group.loc[pd.to_numeric(group["high"], errors="coerce") < 0, "minutes"]
        last = int(negative.max()) if len(negative) else None
        rows.append(
            {
                "hop": int(hop),
                "steps_negative": int(len(negative)),
                "last_negative_minutes": last,
                "censored": last is not None and last == int(group["minutes"].max()),
            }
        )
    return pd.DataFrame(rows)


def against_placebo(effect, placebo):
    """The effect beside the placebo at the same hop and step. `placebo_share` is
    `|placebo| / |effect|` and nothing more: unbounded, above 1 when the placebo
    is larger, not a probability. A large share means the estimate cannot be
    separated from pre-existing divergence; it does not mean the effect is zero.
    `inf` where the effect rounds to zero, so that row is flagged, not blanked."""
    merged = effect.merge(
        placebo[["hop", "minutes", "effect"]].rename(columns={"effect": "placebo"}),
        on=["hop", "minutes"],
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        merged["placebo_share"] = (merged["placebo"].abs() / merged["effect"].abs()).round(2)
    return merged[["hop", "minutes", "effect", "low", "high", "placebo", "placebo_share", "events"]]


def fixed_cohort(did):
    """Events observed at every (hop, step): an available-case estimate can fade
    with distance purely because far rings are measured on a different set of
    events. Roads and controls still vary step by step."""
    wanted = did.groupby(["hop", "minutes"]).ngroups
    seen = did.groupby("event_id")[["hop", "minutes"]].apply(
        lambda g: len(g.drop_duplicates()), include_groups=False
    )
    return did[did.event_id.isin(seen[seen == wanted].index)]


def pre_trends(reference, events, controls, edge_index, hops, leads):
    """Placebo DiD on the bins before the event: shift every origin back `leads`
    bins and re-estimate. A sloped result says the arms were already diverging."""
    shifted = copy.copy(reference)
    shifted.history, shifted.horizon = reference.history - leads, leads
    did, _, _ = event_study(
        shifted,
        events.assign(origin=events["origin"] - leads),
        controls.assign(origin=controls["origin"] - leads),
        edge_index,
        hops,
    )
    return summarise(did)


def covariate_balance(reference, events, controls, segments, segment_ids):
    """Standardised differences between the arms on the crash road, controls
    averaged within event first so an event with five controls counts once. Do
    not read the usual "under 0.1" bar: a pre-trend gap of -0.23 mph against a
    pooled SD of 3.37 reports as -0.068 while the effect is 0.14 to 0.61 mph.
    Read `gap` in mph against the effect."""
    static = segments.set_index("segment_id").reindex(segment_ids)
    level, trend = pre_event_stats(reference.values.numpy(), reference.history)

    def describe(frame):
        rows = []
        for event_id, road, origin in zip(
            frame["event_id"], frame["road"], frame["origin"], strict=True
        ):
            row = {
                "event_id": event_id,
                "pre_level": float(level[origin, road]),
                "pre_trend": float(trend[origin, road]),
            }
            for name in BALANCE_FEATURES:
                row[name] = (
                    float(static[name].iloc[int(road)]) if name in static.columns else np.nan
                )
            rows.append(row)
        return pd.DataFrame(rows).groupby("event_id", as_index=False).mean(numeric_only=True)

    crash, control = describe(events), describe(controls)
    rows = []
    for name in ["pre_level", "pre_trend", *BALANCE_FEATURES]:
        a, b = crash[name].dropna(), control[name].dropna()
        if not a.size or not b.size:
            continue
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
    """Crash residual minus matched-control residual per horizon step, paired
    within crash: each crash's mean residual minus the mean residual of its own
    controls, over the crashes observed in both arms at that step. The interval
    is the spread of those paired contrasts, so `events` is the sample size. A
    crash whose controls are all unobserved at a step leaves that step rather
    than being differenced against other crashes' controls."""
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
    """Per-cell effect with the forecaster's bias on matched controls subtracted.
    A cell with no surviving control is dropped, not left uncorrected."""
    bias = (
        pairs.merge(control, on=["origin", "road"])
        .groupby(["event_id", "road", "minutes"], as_index=False)["effect"]
        .mean()
        .rename(columns={"effect": "bias"})
    )
    merged = event.merge(bias, on=["event_id", "road", "minutes"])
    merged["estimated"] = merged["effect"] - merged["bias"]
    return merged


def effect_recovery(estimate, truth):
    """Known-effect recovery pooled, per hop and per step. `true_mph`,
    `estimated_mph` and `bias_mph` are event-weighted so they compose exactly;
    the bias carries an event-clustered interval. `effect_mae`/`effect_rmse` are
    cell-level error sizes. This is effect error, never forecast error."""
    joined = estimate.merge(
        truth[["event_id", "road", "minutes", "hop", "true_effect"]],
        on=["event_id", "road", "minutes"],
        validate="1:1",
    )

    def row(frame, group, value):
        error = frame["estimated"] - frame["true_effect"]
        per_event = error.groupby(frame["event_id"]).mean()
        half = 1.96 * float(per_event.sem()) if len(per_event) > 1 else float("nan")
        by_event = frame.groupby("event_id")[["estimated", "true_effect"]].mean()
        bias = float(per_event.mean())
        return {
            "group": group,
            "value": value,
            "n": len(frame),
            "events": frame["event_id"].nunique(),
            "true_mph": round(float(by_event["true_effect"].mean()), 3),
            "estimated_mph": round(float(by_event["estimated"].mean()), 3),
            "bias_mph": round(bias, 3),
            "bias_low": round(bias - half, 3) if np.isfinite(half) else None,
            "bias_high": round(bias + half, 3) if np.isfinite(half) else None,
            "effect_mae": round(float(error.abs().mean()), 3),
            "effect_rmse": round(float(np.sqrt((error**2).mean())), 3),
        }

    rows = [row(joined, "pooled", "all")]
    rows += [row(g, "hop", int(k)) for k, g in joined.groupby("hop")]
    rows += [row(g, "minutes", int(k)) for k, g in joined.groupby("minutes")]
    return pd.DataFrame(rows)
