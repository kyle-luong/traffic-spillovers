"""Effect estimators and their diagnostics.

Two estimators live here. The matched event study uses no forecaster at all:

    did = (crash road after - its own pre-crash level)
        - (matched control after - its own pre-control level)

The first difference removes each road's speed level, the second removes
whatever the slot of the week does to every road alike. Nothing is fitted, so
nothing can leak: it is the interpretable baseline the graph models have to
beat, and a check on them. The second estimator corrects a forecaster's
residual with the same forecaster's bias measured on matched control windows.

Neither makes an estimate causal. They control for the road's own level, the
slot of the week and road identity. They do not control for weather, for why
this road had a crash and the control week did not, or for a second crash
arriving on a neighbour -- which is counted and reported rather than assumed
away. Hop rings are exclusive: hop 0 is the crash road, hop 1 the roads
adjacent to it and no nearer.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from torch import Tensor

from data import BIN_MINUTES
from events import Windows, crash_index, pre_event_stats
from graph import hop_rings, neighbourhood


def reported_cells(
    crashes: pd.DataFrame, times: pd.DatetimeIndex, segment_ids: np.ndarray
) -> np.ndarray:
    """`[bins, roads]` bool: where a crash was *reported*, with no hop spread.

    `Windows.clean` marks everything a crash contaminates, including the index
    crash's own wake, so it cannot distinguish "this crash" from "another". This
    marks only report sites, which is what identifies a second crash landing on
    a neighbour road inside the window.
    """
    bins, roads, on_grid = crash_index(crashes, times, segment_ids)
    cells = np.zeros((len(times), len(segment_ids)), dtype=bool)
    inside = on_grid & (bins >= 0)
    cells[bins[inside], roads[inside]] = True
    return cells


def arm_table(
    reference: Windows,
    frame: pd.DataFrame,
    edge_index: Tensor,
    hops: int = 2,
    reported: np.ndarray | None = None,
    require_clean_post: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Observed speed minus each window's own pre-event baseline, per ring road.

    `frame` needs `event_id`, `road` and `origin`; `road` is the crash road and
    the rings expand from it, so a control window inherits the rings of the
    event it was matched to.

    A ring road is skipped unless its pre-event span is crash-free and has at
    least one observed speed: a depressed or empty baseline makes the first
    difference meaningless. `require_clean_post` additionally demands a
    crash-free post span, which is what the control arm needs -- a control is
    vetted only on the crash road, so a neighbour of it may carry a real crash.
    The event arm must not use it, because the index crash dirties its own post
    span by construction. That asymmetry is one-sided and keeps the calmer
    control weeks, worth up to 0.02 mph, and the pre-trend placebo is silent on
    it because the two runs are filtered differently.

    With `reported`, `other_crash` flags rows whose post span contains a crash
    reported on that road **or any road adjacent to it**, excluding the index
    crash. It is returned as a column so a caller can report both the
    available-case and the clean-cohort estimate rather than silently choosing.

    Returns the per-cell table and, by hop and step, eligible ring roads against
    observed targets: the missingness audit.
    """
    values = reference.values.numpy()
    clean = reference.clean.numpy()
    history, horizon = reference.history, reference.horizon
    rings = hop_rings(edge_index, reference.num_roads, hops)
    levels, trends = pre_event_stats(values, history)
    # Reports within one hop of each road, counted so the index crash's own
    # report can be subtracted exactly rather than masking a genuine second one.
    near_reports = None
    if reported is not None:
        near_reports = reported.astype(np.int32) @ neighbourhood(edge_index, reference.num_roads, 1)

    rows: list[dict] = []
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
                if not clean[pre, other].all():
                    continue
                if require_clean_post and not clean[post, other].all():
                    continue
                level = levels[origin, other]
                if not np.isfinite(level):
                    continue
                eligible[hop] += 1
                observed[hop] += np.isfinite(values[post, other])
                second = False
                if near_reports is not None:
                    hits = near_reports[post, other].copy()
                    if hop <= 1:
                        # The index crash sits within one hop of its own road and
                        # its immediate neighbours, in the window's first bin.
                        # That one is the treatment, not a confound.
                        hits[0] -= 1
                    second = bool((hits > 0).any())
                for step in range(horizon):
                    speed = values[origin + 1 + step, other]
                    if not np.isfinite(speed):
                        continue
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


def nearest_on_target(crash_arm: pd.DataFrame, control_arm: pd.DataFrame) -> pd.DataFrame:
    """Keep, per (event, ring road), the control closest on that road's own
    pre-event level and trend.

    The draw in `event_datasets` matches the crash road, so the ring roads the
    hop effects are measured on are matched on nothing, and one control week
    cannot be closest for all of them at once.
    """
    keys = ["event_id", "road"]
    stats = ["baseline", "trend"]
    target = crash_arm.groupby(keys, as_index=False)[stats].first()
    candidates = control_arm.groupby([*keys, "origin"], as_index=False)[stats].first()
    gap = candidates.merge(target, on=keys, suffixes=("", "_crash"))
    level_scale = max(float(crash_arm.baseline.std()), 1e-6)
    trend_scale = max(float(crash_arm.trend.std()), 1e-6)
    gap["distance"] = (
        abs(gap.baseline - gap.baseline_crash) / level_scale
        + abs(gap.trend - gap.trend_crash) / trend_scale
    )
    best = gap.loc[gap.groupby(keys).distance.idxmin(), [*keys, "origin"]]
    return control_arm.merge(best, on=[*keys, "origin"])


def event_study(
    reference: Windows,
    events: pd.DataFrame,
    controls: pd.DataFrame,
    edge_index: Tensor,
    hops: int = 2,
    reported: np.ndarray | None = None,
    match_target: bool = False,
) -> pd.DataFrame:
    """Matched difference-in-differences, one row per (event, road, step).

    Controls are averaged within each (event, road, step) before differencing,
    so an event with five controls does not outweigh one with two. No `reported`
    for the control arm: `require_clean_post` already rejects any road whose post
    span is dirty, and a reported crash always sits inside that mask.
    """
    crash_arm, crash_seen = arm_table(reference, events, edge_index, hops, reported)
    control_arm, control_seen = arm_table(
        reference, controls, edge_index, hops, require_clean_post=True
    )
    if match_target:
        control_arm = nearest_on_target(crash_arm, control_arm)
    pooled = control_arm.groupby(["event_id", "road", "hop", "minutes"], as_index=False).agg(
        control_delta=("delta", "mean"), n_controls=("delta", "size")
    )
    keys = ["event_id", "road", "hop", "minutes"]
    merged = crash_arm.merge(pooled, on=keys, how="left", indicator=True)
    # A crash cell whose control did not survive is dropped, and the loss is
    # hop-dependent, so count it rather than letting the distance profile be
    # read across slightly different samples per ring.
    merged.attrs["dropped_by_hop"] = (
        merged.loc[merged["_merge"] == "left_only"].groupby("hop").size().to_dict()
    )
    merged = merged.loc[merged["_merge"] == "both"].drop(columns="_merge")
    merged["did"] = merged["delta"] - merged["control_delta"]
    # Records, not a frame: pandas carries `attrs` through merges and compares
    # the values, which is ambiguous for a DataFrame.
    merged.attrs["availability"] = pd.concat(
        [crash_seen.assign(arm="crash"), control_seen.assign(arm="control")], ignore_index=True
    ).to_dict("records")
    return merged


def summarise(did: pd.DataFrame, column: str = "did") -> pd.DataFrame:
    """By hop ring and horizon step, with **event-clustered** 95% intervals.

    Road-time cells inside one event are correlated and numerous, so treating
    them as independent would shrink the interval by roughly the square root of
    that count and manufacture significance. Cells are averaged within an event
    first, so `events` is the real sample size, not `n`.
    """
    per_event = did.groupby(["hop", "minutes", "event_id"], as_index=False)[column].mean()
    rows = []
    for (hop, minutes), group in per_event.groupby(["hop", "minutes"]):
        cells = did[(did.hop == hop) & (did.minutes == minutes)]
        mean = float(group[column].mean())
        spread = float(group[column].sem()) if len(group) > 1 else float("nan")
        half = 1.96 * spread if np.isfinite(spread) else float("nan")
        rows.append(
            {
                "hop": int(hop),
                "minutes": int(minutes),
                "events": int(group.event_id.nunique()),
                "roads": int(cells.road.nunique()),
                "n": int(len(cells)),
                "effect": round(mean, 3),
                "low": round(mean - half, 3) if np.isfinite(half) else None,
                "high": round(mean + half, 3) if np.isfinite(half) else None,
            }
        )
    return pd.DataFrame(rows)


def effect_duration(summary: pd.DataFrame) -> pd.DataFrame:
    """Per hop, how far into the window the contrast stays detectably negative.

    Reuses `summarise`'s intervals rather than testing anything new: a step
    counts when its interval lies wholly below zero. Read it only after the
    placebo, matching and missingness diagnostics, because a duration taken from
    intervals the placebo cannot clear describes the arms rather than the crash.
    `censored` marks a ring still negative at the last step.
    """
    rows = []
    for hop, group in summary.groupby("hop"):
        high = pd.to_numeric(group["high"], errors="coerce")
        negative = group.loc[high < 0, "minutes"]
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


def against_placebo(effect: pd.DataFrame, placebo: pd.DataFrame) -> pd.DataFrame:
    """The headline effect beside the placebo at the same hop and step.

    This is the table to read before quoting any effect, and it is one table
    rather than two because nobody compares two tables. The placebo estimates
    something the crash cannot have caused, so an effect of comparable size is
    not evidence of a crash effect -- it is evidence the arms were already
    diverging.

    `placebo_share` is the ratio `|placebo| / |effect|` and nothing more. It is
    unbounded, exceeds 1 whenever the placebo is larger, and is **not** a
    probability or a p-value. Treat anything above roughly a third as
    unresolved, and read it together with the interval. A large share means the
    estimate cannot be separated from pre-existing divergence; it does not mean
    the effect is zero.
    """
    merged = effect.merge(
        placebo[["hop", "minutes", "effect"]].rename(columns={"effect": "placebo"}),
        on=["hop", "minutes"],
    )
    # `inf`, not NaN, when the effect rounds to zero. An effect of -0.000 beside
    # a placebo of -0.018 is the most unidentified row there is, and dividing by
    # the rounded effect used to blank it -- so the table went quiet on exactly
    # the row it exists to flag.
    with np.errstate(divide="ignore", invalid="ignore"):
        share = merged["placebo"].abs() / merged["effect"].abs()
    merged["placebo_share"] = share.round(2)
    keep = ["hop", "minutes", "effect", "low", "high", "placebo", "placebo_share", "events"]
    return merged[[c for c in keep if c in merged.columns]]


def fixed_cohort(did: pd.DataFrame) -> pd.DataFrame:
    """The events observed at every (hop, step) the table covers.

    An available-case estimate can show an effect fading with distance purely
    because the far rings are measured on a different, better-observed set of
    events. Report both; the gap between them is itself a finding. It fixes the
    **event** set and nothing else: the roads and control windows still vary
    step by step, so a time profile read off either table is still a profile
    across changing populations.
    """
    wanted = did.groupby(["hop", "minutes"]).ngroups
    seen = did.groupby("event_id")[["hop", "minutes"]].apply(
        lambda g: len(g.drop_duplicates()), include_groups=False
    )
    return did[did.event_id.isin(seen[seen == wanted].index)]


def pre_trends(
    reference: Windows,
    events: pd.DataFrame,
    controls: pd.DataFrame,
    edge_index: Tensor,
    hops: int = 2,
    leads: int = 3,
) -> pd.DataFrame:
    """Placebo difference-in-differences on the bins *before* the event.

    Shifts every origin back `leads` bins and runs the same estimator, so the
    "effect" it reports is one the crash cannot have caused. A flat, near-zero
    result supports the design; a sloped one says the arms were already
    diverging and the headline estimate is partly that divergence.
    """
    if leads >= reference.history:
        raise ValueError(f"leads={leads} needs history greater than it, got {reference.history}")
    shifted = copy.copy(reference)
    shifted.history = reference.history - leads
    shifted.horizon = leads
    return summarise(
        event_study(
            shifted,
            events.assign(origin=events["origin"] - leads),
            controls.assign(origin=controls["origin"] - leads),
            edge_index,
            hops,
        )
    )


def covariate_balance(
    reference: Windows,
    events: pd.DataFrame,
    controls: pd.DataFrame,
    segments: pd.DataFrame,
    segment_ids: np.ndarray,
    columns: tuple[str, ...] = ("length_m", "degree", "betweenness"),
) -> pd.DataFrame:
    """Standardised differences between the arms, on the crash road.

    The control arm is averaged **within event** first, because an event with
    five controls would otherwise count five times, and `summarise` weights
    events equally. On the frozen data row-weighting understated the pre-event
    level imbalance threefold.

    **Do not read the conventional "under 0.1 is balanced" bar here.** That
    convention assumes the effect is large next to the covariate spread; here a
    pre-event trend gap of -0.23 mph against a pooled SD of 3.37 reports as
    -0.068 and looks balanced, while the effect being estimated is 0.14 to 0.61
    mph. Read `crash_mean` against `control_mean` in mph and compare that to the
    effect. Road features balance by construction -- a control is the same road
    -- so those rows check that matching did what it claims. Balance on any of
    this says nothing about weather or whatever made this road crash this hour.
    """
    if len(segment_ids) != reference.num_roads:
        raise ValueError("segment_ids does not match the grid these windows were built on")
    static = segments.set_index("segment_id").reindex(segment_ids)
    # The matcher's own statistics, not a second implementation of them.
    level, trend = pre_event_stats(reference.values.numpy(), reference.history)

    def describe(frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for event_id, road, origin in zip(
            frame["event_id"], frame["road"], frame["origin"], strict=True
        ):
            road, origin = int(road), int(origin)
            row = {
                "event_id": event_id,
                "pre_level": float(level[origin, road]),
                "pre_trend": float(trend[origin, road]),
            }
            for name in columns:
                row[name] = float(static[name].iloc[road]) if name in static.columns else np.nan
            rows.append(row)
        return pd.DataFrame(rows)

    crash = describe(events).groupby("event_id", as_index=False).mean(numeric_only=True)
    control = describe(controls).groupby("event_id", as_index=False).mean(numeric_only=True)

    rows = []
    for name in ["pre_level", "pre_trend", *columns]:
        if name not in crash.columns:
            continue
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
                "std_diff": (
                    round(float((a.mean() - b.mean()) / pooled), 3)
                    if np.isfinite(pooled) and pooled
                    else None
                ),
                "n_crash": int(a.size),
                "n_control": int(b.size),
            }
        )
    return pd.DataFrame(rows)


def placebo_corrected(event: pd.DataFrame, control: pd.DataFrame) -> pd.DataFrame:
    """Crash arm minus matched-control arm, per horizon bin, with an interval.

    The control arm is not a second finding: it is the forecaster's own bias on
    windows where nothing happened, and it has to be subtracted rather than
    displayed beside the crash arm. Both arms are averaged within a crash first,
    so a crash that drew more controls does not weigh more and the interval comes
    from the spread across crashes. `events` is the sample size, not `n`.
    """
    rows = []
    for minutes in sorted(event.minutes.unique()):
        cells = event[event.minutes == minutes]
        per_crash = cells.groupby("crash_record_id")["effect"].mean()
        per_control = (
            control.loc[control.minutes == minutes].groupby("crash_record_id")["effect"].mean()
        )
        effect = per_crash.mean() - per_control.mean()
        spread = 1.96 * float(np.hypot(per_crash.sem(), per_control.sem()))
        rows.append(
            {
                "minutes": int(minutes),
                "crash": round(per_crash.mean(), 3),
                "control": round(per_control.mean(), 3),
                "effect": round(effect, 3),
                "low": round(effect - spread, 3),
                "high": round(effect + spread, 3),
                "events": int(len(per_crash)),
                "n": int(len(cells)),
            }
        )
    return pd.DataFrame(rows)


def control_corrected(
    event: pd.DataFrame, control: pd.DataFrame, pairs: pd.DataFrame
) -> pd.DataFrame:
    """Per-cell effect with the forecaster's own bias subtracted.

    The same correction `placebo_corrected` applies in aggregate, kept per cell
    so known-effect recovery can be scored by hop and horizon. A cell with no
    matched control is dropped rather than left uncorrected: mixing corrected
    and raw residuals in one average would report neither.
    """
    bias = (
        pairs.merge(control, on=["origin", "road"])
        .groupby(["event_id", "road", "minutes"], as_index=False)["effect"]
        .mean()
        .rename(columns={"effect": "bias"})
    )
    merged = event.merge(bias, on=["event_id", "road", "minutes"])
    merged["estimated"] = merged["effect"] - merged["bias"]
    return merged


def _recovery_row(frame: pd.DataFrame, group: str, value) -> dict:
    """One recovery row, with an event-clustered interval on the bias.

    `true_mph`, `estimated_mph` and `bias_mph` are all event-weighted, so
    `estimated_mph - true_mph == bias_mph` holds exactly. Cell-weighting these
    while the bias was event-weighted made one row disagree with itself by up to
    0.5 mph, because events carry 6 to 118 cells each. `effect_mae` and
    `effect_rmse` stay cell-level: they describe the size of the error, not an
    estimate, so they carry no interval and do not compose with the other three.
    """
    error = frame["estimated"] - frame["true_effect"]
    per_event = error.groupby(frame["event_id"]).mean()
    spread = float(per_event.sem()) if len(per_event) > 1 else float("nan")
    half = 1.96 * spread
    bias = float(per_event.mean())
    by_event = frame.groupby("event_id")[["estimated", "true_effect"]].mean()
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


def effect_recovery(estimate: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Known-effect recovery against injected ground truth.

    Reported pooled, per hop ring and per horizon step, because a pooled number
    hides whether the spatial and time profiles were recovered at all -- which is
    the question the benchmark exists to answer. The bias carries an
    event-clustered interval, so a recovery that merely looks close can be told
    from one that is close beyond the spread across events.

    This is **effect** error and is not forecast error. A model can win one
    while losing the other, so the two are always reported separately.
    """
    # `1:1`, so a duplicated key fans out loudly instead of silently inflating
    # `n` and reweighting the pooled row. Both sides carry one row per
    # (event, road, step) by construction.
    joined = estimate.merge(
        truth[["event_id", "road", "minutes", "hop", "true_effect"]],
        on=["event_id", "road", "minutes"],
        validate="1:1",
    )
    if joined.empty:
        raise ValueError(
            "no estimated cell matches a truth cell; check that event_id, road and "
            "minutes line up between the estimate and the injected truth"
        )
    rows = [_recovery_row(joined, "pooled", "all")]
    rows += [_recovery_row(g, "hop", int(k)) for k, g in joined.groupby("hop")]
    rows += [_recovery_row(g, "minutes", int(k)) for k, g in joined.groupby("minutes")]
    return pd.DataFrame(rows)
