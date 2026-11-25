"""Known disruptions injected into real held-out crash-free windows.

Recovering a known effect is the evidence an estimator works; forecast accuracy
is not. Injection starts at `origin + 1`, so the inputs are exactly what the
forecaster would have seen untreated and the injected effect is never an input.
`truth` records the effect realised after the floor at 0 mph, not the one
requested. Events are separated by their whole lag-and-horizon span across every
road, because `x` carries the full `[history, roads]` grid.

Because `x` is identical in both arms, differencing treated and untreated
residuals cancels the prediction and returns the truth itself: an effect MAE of
exactly 0.000 for any model, including an untrained one. What is scored is the
estimator the study has for a real crash -- the residual against the
no-disruption forecast, corrected by matched untreated controls.
"""

import numpy as np
import pandas as pd
import torch

from traffic_spillovers.data import BIN_MINUTES
from traffic_spillovers.graph import hop_rings

FLOOR = 0.0


def effect_profile(shape, horizon, duration):
    """Per-step multiplier on the hop-0 magnitude: `decay` halves every
    `duration` bins, `plateau` holds for `duration` bins then stops."""
    step = np.arange(horizon, dtype="float64")
    return 0.5 ** (step / duration) if shape == "decay" else (step < duration).astype("float64")


def inject(
    reference, edge_index, events, magnitude, hops, hop_decay, shape, duration, placement, seed
):
    """Inject `events` slowdowns into `reference`'s usable windows.

    The slowdown is `magnitude` mph at the event road and `hop_decay ** hop` of
    that on each exclusive ring out to `hops`. `hop_decay=0` is the null: a real
    crash-road effect and a true, labelled zero on both outer rings.
    `placement="congested"` draws from the slowest third of candidates by
    pre-event mean, the selection pattern a matched estimator must survive.
    Returns the treated grid, one row per event, one truth row per observed
    affected cell, and the settings.
    """
    rng = np.random.default_rng(seed)
    untreated = reference.values.numpy()
    values = untreated.copy()
    history, horizon = reference.history, reference.horizon
    observed = np.isfinite(untreated)
    # A ring cell must be crash-free too: a real crash three hops out dirties the
    # ring while leaving the event road clean, and the control arm demands clean.
    clean = reference.clean.numpy()
    origins = reference.origins.numpy()
    profile = effect_profile(shape, horizon, duration)
    rings = hop_rings(edge_index, reference.num_roads, hops)

    window_of, road_of = reference.usable.numpy().nonzero()
    pool = rng.permutation(len(window_of))[: events * 50]  # only a few thousand can matter
    if placement == "congested":
        pre_mean = np.array(
            [
                np.nanmean(untreated[origins[w] - history + 1 : origins[w] + 1, r])
                if observed[origins[w] - history + 1 : origins[w] + 1, r].any()
                else np.inf
                for w, r in zip(window_of[pool], road_of[pool], strict=True)
            ]
        )
        pool = pool[rng.permutation(np.argsort(pre_mean, kind="stable")[: max(len(pool) // 3, 1)])]

    claimed = np.zeros(values.shape[0], dtype=bool)
    rows, chosen = [], []
    for index in pool:
        if len(chosen) == events:
            break
        window, road = int(window_of[index]), int(road_of[index])
        origin = int(origins[window])
        if not observed[origin - history + 1 : origin + 1, road].any():
            continue
        guard = slice(origin - history + 1, origin + 1 + horizon)
        if claimed[guard].any():
            continue
        claimed[guard] = True
        size = float(rng.uniform(*magnitude))
        event_id = f"SYN{len(chosen):05d}"
        for hop in range(hops + 1):
            ring = rings[hop][road]
            if hop:
                ring = np.setdiff1d(ring, rings[hop - 1][road])
            for step, want in enumerate(size * hop_decay**hop * profile):
                bin_ = origin + 1 + step
                seen = ring[observed[bin_, ring] & clean[bin_, ring]]
                if not len(seen):
                    continue
                # `want == 0` is labelled, not skipped, so an off-period overshoot is scored.
                before = untreated[bin_, seen]
                after = np.maximum(before - want, FLOOR)
                values[bin_, seen] = after
                rows += [
                    {
                        "event_id": event_id,
                        "origin": origin,
                        "road": int(r),
                        "hop": hop,
                        "minutes": (step + 1) * BIN_MINUTES,
                        "untreated": float(u),
                        "treated": float(v),
                        "true_effect": float(v - u),
                        "requested_effect": -float(want),
                    }
                    for r, u, v in zip(seen, before, after, strict=True)
                ]
        chosen.append({"event_id": event_id, "origin": origin, "road": road, "magnitude": size})
    if not chosen:
        raise ValueError("no candidate window could take a disruption")
    settings = {
        "events": len(chosen),
        "requested_events": events,
        "magnitude": list(magnitude),
        "hops": hops,
        "hop_decay": hop_decay,
        "shape": shape,
        "duration": duration,
        "placement": placement,
        "seed": seed,
        "floor_mph": FLOOR,
        "profile": [round(float(p), 6) for p in profile],
    }
    return values, pd.DataFrame(chosen), pd.DataFrame(rows), settings


def exposure_labels(truth, shape):
    """`[bins, roads]` exposure states for the injected events, as `EXPOSURES`
    indexes them: ring `hop` becomes label `hop + 1`."""
    grid = np.zeros(shape, dtype=np.int8)
    bins = truth["origin"].to_numpy() + truth["minutes"].to_numpy() // BIN_MINUTES
    grid[bins, truth["road"].to_numpy()] = truth["hop"].to_numpy() + 1
    return grid


def treated_windows(reference, values, events, truth):
    """Event windows over the treated grid, scoring every road a disruption
    reached. `usable` broadcasts over the horizon, so a scored road may have steps
    with no truth label; `effect_recovery` inner-joins them away."""
    usable = np.zeros((len(events), reference.num_roads), dtype=bool)
    position = {event: i for i, event in enumerate(events["event_id"])}
    usable[[position[e] for e in truth["event_id"]], truth["road"].to_numpy()] = True
    data = reference.at(events["origin"].to_numpy(), usable)
    data.values = torch.from_numpy(values)
    return data


def matched_controls(reference, events, truth, fitted, controls, seed):
    """Untreated controls for every road a disruption reached, by the real-crash
    rule: same road, same slot of the week, another week, crash-free across the
    span, never a cell in `fitted`. They read the untreated grid, so they measure
    the forecaster's own bias where nothing happened and the prediction does not
    cancel. The held-out span must exceed a week or no control exists."""
    history, horizon = reference.history, reference.horizon
    values, clean, slot = reference.values.numpy(), reference.clean.numpy(), reference.slot.numpy()
    n_bins = values.shape[0]
    rng = np.random.default_rng(seed)
    same_slot = {int(s): np.flatnonzero(slot == s) for s in np.unique(slot)}
    origin_of = dict(zip(events["event_id"], events["origin"], strict=True))
    pairs = []
    wanted = truth[["event_id", "road"]].drop_duplicates()
    for event_id, road in zip(wanted["event_id"], wanted["road"], strict=True):
        origin, road = int(origin_of[event_id]), int(road)
        eligible = [
            int(t)
            for t in same_slot[int(slot[origin])]
            if abs(t - origin) >= history + horizon
            and t - history + 1 >= 0
            and t + horizon < n_bins
            and not fitted[t + 1 : t + 1 + horizon, road].any()
            and clean[t - history + 1 : t + horizon + 1, road].all()
            and np.isfinite(values[t + 1 : t + 1 + horizon, road]).any()
        ]
        if eligible:
            for t in np.atleast_1d(
                rng.choice(eligible, size=min(controls, len(eligible)), replace=False)
            ):
                pairs.append({"event_id": event_id, "road": road, "origin": int(t)})
    table = pd.DataFrame(pairs)
    if table.empty:
        raise ValueError(
            "no disruption road has an eligible control; the held-out split is too short"
        )
    # One window per distinct origin, unmasking every road wanted there.
    origins = np.unique(table["origin"].to_numpy())
    only = np.zeros((len(origins), reference.num_roads), dtype=bool)
    only[np.searchsorted(origins, table["origin"].to_numpy()), table["road"].to_numpy()] = True
    return table, reference.at(origins, only)
