"""Known disruptions injected into real crash-free windows.

Recovering a known effect is the evidence that the estimator works; forecast
accuracy is not. The speeds here are real and held out, and only the disruption
is invented, so an estimator is scored against a truth that exists.

The contract:

- Untreated outcomes are the real observed speeds, kept in `Disruptions.untreated`.
- Injection starts at `origin + 1`, so the whole `history` span is untouched and
  a forecaster reading the treated grid sees **exactly** the inputs it would
  have seen untreated. The injected effect is never an input.
- `Disruptions.truth` records the effect actually realised in the data, after
  the floor at 0 mph, not the effect that was requested. A label that disagreed
  with the array it describes would score every estimator wrong.
- Events never overlap, and are separated by their whole lag-and-horizon span
  across every road: a window's `x` carries the full `[history, roads]` grid, so
  a nearby event's injection would otherwise arrive as this event's input. That
  caps how many events a split can hold, and a short split silently yields fewer.

Because `x` is identical in the treated and untreated arms, differencing the two
arms' residuals cancels the prediction and returns the injected truth itself --
an effect MAE of exactly 0.000 mph for every model, including an untrained one.
That is an algebraic identity, not a result. What is scored instead is the
estimator the study has for a real crash: the residual against the no-disruption
forecast, bias-corrected with matched untreated controls drawn by the same rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from data import BIN_MINUTES
from events import WEEK_SLOTS, Windows
from graph import hop_rings

#: Time profiles, both driven by one `duration` in bins.
SHAPES = ("decay", "plateau")
#: How an event's road is chosen. `congested` is the selection stress test.
PLACEMENTS = ("uniform", "congested")
#: Speeds cannot go negative; the realised effect is recorded after this floor.
FLOOR = 0.0


@dataclass
class Disruptions:
    """An injected benchmark and its ground truth.

    `values` is the treated grid, `untreated` the real one it was copied from.
    `events` is one row per disruption with the arguments that produced it;
    `truth` is one row per observed affected cell, carrying the realised effect.
    """

    values: np.ndarray
    untreated: np.ndarray
    events: pd.DataFrame
    truth: pd.DataFrame
    settings: dict


def effect_profile(shape: str, horizon: int, duration: float) -> np.ndarray:
    """Per-step multiplier on the hop-0 magnitude, length `horizon`.

    `decay` halves every `duration` bins; `plateau` holds full strength for
    `duration` bins and then stops. One parameter drives both, which keeps the
    family small enough to report in a table.
    """
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    step = np.arange(horizon, dtype="float64")
    if shape == "decay":
        return 0.5 ** (step / duration)
    if shape == "plateau":
        return (step < duration).astype("float64")
    raise ValueError(f"unknown shape {shape!r}; choose from {SHAPES}")


def _pre_mean(series: np.ndarray) -> float:
    """`inf` when nothing was observed, so a candidate with no history sorts
    last and never reaches the congested pool."""
    finite = series[np.isfinite(series)]
    return float(finite.mean()) if finite.size else float("inf")


def inject(
    reference: Windows,
    edge_index: Tensor,
    events: int = 200,
    magnitude: tuple[float, float] = (4.0, 12.0),
    hops: int = 2,
    hop_decay: float = 0.45,
    shape: str = "decay",
    duration: float = 2.0,
    placement: str = "uniform",
    seed: int = 42,
) -> Disruptions:
    """Inject `events` known slowdowns into `reference`'s crash-free windows.

    Candidates are exactly the windows `reference` marks usable, the same bar a
    real crash event clears, plus an observed pre-event history to forecast
    from. The slowdown is `magnitude` mph at the event road and
    `hop_decay ** hop` of that on each ring out to `hops`, shaped over the
    horizon by `shape` and `duration`.

    Pass the **held-out** split: injecting into windows a forecaster trained on
    measures memorisation, not recovery. `hop_decay=0` is the synthetic null --
    a real crash-road effect and a true zero on both outer rings, so any
    neighbour effect recovered there is spurious by construction.
    `placement="congested"` draws only from the third of candidates with the
    lowest pre-event mean speed, which is the selection pattern a matched
    estimator is supposed to survive.
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"unknown placement {placement!r}; choose from {PLACEMENTS}")
    low, high = magnitude
    if low > high:
        raise ValueError(f"magnitude must be (low, high), got {magnitude}")

    rng = np.random.default_rng(seed)
    untreated = reference.values.numpy()
    values = untreated.copy()
    history, horizon = reference.history, reference.horizon
    observed = np.isfinite(untreated)
    # A ring cell must be crash-free as well as observed. The event road is, by
    # coming from `usable`, but a ring road is not checked by anything:
    # contamination spreads `exposure_hops` from a real crash and a ring sits up
    # to `hops` from the event, so a crash three hops out dirties the ring while
    # leaving the event road clean. Injecting there would stack a fake slowdown
    # on a real one and label only the fake part, while the control arm already
    # demands `clean` -- biasing the very hop rows this exists to score.
    clean = reference.clean.numpy()
    origins = reference.origins.numpy()
    profile = effect_profile(shape, horizon, duration)
    rings = hop_rings(edge_index, reference.num_roads, hops)

    window_of, road_of = reference.usable.numpy().nonzero()
    if not len(window_of):
        raise ValueError("the reference split has no usable (window, road) pair to inject into")

    # Rank a subsample rather than every candidate: on real data `usable` holds
    # millions of pairs and only the order of a few thousand can matter.
    pool = rng.permutation(len(window_of))[: max(events * 50, events)]
    pre_mean = np.array(
        [
            _pre_mean(untreated[origins[w] - history + 1 : origins[w] + 1, r])
            for w, r in zip(window_of[pool], road_of[pool], strict=True)
        ]
    )
    if placement == "congested":
        slowest = np.argsort(pre_mean, kind="stable")[: max(len(pool) // 3, 1)]
        order = pool[rng.permutation(slowest)]
    else:
        order = pool

    claimed = np.zeros(values.shape[0], dtype=bool)
    rows: list[dict] = []
    chosen: list[dict] = []
    for index in order:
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

        size = float(rng.uniform(low, high))
        event_id = f"SYN{len(chosen):05d}"
        for hop in range(hops + 1):
            # Exclusive rings, so a road carries one hop label and one effect.
            ring = rings[hop][road]
            if hop:
                ring = np.setdiff1d(ring, rings[hop - 1][road])
            if not len(ring):
                continue
            for step, want in enumerate(size * hop_decay**hop * profile):
                bin_ = origin + 1 + step
                seen = ring[observed[bin_, ring] & clean[bin_, ring]]
                # `want == 0` is labelled, not skipped: the write is a no-op so
                # the grid is unchanged, but the truth row records an honest
                # zero. Skipping it left the `plateau` shape's off-period
                # unscored, so overshoot after the plateau was never penalised.
                if not len(seen) or want < 0:
                    continue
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
                        # Realised, not requested: the floor can clip a slowdown.
                        "true_effect": float(v - u),
                        "requested_effect": -float(want),
                    }
                    for r, u, v in zip(seen, before, after, strict=True)
                ]
        chosen.append(
            {
                "event_id": event_id,
                "origin": origin,
                "road": road,
                "magnitude": size,
                "shape": shape,
                "duration": duration,
                "hop_decay": hop_decay,
                "hops": hops,
                "placement": placement,
            }
        )

    if not chosen:
        raise ValueError("no candidate window could take a disruption; widen the split")
    settings = {
        "events": len(chosen),
        "requested_events": events,
        "magnitude": [low, high],
        "hops": hops,
        "hop_decay": hop_decay,
        "shape": shape,
        "duration": duration,
        "placement": placement,
        "seed": seed,
        "floor_mph": FLOOR,
        "profile": [round(float(p), 6) for p in profile],
    }
    return Disruptions(values, untreated, pd.DataFrame(chosen), pd.DataFrame(rows), settings)


def exposure_labels(disruptions: Disruptions) -> np.ndarray:
    """`[bins, roads]` exposure states for the injected events, as
    `events.EXPOSURES` indexes them: ring `hop` becomes label `hop + 1`.

    Lets an exposure-conditioned model be asked for the outcome under the
    injected exposure and under none, where the difference has a known answer.
    """
    truth = disruptions.truth
    grid = np.zeros(disruptions.values.shape, dtype=np.int8)
    bins = truth["origin"].to_numpy() + truth["minutes"].to_numpy() // BIN_MINUTES
    grid[bins, truth["road"].to_numpy()] = truth["hop"].to_numpy() + 1
    return grid


def treated_windows(reference: Windows, disruptions: Disruptions) -> Windows:
    """Event windows over the treated grid, scoring every road a disruption reached.

    `usable` is per-road and broadcasts over the horizon, so a road carrying a
    known effect at one step is unmasked at every step. That can yield rows with
    no truth label, where the cell was unobserved or contaminated;
    `effect_recovery` inner-joins on (event_id, road, minutes), so those are
    dropped before anything is scored. Do not aggregate this frame without
    joining it to `truth` first.
    """
    events = disruptions.events
    truth = disruptions.truth
    usable = np.zeros((len(events), reference.num_roads), dtype=bool)
    position = {event: i for i, event in enumerate(events["event_id"])}
    usable[[position[e] for e in truth["event_id"]], truth["road"].to_numpy()] = True
    data = reference.at(events["origin"].to_numpy(), usable)
    data.values = torch.from_numpy(disruptions.values)
    return data


def matched_controls(
    reference: Windows,
    disruptions: Disruptions,
    fitted: np.ndarray,
    controls: int = 5,
    seed: int = 42,
) -> tuple[pd.DataFrame, Windows]:
    """Untreated control windows for every road a disruption reached.

    Held to the same rule as a real crash's control: the same road at the same
    slot of the week in another week, crash-free across its whole span, and
    never a cell in `fitted`. These read the **untreated** grid, so each is a
    genuine no-disruption window and the correction they supply is the
    forecaster's own bias measured where nothing happened. A control does not
    share the event's inputs, so the prediction does not cancel.

    `fitted` is normally `events.fitted_cells(train)`, which covers cells a
    gradient step touched and **not** the validation period early stopping
    selected on; a control one or more whole weeks from a held-out event
    frequently lands there. Pass `fitted_cells(train) | fitted_cells(val)` to
    exclude those too, and expect control supply to fall sharply.

    **The held-out span has to exceed a week**, or every sibling bin falls in
    training and the road gets no control at all.
    """
    history, horizon = reference.history, reference.horizon
    values = disruptions.untreated
    clean = reference.clean.numpy()
    slot = reference.slot.numpy()
    n_bins = values.shape[0]
    rng = np.random.default_rng(seed)

    same_slot = {int(s): np.flatnonzero(slot == s) for s in np.unique(slot)}
    origin_of = dict(zip(disruptions.events["event_id"], disruptions.events["origin"], strict=True))
    pairs: list[dict] = []
    wanted = disruptions.truth[["event_id", "road"]].drop_duplicates()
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
        if not eligible:
            continue
        chosen = rng.choice(eligible, size=min(controls, len(eligible)), replace=False)
        pairs += [
            {"event_id": event_id, "road": road, "origin": int(t)} for t in np.atleast_1d(chosen)
        ]

    table = pd.DataFrame(pairs)
    if table.empty:
        raise ValueError(
            "no disruption road has an eligible untreated control window. A control sits one "
            "or more whole weeks from its event, so if the held-out split is shorter than a "
            f"week every sibling bin is a fitted training cell. This split spans {n_bins:,} "
            f"bins with {WEEK_SLOTS:,} per week; inject into a longer held-out period."
        )

    # One window per distinct origin, unmasking every road wanted there. Roads
    # of one event share candidate bins, so a row per (origin, road) rebuilt the
    # same origin about seven times. The mask does not reach the prediction --
    # `x_mask` comes from `clean` and `isfinite`, never from `usable` -- so the
    # rows this yields are identical.
    origins = np.unique(table["origin"].to_numpy())
    only = np.zeros((len(origins), reference.num_roads), dtype=bool)
    only[np.searchsorted(origins, table["origin"].to_numpy()), table["road"].to_numpy()] = True
    windows = reference.at(origins, only)
    windows.values = torch.from_numpy(values)
    return table, windows
