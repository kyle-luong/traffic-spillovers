"""Known disruptions injected into real held-out crash-free windows from `origin + 1`, so
the inputs stay untreated; `truth` is the effect realised after the 0 mph floor."""

import numpy as np
import pandas as pd
import torch

from traffic_spillovers.data import BIN_MINUTES
from traffic_spillovers.events import control_finder, nearest_pre_event
from traffic_spillovers.graph import hop_rings

FLOOR = 0.0


def effect_profile(shape, horizon, duration):
    step = np.arange(horizon, dtype="float64")
    return 0.5 ** (step / duration) if shape == "decay" else (step < duration).astype("float64")


def inject(reference, edge_index, cfg):
    """Slowdowns of `magnitude` mph on a usable road and `hop_decay ** hop` of it on each
    exclusive ring (a zero ring is still labelled), spans disjoint; fewer on a short split."""
    rng = np.random.default_rng(cfg["seed"])
    untreated = reference.values.numpy()
    values = untreated.copy()
    history, horizon = reference.history, reference.horizon
    observed = np.isfinite(untreated)
    clean = reference.clean.numpy()  # a ring road may carry a real crash the event road did not
    origins = reference.origins.numpy()
    profile = effect_profile(cfg["shape"], horizon, cfg["duration"])
    rings = hop_rings(edge_index, reference.num_roads, cfg["hops"])

    window_of, road_of = reference.usable.numpy().nonzero()
    pool = rng.permutation(len(window_of))[: cfg["events"] * 50]
    if cfg["placement"] == "congested":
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
        if len(chosen) == cfg["events"]:
            break
        window, road = int(window_of[index]), int(road_of[index])
        origin = int(origins[window])
        if not observed[origin - history + 1 : origin + 1, road].any():
            continue
        guard = slice(origin - history + 1, origin + 1 + horizon)
        if claimed[guard].any():
            continue
        claimed[guard] = True
        size = float(rng.uniform(*cfg["magnitude"]))
        event_id = f"SYN{len(chosen):05d}"
        for hop in range(cfg["hops"] + 1):
            ring = rings[hop][road]
            if hop:
                ring = np.setdiff1d(ring, rings[hop - 1][road])
            for step, want in enumerate(size * cfg["hop_decay"] ** hop * profile):
                bin_ = origin + 1 + step
                seen = ring[observed[bin_, ring] & clean[bin_, ring]]
                if not len(seen):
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
                        "true_effect": float(v - u),
                        "requested_effect": -float(want),
                    }
                    for r, u, v in zip(seen, before, after, strict=True)
                ]
        chosen.append({"event_id": event_id, "origin": origin, "road": road, "magnitude": size})
    if not chosen:
        raise ValueError("no candidate window could take a disruption")
    return values, pd.DataFrame(chosen), pd.DataFrame(rows)


def exposure_labels(truth, shape):
    grid = np.zeros(shape, dtype=np.int8)
    bins = truth["origin"].to_numpy() + truth["minutes"].to_numpy() // BIN_MINUTES
    grid[bins, truth["road"].to_numpy()] = truth["hop"].to_numpy() + 1
    return grid


def treated_windows(reference, values, events, truth):
    usable = np.zeros((len(events), reference.num_roads), dtype=bool)
    position = {event: i for i, event in enumerate(events["event_id"])}
    usable[[position[e] for e in truth["event_id"]], truth["road"].to_numpy()] = True
    data = reference.at(events["origin"].to_numpy(), usable)
    data.values = torch.from_numpy(values)
    return data


def matched_controls(reference, events, truth, fitted, controls, seed, stats, nearest):
    """Untreated control origins for every disruption road, never a fitted cell: a seeded
    random draw among the eligible, or with `nearest` those closest on the road's pre-event
    level and trend (the real-crash rule). `stats` must come from the untreated series."""
    eligible = control_finder(reference, fitted)
    rng = np.random.default_rng(seed)
    spread = [max(float(np.nanstd(stat)), 1e-6) for stat in stats]
    origin_of = dict(zip(events["event_id"], events["origin"], strict=True))
    pairs = []
    wanted = truth[["event_id", "road"]].drop_duplicates()
    for event_id, road in zip(wanted["event_id"], wanted["road"], strict=True):
        origin, road = int(origin_of[event_id]), int(road)
        candidates = eligible(origin, road)
        if not len(candidates):
            continue
        if nearest:
            drawn = nearest_pre_event(candidates, origin, road, stats, spread, controls)
        else:
            drawn = rng.choice(candidates, size=min(controls, len(candidates)), replace=False)
        pairs += [
            {
                "event_id": event_id,
                "road": road,
                "origin": int(t),
                "level_gap": float(stats[0][t, road] - stats[0][origin, road]),
                "trend_gap": float(stats[1][t, road] - stats[1][origin, road]),
            }
            for t in drawn
        ]
    if not pairs:
        raise ValueError(
            "no disruption road has an eligible control; the held-out split is too short"
        )
    return pd.DataFrame(pairs)


def control_windows(reference, pairs):
    """One untreated window per control origin, scoring only the roads paired with it."""
    origins = np.unique(pairs["origin"].to_numpy())
    only = np.zeros((len(origins), reference.num_roads), dtype=bool)
    only[np.searchsorted(origins, pairs["origin"].to_numpy()), pairs["road"].to_numpy()] = True
    return reference.at(origins, only)
