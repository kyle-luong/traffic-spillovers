"""Known disruptions injected into real held-out crash-free windows from `origin + 1`,
so the inputs stay untreated; `truth` is the effect realised after the 0 mph floor.
Differencing treated and untreated residuals returns the truth identically, so what
is scored is the real-crash estimator: residual minus matched untreated controls."""

import numpy as np
import pandas as pd
import torch

from traffic_spillovers.data import BIN_MINUTES
from traffic_spillovers.events import control_finder
from traffic_spillovers.graph import hop_rings

FLOOR = 0.0


def effect_profile(shape, horizon, duration):
    """`decay` halves every `duration` bins; `plateau` holds for `duration` bins."""
    step = np.arange(horizon, dtype="float64")
    return 0.5 ** (step / duration) if shape == "decay" else (step < duration).astype("float64")


def inject(reference, edge_index, cfg):
    """`cfg['events']` slowdowns of `magnitude` mph on a usable road and `hop_decay **
    hop` of it on each exclusive ring (zero rings are labelled), spans disjoint;
    `congested` placement draws from the slowest third. Fewer events on a short split."""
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
    """`[bins, roads]` exposure index for the injected events: ring `hop` is `hop + 1`."""
    grid = np.zeros(shape, dtype=np.int8)
    bins = truth["origin"].to_numpy() + truth["minutes"].to_numpy() // BIN_MINUTES
    grid[bins, truth["road"].to_numpy()] = truth["hop"].to_numpy() + 1
    return grid


def treated_windows(reference, values, events, truth):
    """Event windows over the treated grid, scoring every road a disruption reached."""
    usable = np.zeros((len(events), reference.num_roads), dtype=bool)
    position = {event: i for i, event in enumerate(events["event_id"])}
    usable[[position[e] for e in truth["event_id"]], truth["road"].to_numpy()] = True
    data = reference.at(events["origin"].to_numpy(), usable)
    data.values = torch.from_numpy(values)
    return data


def matched_controls(reference, events, truth, fitted, controls, seed):
    """Untreated controls for every road a disruption reached, by the real-crash
    rule and never a fitted cell; one window per distinct origin."""
    eligible = control_finder(reference, fitted)
    rng = np.random.default_rng(seed)
    origin_of = dict(zip(events["event_id"], events["origin"], strict=True))
    pairs = []
    wanted = truth[["event_id", "road"]].drop_duplicates()
    for event_id, road in zip(wanted["event_id"], wanted["road"], strict=True):
        candidates = eligible(int(origin_of[event_id]), int(road))
        if len(candidates):
            drawn = rng.choice(candidates, size=min(controls, len(candidates)), replace=False)
            pairs += [{"event_id": event_id, "road": int(road), "origin": int(t)} for t in drawn]
    table = pd.DataFrame(pairs)
    if table.empty:
        raise ValueError(
            "no disruption road has an eligible control; the held-out split is too short"
        )
    origins = np.unique(table["origin"].to_numpy())
    only = np.zeros((len(origins), reference.num_roads), dtype=bool)
    only[np.searchsorted(origins, table["origin"].to_numpy()), table["road"].to_numpy()] = True
    return table, reference.at(origins, only)
