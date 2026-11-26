"""Windows, masks, splits, exposure labels and matched controls.

A crash contaminates its own road and every road within `exposure_hops` for
`horizon` bins after it is reported, undirected. A road is dropped from a
window's targets if any contaminated cell falls in its lag or target span, and
contaminated cells stay out of the historical-mean table and the normalisation
statistics, or the slowdown would sit inside the counterfactual it is measured
against.

Batch: `x` is `[batch, history, roads, features]` with channels `speed, tod_sin,
tod_cos, dow_sin, dow_cos`, then the static road columns, then the optional
neighbour-mean channel; `y` is `[batch, horizon, roads]`; `x_mask` and `y_mask`
match their tensor's axes. Speeds are normalised on crash-free training cells,
and a missing or contaminated speed is zero (the training mean) with a false mask.
"""

import copy

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset

from traffic_spillovers.data import BIN_MINUTES, FREQ, TABLES, align_grid, local_time
from traffic_spillovers.graph import build_edge_index, neighbourhood

BINS_PER_DAY = 24 * 60 // BIN_MINUTES
WEEK_SLOTS = 7 * BINS_PER_DAY
FEATURES = ("speed", "tod_sin", "tod_cos", "dow_sin", "dow_cos")
EXPOSURES = ("none", "own", "hop1", "hop2")


def processed_tables(speeds, crash_audit, segments, edges, window):
    """Join the study speeds, matched crashes and the road graph into the four
    contract tables. Only `matched` crashes become events; only segments observed
    in the window become nodes; and only the window's upper bound filters
    crashes, because contamination runs forward and a crash just before the
    window still touches its first bins."""
    observed = set(speeds.loc[speeds["speed"].notna(), "segment_id"].unique())
    keep = np.array(sorted(observed & set(segments["segment_id"])))
    crashes = crash_audit.loc[crash_audit["match_status"] == "matched"].copy()
    crashes["crash_time"] = pd.to_datetime(crashes["crash_time"])
    crashes["segment_id"] = crashes["segment_id"].astype("int64")
    crashes = crashes.loc[crashes["segment_id"].isin(keep)]
    crashes = crashes.loc[crashes["crash_time"] < pd.Timestamp(window[1])]
    return {
        "speeds": speeds.loc[speeds["segment_id"].isin(keep)].reset_index(drop=True),
        "crashes": crashes[list(TABLES["crashes"])].reset_index(drop=True),
        "segments": segments.loc[segments["segment_id"].isin(keep)].reset_index(drop=True),
        "edges": edges.loc[edges["src"].isin(keep) & edges["dst"].isin(keep)].reset_index(
            drop=True
        ),
    }


def clock_features(times):
    """Cyclic time-of-day and day-of-week in local time, `[bins, 4]`."""
    local = local_time(times)
    day = 2 * np.pi * (np.asarray(local.hour) * 60 + np.asarray(local.minute)) / 1440
    week = 2 * np.pi * np.asarray(local.day_of_week) / 7
    return np.stack([np.sin(day), np.cos(day), np.sin(week), np.cos(week)], 1).astype("float32")


def week_slot(times):
    """Which of the week's 1008 ten-minute slots each bin falls in, local time."""
    local = local_time(times)
    into_day = (
        np.asarray(local.hour) * (60 // BIN_MINUTES) + np.asarray(local.minute) // BIN_MINUTES
    )
    return (np.asarray(local.day_of_week) * BINS_PER_DAY + into_day).astype("int64")


def encode_static(segments, segment_ids, columns):
    """Standardised static road features, `[roads, features]`."""
    if not columns:
        return np.zeros((len(segment_ids), 0), dtype="float32")
    table = segments.set_index("segment_id").reindex(segment_ids)[list(columns)]
    values = np.nan_to_num(table.to_numpy("float32"))
    spread = values.std(0)
    return ((values - values.mean(0)) / np.where(spread > 0, spread, 1.0)).astype("float32")


def pre_event_stats(values, history):
    """Mean speed over the `history` bins ending at each bin, and its trend (the
    second half's mean minus the first half's), `[bins, roads]` each, NaN where
    nothing was observed. Computed once over the grid with cumulative sums."""
    bins = values.shape[0]
    finite = np.isfinite(values)
    total = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(np.where(finite, values, 0.0), 0)])
    count = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(finite, 0)])

    def mean(width, back):
        high = np.clip(np.arange(bins) + 1 - back, 0, bins)
        low = np.clip(high - width, 0, bins)
        seen = count[high] - count[low]
        return np.divide(
            total[high] - total[low], seen, out=np.full_like(total[high], np.nan), where=seen > 0
        )

    half = history // 2
    return mean(history, 0), mean(half, 0) - mean(history - half, half)


def smooth_over_neighbourhood(stat, reach):
    """Mean of a `[bins, roads]` statistic over each road's neighbourhood,
    leaving unobserved cells out of the average."""
    finite = np.isfinite(stat)
    weights = reach.astype(stat.dtype)
    total = np.where(finite, stat, 0.0) @ weights.T
    count = finite.astype(stat.dtype) @ weights.T
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def crash_index(crashes, times, segment_ids):
    """Each crash's (bin, road) and whether it lands on this grid. A crash on a
    segment that is not a road here is rejected, not snapped: `searchsorted`
    alone would put segment 25 on road 30. A `NaT` must not become bin 0. A crash
    before the grid keeps its negative bin so its wake can still be masked."""
    when = pd.to_datetime(crashes["crash_time"]).dt.floor(FREQ)
    dated = when.notna().to_numpy()
    bins = np.full(len(when), -1, dtype=np.int64)
    bins[dated] = (when[dated] - times[0]) // pd.Timedelta(FREQ)
    wanted = crashes["segment_id"].to_numpy()
    roads = np.minimum(np.searchsorted(segment_ids, wanted), len(segment_ids) - 1)
    return bins, roads, (segment_ids[roads] == wanted) & dated & (bins < len(times))


def crash_cells(crashes, times, segment_ids, edge_index, hops, horizon):
    """`[bins, roads]` bool: cells a crash contaminates, `hops` across the graph
    and `horizon` bins forward. The forward extent is an assumption, and the
    backward one is not exact either: officers round crash times."""
    bins, roads, on_grid = crash_index(crashes, times, segment_ids)
    lasts = np.arange(horizon + 1)
    rows = (bins[on_grid][:, None] + lasts).ravel()
    columns = np.repeat(roads[on_grid], lasts.size)
    inside = (rows >= 0) & (rows < len(times))
    hit = sp.csr_matrix(
        (np.ones(int(inside.sum()), dtype=bool), (rows[inside], columns[inside])),
        shape=(len(times), len(segment_ids)),
    )
    return (hit @ neighbourhood(edge_index, len(segment_ids), hops)).toarray()


def exposure_labels(crashes, times, segment_ids, edge_index, horizon):
    """`[bins, roads]` int8 index into `EXPOSURES`; the nearer crash wins."""
    labels = np.zeros((len(times), len(segment_ids)), dtype=np.int8)
    for hop in reversed(range(len(EXPOSURES) - 1)):
        labels[crash_cells(crashes, times, segment_ids, edge_index, hop, horizon)] = hop + 1
    return labels


def _span_sum(cumulative, low, high):
    """Inclusive `low..high` sums down the bin axis of a cumulative array."""
    before = (low > 0).reshape((-1,) + (1,) * (cumulative.ndim - 1))
    return cumulative[high] - np.where(before, cumulative[np.maximum(low - 1, 0)], 0)


def crash_free_roads(values, dirty, history, horizon, stride):
    """Window origins and the `[windows, roads]` mask of usable roads: clean across
    the whole lag-and-target span, with at least one observed target."""
    origins = np.arange(history - 1, values.shape[0] - horizon, stride, dtype=np.int64)
    if origins.size == 0:
        raise ValueError("speed history is shorter than one window")
    crashed = np.cumsum(dirty, axis=0, dtype=np.int32)
    observed = np.cumsum(np.isfinite(values), axis=0, dtype=np.int32)
    usable = (_span_sum(crashed, origins - history + 1, origins + horizon) == 0) & (
        _span_sum(observed, origins + 1, origins + horizon) > 0
    )
    keep = usable.any(axis=1)
    return origins[keep], usable[keep]


def split_windows(count, gap):
    """Chronological 70/15/15, dropping `gap` windows at each boundary. Windows
    overlap at stride 1, so a random split would leak neighbouring targets."""
    train_end, val_end = int(count * 0.7), int(count * 0.85)
    splits = {
        "train": np.arange(0, train_end - gap),
        "val": np.arange(train_end, val_end - gap),
        "test": np.arange(val_end, count),
    }
    if any(index.size == 0 for index in splits.values()):
        raise ValueError(f"{count} windows cannot fill three splits with a gap of {gap}")
    return splits


def fitted_cells(reference):
    """`[bins, roads]` cells a window set was fitted on: the targets of its
    windows, not their origins."""
    trained = np.zeros(tuple(reference.values.shape), dtype=bool)
    origins, fitted = reference.origins.numpy(), reference.usable.numpy()
    for step in range(1, reference.horizon + 1):
        trained[origins + step] |= fitted
    return trained


def control_finder(reference, fitted=None):
    """`eligible(origin, road)`: the bins that can stand in as a control window
    for a road, the one rule shared by the real crashes and the injected ones.

    A control is the same road at the same slot of the week, at least
    `history + horizon` bins from the event, in bounds, crash-free across its
    whole lag-and-target span, with an observed target, and -- when `fitted` is
    given -- with no target cell a forecaster was fitted on, or the control arm
    would report in-sample residuals against the event arm's out-of-sample ones.
    Bins are indexed by slot once, and the span tests are cumulative sums.
    """
    history, horizon = reference.history, reference.horizon
    slot = reference.slot.numpy()
    n_bins = len(slot)
    by_slot = {int(s): np.flatnonzero(slot == s) for s in np.unique(slot)}
    dirty = np.cumsum(~reference.clean.numpy(), axis=0, dtype=np.int32)
    seen = np.cumsum(np.isfinite(reference.values.numpy()), axis=0, dtype=np.int32)
    taken = None if fitted is None else np.cumsum(fitted, axis=0, dtype=np.int32)

    def eligible(origin, road):
        t = by_slot[int(slot[origin])]
        t = t[
            (np.abs(t - origin) >= history + horizon)
            & (t - history + 1 >= 0)
            & (t + horizon < n_bins)
        ]
        ok = _span_sum(dirty[:, road], t - history + 1, t + horizon) == 0
        ok &= _span_sum(seen[:, road], t + 1, t + horizon) > 0
        if taken is not None:
            ok &= _span_sum(taken[:, road], t + 1, t + horizon) == 0
        return t[ok]

    return eligible


class Windows(Dataset):
    def __init__(
        self,
        values,
        times,
        static,
        clean,
        origins,
        usable,
        history,
        horizon,
        norm,
        neighbour=None,
        exposure=None,
    ):
        self.values = torch.from_numpy(values)
        self.times = times
        self.clock = torch.from_numpy(clock_features(times))
        self.slot = torch.from_numpy(week_slot(times))
        self.static = torch.from_numpy(static)
        self.clean = torch.from_numpy(clean)
        self.origins = torch.from_numpy(origins)
        self.usable = torch.from_numpy(usable)
        self.neighbour = None if neighbour is None else torch.from_numpy(neighbour)
        self.exposure = None if exposure is None else torch.from_numpy(exposure)
        self.history, self.horizon = history, horizon
        self.mean, self.std = norm
        self.num_roads = values.shape[1]
        self.num_features = len(FEATURES) + static.shape[1] + (neighbour is not None)

    def at(self, origins, usable):
        """Same grid and statistics, different windows."""
        other = copy.copy(self)
        other.origins = torch.from_numpy(np.asarray(origins, dtype=np.int64))
        other.usable = torch.from_numpy(np.asarray(usable, dtype=bool))
        return other

    def factual(self):
        """Every road scorable, so an exposure-conditioned head sees a gradient."""
        return self.at(
            self.origins.numpy(), np.ones((len(self.origins), self.num_roads), dtype=bool)
        )

    def encode(self, speed):
        return (speed - self.mean) / self.std

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        t = int(self.origins[i])
        lag = slice(t - self.history + 1, t + 1)
        lags = self.values[lag]
        future = self.values[t + 1 : t + 1 + self.horizon]
        # A contaminated input is masked like a missing one. Masking only `y` let
        # a clean target read a crashed neighbour inside the receptive field,
        # which reaches the graph models and never the edgeless ones.
        x_mask = torch.isfinite(lags) & self.clean[lag]
        y_seen = torch.isfinite(future)
        clock = self.clock[lag].unsqueeze(1)
        channels = [
            torch.where(x_mask, self.encode(lags), 0.0).unsqueeze(-1),
            clock.expand(self.history, self.num_roads, clock.shape[-1]),
            self.static.expand(self.history, *self.static.shape),
        ]
        if self.neighbour is not None:
            nearby = self.neighbour[lag]
            channels.append(
                torch.where(torch.isfinite(nearby), self.encode(nearby), 0.0).unsqueeze(-1)
            )
        item = {
            "x": torch.cat(channels, dim=-1),
            "x_mask": x_mask,
            "y": torch.where(y_seen, self.encode(future), 0.0),
            "y_mask": y_seen & self.usable[i].unsqueeze(0),
            "origin": self.origins[i],
        }
        if self.exposure is not None:
            item["exposure"] = self.exposure[t + 1 : t + 1 + self.horizon].long()
        return item


def build_windows(tables, cfg, label_exposure=False):
    """Crash-free train/val/test window sets and the road `edge_index`, from the
    `history`, `horizon`, `exposure_hops`, `stride`, `static_features`,
    `drop_zero_speed` and `neighbour_hops` settings.

    `drop_zero_speed` treats an observed 0.0 mph as missing. It is not a clean
    target-side ablation: it also moves the inputs, the normalisation and the
    historical-mean fallback.
    """
    history, horizon, stride = cfg["history"], cfg["horizon"], cfg["stride"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    values, times = align_grid(tables["speeds"], segment_ids)
    if cfg["drop_zero_speed"]:
        values = np.where(values == 0.0, np.nan, values).astype("float32")
    edges = build_edge_index(tables["edges"], segment_ids)
    dirty = crash_cells(tables["crashes"], times, segment_ids, edges, cfg["exposure_hops"], horizon)
    clean = ~dirty
    origins, usable = crash_free_roads(values, dirty, history, horizon, stride)
    splits = split_windows(len(origins), -(-(history + horizon) // stride))

    # Crash-free cells of the training split only: later bins would leak, and a
    # crashed cell would make the fill value for a missing speed crash-depressed.
    cut = int(origins[splits["train"]][-1]) + 1
    seen = values[:cut][clean[:cut]]
    seen = seen[np.isfinite(seen)]
    spread = float(seen.std())
    norm = (float(seen.mean()), spread if spread > 0 else 1.0)

    neighbour = None
    if cfg["neighbour_hops"]:  # real graph, masked cells only, so no crash enters the summary
        masked = np.where(clean & np.isfinite(values), values, np.nan).astype(values.dtype)
        reach = neighbourhood(edges, len(segment_ids), cfg["neighbour_hops"])
        neighbour = smooth_over_neighbourhood(masked, reach)
    exposure = None
    if label_exposure:
        exposure = exposure_labels(tables["crashes"], times, segment_ids, edges, horizon)
    static = encode_static(tables["segments"], segment_ids, cfg["static_features"])
    sets = {
        name: Windows(
            values,
            times,
            static,
            clean,
            origins[index],
            usable[index],
            history,
            horizon,
            norm,
            neighbour,
            exposure,
        )
        for name, index in splits.items()
    }
    return sets, edges


def event_datasets(
    reference,
    crashes,
    segment_ids,
    controls,
    seed,
    held_out=True,
    match_pre_event=True,
    match_hops=0,
    edge_index=None,
):
    """Before/after windows for each matched crash, plus accident-free controls.

    The event origin is the last bin before the crash, so `x` is pre-crash and
    `y` spans it; only the crash road is unmasked. A crash is eligible when it
    is on the grid, `history` bins fit before and `horizon` after, its lag is
    crash-free with an observed bin, it is the first report in its (bin, road),
    and a control exists. `held_out=False` is for the model-free event study,
    where there is nothing to be in-sample of; keeping it on there pushed every
    control into the weeks after its event and cut supply to 1.9 per crash.

    `match_pre_event` picks the controls closest on pre-crash level and trend,
    each scaled by its spread; a matched draw is deterministic, so `seed` only
    matters for the random draw. `match_hops` matches on the mean over the crash
    road's neighbourhood instead. Returns one row per crash, one per (crash,
    control) pair, and the two window sets.
    """
    history, horizon = reference.history, reference.horizon
    values, clean = reference.values.numpy(), reference.clean.numpy()
    times, n_bins = reference.times, values.shape[0]
    eligible = control_finder(reference, fitted_cells(reference) if held_out else None)
    bins, roads, on_grid = crash_index(crashes, times, segment_ids)
    rng = np.random.default_rng(seed)
    level, trend = pre_event_stats(values, history)
    if match_hops:
        reach = neighbourhood(edge_index, len(segment_ids), match_hops)
        level, trend = (smooth_over_neighbourhood(s, reach) for s in (level, trend))
    spread = [max(float(np.nanstd(stat)), 1e-6) for stat in (level, trend)]

    events, pairs, seen = [], [], set()
    for record, crash_bin, road, known in zip(
        crashes["crash_record_id"], bins, roads, on_grid, strict=True
    ):
        origin = int(crash_bin) - 1
        if not known or origin - history + 1 < 0 or origin + horizon >= n_bins:
            continue
        if (origin, int(road)) in seen:  # one disturbance observed once, not several events
            continue
        lag = slice(origin - history + 1, origin + 1)
        if not clean[lag, road].all() or not np.isfinite(values[lag, road]).any():
            continue
        seen.add((origin, int(road)))
        candidates = eligible(origin, road)
        if not len(candidates):
            continue
        shared = {
            "crash_record_id": record,
            "segment_id": int(segment_ids[road]),
            "road": int(road),
        }
        events.append({**shared, "crash_time": times[int(crash_bin)], "origin": origin})
        if match_pre_event:
            terms = [
                np.abs(stat[candidates, road] - stat[origin, road]) / scale
                for stat, scale in zip((level, trend), spread, strict=True)
            ]
            # `nansum`: 3% of events have no pre-event trend, which made every
            # gap NaN and a stable argsort returned bin order. Fall back to level.
            gap = np.nansum(terms, axis=0)
            gap[np.all(np.isnan(terms), axis=0)] = np.inf
            chosen = candidates[np.argsort(gap, kind="stable")[:controls]]
        else:
            chosen = rng.choice(candidates, size=min(controls, len(candidates)), replace=False)
        pairs += [{**shared, "origin": int(t)} for t in np.atleast_1d(chosen)]

    table, control_table = pd.DataFrame(events), pd.DataFrame(pairs)
    if table.empty:
        raise ValueError("no crash has a crash-free history and an eligible control")

    def windows(frame):
        unique = frame.drop_duplicates(subset=["origin", "road"])
        only = np.zeros((len(unique), reference.num_roads), dtype=bool)
        only[np.arange(len(unique)), unique["road"].to_numpy()] = True
        return reference.at(unique["origin"].to_numpy(), only)

    return table, control_table, windows(table), windows(control_table)
