"""Windows, masks, splits, exposure labels and matched controls.

`x` is `[batch, history, roads, features]`, `y` is `[batch, horizon, roads]`; speeds
are normalised on crash-free training cells, and a missing or crash-contaminated
speed is zero with a false mask."""

import copy

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset

from traffic_spillovers.data import BIN_MINUTES, FREQ
from traffic_spillovers.graph import build_edge_index, neighbourhood

BINS_PER_DAY = 24 * 60 // BIN_MINUTES
WEEK_SLOTS = 7 * BINS_PER_DAY
FEATURES = ("speed", "tod_sin", "tod_cos", "dow_sin", "dow_cos")
EXPOSURES = ("none", "own", "hop1", "hop2")


def processed_tables(crash_audit, segments, edges, directed, end):
    """The road tables and the crashes matched to their nodes. Only `end` filters crashes,
    since contamination runs forward from one reported before an era begins."""
    crashes = crash_audit.loc[crash_audit["match_status"] == "matched"].copy()
    crashes["crash_time"] = pd.to_datetime(crashes["crash_time"])
    crashes["segment_id"] = crashes["segment_id"].astype("int64")
    crashes = crashes.loc[crashes["segment_id"].isin(segments["segment_id"])]
    crashes = crashes.loc[crashes["crash_time"] < pd.Timestamp(end)]
    columns = ["crash_record_id", "crash_time", "segment_id", "distance_m"]
    return {
        "crashes": crashes[columns].reset_index(drop=True),
        "segments": segments,
        "edges": edges,
        "directed_edges": directed,
    }


def clock_features(times):
    day = 2 * np.pi * (np.asarray(times.hour) * 60 + np.asarray(times.minute)) / 1440
    week = 2 * np.pi * np.asarray(times.day_of_week) / 7
    return np.stack([np.sin(day), np.cos(day), np.sin(week), np.cos(week)], 1).astype("float32")


def week_slot(times):
    into_day = (
        np.asarray(times.hour) * (60 // BIN_MINUTES) + np.asarray(times.minute) // BIN_MINUTES
    )
    return (np.asarray(times.day_of_week) * BINS_PER_DAY + into_day).astype("int64")


def encode_static(segments, segment_ids, columns):
    if not columns:
        return np.zeros((len(segment_ids), 0), dtype="float32")
    table = segments.set_index("segment_id").reindex(segment_ids)[list(columns)]
    values = np.nan_to_num(table.to_numpy("float32"))
    spread = values.std(0)
    return ((values - values.mean(0)) / np.where(spread > 0, spread, 1.0)).astype("float32")


def pre_event_stats(values, history, lag=0):
    """Per bin and road: the mean over the `history` bins ending `lag` bins earlier, and
    the second half's mean minus the first half's; NaN where unobserved."""
    bins, roads = values.shape
    finite = np.isfinite(values)
    # float64 running sums: a float32 cumsum over a year of bins loses ~0.01 mph.
    total = np.zeros((bins + 1, roads))
    np.cumsum(np.where(finite, values, 0.0), 0, dtype=np.float64, out=total[1:])
    count = np.zeros((bins + 1, roads), dtype=np.int32)
    np.cumsum(finite, 0, dtype=np.int32, out=count[1:])

    def mean(width, back):  # in place, so a call holds two [bins, roads] arrays at most
        high = np.clip(np.arange(bins) + 1 - back, 0, bins)
        low = np.clip(high - width, 0, bins)
        seen = count[high]
        seen -= count[low]
        summed = total[high]
        summed -= total[low]
        np.divide(summed, seen, out=summed, where=seen > 0)
        summed[seen == 0] = np.nan
        return summed

    half = history // 2
    return mean(history, lag), mean(half, lag) - mean(history - half, half + lag)


def smooth_over_neighbourhood(stat, reach):
    finite = np.isfinite(stat)
    weights = reach.astype(stat.dtype)
    total = np.where(finite, stat, 0.0) @ weights.T
    count = finite.astype(stat.dtype) @ weights.T
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def crash_index(crashes, times, segment_ids):
    """Each crash's (bin, road) and whether it is on this grid. An unknown segment is
    rejected, not snapped; a NaT is not bin 0; a crash before the grid keeps its
    negative bin so its wake can still be masked."""
    when = pd.to_datetime(crashes["crash_time"]).dt.floor(FREQ)
    dated = when.notna().to_numpy()
    bins = np.full(len(when), -1, dtype=np.int64)
    bins[dated] = (when[dated] - times[0]) // pd.Timedelta(FREQ)
    wanted = crashes["segment_id"].to_numpy()
    roads = np.minimum(np.searchsorted(segment_ids, wanted), len(segment_ids) - 1)
    return bins, roads, (segment_ids[roads] == wanted) & dated & (bins < len(times))


def crash_cells(crashes, times, segment_ids, edge_index, hops, horizon):
    """`[bins, roads]` a crash contaminates: `hops` undirected hops, `horizon` bins forward."""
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
    """`[bins, roads]` index into `EXPOSURES`; the nearer crash wins."""
    labels = np.zeros((len(times), len(segment_ids)), dtype=np.int8)
    for hop in reversed(range(len(EXPOSURES) - 1)):
        labels[crash_cells(crashes, times, segment_ids, edge_index, hop, horizon)] = hop + 1
    return labels


def _span_sum(cumulative, low, high):
    """Inclusive `low..high` sums down the bin axis of a cumulative array."""
    before = (low > 0).reshape((-1,) + (1,) * (cumulative.ndim - 1))
    return cumulative[high] - np.where(before, cumulative[np.maximum(low - 1, 0)], 0)


def crash_free_roads(values, dirty, history, horizon, stride):
    """Window origins and the `[windows, roads]` mask of roads clean over the whole
    lag-and-target span with an observed target."""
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
    """Chronological 70/15/15 with `gap` windows dropped at each boundary: windows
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
    """`[bins, roads]` cells a window set's targets covered."""
    trained = np.zeros(tuple(reference.values.shape), dtype=bool)
    origins, fitted = reference.origins.numpy(), reference.usable.numpy()
    for step in range(1, reference.horizon + 1):
        trained[origins + step] |= fitted
    return trained


def matching_scales(stats, until=None):
    """One spread per statistic, from the bins before `until`: a held-out comparison must
    pass its training cut, so no later outcome sets how level trades against trend."""
    return [max(float(np.nanstd(stat[:until])), 1e-6) for stat in stats]


def nearest_pre_event(candidates, origin, road, stats, spread, controls):
    """The `controls` candidate origins nearest this road's pre-event level and trend."""
    terms = [
        np.abs(stat[candidates, road] - stat[origin, road]) / scale
        for stat, scale in zip(stats, spread, strict=True)
    ]
    gap = np.nansum(terms, axis=0)  # level alone when a trend is unobserved
    gap[np.all(np.isnan(terms), axis=0)] = np.inf
    return candidates[np.argsort(gap, kind="stable")[:controls]]


def control_finder(reference, fitted=None):
    """`eligible(origin, road)`: control origins for a road in chronological order: same
    slot of the week, at least history+horizon bins away, in bounds, crash-free over the
    whole span, an observed target, and never a fitted target cell."""
    history, horizon = reference.history, reference.horizon
    slot = reference.slot.numpy()
    n_bins = len(slot)
    order = np.argsort(slot, kind="stable")  # bins grouped by slot, chronological within
    bounds = np.searchsorted(slot[order], np.arange(WEEK_SLOTS + 1))
    dirty = np.cumsum(~reference.clean.numpy(), axis=0, dtype=np.int32)
    seen = np.cumsum(np.isfinite(reference.values.numpy()), axis=0, dtype=np.int32)
    taken = None if fitted is None else np.cumsum(fitted, axis=0, dtype=np.int32)

    def eligible(origin, road):
        s = slot[origin]
        t = order[bounds[s] : bounds[s + 1]]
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
        self.mean, self.std = 0.0, 1.0  # build_windows sets both from the training cells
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
        # A contaminated input is masked like a missing one; masking only `y` let a
        # clean target read a crashed neighbour through the graph models alone.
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


def views(reference, frame):
    """One window per (origin, road) row of `frame`, scoring that road only."""
    unique = frame.drop_duplicates(subset=["origin", "road"])
    only = np.zeros((len(unique), reference.num_roads), dtype=bool)
    only[np.arange(len(unique)), unique["road"].to_numpy()] = True
    return reference.at(unique["origin"].to_numpy(), only)


def build_windows(tables, cfg, label_exposure=False):
    """Crash-free window sets and the road `edge_index`: the recent era split into
    train/val/test, and each era of `cfg["extra_eras"]` whole under its own name. An era is
    its own gap-free grid, so no window, crash wake or control spans two archives."""
    history, horizon, stride = cfg["history"], cfg["horizon"], cfg["stride"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    edges = build_edge_index(tables["edges"], segment_ids)
    static = encode_static(tables["segments"], segment_ids, cfg["static_features"])
    whole = {}
    for era in ("recent", *cfg["extra_eras"]):
        frame = tables[f"speeds-{era}"]
        if list(frame.columns[1:]) != [str(segment) for segment in segment_ids]:
            raise ValueError(f"speeds-{era} is not on the study's road nodes")
        values, times = frame.iloc[:, 1:].to_numpy("float32"), pd.DatetimeIndex(frame["time"])
        if cfg["drop_zero_speed"]:  # moves the inputs, normalisation and historical mean too
            values = np.where(values == 0.0, np.nan, values).astype("float32")
        dirty = crash_cells(
            tables["crashes"], times, segment_ids, edges, cfg["exposure_hops"], horizon
        )
        origins, usable = crash_free_roads(values, dirty, history, horizon, stride)
        neighbour = exposure = None
        if cfg["neighbour_hops"]:  # real graph, masked cells only
            masked = np.where(~dirty & np.isfinite(values), values, np.nan).astype(values.dtype)
            reach = neighbourhood(edges, len(segment_ids), cfg["neighbour_hops"])
            neighbour = smooth_over_neighbourhood(masked, reach)
        if label_exposure:
            exposure = exposure_labels(tables["crashes"], times, segment_ids, edges, horizon)
        whole[era] = Windows(
            values, times, static, ~dirty, origins, usable, history, horizon, neighbour, exposure
        )
    recent = whole.pop("recent")
    splits = split_windows(len(recent), -(-(history + horizon) // stride))
    sets = {
        name: recent.at(recent.origins.numpy()[index], recent.usable.numpy()[index])
        for name, index in splits.items()
    }
    # Normalise on crash-free training cells only: later recent bins would leak and a
    # crashed cell would make the fill value for a missing speed crash-depressed.
    cut = int(sets["train"].origins[-1]) + 1
    training = [(recent, cut), *((data, None) for data in whole.values())]
    seen = np.concatenate(
        [data.values.numpy()[:end][data.clean.numpy()[:end]] for data, end in training]
    )
    seen = seen[np.isfinite(seen)]
    spread = float(seen.std())
    sets |= whole
    for data in sets.values():
        data.mean, data.std = float(seen.mean()), spread if spread > 0 else 1.0
    return sets, edges


def event_datasets(
    reference,
    crashes,
    segment_ids,
    controls,
    seed,
    stats,
    held_out=True,
    match_pre_event=True,
    match_hops=0,
    edge_index=None,
    max_gap=None,
):
    """One row per eligible crash (origin = the last bin before it; crash-free observed
    history; first report in its cell; at least one control) and one per (crash,
    control) pair: the controls nearest on pre-crash level and trend from `stats`, or
    a seeded random draw; with `held_out`, never a cell a forecaster was fitted on, and
    the matching scales come from the bins up to the last training origin. `max_gap`
    keeps only controls within that many bins of the crash."""
    history, horizon = reference.history, reference.horizon
    values, clean = reference.values.numpy(), reference.clean.numpy()
    times, n_bins = reference.times, values.shape[0]
    eligible = control_finder(reference, fitted_cells(reference) if held_out else None)
    bins, roads, on_grid = crash_index(crashes, times, segment_ids)
    rng = np.random.default_rng(seed)
    level, trend = stats
    if match_hops:
        reach = neighbourhood(edge_index, len(segment_ids), match_hops)
        level, trend = (smooth_over_neighbourhood(s, reach) for s in (level, trend))
    until = int(reference.origins[-1]) + 1 if held_out else None
    spread = matching_scales((level, trend), until)

    events, pairs, seen = [], [], set()
    for record, crash_bin, road, known in zip(
        crashes["crash_record_id"], bins, roads, on_grid, strict=True
    ):
        origin = int(crash_bin) - 1
        if not known or origin - history + 1 < 0 or origin + horizon >= n_bins:
            continue
        if (origin, int(road)) in seen:  # one disturbance observed once
            continue
        lag = slice(origin - history + 1, origin + 1)
        if not clean[lag, road].all() or not np.isfinite(values[lag, road]).any():
            continue
        seen.add((origin, int(road)))
        candidates = eligible(origin, road)
        if max_gap:
            candidates = candidates[np.abs(candidates - origin) <= max_gap]
        if not len(candidates):
            continue
        shared = {
            "crash_record_id": record,
            "segment_id": int(segment_ids[road]),
            "road": int(road),
        }
        events.append({**shared, "crash_time": times[int(crash_bin)], "origin": origin})
        if match_pre_event:
            chosen = nearest_pre_event(candidates, origin, road, (level, trend), spread, controls)
        else:
            chosen = rng.choice(candidates, size=min(controls, len(candidates)), replace=False)
        pairs += [{**shared, "origin": int(t)} for t in np.atleast_1d(chosen)]
    if not events:
        raise ValueError("no crash has a crash-free history and an eligible control")
    return pd.DataFrame(events), pd.DataFrame(pairs)
