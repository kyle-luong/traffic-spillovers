"""Windows, masks, splits, exposure and matched controls: the scientific core.

The rule this module owns: a crash contaminates its own road and every road
within `exposure_hops` for `horizon` bins after it is reported, undirected; a
road is dropped from a window's targets if any contaminated cell falls in its
lag or target span; and contaminated cells are kept out of the historical-mean
table and the normalisation statistics. Fitting them would put the slowdown
inside the very counterfactual it is measured against.

Batch contract. `x` is `[batch, history, roads, features]` with channels
`speed, tod_sin, tod_cos, dow_sin, dow_cos` then any static road columns and
the optional neighbour-mean channel; `y` is `[batch, horizon, roads]`; `x_mask`
and `y_mask` match their tensor's axes. Speeds are normalised on crash-free
training cells only, and a missing or contaminated speed is zero (the training
mean) with a false mask.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import Tensor
from torch.utils.data import Dataset

from data import BIN_MINUTES, FREQ, TABLES, align_grid, load_speed_dataset, local_time
from graph import build_edge_index, neighbourhood

BINS_PER_DAY = 24 * 60 // BIN_MINUTES
WEEK_SLOTS = 7 * BINS_PER_DAY
FEATURES = ("speed", "tod_sin", "tod_cos", "dow_sin", "dow_cos")
#: Factual exposure states, indexed by `exposure_labels`.
EXPOSURES = ("none", "own", "hop1", "hop2")


def processed_tables(
    speeds_dir: Path,
    crash_audit: pd.DataFrame,
    segments: pd.DataFrame,
    edges: pd.DataFrame,
    window: tuple[str, str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Join speeds, matched crashes and the road graph into the model contract.

    Three narrowing judgement calls: only `matched` crashes become events, since
    an unmatched crash has no road to attribute a slowdown to; only segments
    with an observed speed in the window become nodes, so the dense
    `[bins, roads]` grid is not mostly empty columns; and only the window's
    upper bound filters crashes, because contamination runs forward and a crash
    just before the window still touches its first bins.
    """
    speeds = load_speed_dataset(speeds_dir, window)
    observed = speeds.loc[speeds["speed"].notna(), "segment_id"].unique()
    keep = np.sort(np.array(sorted(set(observed) & set(segments["segment_id"]))))
    if not keep.size:
        raise ValueError("no segment has both an observed speed and a node in the road graph")

    crashes = crash_audit.loc[crash_audit["match_status"] == "matched"].copy()
    crashes["crash_time"] = pd.to_datetime(crashes["crash_time"])
    crashes = crashes.loc[crashes["segment_id"].notna()]
    crashes["segment_id"] = crashes["segment_id"].astype("int64")
    crashes = crashes.loc[crashes["segment_id"].isin(keep)]
    if window is not None:
        crashes = crashes.loc[crashes["crash_time"] < pd.Timestamp(window[1])]

    return {
        "speeds": speeds.loc[speeds["segment_id"].isin(keep)].reset_index(drop=True),
        "crashes": crashes[list(TABLES["crashes"])].reset_index(drop=True),
        "segments": segments.loc[segments["segment_id"].isin(keep)].reset_index(drop=True),
        "edges": edges.loc[edges["src"].isin(keep) & edges["dst"].isin(keep)].reset_index(
            drop=True
        ),
    }


def clock_features(times: pd.DatetimeIndex) -> np.ndarray:
    """Cyclic time-of-day and day-of-week in local time, `[bins, 4]`."""
    local = local_time(times)
    day = 2 * np.pi * (np.asarray(local.hour) * 60 + np.asarray(local.minute)) / 1440
    week = 2 * np.pi * np.asarray(local.day_of_week) / 7
    return np.stack([np.sin(day), np.cos(day), np.sin(week), np.cos(week)], 1).astype("float32")


def week_slot(times: pd.DatetimeIndex) -> np.ndarray:
    """Which of the week's 1008 ten-minute slots each bin falls in, local time."""
    local = local_time(times)
    per_hour = 60 // BIN_MINUTES
    into_day = np.asarray(local.hour) * per_hour + np.asarray(local.minute) // BIN_MINUTES
    return (np.asarray(local.day_of_week) * BINS_PER_DAY + into_day).astype("int64")


def encode_static(
    segments: pd.DataFrame, segment_ids: np.ndarray, columns: tuple[str, ...]
) -> np.ndarray:
    """Standardised static road features, `[roads, features]`; empty when unused."""
    if not columns:
        return np.zeros((len(segment_ids), 0), dtype="float32")
    missing = [c for c in columns if c not in segments.columns]
    if missing:
        raise ValueError(f"segments table has no columns {missing}")
    table = segments.set_index("segment_id").reindex(segment_ids)[list(columns)]
    values = np.nan_to_num(table.to_numpy("float32"))
    spread = values.std(0)
    return ((values - values.mean(0)) / np.where(spread > 0, spread, 1.0)).astype("float32")


def pre_event_stats(values: np.ndarray, history: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean speed over the `history` bins ending at each bin, and its trend.

    `[bins, roads]` each, NaN where nothing was observed. The trend is the
    second half's mean minus the first half's, enough to tell a road that was
    already slowing from one holding steady. Computed once over the whole grid,
    because matching needs it for every candidate control bin.
    """
    bins = values.shape[0]
    finite = np.isfinite(values)
    total = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(np.where(finite, values, 0.0), 0)])
    count = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(finite, 0)])

    def mean(width: int, back: int) -> np.ndarray:
        high = np.clip(np.arange(bins) + 1 - back, 0, bins)
        low = np.clip(high - width, 0, bins)
        seen = count[high] - count[low]
        return np.divide(
            total[high] - total[low], seen, out=np.full_like(total[high], np.nan), where=seen > 0
        )

    half = history // 2
    return mean(history, 0), mean(half, 0) - mean(history - half, half)


def smooth_over_neighbourhood(stat: np.ndarray, reach: sp.csr_matrix) -> np.ndarray:
    """Mean of a `[bins, roads]` statistic over each road's neighbourhood.

    Unobserved cells are left out of the average rather than counted as zero.
    """
    finite = np.isfinite(stat)
    weights = reach.astype(stat.dtype)
    total = np.where(finite, stat, 0.0) @ weights.T
    count = finite.astype(stat.dtype) @ weights.T
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def crash_index(
    crashes: pd.DataFrame, times: pd.DatetimeIndex, segment_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each crash's (bin, road), and a mask of the ones that land on this grid.

    A crash on a segment that is not a road here is rejected, not snapped to a
    neighbour: `searchsorted` alone returns an insertion point, so segment 25
    against roads [10, 20, 30, 40] would come back as road 30 and the effect
    would be measured on a road that never had the crash. A `NaT` crash time
    must not become bin 0 either. A crash *before* the grid keeps its negative
    bin, so `crash_cells` can still mask the part of its wake that lands inside.
    """
    when = pd.to_datetime(crashes["crash_time"]).dt.floor(FREQ)
    dated = when.notna().to_numpy()
    bins = np.full(len(when), -1, dtype=np.int64)
    bins[dated] = (when[dated] - times[0]) // pd.Timedelta(FREQ)
    wanted = crashes["segment_id"].to_numpy()
    roads = np.minimum(np.searchsorted(segment_ids, wanted), len(segment_ids) - 1)
    return bins, roads, (segment_ids[roads] == wanted) & dated & (bins < len(times))


def crash_cells(
    crashes: pd.DataFrame,
    times: pd.DatetimeIndex,
    segment_ids: np.ndarray,
    edge_index: Tensor,
    hops: int,
    horizon: int,
) -> np.ndarray:
    """`[bins, roads]` bool: cells a crash contaminates, `hops` across the graph
    and `horizon` bins forward. The forward extent is an assumption, not a
    measurement, and officers round crash times, so the backward extent is not
    exact either."""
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


def exposure_labels(
    crashes: pd.DataFrame,
    times: pd.DatetimeIndex,
    segment_ids: np.ndarray,
    edge_index: Tensor,
    horizon: int,
) -> np.ndarray:
    """`[bins, roads]` int8 index into `EXPOSURES`.

    The nearest crash wins, so a road exposed by two at once takes the smaller
    hop rather than being dropped or counted twice.
    """
    labels = np.zeros((len(times), len(segment_ids)), dtype=np.int8)
    for hop in reversed(range(len(EXPOSURES) - 1)):
        labels[crash_cells(crashes, times, segment_ids, edge_index, hop, horizon)] = hop + 1
    return labels


def _span_sum(cumulative: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Inclusive `low..high` sums down the bin axis, vectorised over origins."""
    before = np.where((low > 0)[:, None], cumulative[np.maximum(low - 1, 0)], 0)
    return cumulative[high] - before


def crash_free_roads(
    values: np.ndarray, dirty: np.ndarray, history: int, horizon: int, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Window origins, and the `[windows, roads]` mask of usable roads."""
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


def split_windows(count: int, fracs: tuple[float, float, float], gap: int) -> dict[str, np.ndarray]:
    """Chronological split, dropping `gap` *windows* at each boundary.

    Windows overlap at stride 1, so a random split would leak neighbouring
    targets into training. `gap` is in windows, so the caller converts: a window
    every `stride` bins needs `ceil((history + horizon) / stride)` of them to
    cover the span that would otherwise straddle a boundary.
    """
    train_end = int(count * fracs[0])
    val_end = train_end + int(count * fracs[1])
    splits = {
        "train": np.arange(0, train_end - gap),
        "val": np.arange(train_end, val_end - gap),
        "test": np.arange(val_end, count),
    }
    if any(index.size == 0 for index in splits.values()):
        raise ValueError(
            f"{count} windows cannot fill three splits with a gap of {gap}; "
            "lower --history/--horizon or use a longer speed history"
        )
    return splits


def fitted_cells(reference: Windows) -> np.ndarray:
    """`[bins, roads]` cells a window set was fitted on.

    The fitted cells are the *targets* of its windows, not their origins: a
    window at origin `o` learns from `[o+1, o+horizon]`. Marking origins let a
    control whose own targets had been fitted pass a held-out check.
    """
    trained = np.zeros(tuple(reference.values.shape), dtype=bool)
    origins, fitted = reference.origins.numpy(), reference.usable.numpy()
    for step in range(1, reference.horizon + 1):
        trained[origins + step] |= fitted
    return trained


class Windows(Dataset):
    def __init__(
        self,
        values: np.ndarray,
        times: pd.DatetimeIndex,
        static: np.ndarray,
        clean: np.ndarray,
        origins: np.ndarray,
        usable: np.ndarray,
        history: int,
        horizon: int,
        norm: tuple[float, float],
        neighbour: np.ndarray | None = None,
        exposure: np.ndarray | None = None,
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

    def at(self, origins: np.ndarray, usable: np.ndarray) -> Windows:
        """Same grid and statistics, different windows -- for event/control sets."""
        other = copy.copy(self)
        other.origins = torch.from_numpy(np.asarray(origins, dtype=np.int64))
        other.usable = torch.from_numpy(np.asarray(usable, dtype=bool))
        return other

    def factual(self) -> Windows:
        """Same windows with exposed roads scorable, for factual supervision.

        The forecasting sets keep only crash-free roads, so an exposure-
        conditioned head would otherwise never see a gradient.
        """
        usable = np.ones((len(self.origins), self.num_roads), dtype=bool)
        return self.at(self.origins.numpy(), usable)

    def encode(self, speed):
        return (speed - self.mean) / self.std

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        t = int(self.origins[i])
        lag = slice(t - self.history + 1, t + 1)
        lags = self.values[lag]
        future = self.values[t + 1 : t + 1 + self.horizon]
        # A contaminated input is masked exactly like a missing one. Masking only
        # `y` let a clean target read a crashed neighbour inside the receptive
        # field -- about 18% of usable training targets did -- which puts a real
        # slowdown inside the no-crash counterfactual and reaches `gcn`/`sage`
        # but never the edgeless `mlp`, confounding the one graph comparison.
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


def build_windows(
    tables: dict[str, pd.DataFrame],
    history: int = 12,
    horizon: int = 6,
    exposure_hops: int = 2,
    stride: int = 1,
    static_features: tuple[str, ...] = (),
    drop_zero_speed: bool = False,
    neighbour_hops: int = 0,
    label_exposure: bool = False,
) -> tuple[dict[str, Windows], Tensor]:
    """Crash-free train/validation/test window sets, and the road `edge_index`.

    `drop_zero_speed` treats an observed 0.0 mph as missing. Whether 0.0 is a
    real standstill or a second sentinel is unresolved: at the midpoint 164 rows
    of exactly 0.0 carried 31% of the pooled effect. It is **not** a clean
    target-side ablation -- a dropped zero also moves the inputs, the
    normalisation statistics and the historical-mean fallback -- so the default
    keeps zeros and the frozen baseline reproducible.
    """
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    values, times = align_grid(tables["speeds"], segment_ids)
    if drop_zero_speed:
        values = np.where(values == 0.0, np.nan, values).astype("float32")
    edges = build_edge_index(tables["edges"], segment_ids)
    if len(tables["edges"]) and not edges.size(1):
        raise ValueError(
            f"none of the {len(tables['edges'])} edges name two known segments; check that "
            "edges.src/dst use the same ids and dtype as segments.segment_id"
        )

    dirty = crash_cells(tables["crashes"], times, segment_ids, edges, exposure_hops, horizon)
    clean = ~dirty
    origins, usable = crash_free_roads(values, dirty, history, horizon, stride)
    splits = split_windows(len(origins), (0.7, 0.15, 0.15), -(-(history + horizon) // stride))

    # Crash-free cells of the training split only: later bins would leak, and a
    # crashed cell would make the fill value for a missing speed crash-depressed.
    cut = int(origins[splits["train"]][-1]) + 1
    seen = values[:cut][clean[:cut]]
    seen = seen[np.isfinite(seen)]
    if not seen.size:
        raise ValueError("no crash-free observed speeds in the training split to normalise with")
    spread = float(seen.std())
    norm = (float(seen.mean()), spread if spread > 0 else 1.0)

    # Built from the real graph and from masked cells only, so a crashed or
    # unobserved neighbour cannot enter the summary a no-crash forecast reads.
    neighbour = None
    if neighbour_hops:
        masked = np.where(clean & np.isfinite(values), values, np.nan).astype(values.dtype)
        neighbour = smooth_over_neighbourhood(
            masked, neighbourhood(edges, len(segment_ids), neighbour_hops)
        )
    exposure = None
    if label_exposure:
        exposure = exposure_labels(tables["crashes"], times, segment_ids, edges, horizon)

    static = encode_static(tables["segments"], segment_ids, tuple(static_features))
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
        )  # fmt: skip
        for name, index in splits.items()
    }
    return sets, edges


def event_datasets(
    reference: Windows,
    crashes: pd.DataFrame,
    segment_ids: np.ndarray,
    controls: int = 5,
    seed: int = 42,
    held_out: bool = True,
    match_pre_event: bool = True,
    match_hops: int = 0,
    edge_index: Tensor | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, Windows, Windows]:
    """Before/after windows for each matched crash, plus accident-free controls.

    The event origin is the last bin before the crash, so `x` is entirely
    pre-crash and `y` spans the crash itself. Only the crash's own road is
    unmasked, so a window scores that road and nothing else.

    A crash is eligible when it is on the grid, `history` bins fit before and
    `horizon` after, its pre-crash lag is crash-free with at least one observed
    bin, it is the first report in its (bin, road), and a control exists. Both
    arms are held to the same standard, which is what makes a control a placebo
    rather than a flattering one: a control is the same road at the same slot of
    the week in another week, crash-free across its whole span within the same
    `exposure_hops` radius, with an observed target, and -- when `held_out` --
    never a cell a forecaster was fitted on. Without that last rule the control
    arm reports in-sample residuals against the event arm's out-of-sample ones.

    `held_out=False` waives it for an estimator with no model, where there is
    nothing to be in-sample of. Keeping it on costs more than it sounds: on the
    frozen data it pushed every control into the weeks *after* its event (mean
    +3.3 weeks, 88% later) and cut supply to 1.9 per crash. Never pass False for
    a model-based estimate.

    `match_pre_event` picks the eligible controls closest on pre-crash speed
    level and trend instead of drawing at random; both differences are scaled by
    their spread so neither dominates. **`seed` then draws nothing** -- a
    matched draw is deterministic. Vary the control draw with
    `match_pre_event=False`, not with `seed`. `match_hops` widens what is
    matched on to the mean over the crash road's `match_hops`-hop neighbourhood.

    Returns one row per crash, one row per (crash, control) pair, and the two
    window sets. The event set holds one window per crash: repeating it once per
    control would shrink the intervals without adding information.
    """
    if controls < 1:
        raise ValueError(f"controls must be at least 1, got {controls}")
    if match_hops and not match_pre_event:
        raise ValueError("match_hops has no effect without match_pre_event")
    if len(segment_ids) != reference.num_roads:
        raise ValueError("segment_ids does not match the grid these windows were built on")
    history, horizon = reference.history, reference.horizon
    values, clean = reference.values.numpy(), reference.clean.numpy()
    slot = reference.slot.numpy()
    times, n_bins = reference.times, values.shape[0]

    trained = fitted_cells(reference) if held_out else np.zeros(values.shape, dtype=bool)
    bins, roads, on_grid = crash_index(crashes, times, segment_ids)
    rng = np.random.default_rng(seed)
    level, trend = pre_event_stats(values, history)
    if match_hops:
        if edge_index is None:
            raise ValueError("match_hops needs edge_index to build the neighbourhood")
        reach = neighbourhood(edge_index, len(segment_ids), match_hops)
        level, trend = (smooth_over_neighbourhood(s, reach) for s in (level, trend))
    # Scaled, or the ~25 mph level would swamp the ~0.1 mph trend.
    spread = [max(float(np.nanstd(stat)), 1e-6) for stat in (level, trend)]

    events, pairs, seen = [], [], set()
    for record, crash_bin, road, known in zip(
        crashes["crash_record_id"], bins, roads, on_grid, strict=True
    ):
        origin = int(crash_bin) - 1
        if not known or origin - history + 1 < 0 or origin + horizon >= n_bins:
            continue
        # Several reports can land in one bin on one road: that is one
        # disturbance observed once, not several events.
        if (origin, int(road)) in seen:
            continue
        lag = slice(origin - history + 1, origin + 1)
        if not clean[lag, road].all() or not np.isfinite(values[lag, road]).any():
            continue
        seen.add((origin, int(road)))

        usable = [
            int(t)
            for t in np.flatnonzero(slot == slot[origin])
            if abs(t - origin) >= history + horizon
            and t - history + 1 >= 0
            and t + horizon < n_bins
            and not trained[t + 1 : t + 1 + horizon, road].any()
            and clean[t - history + 1 : t + horizon + 1, road].all()
            and np.isfinite(values[t + 1 : t + 1 + horizon, road]).any()
        ]
        if not usable:
            continue

        shared = {
            "crash_record_id": record,
            "segment_id": int(segment_ids[road]),
            "road": int(road),
        }
        events.append({**shared, "crash_time": times[int(crash_bin)], "origin": origin})
        if match_pre_event:
            candidates = np.array(usable)
            terms = [
                np.abs(stat[candidates, road] - stat[origin, road]) / scale
                for stat, scale in zip((level, trend), spread, strict=True)
            ]
            # `nansum`, not `sum`: 3% of events have no pre-event trend of their
            # own, which made every candidate's gap NaN, and a stable argsort
            # then returned bin order -- neither matched nor random. Falling back
            # to the level alone keeps those events matched on something.
            gap = np.nansum(terms, axis=0)
            gap[np.all(np.isnan(terms), axis=0)] = np.inf
            chosen = candidates[np.argsort(gap, kind="stable")[:controls]]
        else:
            chosen = rng.choice(usable, size=min(controls, len(usable)), replace=False)
        pairs += [{**shared, "origin": int(t)} for t in np.atleast_1d(chosen)]

    table, control_table = pd.DataFrame(events), pd.DataFrame(pairs)
    if table.empty:
        raise ValueError(
            "no crash has both a crash-free pre-crash history and an eligible control; "
            "widen the speed window or lower --history/--horizon"
        )

    def windows(frame: pd.DataFrame) -> Windows:
        unique = frame.drop_duplicates(subset=["origin", "road"])
        only = np.zeros((len(unique), reference.num_roads), dtype=bool)
        only[np.arange(len(unique)), unique["road"].to_numpy()] = True
        return reference.at(unique["origin"].to_numpy(), only)

    return table, control_table, windows(table), windows(control_table)
