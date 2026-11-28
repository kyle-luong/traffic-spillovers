"""Chicago speeds and crashes: acquisition, Parquet conversion, loading, the grid."""

import hashlib
import http.client
import json
import os
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

FREQ = "10min"
BIN_MINUTES = 10
PORTAL = "https://data.cityofchicago.org/resource"
#: The two Traffic Tracker archives and the whole days each serves. They share segment
#: ids, schema and Chicago local timestamps; nothing was published between them.
ARCHIVES = (
    ("sxs8-h27x", date(2018, 3, 1), date(2023, 9, 8)),
    ("4g9f-3jbs", date(2024, 6, 11), date(2026, 5, 1)),
)
CRASHES = "85ca-t3if"
LIMIT = 10_000_000  # rows a request may return; a day of speeds is about 150 thousand
#: kind -> the timestamp column, the columns fetched, and the span of one request: the
#: older speed archive answers a day in seconds and a week in minutes; a month of crashes
#: is about ten thousand records.
SOURCES = {
    "speeds": ("time", "time,segment_id,speed,bus_count", "D"),
    "crashes": (
        "crash_date",
        "crash_record_id,crash_date,crash_type,damage,street_no,"
        "street_direction,street_name,latitude,longitude",
        "MS",
    ),
}
TABLES = ("crashes", "segments", "edges", "directed_edges")  # beside one speed grid per era


def _get(url, destination):
    token = os.environ.get("CHICAGO_DATA_APP_TOKEN")
    request = urllib.request.Request(url, headers={"X-App-Token": token} if token else {})
    part = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=300) as response, part.open("wb") as out:
                shutil.copyfileobj(response, out)
            break
        except (OSError, http.client.HTTPException) as error:  # 5xx, 429, dropped connections
            code = getattr(error, "code", 500)
            if attempt == 4 or (code < 500 and code != 429):
                raise
            time.sleep(60 * (attempt + 1))
    part.replace(destination)


def _soda(dataset, select, where):
    query = {"$limit": LIMIT, "$select": select, "$where": where}
    return f"{PORTAL}/{dataset}.csv?" + urllib.parse.urlencode(query)


def archive(start, end):
    """The one archive holding all of `[start, end)`; a span reaching into the gap is refused."""
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    inside = [name for name, opened, closed in ARCHIVES if opened <= first and last <= closed]
    if not inside:
        raise ValueError(f"[{start}, {end}) is not inside one archive of {ARCHIVES}")
    return inside[0]


def partitions(kind, start, end):
    """The dataset and one `(file stem, filter)` per request: half-open spans that tile
    `[start, end)`, cut at every midnight for speeds and at every month start for crashes."""
    column, _, step = SOURCES[kind]
    dataset = archive(start, end) if kind == "speeds" else CRASHES
    inner = pd.date_range(start, end, freq=step).date
    edges = sorted({date.fromisoformat(start), *inner, date.fromisoformat(end)})
    return dataset, [
        (f"{dataset}_{a}_{b}", f"{column} >= '{a}T00:00:00' AND {column} < '{b}T00:00:00'")
        for a, b in zip(edges, edges[1:], strict=False)
    ]


def fetch(kind, start, end, data_dir):
    """Every partition's rows and, beside them, the portal's own count of the same query.
    A file, cached or new, stands only if it ends on a whole row and holds exactly the
    counted rows; otherwise both are fetched once more, and a second mismatch is an error."""
    dataset, wanted = partitions(kind, start, end)
    folder = data_dir / "chunks"
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, where in wanted:
        chunk, counted = folder / f"{stem}.csv", folder / f"{stem}.count"
        for _ in range(2):
            for path, select in ((chunk, SOURCES[kind][1]), (counted, "count(*)")):
                if not path.is_file():
                    print(f"get  {path.name}", flush=True)
                    _get(_soda(dataset, select, where), path)
            text = chunk.read_bytes()
            rows = text.count(b"\n") - 1 if text.endswith(b"\n") else -1  # less the header
            if counted.read_text().replace('"', "").split()[-1:] == [str(rows)]:
                break
            chunk.unlink()
            counted.unlink()
        else:
            raise ValueError(f"{chunk.name}: twice not the rows the portal counted")
        written.append(chunk)
    return written


def fetch_identity(start, end, data_dir):
    """How the archive described every segment in the midday hour of a span's first day,
    of each quarter's first day and of its last day."""
    dataset = archive(start, end)
    path = data_dir / "chunks" / f"{dataset}_identity_{start}_{end}.csv"
    if not path.is_file():
        last = date.fromisoformat(end) - timedelta(days=1)
        quarters = pd.date_range(start, last, freq="QS").date
        sampled = sorted({date.fromisoformat(start), *quarters, last})
        hours = [f"time between '{day}T12:00:00' and '{day}T13:00:00'" for day in sampled]
        select = (
            "time,segment_id,street,direction,from_street,to_street,"
            "start_longitude,start_latitude,end_longitude,end_latitude"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        _get(_soda(dataset, select, " OR ".join(hours)), path)
    return pd.read_csv(path)


def install(staged, destination):
    """Move a finished `staged` directory to `destination`; if the move fails, whatever
    was there before stays, and it is deleted only once the new one is in place."""
    previous = destination.with_name(destination.name + ".previous")
    if previous.exists() and not destination.exists():  # an earlier install was killed midway
        previous.rename(destination)
    shutil.rmtree(previous, ignore_errors=True)
    if destination.exists():
        destination.rename(previous)
    try:
        staged.rename(destination)
    except OSError:
        if previous.exists():
            previous.rename(destination)
        raise
    shutil.rmtree(previous, ignore_errors=True)


def _timestamps(values):
    parsed = pd.to_datetime(values, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(values.loc[missing], format="ISO8601")
    if parsed.dt.tz is not None:
        raise ValueError("expected the portal's timezone-naive timestamps")
    return parsed.astype("datetime64[us]")


def csv_to_parquet(sources, destination, kind, window):
    """Stream CSVs into `date=` partitions, staged so a failure leaves an existing set intact."""
    time_column = "time" if kind == "speeds" else "crash_date"
    rows, digests = dict.fromkeys((s.name for s in sources), 0), {}
    options = ds.ParquetFileFormat().make_write_options(compression="zstd")
    partitioning = ds.partitioning(pa.schema([("date", pa.date32())]), flavor="hive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        for source in sources:
            span = source.stem.split("_")[1:]  # the request's own [first, last)
            with pd.read_csv(source, dtype=str, chunksize=500_000) as reader:
                for batch, frame in enumerate(reader):
                    frame.columns = frame.columns.str.strip().str.lower()
                    if frame.empty:
                        continue
                    frame = frame.rename(columns={time_column: "timestamp"})
                    frame["timestamp"] = _timestamps(frame["timestamp"])
                    if not frame["timestamp"].between(*span, inclusive="left").all():
                        raise ValueError(f"{source.name} holds rows outside its span")
                    types = dict.fromkeys(frame.columns, pa.string())
                    types["timestamp"] = pa.timestamp("us")
                    if kind == "speeds":
                        frame["segment_id"] = pd.to_numeric(frame["segment_id"]).astype("int64")
                        speed = pd.to_numeric(frame["speed"], errors="coerce")
                        # -1 at the source is no estimate, kept apart from a reported zero
                        frame["speed"] = speed.where(speed >= 0).astype("float32")
                        frame["bus_count"] = pd.to_numeric(frame["bus_count"]).astype("int16")
                        types |= {
                            "segment_id": pa.int64(),
                            "speed": pa.float32(),
                            "bus_count": pa.int16(),
                        }
                    else:
                        for column in ("latitude", "longitude"):
                            frame[column] = pd.to_numeric(frame[column], errors="coerce")
                            types[column] = pa.float64()
                    table = pa.Table.from_pandas(
                        frame,
                        schema=pa.schema([(c, types[c]) for c in frame.columns]),
                        preserve_index=False,
                    )
                    table = table.append_column("date", table["timestamp"].cast(pa.date32()))
                    ds.write_dataset(
                        table,
                        base_dir=staged,
                        format="parquet",
                        file_options=options,
                        partitioning=partitioning,
                        basename_template=f"{source.stem}-{batch:05d}-{{i}}.parquet",
                        existing_data_behavior="overwrite_or_ignore",
                        max_rows_per_file=250_000,
                        max_rows_per_group=64_000,
                    )
                    rows[source.name] += len(frame)
            if rows[source.name] != int(pd.read_csv(source.with_suffix(".count")).iloc[0, 0]):
                raise ValueError(f"{source.name}: {rows[source.name]} rows, not the portal's count")
            with source.open("rb") as handle:  # so a later fetch shows whether the portal changed
                digests[source.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        manifest = {
            "kind": kind,
            "window": list(window),
            "rows_by_source": rows,
            "sha256_by_source": digests,
        }
        (staged / "_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
        install(staged, destination)
    return manifest


def dataset_manifest(path, kind, window):
    """The manifest, checked for kind and window, a conversion of exactly the window's
    partitions, and as many rows on disk, from the Parquet metadata, as were converted."""
    record = Path(path) / "_conversion.json"
    if not record.is_file():
        raise FileNotFoundError(f"{path}: no _conversion.json")
    manifest = json.loads(record.read_text())
    if (manifest.get("kind"), manifest.get("window")) != (kind, list(window)):
        raise ValueError(f"{path}: not a {kind} conversion for {window}: {manifest}")
    # a partition may hold no rows, but only if the portal counted none
    wanted = {f"{stem}.csv" for stem, _ in partitions(kind, *window)[1]}
    if set(manifest["rows_by_source"]) != wanted:
        absent = sorted(wanted ^ set(manifest["rows_by_source"]))
        raise ValueError(f"{path}: the conversion does not hold exactly {absent[:5]}")
    stored = ds.dataset(path, format="parquet", partitioning="hive").count_rows()
    if stored != sum(manifest["rows_by_source"].values()):
        raise ValueError(
            f"{path}: {stored} rows on disk, {sum(manifest['rows_by_source'].values())} converted"
        )
    return manifest


def ensure_datasets(eras, crash_window, data_dir):
    """Fetch and convert what is not already whole: one speed dataset per era, one of crashes."""
    wanted = {f"speeds-{era}": ("speeds", window) for era, window in eras.items()}
    wanted["crashes"] = ("crashes", crash_window)
    manifests = {}
    for name, (kind, window) in wanted.items():
        print(f"{name}: {len(partitions(kind, *window)[1]):,} requests and as many counts")
        destination = data_dir / "parquet" / name
        try:
            manifests[name] = dataset_manifest(destination, kind, window)
        except (OSError, ValueError, KeyError):
            csv_to_parquet(fetch(kind, *window, data_dir), destination, kind, window)
            manifests[name] = dataset_manifest(destination, kind, window)
    return data_dir / "parquet", manifests


def load_speed_dataset(path, window):
    start, end = (pd.Timestamp(edge) for edge in window)
    selection = (  # whole date partitions pruned before the timestamp filter
        (ds.field("date") >= start.date().isoformat())
        & (ds.field("date") <= end.date().isoformat())
        & (ds.field("timestamp") >= start.to_pydatetime())
        & (ds.field("timestamp") < end.to_pydatetime())
    )
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    columns = ["segment_id", "timestamp", "speed", "bus_count"]
    return dataset.to_table(columns=columns, filter=selection).to_pandas()


def load_crash_dataset(path, window):
    start, end = (pd.Timestamp(edge) for edge in window)
    selection = (ds.field("timestamp") >= start.to_pydatetime()) & (
        ds.field("timestamp") < end.to_pydatetime()
    )
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    return dataset.to_table(filter=selection).to_pandas()


def load_tables(path, eras, prefixes=("speeds",)):
    names = [*TABLES, *(f"{prefix}-{era}" for prefix in prefixes for era in eras)]
    return {name: pd.read_parquet(Path(path) / f"{name}.parquet") for name in names}


def align_grid(rows, segment_ids, window):
    """Speeds and bus counts as `[bins, roads]` frames on the 10-minute grid of the era's
    `[start, end)` in the source's Chicago local time, NaN where nothing was reported, and
    what the source repeated on the study's roads. A cell is the mean of its estimates, so
    row order cannot matter and a record without an estimate (-1 at the source) never
    dilutes one. The hour skipped each spring is simply unreported; the source carries no
    second copy of the hour repeated each autumn."""
    times = pd.date_range(*window, freq=FREQ, inclusive="left")
    road = np.minimum(np.searchsorted(segment_ids, rows["segment_id"]), len(segment_ids) - 1)
    known = segment_ids[road] == rows["segment_id"].to_numpy()
    bins = ((rows["timestamp"].dt.floor(FREQ) - times[0]) // pd.Timedelta(FREQ)).to_numpy()
    cell = (bins * len(segment_ids) + road)[known]
    size = len(times) * len(segment_ids)
    speed, buses = (rows[column].to_numpy("float64")[known] for column in ("speed", "bus_count"))
    valid = np.isfinite(speed)
    records = np.bincount(cell, minlength=size)
    estimates = np.bincount(cell[valid], minlength=size)
    total = np.bincount(cell[valid], weights=speed[valid], minlength=size)
    squares = np.bincount(cell[valid], weights=speed[valid] ** 2, minlength=size)
    again = rows.iloc[np.flatnonzero(known)[records[cell] > 1]]
    repeats = {
        "records_repeating_a_timestamp_and_segment": int(
            again.duplicated(["timestamp", "segment_id"]).sum()
        ),
        "records_repeated_in_full": int(again.duplicated().sum()),
        "cells_with_two_records": int((records > 1).sum()),
        "cells_with_two_estimates": int((estimates > 1).sum()),
        "cells_with_two_without_estimate": int((records - estimates > 1).sum()),
        # n * sum(x^2) = sum(x)^2 exactly when the n estimates are equal
        "cells_with_differing_estimates": int((estimates * squares - total**2 > 1e-6).sum()),
    }

    def frame(total, count):
        grid = np.where(count > 0, total / np.maximum(count, 1), np.nan).astype("float32")
        table = pd.DataFrame(grid.reshape(len(times), -1), columns=[str(s) for s in segment_ids])
        table.insert(0, "time", times)
        return table

    bus_total = np.bincount(cell, weights=buses, minlength=size)
    return frame(total, estimates), frame(bus_total, records), repeats


def source_audit(rows):
    """Per month of one era, as the source reported it: rows, segments, the share without
    an estimate (-1 at the source), the share at exactly zero, the mean of the rest, and
    how many buses stood behind an estimate."""
    valid = rows["speed"].notna()
    frame = pd.DataFrame(
        {
            "month": rows["timestamp"].dt.to_period("M"),  # a string per row would not fit
            "segment_id": rows["segment_id"],
            "no_estimate": ~valid,
            "zero": rows["speed"] == 0,
            "speed": rows["speed"],
            "buses": rows["bus_count"].where(valid),
            "one_bus": (rows["bus_count"] == 1).where(valid),
        }
    )
    return (
        frame.groupby("month")
        .agg(
            rows=("month", "size"),
            segments=("segment_id", "nunique"),
            no_estimate_share=("no_estimate", "mean"),
            zero_share=("zero", "mean"),
            mean_speed=("speed", "mean"),
            mean_buses=("buses", "mean"),
            one_bus_share=("one_bus", "mean"),
        )
        .round(4)
        .reset_index()
        .astype({"month": str})
    )


def write_tables(tables, out):
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(out / f"{name}.parquet", index=False)


def mock_tables(rows=6, cols=6, days=60, crashes=200, seed=0, extra_eras=()):
    """Contract tables for the smoke run and the tests; not evidence about Chicago. Each
    era of `extra_eras` is an independent earlier block on the same roads."""
    ids = np.arange(rows * cols, dtype="int64") + 1
    node = ids.reshape(rows, cols)
    links = [(node[r, c], node[r, c + 1]) for r in range(rows) for c in range(cols - 1)]
    links += [(node[r, c], node[r + 1, c]) for r in range(rows - 1) for c in range(cols)]
    edges = pd.DataFrame(links, columns=["src", "dst"]).astype("int64")  # eastward and southward
    neighbours = {int(i): [] for i in range(ids.size)}
    for src, dst in edges.to_numpy() - 1:
        neighbours[int(src)].append(int(dst))
        neighbours[int(dst)].append(int(src))

    def block(seed, start, tag):
        rng = np.random.default_rng(seed)
        times = pd.date_range(start, periods=days * 144, freq=FREQ)
        hour = np.asarray(times.hour) + np.asarray(times.minute) / 60
        rush = np.exp(-0.5 * ((hour - 8) / 1.4) ** 2) + np.exp(-0.5 * ((hour - 17.5) / 1.6) ** 2)
        dip = ((np.asarray(times.day_of_week) < 5) * rush)[:, None]
        values = rng.uniform(22, 34, ids.size) - rng.uniform(6, 14, ids.size) * dip
        noise = rng.normal(0, 1.2, values.shape)
        for t in range(1, len(times)):
            noise[t] += 0.7 * noise[t - 1]
        values = values + noise
        crash_road = rng.integers(0, ids.size, crashes)
        crash_bin = rng.integers(12, len(times) - 12, crashes)
        for road, bin_ in zip(crash_road, crash_bin, strict=True):
            for step in range(6):
                hit = 8.0 * 0.7**step
                values[bin_ + step, road] -= hit
                values[bin_ + step, neighbours[int(road)]] -= hit * 0.45
        seen = rng.random(values.shape) >= 0.15
        speeds = pd.DataFrame(
            np.where(seen, np.clip(values, 2, 45), np.nan).astype("float32"),
            columns=[str(i) for i in ids],
        )
        speeds.insert(0, "time", times)
        buses = speeds.assign(**{str(i): seen[:, n] * 2.0 for n, i in enumerate(ids)})
        reports = pd.DataFrame(
            {
                "crash_record_id": [f"{tag}{i:05d}" for i in range(crashes)],
                "crash_time": times[crash_bin],
                "segment_id": ids[crash_road],
                "distance_m": np.linspace(0.0, 50.0, crashes),
            }
        )
        return speeds, buses, reports

    starts = pd.date_range("2019-01-07", periods=len(extra_eras), freq="52W-MON")
    blocks = {"recent": block(seed, "2025-01-06", "MOCK")}
    blocks |= {
        era: block(seed + 1 + n, start, f"M{n}-")
        for n, (era, start) in enumerate(zip(extra_eras, starts, strict=True))
    }
    reports = pd.concat([reports for _, _, reports in blocks.values()])
    return {
        **{f"speeds-{era}": speeds for era, (speeds, _, _) in blocks.items()},
        **{f"buses-{era}": buses for era, (_, buses, _) in blocks.items()},
        "crashes": reports.sort_values("crash_time", ignore_index=True),
        "segments": pd.DataFrame(
            {
                "segment_id": ids,
                "length_m": np.linspace(120.0, 400.0, ids.size).astype("float32"),
                "x_m": np.tile(np.arange(cols), rows) * 400.0,
                "y_m": np.repeat(np.arange(rows), cols) * 400.0,
            }
        ),
        "edges": edges,
        "directed_edges": edges,
    }
