"""Chicago speeds and crashes: acquisition, conversion, loading, alignment."""

import hashlib
import json
import os
import shutil
import tempfile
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
LOCAL_TZ = "America/Chicago"  # the portal publishes naive local timestamps

PORTAL = "https://data.cityofchicago.org/resource"
# Verified bulk spans of the two segment-speed archives (checked 2026-11-22), not
# their metadata extremes: each carries one stray 1047-row snapshot nine months
# outside its real coverage. The gap between them is covered by nothing.
SPEED_ARCHIVES = (
    ("sxs8-h27x", date(2018, 2, 28), date(2023, 9, 7)),
    ("4g9f-3jbs", date(2024, 6, 11), date(2026, 5, 1)),
)
CRASHES = "85ca-t3if"
SEGMENTS = "n4j6-wkkf"
CRASH_COLUMNS = (
    "crash_record_id,crash_date,crash_type,damage,street_no,"
    "street_direction,street_name,latitude,longitude"
)
TABLES = {
    "speeds": ("segment_id", "time", "speed"),
    "crashes": ("crash_record_id", "crash_time", "segment_id"),
    "segments": ("segment_id",),
    "edges": ("src", "dst"),
}


def _get(url, destination):
    headers = {"Accept-Encoding": "gzip, deflate"}
    if os.environ.get("CHICAGO_DATA_APP_TOKEN"):
        headers["X-App-Token"] = os.environ["CHICAGO_DATA_APP_TOKEN"]
    part = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out)
    part.replace(destination)


def _soda(dataset, select, where, limit=10_000_000):
    query = {"$limit": limit, "$select": select, "$where": where}
    return f"{PORTAL}/{dataset}.csv?" + urllib.parse.urlencode(query)


def fetch_speeds(start, end, data_dir):
    """One request per month, resumable. A single wide request truncates
    silently at its row limit; calendar 2025 alone holds 53.6M rows."""
    low, high = date.fromisoformat(start), date.fromisoformat(end)
    chunks = data_dir / "speed-chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    written = []
    for dataset, era_low, era_high in SPEED_ARCHIVES:
        cursor = max(low, era_low)
        while cursor < min(high, era_high):
            following = min((cursor.replace(day=28) + timedelta(days=4)).replace(day=1), high)
            chunk = chunks / f"speeds_{cursor}.csv"
            if not chunk.is_file() or chunk.stat().st_size == 0:
                print(f"get  {cursor} -> {following}  {dataset}", flush=True)
                where = f"time >= '{cursor}T00:00:00' AND time < '{following}T00:00:00'"
                _get(_soda(dataset, "time,segment_id,speed", where), chunk)
            written.append(chunk)
            cursor = following
    if not written:
        raise SystemExit(f"no published segment speeds between {start} and {end}")
    return written


def fetch_crashes(start, end, data_dir):
    path = data_dir / "chicago-crashes.csv"
    if not path.is_file():
        where = f"crash_date >= '{start}T00:00:00' AND crash_date < '{end}T00:00:00'"
        _get(_soda(CRASHES, CRASH_COLUMNS, where, limit=50_000_000), path)
    return [path]


def _timestamps(values):
    parsed = pd.to_datetime(values, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(values.loc[missing], format="ISO8601")
    if parsed.dt.tz is not None:
        raise ValueError("expected the portal's timezone-naive timestamps")
    return parsed.astype("datetime64[us]")


def csv_to_parquet(sources, destination, kind):
    """Stream portal CSVs into `date=` partitions. Negative and nonnumeric speeds
    become null: Chicago's `-1` means no estimate was published, not a stopped
    road. The replacement is staged so a failure leaves an existing dataset intact."""
    time_column = "time" if kind == "speeds" else "crash_date"
    rows, first, last = 0, None, None
    options = ds.ParquetFileFormat().make_write_options(compression="zstd")
    partitioning = ds.partitioning(pa.schema([("date", pa.date32())]), flavor="hive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        for source in sources:
            with pd.read_csv(source, dtype=str, chunksize=500_000) as reader:
                for batch, frame in enumerate(reader):
                    frame.columns = frame.columns.str.strip().str.lower()
                    if frame.empty:
                        continue
                    frame = frame.rename(columns={time_column: "timestamp"})
                    frame["timestamp"] = _timestamps(frame["timestamp"])
                    types = dict.fromkeys(frame.columns, pa.string())
                    types["timestamp"] = pa.timestamp("us")
                    if kind == "speeds":
                        frame["segment_id"] = pd.to_numeric(frame["segment_id"]).astype("int64")
                        speed = pd.to_numeric(frame["speed"], errors="coerce")
                        frame["speed"] = speed.where(speed >= 0).astype("float32")
                        types |= {"segment_id": pa.int64(), "speed": pa.float32()}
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
                    rows += len(frame)
                    low, high = frame.timestamp.min(), frame.timestamp.max()
                    first = low if first is None else min(first, low)
                    last = high if last is None else max(last, high)
        if not rows:
            raise ValueError(f"no {kind} records in {[str(s) for s in sources]}")
        manifest = {
            "kind": kind,
            "sources": [str(s) for s in sources],
            "rows": rows,
            "first_timestamp": first.isoformat(),
            "last_timestamp": last.isoformat(),
            "parquet_files": len(list(staged.rglob("*.parquet"))),
        }
        (staged / "_conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if destination.exists():
            destination.rename(Path(tmp) / "previous")
        staged.rename(destination)
    return manifest


def dataset_manifest(path, kind, window):
    """The conversion manifest, checked against disk and against the window.

    A file count that disagrees with the manifest is a half-copied conversion.
    A span that stops short of the window is the silent truncation the portal
    produces when one request exceeds its row limit; a row count cannot show it,
    so the first and last day are checked against the study window.
    """
    record = Path(path) / "_conversion.json"
    if not record.is_file():
        raise FileNotFoundError(f"{path}: no _conversion.json")
    manifest = json.loads(record.read_text())
    files = len(list(Path(path).rglob("*.parquet")))
    if manifest.get("kind") != kind or files != manifest.get("parquet_files"):
        raise ValueError(f"{path}: {files} parquet files on disk; manifest says {manifest}")
    start, end = (pd.Timestamp(edge) for edge in window)
    first, last = (pd.Timestamp(manifest[k]) for k in ("first_timestamp", "last_timestamp"))
    if first.date() > start.date() or last.date() < (end - pd.Timedelta(days=1)).date():
        raise ValueError(
            f"{path} spans {first} to {last}, which does not cover [{start}, {end}); "
            "the extract is truncated or was fetched for another window"
        )
    return manifest


def ensure_datasets(speed_window, crash_window, data_dir):
    """The one acquisition path: fetch and convert whatever does not already
    cover its window. Never downloads over a valid dataset."""
    data_dir.mkdir(parents=True, exist_ok=True)
    metadata = data_dir / "chicago-traffic-segments.json"
    if not metadata.is_file():
        _get(f"{PORTAL}/{SEGMENTS}.json?$limit=5000", metadata)
    speeds = data_dir / "parquet" / "chicago-speeds-history"
    crashes = data_dir / "parquet" / "chicago-crashes"
    for kind, destination, window, fetch in (
        ("speeds", speeds, speed_window, fetch_speeds),
        ("crashes", crashes, crash_window, fetch_crashes),
    ):
        try:
            dataset_manifest(destination, kind, window)
        except (OSError, ValueError):
            csv_to_parquet(fetch(*window, data_dir), destination, kind)
            dataset_manifest(destination, kind, window)
    return speeds, crashes


def load_speed_dataset(path, window):
    """The long `speeds` table over `[start, end)`, pruning whole `date`
    partitions before any file is opened."""
    start, end = (pd.Timestamp(edge) for edge in window)
    selection = (
        (ds.field("date") >= start.date().isoformat())
        & (ds.field("date") <= end.date().isoformat())
        & (ds.field("timestamp") >= start.to_pydatetime())
        & (ds.field("timestamp") < end.to_pydatetime())
    )
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    table = dataset.to_table(columns=["segment_id", "timestamp", "speed"], filter=selection)
    return table.to_pandas().rename(columns={"timestamp": "time"})


def load_crash_dataset(path, window):
    start, end = (pd.Timestamp(edge) for edge in window)
    selection = (ds.field("timestamp") >= start.to_pydatetime()) & (
        ds.field("timestamp") < end.to_pydatetime()
    )
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    return dataset.to_table(filter=selection).to_pandas()


def load_tables(path):
    """The four contract tables. A missing speed must arrive as NaN, never as
    the `-1` Chicago publishes: a sentinel read as a speed is a standstill in
    every estimate, so negatives are nulled here, once, at the boundary."""
    tables = {}
    for name, columns in TABLES.items():
        file = Path(path) / f"{name}.parquet"
        if not file.exists():
            raise FileNotFoundError(f"{file} not found; run `python run.py prepare` first")
        tables[name] = pd.read_parquet(file)
        missing = [c for c in columns if c not in tables[name].columns]
        if missing:
            raise ValueError(f"{file} is missing columns {missing}")
    speed = tables["speeds"]["speed"].astype("float32")
    tables["speeds"]["speed"] = speed.where(speed >= 0)
    return tables


def align_grid(speeds, segment_ids):
    """`[bins, roads]` mph on a gap-free 10-minute grid, NaN where missing."""
    frame = speeds[["segment_id", "time", "speed"]].copy()
    frame["time"] = pd.to_datetime(frame["time"]).dt.floor(FREQ)
    times = pd.date_range(frame["time"].min(), frame["time"].max(), freq=FREQ)
    wide = (
        frame.groupby(["time", "segment_id"])["speed"]
        .mean()
        .unstack("segment_id")
        .reindex(index=times, columns=segment_ids)
    )
    return wide.to_numpy("float32", copy=True), times


def local_time(times):
    """Naive input is already local; getting this backwards puts every clock
    feature hours out of phase."""
    return times if times.tz is None else times.tz_convert(LOCAL_TZ)


def write_tables(tables, out):
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(out / f"{name}.parquet", index=False)
    return out


def file_digest(path):
    """Streamed sha256 prefix, so a multi-GB table is never read into memory."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()[:16]


def mock_tables(rows=6, cols=6, days=60, crashes=200, seed=0):
    """Contract tables for the smoke test and the offline tests. The roads are
    coupled only through the injected shock, which crash-free masking then
    removes, so no graph-versus-no-graph result may be read off this."""
    rng = np.random.default_rng(seed)
    ids = np.arange(rows * cols, dtype="int64") + 1
    node = ids.reshape(rows, cols)
    links = [(node[r, c], node[r, c + 1]) for r in range(rows) for c in range(cols - 1)]
    links += [(node[r, c], node[r + 1, c]) for r in range(rows - 1) for c in range(cols)]
    edges = pd.DataFrame(links, columns=["src", "dst"]).astype("int64")

    times = pd.date_range("2025-01-06", periods=days * 144, freq=FREQ)
    local = local_time(times)
    hour = np.asarray(local.hour) + np.asarray(local.minute) / 60
    rush = np.exp(-0.5 * ((hour - 8) / 1.4) ** 2) + np.exp(-0.5 * ((hour - 17.5) / 1.6) ** 2)
    dip = ((np.asarray(local.day_of_week) < 5) * rush)[:, None]
    values = rng.uniform(22, 34, ids.size) - rng.uniform(6, 14, ids.size) * dip
    noise = rng.normal(0, 1.2, values.shape)
    for t in range(1, len(times)):
        noise[t] += 0.7 * noise[t - 1]
    values = values + noise

    neighbours = {int(i): [] for i in range(ids.size)}
    for src, dst in edges.to_numpy() - 1:
        neighbours[int(src)].append(int(dst))
        neighbours[int(dst)].append(int(src))
    crash_road = rng.integers(0, ids.size, crashes)
    crash_bin = rng.integers(12, len(times) - 12, crashes)
    for road, bin_ in zip(crash_road, crash_bin, strict=True):
        for step in range(6):
            hit = 8.0 * 0.7**step
            values[bin_ + step, road] -= hit
            values[bin_ + step, neighbours[int(road)]] -= hit * 0.45

    frame = pd.DataFrame(np.clip(values, 2, 45).astype("float32"), index=times, columns=ids)
    speeds = (
        frame.where(rng.random(values.shape) >= 0.15)
        .rename_axis(index="time", columns="segment_id")
        .reset_index()
        .melt(id_vars="time", var_name="segment_id", value_name="speed")
        .dropna(subset=["speed"])
        .sort_values(["time", "segment_id"], ignore_index=True)
    )
    speeds["segment_id"] = speeds["segment_id"].astype("int64")
    return {
        "speeds": speeds,
        "crashes": pd.DataFrame(
            {
                "crash_record_id": [f"MOCK{i:05d}" for i in range(crashes)],
                "crash_time": times[crash_bin],
                "segment_id": ids[crash_road],
            }
        ).sort_values("crash_time", ignore_index=True),
        "segments": pd.DataFrame(
            {
                "segment_id": ids,
                "length_m": np.linspace(120.0, 400.0, ids.size).astype("float32"),
                "degree": np.array([len(neighbours[i]) for i in range(ids.size)], dtype="int64"),
                "betweenness": np.linspace(0.0, 0.2, ids.size),
            }
        ),
        "edges": edges,
    }
