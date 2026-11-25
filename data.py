"""Chicago speeds and crashes: acquisition, conversion, loading, alignment."""

from __future__ import annotations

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
#: The portal publishes naive local timestamps; rush hour is a local phenomenon.
LOCAL_TZ = "America/Chicago"

PORTAL = "https://data.cityofchicago.org/resource"
#: Verified *bulk* spans of the two segment-speed archives, checked 2026-11-22.
#: Not the dataset titles and not their min/max metadata: each archive carries
#: one stray 1047-row snapshot outside its real coverage, which makes the
#: published extremes look nine months wider than the data is. The gap between
#: them (2023-09-07 to 2024-06-11) is covered by no segment-level dataset, so no
#: event window may straddle it.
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

#: Required columns of the processed tables.
TABLES = {
    "speeds": ("segment_id", "time", "speed"),
    "crashes": ("crash_record_id", "crash_time", "segment_id"),
    "segments": ("segment_id",),
    "edges": ("src", "dst"),
}


# --- acquisition ---------------------------------------------------------


def _get(url: str, destination: Path) -> None:
    headers = {"Accept-Encoding": "gzip, deflate"}
    token = os.environ.get("CHICAGO_DATA_APP_TOKEN")
    if token:
        headers["X-App-Token"] = token
    part = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out)
    part.replace(destination)


def _soda(dataset: str, select: str, where: str, limit: int = 10_000_000) -> str:
    query = {"$limit": limit, "$select": select, "$where": where}
    return f"{PORTAL}/{dataset}.csv?" + urllib.parse.urlencode(query)


def _months(start: date, end: date):
    cursor = start
    while cursor < end:
        following = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield cursor, min(following, end)
        cursor = following


def fetch_speeds(start: str, end: str, data_dir: Path) -> list[Path]:
    """Download the speed history one month per request, reusing what is on disk.

    A single wide request truncates silently at its row limit, and calendar 2025
    alone holds 53.6M rows. One month costs about 4.5M, so a failure costs one
    month and a rerun resumes.
    """
    low, high = (date.fromisoformat(edge) for edge in (start, end))
    chunks = data_dir / "speed-chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    written = []
    for dataset, era_low, era_high in SPEED_ARCHIVES:
        for first, last in _months(max(low, era_low), min(high, era_high)):
            chunk = chunks / f"speeds_{first}.csv"
            if not chunk.is_file() or chunk.stat().st_size == 0:
                print(f"get  {first} -> {last}  {dataset}", flush=True)
                _get(
                    _soda(
                        dataset,
                        "time,segment_id,speed",
                        f"time >= '{first}T00:00:00' AND time < '{last}T00:00:00'",
                    ),
                    chunk,
                )
            written.append(chunk)
    if not written:
        raise SystemExit(f"no published segment speeds between {start} and {end}")
    return written


def fetch_crashes(start: str, end: str, data_dir: Path) -> Path:
    path = data_dir / "chicago-crashes.csv"
    if not path.is_file():
        _get(
            _soda(
                CRASHES,
                CRASH_COLUMNS,
                f"crash_date >= '{start}T00:00:00' AND crash_date < '{end}T00:00:00'",
                limit=50_000_000,
            ),
            path,
        )
    return path


def fetch_segment_metadata(data_dir: Path) -> Path:
    path = data_dir / "chicago-traffic-segments.json"
    if not path.is_file():
        _get(f"{PORTAL}/{SEGMENTS}.json?$limit=5000", path)
    return path


# --- conversion ----------------------------------------------------------


def _timestamps(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, format="%m/%d/%Y %I:%M:%S %p", errors="coerce").astype(
        "datetime64[us]"
    )
    missing = parsed.isna()
    if missing.any():
        fallback = pd.to_datetime(values.loc[missing], format="ISO8601", errors="coerce")
        if fallback.dt.tz is not None:
            raise ValueError("expected the portal's timezone-naive timestamps")
        parsed.loc[missing] = fallback.astype("datetime64[us]")
    if parsed.isna().any():
        raise ValueError(f"{int(parsed.isna().sum())} missing or invalid timestamps")
    return parsed


def csv_to_parquet(
    sources: Path | list[Path],
    destination: Path,
    kind: str,
    chunksize: int = 500_000,
) -> dict:
    """Stream portal CSVs into `date=YYYY-MM-DD` partitions and return a manifest.

    Negative and nonnumeric speeds become null: Chicago publishes `-1` for "no
    estimate was published", which is neither a stopped road nor a zero speed.
    The replacement is staged, so a failure leaves an existing dataset intact.
    """
    sources = [Path(sources)] if isinstance(sources, (str, Path)) else [Path(s) for s in sources]
    destination = Path(destination)
    time_column = "time" if kind == "speeds" else "crash_date"
    rows, first, last = 0, None, None
    options = ds.ParquetFileFormat().make_write_options(compression="zstd")
    partitioning = ds.partitioning(pa.schema([("date", pa.date32())]), flavor="hive")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        for source in sources:
            with pd.read_csv(source, dtype=str, chunksize=chunksize) as reader:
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
                        frame["speed"] = speed.where(np.isfinite(speed) & (speed >= 0)).astype(
                            "float32"
                        )
                        types |= {"segment_id": pa.int64(), "speed": pa.float32()}
                    else:
                        for column in ("latitude", "longitude"):
                            degrees = pd.to_numeric(frame[column], errors="coerce")
                            frame[column] = degrees.where(np.isfinite(degrees))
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
        previous = Path(temporary) / "previous"
        if destination.exists():
            destination.rename(previous)
        try:
            staged.rename(destination)
        except OSError:
            if previous.exists():
                previous.rename(destination)
            raise
    return manifest


def dataset_manifest(path: Path, kind: str) -> dict:
    """The conversion manifest, checked against what is on disk.

    A file count that disagrees with the manifest means a half-copied or
    interrupted conversion, which must be rejected rather than half-read.
    """
    record = Path(path) / "_conversion.json"
    if not record.is_file():
        raise FileNotFoundError(f"{path}: no _conversion.json")
    manifest = json.loads(record.read_text())
    if manifest.get("kind") != kind:
        raise ValueError(f"{path}: manifest kind is {manifest.get('kind')!r}, expected {kind!r}")
    files = len(list(Path(path).rglob("*.parquet")))
    if files != manifest.get("parquet_files") or not manifest.get("rows"):
        raise ValueError(f"{path}: {files} parquet files on disk, manifest says {manifest}")
    return manifest


# --- loading -------------------------------------------------------------


def load_speed_dataset(path: Path, window: tuple[str, str] | None = None) -> pd.DataFrame:
    """The long `speeds` table; `window` is `[start, end)` in naive local time.

    The `date` partition is filtered too, so whole days are pruned before any
    file is opened.
    """
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    selection = None
    if window is not None:
        start, end = (pd.Timestamp(edge) for edge in window)
        if start.tzinfo or end.tzinfo or start >= end:
            raise ValueError("use a nonempty [start, end) window of naive timestamps")
        selection = (
            (ds.field("date") >= start.date().isoformat())
            & (ds.field("date") <= end.date().isoformat())
            & (ds.field("timestamp") >= start.to_pydatetime())
            & (ds.field("timestamp") < end.to_pydatetime())
        )
    table = dataset.to_table(columns=["segment_id", "timestamp", "speed"], filter=selection)
    return table.to_pandas().rename(columns={"timestamp": "time"})


def load_crash_dataset(path: Path, window: tuple[str, str] | None = None) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet", partitioning="hive")
    selection = None
    if window is not None:
        start, end = (pd.Timestamp(edge) for edge in window)
        selection = (ds.field("timestamp") >= start.to_pydatetime()) & (
            ds.field("timestamp") < end.to_pydatetime()
        )
    return dataset.to_table(filter=selection).to_pandas()


def load_tables(path: Path) -> dict[str, pd.DataFrame]:
    """Read the four contract tables, the trust boundary for `--data`.

    A missing speed has to arrive as NaN, never as the `-1` Chicago publishes:
    a sentinel read as a speed would put a standstill into every estimate.
    """
    tables = {}
    for name, columns in TABLES.items():
        file = Path(path) / f"{name}.parquet"
        if not file.exists():
            raise FileNotFoundError(f"{file} not found; run `python run.py prepare` first")
        tables[name] = pd.read_parquet(file)
        missing = [c for c in columns if c not in tables[name].columns]
        if missing:
            raise ValueError(f"{file} is missing columns {missing}")
    speeds = tables["speeds"]
    speeds["speed"] = speeds["speed"].astype("float32").where(speeds["speed"] >= 0)
    return tables


def align_grid(
    speeds: pd.DataFrame, segment_ids: np.ndarray
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Speeds on a gap-free grid: `[bins, roads]` in mph, NaN where missing."""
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


def local_time(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive input is already local, which is what the portal publishes.

    Getting this backwards puts every clock feature hours out of phase.
    """
    return times if times.tz is None else times.tz_convert(LOCAL_TZ)


# --- development fixture -------------------------------------------------


def mock_tables(
    rows: int = 6,
    cols: int = 6,
    days: int = 60,
    crashes: int = 200,
    missing_rate: float = 0.15,
    shock: float = 8.0,
    seed: int = 0,
) -> dict[str, pd.DataFrame]:
    """Contract tables for the smoke test and the offline tests.

    Nothing here is evidence about Chicago traffic: the roads are coupled only
    through the injected shock, which crash-free masking then removes from
    training, so no graph-versus-no-graph result may be read off it.
    """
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
    weekday = (np.asarray(local.day_of_week) < 5).astype("float32")
    dip = (weekday * rush)[:, None]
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
            hit = shock * 0.7**step
            values[bin_ + step, road] -= hit
            values[bin_ + step, neighbours[int(road)]] -= hit * 0.45

    frame = pd.DataFrame(np.clip(values, 2, 45).astype("float32"), index=times, columns=ids)
    speeds = (
        frame.where(rng.random(values.shape) >= missing_rate)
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


def write_tables(tables: dict[str, pd.DataFrame], out: Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(out / f"{name}.parquet", index=False)
    return out


def ensure_datasets(
    speed_window: tuple[str, str], crash_window: tuple[str, str], data_dir: Path
) -> tuple[Path, Path]:
    """Acquire whatever is missing and return the two converted datasets.

    This is the only supported acquisition path. A rerun reuses a completed
    conversion and never downloads over a valid one.
    """
    data_dir = Path(data_dir)
    speeds_dir = data_dir / "parquet" / "chicago-speeds-history"
    crashes_dir = data_dir / "parquet" / "chicago-crashes"
    data_dir.mkdir(parents=True, exist_ok=True)
    fetch_segment_metadata(data_dir)
    for kind, destination, window, fetch in (
        ("speeds", speeds_dir, speed_window, fetch_speeds),
        ("crashes", crashes_dir, crash_window, fetch_crashes),
    ):
        try:
            dataset_manifest(destination, kind)
        except (OSError, ValueError):
            csv_to_parquet(fetch(*window, data_dir), destination, kind)
    return speeds_dir, crashes_dir
