"""The guarantees the study rests on, then that the matrix runs, reports, schedules and resumes."""

import copy
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import ConcatDataset, Dataset

from traffic_spillovers import causal, experiments, results
from traffic_spillovers import data as source
from traffic_spillovers.data import (
    FREQ,
    _get,
    align_grid,
    archive,
    csv_to_parquet,
    dataset_manifest,
    fetch,
    fetch_identity,
    mock_tables,
)
from traffic_spillovers.events import (
    EXPOSURES,
    build_windows,
    crash_cells,
    crash_index,
    event_datasets,
    exposure_labels,
    fitted_cells,
    matching_scales,
    nearest_pre_event,
    pre_event_stats,
    views,
)
from traffic_spillovers.graph import (
    build_edge_index,
    directed_transitions,
    hop_rings,
    identity_mismatches,
    message_edges,
    proximity_edges,
)
from traffic_spillovers.models import MODELS, effects, fit
from traffic_spillovers.synthetic import control_windows, inject, matched_controls, treated_windows

ROOT = Path(__file__).resolve().parent
CFG = experiments.FROZEN
KEYS = ["scenario", "seed", "model", "estimator"]


@pytest.fixture(scope="module")
def tables():
    return mock_tables(rows=4, cols=4, days=40, crashes=40, seed=7)


@pytest.fixture(scope="module")
def built(tables):
    sets, edge_index = build_windows(tables, CFG)
    return sets, edge_index, np.sort(tables["segments"]["segment_id"].unique())


@pytest.fixture(scope="module")
def matched(built, tables):
    sets, _, segment_ids = built
    train = sets["train"]
    stats = pre_event_stats(train.values.numpy(), train.history)
    return (*event_datasets(train, tables["crashes"], segment_ids, 5, 42, stats), stats)


@pytest.fixture(scope="module")
def line():
    """Five roads in a line at a constant 30 mph with one crash of known shape, so
    the event study must return the shock itself: -8 / -3.6 / 0 at 0/1/2 hops."""
    times = pd.date_range("2025-01-06", periods=30 * 144, freq=FREQ)
    grid = np.full((len(times), 5), 30.0, dtype="float32")
    for step in range(6):
        grid[2000 + step, 2] -= 8.0 * 0.7**step
        grid[2000 + step, [1, 3]] -= 8.0 * 0.7**step * 0.45
    speeds = pd.DataFrame(grid, columns=list("12345"))
    speeds.insert(0, "time", times)
    return {
        "speeds-recent": speeds,
        "crashes": pd.DataFrame(
            {"crash_record_id": ["ONE"], "crash_time": [times[2000]], "segment_id": [3]}
        ),
        "segments": pd.DataFrame(
            {"segment_id": np.arange(1, 6), "length_m": np.ones(5, "float32")}
        ),
        "edges": pd.DataFrame({"src": [1, 2, 3, 4], "dst": [2, 3, 4, 5]}),
    }


def renamed(frame):
    return frame.rename(columns={"crash_record_id": "event_id"})


# --- sources and the grid ------------------------------------------------------


def test_each_era_lies_inside_one_archive_and_none_reaches_into_the_gap():
    eras = experiments.FROZEN["eras"]
    assert eras["recent"] == ("2024-07-01", "2026-04-01")  # the original study
    assert [archive(*span) for span in eras.values()] == ["sxs8-h27x"] * 3 + ["4g9f-3jbs"]
    spans = list(eras.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))
    refused = (
        ("2023-06-01", "2024-08-01"),
        ("2023-10-01", "2024-01-01"),
        ("2017-01-01", "2018-06-01"),
    )
    for span in refused:
        with pytest.raises(ValueError, match="not inside one archive"):
            archive(*span)


def test_the_grid_spans_the_era_averages_estimates_in_any_order_and_counts_repeats():
    """An era of 9 to 11 March 2019 whose first and last days the source left empty, and
    the night the clocks spring forward: nothing is reported from 02:00 to 03:00. Segment
    10 has two differing estimates in one bin and one record twice over; 20 is reported
    twice with no estimate; 99 is not a study road."""
    stamps = ["01:50:07", "01:50:07", "03:00:04", "03:01:30", "03:00:09", "03:05:00", "03:10:00"]
    rows = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([f"2019-03-10 {stamp}" for stamp in stamps]),
            "segment_id": [10, 10, 10, 10, 20, 20, 99],
            "speed": [30.0, 30.0, 20.0, 24.0, np.nan, np.nan, 50.0],
            "bus_count": [2, 2, 1, 1, 0, 0, 3],
        }
    )
    era = ("2019-03-09", "2019-03-12")
    grid, buses, repeats = align_grid(rows, np.array([10, 20]), era)
    assert list(grid.columns) == ["time", "10", "20"] and len(grid) == 3 * 144
    assert grid["time"].iloc[[0, -1]].astype(str).tolist() == [
        "2019-03-09 00:00:00",
        "2019-03-11 23:50:00",
    ]
    night = grid.set_index("time").loc["2019-03-10 01:50":"2019-03-10 03:10"]
    assert np.array_equal(night["10"], [30, *[np.nan] * 6, 22, np.nan], equal_nan=True)
    assert grid["20"].isna().all() and grid.iloc[:144, 1:].isna().all().all()
    assert buses.set_index("time").loc["2019-03-10 03:00", "20"] == 0  # reported, no bus
    assert repeats == {
        "records_repeating_a_timestamp_and_segment": 1,
        "records_repeated_in_full": 1,
        "cells_with_two_records": 3,
        "cells_with_two_estimates": 2,
        "cells_with_two_without_estimate": 1,
        "cells_with_differing_estimates": 1,
    }
    again = align_grid(rows.iloc[::-1], np.array([10, 20]), era)
    assert again[0].equals(grid) and again[1].equals(buses) and again[2] == repeats


def test_a_download_outlasts_portal_outages_but_not_a_bad_request(tmp_path, monkeypatch):
    answers = [503, 429, http.client.IncompleteRead(b""), b"time,segment_id,speed\n"]

    def urlopen(request, timeout):
        answer = answers.pop(0)
        if isinstance(answer, int):
            raise urllib.error.HTTPError(request.full_url, answer, "busy", {}, None)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    _get("https://portal/x.csv", tmp_path / "x.csv")
    assert (tmp_path / "x.csv").read_bytes() == b"time,segment_id,speed\n" and not answers
    answers.append(404)
    with pytest.raises(urllib.error.HTTPError):
        _get("https://portal/y.csv", tmp_path / "y.csv")
    assert not (tmp_path / "y.csv").exists()


def test_a_conversion_reconciles_with_the_portal_count_and_must_cover_every_day(
    tmp_path, monkeypatch
):
    window = ("2019-07-01", "2019-07-03")
    sources = []
    for day, next_day in (("01", "02"), ("02", "03")):
        source = tmp_path / f"sxs8-h27x_2019-07-{day}_2019-07-{next_day}.csv"
        source.write_text(
            f"time,segment_id,speed,bus_count\n2019-07-{day}T08:10:04.000,7,-1,0\n"
            f"2019-07-{day}T08:20:04.000,7,21,2\n"
        )
        source.with_suffix(".count").write_text('"count"\n"2"\n')
        sources.append(source)
    manifest = csv_to_parquet(sources, tmp_path / "speeds", "speeds", window)
    assert manifest["rows_by_source"] == {source.name: 2 for source in sources}
    digest = hashlib.sha256(sources[0].read_bytes()).hexdigest()
    assert manifest["sha256_by_source"][sources[0].name] == digest
    assert dataset_manifest(tmp_path / "speeds", "speeds", window) == manifest
    speeds = pd.read_parquet(tmp_path / "speeds")["speed"]
    assert sorted(speeds.fillna(-1)) == [-1, -1, 21, 21]  # no estimate is missing, not zero
    with pytest.raises(ValueError, match="not a speeds conversion"):  # another era's window
        dataset_manifest(tmp_path / "speeds", "speeds", ("2019-07-01", "2019-07-04"))
    record = tmp_path / "speeds/_conversion.json"
    record.write_text(json.dumps({**manifest, "rows_by_source": {sources[0].name: 2}}))
    with pytest.raises(ValueError, match="2019-07-02"):  # a day was never converted
        dataset_manifest(tmp_path / "speeds", "speeds", window)
    record.write_text(json.dumps(manifest))
    stored = sorted((tmp_path / "speeds").rglob("*.parquet"))
    whole = stored[0].read_bytes()
    pd.read_parquet(stored[0]).iloc[:1].to_parquet(stored[0])  # readable, as many files
    with pytest.raises(ValueError, match="3 rows on disk, 4 converted"):
        dataset_manifest(tmp_path / "speeds", "speeds", window)
    stored[0].write_bytes(whole)
    sources[1].with_suffix(".count").write_text('"count"\n"3"\n')  # the portal holds one more
    with pytest.raises(ValueError, match="portal's count"):
        csv_to_parquet(sources, tmp_path / "short", "speeds", window)
    sources[1].with_suffix(".count").write_text('"count"\n"2"\n')
    stray = sources[1].read_text().replace("07-02T08:20", "07-03T00:00")  # the next day's row
    sources[1].write_text(stray)
    with pytest.raises(ValueError, match="outside its span"):
        csv_to_parquet(sources, tmp_path / "stray", "speeds", window)
    assert not (tmp_path / "short").exists() and not (tmp_path / "stray").exists()
    # A conversion that cannot be installed leaves the dataset that was there.
    sources[1].write_text(stray.replace("07-03T00:00", "07-02T08:20"))
    before = sorted(p.relative_to(tmp_path) for p in (tmp_path / "speeds").rglob("*"))
    rename = Path.rename

    def full_disk(self, target):
        if self.name == "dataset":
            raise OSError("no space left")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", full_disk)
    with pytest.raises(OSError, match="no space left"):
        csv_to_parquet(sources, tmp_path / "speeds", "speeds", window)
    monkeypatch.undo()
    assert sorted(p.relative_to(tmp_path) for p in (tmp_path / "speeds").rglob("*")) == before
    assert dataset_manifest(tmp_path / "speeds", "speeds", window)["kind"] == "speeds"
    assert csv_to_parquet(sources, tmp_path / "speeds", "speeds", window)["rows_by_source"]
    assert not list(tmp_path.glob("*.previous"))


def test_crash_partitions_tile_the_window_and_only_reconciled_files_stand(tmp_path, monkeypatch):
    """A portal of four crashes, one on each side of a month and of a year boundary. It
    answers the code's own queries; `cut` shortens its next answers."""
    stamps = (
        "2018-02-28T23:59:59",
        "2018-03-01T00:00:00",
        "2018-12-31T23:59:59",
        "2019-01-01T00:00:00",
    )
    portal = pd.DataFrame({"crash_record_id": list("ABCD"), "crash_date": stamps})
    portal = portal.assign(latitude=41.9, longitude=-87.6)
    asked, cut = [], []

    def get(url, destination):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        first, last = re.findall("'(.+?)'", query["$where"][0])
        rows = portal[(portal["crash_date"] >= first) & (portal["crash_date"] < last)]
        asked.append(destination.name)
        if query["$select"] == ["count(*)"]:
            destination.write_text(f'"count"\n"{len(rows)}"\n')
        else:
            text = rows.to_csv(index=False)
            destination.write_text(text[: cut.pop()] if cut else text)

    monkeypatch.setattr(source, "_get", get)
    window = ("2018-02-28", "2019-02-01")
    files = fetch("crashes", *window, tmp_path)
    names = [file.name for file in files]
    assert names[:2] == [
        "85ca-t3if_2018-02-28_2018-03-01.csv",
        "85ca-t3if_2018-03-01_2018-04-01.csv",
    ]
    assert len(files) == 12 and names[-1] == "85ca-t3if_2019-01-01_2019-02-01.csv"
    held = [pd.read_csv(file)["crash_record_id"].tolist() for file in files]
    assert held == [["A"], ["B"], *[[]] * 8, ["C"], ["D"]]  # each once, on its side of midnight
    whole = tmp_path / "whole.csv"  # the same records as one query over the window
    get(
        source._soda("85ca-t3if", "*", "crash_date >= '2018-02-28' AND crash_date < '2019-02'"),
        whole,
    )
    parts = pd.concat(pd.read_csv(file, dtype=str) for file in files).reset_index(drop=True)
    assert parts.equals(pd.read_csv(whole, dtype=str))
    asked.clear()
    assert fetch("crashes", *window, tmp_path) == files and not asked  # nothing fetched twice

    # A cached file that lost its last row or stops mid-row is fetched again with its count.
    january, text = files[-1], files[-1].read_text()
    for short in (text[: text.rindex("\n", 0, -1) + 1], text[:-1]):
        january.write_text(short)
        asked.clear()
        fetch("crashes", *window, tmp_path)
        assert asked == [january.name, january.with_suffix(".count").name]
        assert january.read_text() == text
    # A response cut short once is asked for again; cut short twice it is refused and gone.
    january.unlink()
    cut.append(-5)
    assert fetch("crashes", *window, tmp_path) == files and january.read_text() == text
    january.unlink()
    cut += [-5, -5]
    with pytest.raises(ValueError, match="portal counted"):
        fetch("crashes", *window, tmp_path)
    assert not january.exists()
    manifest = csv_to_parquet(
        fetch("crashes", *window, tmp_path), tmp_path / "set", "crashes", window
    )
    assert sum(manifest["rows_by_source"].values()) == 4
    assert dataset_manifest(tmp_path / "set", "crashes", window) == manifest


# --- identity and exposure -----------------------------------------------------


def test_an_archive_that_describes_a_segment_as_another_road_is_caught(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(
        source, "_get", lambda url, path: asked.append(url) or path.write_text("time\n")
    )
    fetch_identity("2018-03-01", "2020-01-01", tmp_path)  # the era's ends and every quarter
    sampled = re.findall("'(.{10})T12", urllib.parse.unquote_plus(asked[0]))
    quarters = [f"{year}-{month}-01" for year in (2018, 2019) for month in ("04", "07", "10")]
    assert sampled == sorted(["2018-03-01", *quarters, "2019-01-01", "2019-12-31"])
    road = dict(street="Ashland", _direction="NB", _fromst="Addison", _tost="Irving Park")
    ends = dict(start_lon="-87.6687", _lif_lat="41.9470", _lit_lon="-87.6689", _lit_lat="41.9543")
    reference = tmp_path / "segments.json"
    reference.write_text(json.dumps([{"segmentid": str(i), **road, **ends} for i in (1, 2, 3, 4)]))
    same = dict(street="ashland ", direction="NB", from_street="Addison", to_street="Irving Park")
    there = dict(start_longitude=-87.6687, start_latitude=41.9470, end_longitude=-87.6689)
    reported = pd.DataFrame(
        [
            {"segment_id": 1, **same, **there, "end_latitude": 41.95431},  # a metre off
            {"segment_id": 2, **same, **there, "end_latitude": 41.9643},  # a kilometre off
            {
                "segment_id": 3,
                **{**same, "to_street": "Montrose"},
                **there,
                "end_latitude": 41.9543,
            },
            {"segment_id": 4, **{**same, "direction": "SB"}, **there, "end_latitude": 41.9543},
        ]
    )
    assert identity_mismatches(reported, np.array([1, 2, 3, 4]), reference).tolist() == [2, 3, 4]
    assert identity_mismatches(reported, np.array([1, 4]), reference).tolist() == [4]  # study roads


def test_edge_index_follows_sorted_segment_ids_and_drops_strangers():
    edges = pd.DataFrame({"src": [10, 30, 20, 99, 40], "dst": [20, 40, 20, 10, 25]})
    assert build_edge_index(edges, np.array([10, 20, 30, 40])).tolist() == [[0, 2], [1, 3]]


def test_a_crash_on_an_unknown_segment_is_rejected_not_snapped():
    times = pd.date_range("2025-01-06", periods=4, freq=FREQ)
    crashes = pd.DataFrame(
        {
            "crash_record_id": list("ABC"),
            "crash_time": [times[1], times[2], pd.NaT],
            "segment_id": [25, 30, 30],
        }
    )
    _, roads, on_grid = crash_index(crashes, times, np.array([10, 20, 30, 40]))
    assert on_grid.tolist() == [False, True, False] and roads[1] == 2


def test_hop_rings_nest_and_every_relabelling_is_a_distinct_reproducible_wrong_graph(line, built):
    rings = hop_rings(build_edge_index(line["edges"], np.arange(1, 6)), 5, 2)
    assert [rings[hop][2].tolist() for hop in range(3)] == [[2], [1, 3], [0, 4]]  # exclusive
    _, edge_index, _ = built
    points = np.stack([np.tile(np.arange(4.0), 4), np.repeat(np.arange(4.0), 4)], axis=1)

    def edges(mode, seed=42):
        return message_edges(mode, seed, edge_index, edge_index, points, 2)

    real = sorted(np.bincount(edge_index.flatten().numpy(), minlength=16))
    drawn = {tuple(edges("permuted", seed).flatten().tolist()) for seed in experiments.GRAPH_SEEDS}
    assert len(drawn) == len(experiments.GRAPH_SEEDS) == 10
    assert tuple(edge_index.flatten().tolist()) not in drawn
    for seed in experiments.GRAPH_SEEDS:
        permuted = edges("permuted", seed)
        assert (
            torch.equal(permuted, edges("permuted", seed)) and permuted.size() == edge_index.size()
        )
        assert sorted(np.bincount(permuted.flatten().numpy(), minlength=16)) == real
    assert edges("none").size(1) == 0 and torch.equal(edges("real"), edge_index)
    assert torch.equal(edges("upstream"), edges("downstream").flip(0))


def test_directed_transitions_follow_travel_and_skip_u_turns():
    """Junction 2 joins segment 10 (arriving east), 20 (leaving east), 30 (leaving north),
    11 (10's opposite direction, leaving west on its own carriageway) and 40 (arriving
    from the north): only the through movement and the turns are transitions."""
    roads = pd.DataFrame(
        [
            (1, 2, 10, 100.0, 0.0),
            (2, 3, 20, 100.0, 0.0),
            (2, 4, 30, 0.0, 100.0),
            (2, 5, 11, -100.0, 5.0),
            (6, 2, 40, 0.0, -100.0),
        ],
        columns=["edge_u", "edge_v", "segment_id", "dx", "dy"],
    )
    transitions, u_turns = directed_transitions(roads)
    assert set(map(tuple, transitions.to_numpy().tolist())) == {
        (10, 20),
        (10, 30),
        (40, 20),
        (40, 11),
    }
    assert u_turns == 2  # 10 back onto 11, and 40 back north onto 30


def test_a_road_hears_its_source_so_upstream_reverses_what_downstream_passes(built):
    """Traffic leaves road 0 for road 1. Passing messages downstream, road 1's forecast
    moves with road 0's speeds; upstream it does not, and no other road ever does."""
    train = built[0]["train"]
    torch.manual_seed(0)
    model = MODELS["gcn"](train).eval()
    batch = {k: v.unsqueeze(0) for k, v in train[0].items()}
    changed = batch["x"].clone()
    changed[:, :, 0, 0] += 5.0
    downstream = torch.tensor([[0], [1]])

    def moved(edges):
        with torch.no_grad():
            before, after = (model(x, batch["x_mask"], edges) for x in (batch["x"], changed))
        return (after - before).abs().amax(dim=(0, 1))

    assert moved(downstream)[1] > 0 and moved(downstream.flip(0))[1] == 0
    assert moved(downstream)[2:].max() == 0 and moved(downstream.flip(0))[2:].max() == 0
    # On the empty graph a GCN layer is a linear map, so `gcn` there is the MLP baseline.
    empty = downstream[:, :0]
    assert moved(empty)[0] > 0 and moved(empty)[1:].max() == 0  # each road hears only itself
    hidden = torch.randn(train.num_roads, 64)
    layer = model.layers[0]
    assert torch.allclose(layer(hidden, empty), layer.lin(hidden) + layer.bias)


def test_the_proximity_graph_is_symmetric_and_the_audit_reads_direction_and_overlap():
    points = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [6.0, 0.0]])
    arcs = set(map(tuple, proximity_edges(points, 1).t().tolist()))
    assert {(0, 1), (1, 0), (3, 4), (4, 3)} <= arcs and all((b, a) in arcs for a, b in arcs)
    table = results.graph_audit(
        {
            "real": torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
            "downstream": torch.tensor([[0, 1], [1, 2]]),
            "elsewhere": torch.tensor([[0], [2]]),
        },
        3,
    ).set_index("graph")
    assert table.loc["real", ["reciprocity", "road_links_both_ways"]].tolist() == [1.0, 1.0]
    assert table.loc["downstream", ["reciprocity", "road_links_one_way"]].tolist() == [0.0, 1.0]
    assert table.loc["downstream", ["no_in", "no_out", "weak_components"]].tolist() == [1, 1, 1]
    assert table.loc["elsewhere", ["arcs_on_road_links", "road_links_absent"]].tolist() == [0, 1]


def test_exposure_spreads_two_hops_and_the_horizon_forward_even_from_before_the_grid(line):
    edge_index = build_edge_index(line["edges"], np.arange(1, 6))
    times = pd.DatetimeIndex(line["speeds-recent"]["time"])
    dirty = crash_cells(line["crashes"], times, np.arange(1, 6), edge_index, 2, 6)
    assert dirty[2000:2007].all() and not dirty[1999].any() and not dirty[2007].any()
    early = line["crashes"].assign(crash_time=times[0] - pd.Timedelta("20min"))
    dirty = crash_cells(early, times, np.arange(1, 6), edge_index, 2, 6)
    assert dirty[:5].all() and not dirty[5].any()  # its wake reaches into the era
    crashes = pd.DataFrame(
        {"crash_record_id": list("AB"), "crash_time": [times[2000]] * 2, "segment_id": [1, 5]}
    )
    labels = exposure_labels(crashes, times, np.arange(1, 6), edge_index, 6)
    assert [EXPOSURES[v] for v in labels[2000]] == ["own", "hop1", "hop2", "hop1", "own"]


def test_no_training_cell_is_crash_contaminated_and_inputs_are_masked(built):
    train = built[0]["train"]
    clean, origins, usable = train.clean.numpy(), train.origins.numpy(), train.usable.numpy()
    for row, origin in enumerate(origins[:40]):
        span = clean[origin - train.history + 1 : origin + train.horizon + 1]
        assert not usable[row][~span.all(axis=0)].any()
    item, origin = train[0], int(origins[0])
    lag = slice(origin - train.history + 1, origin + 1)
    expected = torch.isfinite(train.values[lag]) & train.clean[lag]
    assert torch.equal(item["x_mask"], expected) and (item["x"][..., 0][~expected] == 0).all()
    assert train.factual().usable.all() and not usable.all()  # what an exposure head learns from


# --- splits, eras and what training may read -----------------------------------


def test_splits_are_chronological_and_embargoed(built):
    train, val, test = (built[0][n].origins.numpy() for n in ("train", "val", "test"))
    gap = CFG["history"] + CFG["horizon"]
    assert val.min() - train.max() >= gap and test.min() - val.max() >= gap


def test_eras_are_separate_grids_and_more_training_leaves_the_recent_evaluation_alone():
    eras = ("2018-2019", "2020-2021")
    tables = mock_tables(rows=3, cols=3, days=40, crashes=30, seed=5, extra_eras=eras)
    expanded = {**CFG, "extra_eras": eras}
    alone, _ = build_windows(tables, CFG)
    sets, _ = build_windows(tables, expanded)
    assert set(sets) == {"train", "val", "test", *eras} and set(alone) == {"train", "val", "test"}
    for name in alone:  # the same recent windows, scored cells and outcomes
        assert torch.equal(sets[name].origins, alone[name].origins)
        assert torch.equal(sets[name].usable, alone[name].usable)
        assert sets[name].values is not alone[name].values
        assert np.array_equal(sets[name].values, alone[name].values, equal_nan=True)
    for era in eras:  # one gap-free grid each, before the recent one, windows inside it
        data = sets[era]
        assert (np.diff(data.times.asi8) == np.diff(data.times.asi8)[0]).all()
        assert data.times[-1] < sets["train"].times[0] and len(data.values) == 40 * 144
        origins = data.origins.numpy()
        assert origins.min() >= data.history - 1 and origins.max() + data.horizon < len(data.values)
    # One normalisation for both conditions: the clean cells of the recent training
    # period, with nothing later and nothing from the older eras.
    train = sets["train"]
    cut = int(train.origins[-1]) + 1
    seen = train.values.numpy()[:cut][train.clean.numpy()[:cut]]
    seen = seen[np.isfinite(seen)]
    shared = (float(seen.mean()), float(seen.std()))
    assert {(data.mean, data.std) for data in (*sets.values(), *alone.values())} == {shared}
    values = train.values.numpy()
    assert float(values[np.isfinite(values)].mean()) < shared[0]  # crashes excluded
    later = {**tables, "speeds-recent": tables["speeds-recent"].copy()}
    later["speeds-recent"].iloc[cut + train.horizon :, 1:] -= 9.0  # every held-out outcome
    for cfg in (CFG, expanded):
        again = build_windows(later, cfg)[0]["train"]
        assert (again.mean, again.std) == shared
    # An older era's windows read in those units, and a forecast returns to mph.
    item, origin = sets[eras[0]][0], int(sets[eras[0]].origins[0])
    raw = sets[eras[0]].values[origin + 1 : origin + 7]
    assert torch.allclose(
        item["y"][item["y_mask"]], ((raw - shared[0]) / shared[1])[item["y_mask"]]
    )
    model = MODELS["persistence"](sets["test"])
    cells = effects(model, sets["test"], torch.zeros((2, 0), dtype=torch.long), "cpu")
    at = (cells["origin"] + cells["minutes"] // 10, cells["road"])
    assert np.allclose(cells["observed"], sets["test"].values.numpy()[at], atol=1e-4)
    # The matching scales of a held-out comparison stop at the training cut too.
    stats = pre_event_stats(values, train.history)
    moved = pre_event_stats(later["speeds-recent"].iloc[:, 1:].to_numpy("float32"), train.history)
    assert matching_scales(moved, cut) == matching_scales(stats, cut)
    assert matching_scales(moved) != matching_scales(stats)
    # A grid on other road nodes is refused, not relabelled.
    stray = {**tables, "speeds-2018-2019": tables["speeds-2018-2019"].rename(columns={"9": "10"})}
    with pytest.raises(ValueError, match="not on the study's road nodes"):
        build_windows(stray, expanded)


# --- matching and weighting ----------------------------------------------------


def test_a_control_is_the_same_road_a_clean_week_away_and_never_fitted(built, matched):
    train = built[0]["train"]
    events, pairs, _ = matched
    slot, clean, trained = train.slot.numpy(), train.clean.numpy(), fitted_cells(train)
    origin_of = dict(zip(events["crash_record_id"], events["origin"], strict=True))
    for record, road, t in zip(
        pairs["crash_record_id"], pairs["road"], pairs["origin"], strict=True
    ):
        t, event_origin = int(t), int(origin_of[record])
        assert (
            slot[t] == slot[event_origin] and abs(t - event_origin) >= train.history + train.horizon
        )
        assert clean[t - train.history + 1 : t + train.horizon + 1, road].all()
        assert not trained[t + 1 : t + 1 + train.horizon, road].any()
    windows = views(train, pairs)
    assert len(windows) == len(pairs.drop_duplicates(["origin", "road"]))
    assert (windows.usable.sum(1) == 1).all()


def test_a_missing_matching_statistic_never_counts_as_a_perfect_match():
    """The event at origin 0 has level 30 and trend 1. Candidate 1 matches its level
    exactly and has no trend; candidate 2 is 0.1 off in level with the same trend;
    candidate 3 has no level at all."""
    level = np.array([[30.0], [30.0], [30.1], [np.nan], [31.0]])
    trend = np.array([[1.0], [np.nan], [1.0], [1.0], [1.0]])

    def nearest(candidates, stats=(level, trend)):
        return nearest_pre_event(np.array(candidates), 0, 0, stats, [1.0, 1.0], 2).tolist()

    assert nearest([1, 2, 3, 4]) == [2, 4]  # both statistics, compared on both
    assert nearest([4, 3, 2, 1]) == [2, 4]  # whatever the candidates' order
    assert nearest([1, 3]) == []  # nothing comparable: unmatched, not matched worse
    unknown = trend.copy()
    unknown[0] = np.nan
    assert nearest([1, 2, 3, 4], (level, unknown)) == [
        1,
        2,
    ]  # an event without a trend: level alone
    assert nearest([1, 2], (level * np.nan, trend)) == [2]  # or trend alone
    assert nearest([1, 2], (level * np.nan, trend * np.nan)) == []


def test_a_matched_draw_ignores_the_seed_but_a_random_draw_does_not(built, tables, matched):
    sets, _, segment_ids = built
    stats = matched[2]

    def draw(seed, matched):
        return event_datasets(
            sets["train"], tables["crashes"], segment_ids, 5, seed, stats, match_pre_event=matched
        )[1]["origin"].tolist()

    assert draw(42, True) == draw(99, True) and draw(42, False) != draw(99, False)
    # Without a limit a control may lie weeks from its crash; with one, never further.
    week = 7 * 144

    def apart(**limit):
        events, pairs = event_datasets(
            sets["train"], tables["crashes"], segment_ids, 5, 42, stats, held_out=False, **limit
        )
        origin = pairs["crash_record_id"].map(events.set_index("crash_record_id")["origin"])
        return (pairs["origin"] - origin).abs()

    assert apart().max() > week and set(apart(max_gap=week)) == {week}


def test_matching_statistics_read_only_the_past_and_held_out_ones_skip_the_last_bins():
    values = np.random.default_rng(0).normal(30, 3, (60, 2)).astype("float32")
    level, trend = pre_event_stats(values, 9, lag=3)
    early, full = pre_event_stats(values, 9), pre_event_stats(values, 12)
    assert np.allclose(level[20:], early[0][17:-3]) and np.allclose(trend[20:], early[1][17:-3])
    later = values.copy()
    later[41:] -= 15  # an outcome of any size after origin 40
    assert all(a[40, 0] == b[40, 0] for a, b in zip(pre_event_stats(later, 12), full, strict=True))
    changed = values.copy()
    changed[38:41] += 20  # the three bins before origin 40 are reserved for the placebo
    again = pre_event_stats(changed, 9, lag=3)
    assert again[0][40, 0] == level[40, 0] and again[1][40, 0] == trend[40, 0]
    assert pre_event_stats(changed, 12)[0][40, 0] != full[0][40, 0]


def test_block_bootstrap_resamples_blocks_reproducibly():
    rng = np.random.default_rng(1)
    did = pd.DataFrame(
        {
            "event_id": np.repeat(np.arange(40), 3),
            "hop": 0,
            "minutes": np.tile([10, 20, 30], 40),
            "road": 0,
            "did": np.repeat(np.where(np.arange(40) < 20, -4.0, 0.0), 3) + rng.normal(0, 0.1, 120),
        }
    )
    # two crash roads, each with one effect: resampling roads moves the mean far more
    # than resampling events; one shared week leaves nothing to resample
    events = pd.DataFrame(
        {
            "event_id": np.arange(40),
            "road": np.arange(40) // 20,
            "crash_time": pd.Timestamp("2025-01-06") + pd.to_timedelta(np.arange(40), unit="h"),
        }
    )
    table = causal.interval_sensitivity(did, events, 500, 42)
    assert table.equals(causal.interval_sensitivity(did, events, 500, 42))
    hour = table[table["minutes"].isna()].set_index("block")
    width = hour["high"] - hour["low"]
    assert hour["blocks"].tolist() == [40, 2, 1] and hour["effect"].nunique() == 1
    assert width["week"] == 0 and width["road"] > 2 * width["event"] > 0
    assert len(table) == 3 * (1 + 3)


def test_summarise_and_balance_weight_events_not_cells(matched):
    did = pd.DataFrame(
        {
            "event_id": ["A"] * 20 + ["B"] * 20,
            "hop": 0,
            "minutes": 10,
            "road": list(range(20)) * 2,
            "did": [-1.0] * 20 + [-3.0] * 20,
        }
    )
    row = causal.summarise(did).iloc[0]
    assert (row["events"], row["n"], row["effect"]) == (2, 40, -2.0)
    assert row["high"] - row["low"] == pytest.approx(2 * 1.96, rel=1e-3)  # not ~8x tighter
    events, pairs, stats = matched
    per_event = causal.pre_event_balance(renamed(events), renamed(pairs), stats)
    balance = causal.covariate_balance(per_event).set_index("feature")
    assert balance.loc["pre_level", "n_control"] == len(events) < len(pairs)


# --- estimators ----------------------------------------------------------------


def test_the_event_study_recovers_a_known_shock_and_its_placebo_is_flat(line):
    sets, edge_index = build_windows(line, {**CFG, "static_features": ()})
    train = sets["train"]
    stats = pre_event_stats(train.values.numpy(), train.history)
    events, pairs = (
        renamed(frame)
        for frame in event_datasets(
            train, line["crashes"], np.arange(1, 6), 5, 42, stats, held_out=False
        )
    )
    did, _, _ = causal.event_study(train, events, pairs, edge_index, 2, stats)
    summary = causal.summarise(did).set_index(["hop", "minutes"])["effect"]
    assert summary[(0, 10)] == pytest.approx(-8.0, abs=1e-2) and summary[(0, 20)] == pytest.approx(
        -5.6, abs=1e-2
    )
    assert summary[(1, 10)] == pytest.approx(-3.6, abs=1e-2) and summary[(2, 10)] == pytest.approx(
        0.0, abs=1e-2
    )
    placebo = causal.pre_trends(train, events, pairs, edge_index, 2, 3)
    assert causal.summarise(placebo)["effect"].abs().max() == pytest.approx(0.0, abs=1e-6)
    # Another crash dirties ring road 4 in the bin before this one: the estimate leaves
    # that road out, and so must its placebo.
    dirty = copy.copy(train)
    dirty.clean = train.clean.clone()
    dirty.clean[int(events["origin"].item()), 4] = False
    roads = [
        set(frame["road"])
        for frame in (
            causal.event_study(dirty, events, pairs, edge_index, 2, stats)[0],
            causal.pre_trends(dirty, events, pairs, edge_index, 2, 3),
        )
    ]
    assert 4 in set(placebo["road"]) and roads == [{0, 1, 2, 3}] * 2


def test_the_residual_estimate_is_paired_within_crash_over_the_common_cohort():
    """Crash C has no observed control at this step, so it leaves the step rather than
    being differenced against other crashes' controls. A's control windows count once,
    through their mean, and the window at origin 500 also counts for B, whose control it is
    too."""
    events = pd.DataFrame({"crash_record_id": list("ABC"), "origin": [10, 20, 30], "road": 0})
    controls = pd.DataFrame(
        {"crash_record_id": ["A", "A", "A", "B"], "origin": [500, 600, 700, 500], "road": 0}
    )
    event = pd.DataFrame(
        {"origin": [10, 20, 30], "road": 0, "minutes": 10, "effect": [-2.0, -4.0, -9.0]}
    )
    control = pd.DataFrame(
        {"origin": [500, 600, 700], "road": 0, "minutes": 10, "effect": [1.0, 1.0, 4.0]}
    )
    row = causal.placebo_corrected(event, control, events, controls).iloc[0]
    assert (row["events"], row["n"]) == (2, 3)
    assert (row["crash"], row["control"], row["effect"]) == (-3.0, 1.5, -4.5)  # A -2-2, B -4-1
    assert row["high"] - row["low"] == pytest.approx(2 * 1.96 * pd.Series([-4.0, -5.0]).sem())


def cells_of(layout, estimates):
    """Cells of events A and B, each with `layout` = [(hop, roads, true effect), ...];
    `estimates` maps an estimator to its estimate per hop."""
    rows = [
        {"event_id": event, "hop": hop, "road": 100 * hop + road, "true_effect": true}
        for event in "AB"
        for hop, roads, true in layout
        for road in range(roads)
    ]
    truth = pd.DataFrame(rows).assign(scenario="B0", seed=42, minutes=10, origin=0)
    cells = pd.concat(
        truth.assign(model="m", estimator=name, estimated_effect=truth["hop"].map(by_hop))
        for name, by_hop in estimates.items()
    )
    return cells, truth


def test_recovery_names_its_weighting_and_bias_never_exceeds_mae():
    """Event A has `roads` crash-road cells off by +1, event B has four off by -1."""
    cells, _ = cells_of([(0, 1, -2.0)], {"corrected": {0: -1.0}})

    def row(roads):
        a = pd.concat([cells[cells["event_id"] == "A"]] * roads).assign(road=range(roads))
        b = pd.concat([cells[cells["event_id"] == "B"]] * 4).assign(road=range(4))
        return causal.recovery(pd.concat([a, b.assign(estimated_effect=-3.0)]), KEYS).iloc[0]

    few, many = row(4), row(40)
    for scored in (few, many):
        assert abs(scored["bias_cell"]) <= scored["mae_cell"] <= scored["rmse_cell"]
        assert abs(scored["bias_event"]) <= scored["mae_event"]
        assert scored["estimated_event"] - scored["true_event"] == scored["bias_event"]
    # ten times the roads in one event moves the cell-weighted bias, not the event-weighted
    assert few["bias_event"] == many["bias_event"] == 0.0 and few["mae_event"] == 1.0
    assert few["bias_cell"] == 0.0 and many["bias_cell"] == pytest.approx(0.818, abs=1e-3)
    assert few["keys"] != many["keys"]


def test_common_cells_are_the_exact_intersection_and_their_signature_tells_them_apart():
    cells, truth = cells_of([(0, 4, -4.0)], {"corrected": {0: -4.0}, "exposure-head": {0: -1.0}})
    cells = cells[(cells["estimator"] == "corrected") | (cells["road"] < 2)]
    shared = causal.common_cells(cells, ["model", "estimator"])
    assert shared.groupby("estimator")["road"].apply(sorted).tolist() == [[0, 0, 1, 1]] * 2
    table = causal.recovery_table(cells, truth)
    pooled = table[table["group"] == "pooled"].set_index(["support", "estimator"])
    assert pooled["cells"].to_dict() == {
        ("native", "corrected"): 8,
        ("native", "exposure-head"): 4,
        ("native", "zero"): 8,
        ("common", "corrected"): 4,
        ("common", "exposure-head"): 4,
        ("common", "zero"): 4,
    }
    assert pooled.loc["common", "keys"].nunique() == 1  # one support, to the cell
    assert pooled.loc["native", "keys"].nunique() == 2
    assert pooled.loc[("common", "zero"), "mae_cell"] == 4.0  # the mean realised slowdown
    assert set(table["group"]) == {"pooled", "hop", "minutes", "magnitude"}


def test_a_pair_is_refused_unless_both_arms_scored_exactly_the_same_cells():
    cells, _ = cells_of([(0, 4, -4.0)], {"corrected": {0: -3.0}})
    shuffled = cells.sample(frac=1, random_state=0)
    elsewhere = cells.assign(road=cells["road"].replace(0, 9))  # as many cells, the same errors

    def pair(other, reference=("recent",)):
        rows = [causal.recovery(frame, KEYS) for frame in (cells, other)]
        table = pd.concat(rows).assign(training=["recent", "expanded"], arm=["a", "b"])
        assert table["cells"].nunique() == 1  # as many cells, always
        table = table.assign(**dict.fromkeys(results.METRICS, table["mae_cell"]))
        recent = table["training"].isin(reference)
        return results.paired(table, recent, ["model", "seed", "scenario"], "recent", True)

    assert (pair(shuffled)["forecast_mae_vs_recent"] == 0).all()  # row order is not identity
    with pytest.raises(ValueError, match="different cells"):
        pair(elsewhere)
    with pytest.raises(ValueError, match="no recent pair"):  # every arm finished, one pair absent
        pair(shuffled, reference=())
    # The same cells with another injected truth are not the same comparison.
    with pytest.raises(ValueError, match="different cells"):
        pair(
            cells.assign(
                true_effect=cells["true_effect"] - 0.5,
                estimated_effect=cells["estimated_effect"] - 0.5,
            )
        )
    # A gap of a few thousandths of a mph survives to the paired difference.
    closer = cells.assign(estimated_effect=cells["estimated_effect"] - 0.0004)
    gap = pair(closer)
    assert gap.loc[gap["training"] == "expanded", "forecast_mae_vs_recent"].item() == pytest.approx(
        -0.0004
    )


def test_reports_expose_zero_misplaced_false_and_attenuated_effects():
    """One crash-road cell at -8, four ring-1 cells at -2, five ring-2 cells at 0, per event."""
    cells, truth = cells_of(
        [(0, 1, -8.0), (1, 4, -2.0), (2, 5, 0.0)],
        {
            "misplaced": {0: 0.0, 1: -4.0, 2: 0.0},  # the right total on the wrong roads
            "false-ring": {0: -8.0, 1: -2.0, 2: -1.5},
            "attenuated": {0: -2.0, 1: -2.0, 2: 0.0},
        },
    )
    table = causal.recovery_table(cells, truth)
    table = table[table["support"] == "common"].astype({"value": str})
    pooled = table[table["group"] == "pooled"].set_index("estimator")
    ring = table[table["group"] == "hop"].set_index(["estimator", "value"])
    size = table[table["group"] == "magnitude"].set_index(["estimator", "value"])
    assert pooled.loc["zero", ["bias_cell", "mae_cell", "slope"]].tolist() == [1.6, 1.6, 0.0]
    assert pooled.loc["misplaced", "bias_cell"] == 0.0  # the pooled mean hides it
    assert ring.loc[("misplaced", "0"), "bias_cell"] == 8.0
    assert ring.loc[("misplaced", "1"), "bias_cell"] == -2.0
    assert pooled.loc["misplaced", "mae_cell"] == pooled.loc["zero", "mae_cell"]
    assert ring.loc[("false-ring", "2"), ["true_event", "estimated_event"]].tolist() == [0.0, -1.5]
    assert size.loc[("false-ring", "none"), "bias_cell"] == -1.5
    # a low pooled error, better than predicting nothing, with the crash road far off
    assert pooled.loc["attenuated", "mae_cell"] == 0.6 < pooled.loc["zero", "mae_cell"]
    assert ring.loc[("attenuated", "0"), "bias_cell"] == 6.0
    assert size.loc[("attenuated", "over 5 mph"), "estimated_event"] == -2.0
    assert pooled.loc["attenuated", "slope"] < 0.5


# --- synthetic benchmark -------------------------------------------------------


def test_injection_never_reaches_an_input_and_a_raw_residual_scores_the_forecast(built):
    sets, edge_index, _ = built
    test = sets["test"]
    values, events, truth = inject(
        test, edge_index, {**CFG, "events": 20, "magnitude": (40.0, 60.0)}
    )
    untreated = test.values.numpy()
    for origin in events["origin"]:
        lag = slice(int(origin) - test.history + 1, int(origin) + 1)
        assert np.array_equal(untreated[lag], values[lag], equal_nan=True)
    origins = sorted(int(o) for o in events["origin"])
    assert all(
        b - a >= test.history + test.horizon for a, b in zip(origins, origins[1:], strict=False)
    )
    at = (truth["origin"] + truth["minutes"] // 10, truth["road"])
    assert np.allclose(truth["true_effect"], values[at] - untreated[at], atol=1e-5)
    # the 0 mph floor: less was realised than requested, and truth is what was realised
    assert (truth["true_effect"] > truth["requested_effect"] + 1).any() and np.nanmin(values) >= 0
    # The raw residual's error is the untreated forecast error on the same cells, whatever
    # was injected: it says nothing about recovery that the forecast table has not said.
    treated = treated_windows(test, values, events, truth)
    plain = treated.at(treated.origins.numpy(), treated.usable.numpy())
    plain.values = test.values
    model = MODELS["persistence"](test)
    keys = ["origin", "road", "minutes"]
    raw = effects(model, treated, edge_index, "cpu").merge(truth, on=keys)
    both = raw.merge(effects(model, plain, edge_index, "cpu"), on=keys, suffixes=("", "_untreated"))
    assert len(both) == len(truth)
    assert np.allclose(both["effect"] - both["true_effect"], both["effect_untreated"], atol=1e-3)


def test_the_null_labels_outer_rings_zero_and_controls_are_untreated_and_unfitted(built):
    sets, edge_index, _ = built
    train, test = sets["train"], sets["test"]
    values, events, truth = inject(test, edge_index, {**CFG, "events": 5, "hop_decay": 0.0})
    assert set(truth["hop"]) == {0, 1, 2} and (truth.loc[truth.hop > 0, "true_effect"] == 0.0).all()
    trained = fitted_cells(train)
    stats = pre_event_stats(test.values.numpy(), test.history)
    scales = matching_scales(stats, int(train.origins[-1]) + 1)
    both = pd.concat(
        matched_controls(test, events, truth, trained, 5, 42, stats, rule)
        for rule in (None, scales)
    )
    for road, t in zip(both["road"], both["origin"], strict=True):
        assert not trained[int(t) + 1 : int(t) + 1 + test.horizon, road].any()
    windows = control_windows(test, both)
    assert np.array_equal(windows.values.numpy(), test.values.numpy(), equal_nan=True)
    assert int(windows.usable.sum()) == len(both.drop_duplicates(["origin", "road"]))


def test_the_two_control_rules_share_event_roads_and_the_matched_one_is_nearer(built):
    """On the four-week split a road has several eligible weeks, so the rules can differ."""
    sets, edge_index, _ = built
    data = sets["train"]
    _, events, truth = inject(data, edge_index, {**CFG, "events": 12})
    nothing = np.zeros(tuple(data.values.shape), dtype=bool)
    stats = pre_event_stats(data.values.numpy(), data.history)
    random, nearest = (
        matched_controls(data, events, truth, nothing, 1, 42, stats, rule)
        for rule in (None, matching_scales(stats))
    )
    keys = ["event_id", "road"]
    assert random[keys].equals(nearest[keys]) and not random["origin"].equals(nearest["origin"])
    assert nearest["level_gap"].abs().mean() < random["level_gap"].abs().mean()


def test_equal_update_training_takes_the_same_steps_from_either_training_set():
    """The budget is two passes over the recent training windows. Recent-only training
    draws each of its windows twice; expanded training takes as many minibatches from the
    pool of both eras, from the same initial weights."""
    era = "2018-2019"
    tables = mock_tables(rows=3, cols=3, days=20, crashes=10, seed=5, extra_eras=(era,))
    sets, edge_index = build_windows(tables, {**CFG, "extra_eras": (era,)})
    recent, pooled = sets["train"], ConcatDataset([sets["train"], sets[era]])
    steps = -(-len(recent) // 64)

    class Drawn(Dataset):
        def __init__(self, data):
            self.data, self.drawn = data, []

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            self.drawn.append(index)
            return self.data[index]

    def train(data, steps=None):
        torch.manual_seed(0)
        model = MODELS["gcn"](recent)
        start = torch.cat([weight.flatten() for weight in model.parameters()]).clone()
        drawn = Drawn(data)
        spent = fit(
            model, {"train": drawn, "val": sets["val"]}, edge_index, 2, 1, "cpu", steps=steps
        )[1]
        return spent, drawn.drawn, start

    (alone, once, start), (more, mixed, same_start) = train(recent, steps), train(pooled, steps)
    assert (
        alone["updates"] == more["updates"] == 2 * steps and alone["epochs"] == more["epochs"] == 2
    )
    assert sorted(once) == sorted(2 * list(range(len(recent))))
    assert more["examples"] == len(mixed) == len(set(mixed)) == 2 * steps * 64
    assert (
        sum(index >= len(recent) for index in mixed) > len(mixed) / 3
    )  # the earlier era's windows
    assert torch.equal(start, same_start)
    # The usual protocol gives the larger training set more updates in as many epochs.
    assert train(pooled)[0]["updates"] == 2 * -(-len(pooled) // 64) > more["updates"]


# --- the frozen study ----------------------------------------------------------


def test_the_matrix_fits_each_model_once_and_every_comparison_finds_its_reference():
    f, stages = experiments.FROZEN, experiments.STAGES
    assert f["crash_window"] == ("2018-02-28", "2026-04-01") and f["extra_eras"] == ()
    assert (f["history"], f["horizon"], f["controls"], f["hops"], f["leads"]) == (12, 6, 5, 2, 3)
    assert f["static_features"] == ("length_m",)  # nothing a graph arm could read off the graph
    assert tuple(experiments.SCENARIOS)[0] == "B0" and f["graph_ablation"] == "real"
    arms = [
        (stage, *experiments.settings(stage, task))
        for stage, (_, _, listed) in stages.items()
        for task in range(len(listed))
    ]
    assert len(arms) == len({cfg["name"] for *_, cfg in arms}) == 60
    fitted = [
        cfg
        for _, action, cfg in arms
        if action == "forecast" and cfg["model"] not in ("persistence", "historical_mean")
    ]
    assert len(fitted) == 51

    # No two arms train the same model on the same data, graph, graph draw, seed and budget.
    def trained(c):
        draw = c["graph_seed"] if c["graph_ablation"] == "permuted" else None
        return c["model"], c["graph_ablation"], draw, c["seed"], c["extra_eras"], c["equal_updates"]

    assert len({trained(c) for c in fitted}) == len(fitted)
    assert sum(c["real_crash_estimate"] for *_, c in arms) == 1

    def one(**want):
        found = [c for c in fitted if all(c[k] == v for k, v in want.items())]
        assert len(found) == 1, want
        return found[0]

    recent = {"extra_eras": (), "equal_updates": False}
    for c in fitted:
        if c["extra_eras"] or c["equal_updates"]:  # its recent-only pair, same budget rule
            one(
                model=c["model"],
                graph_ablation=c["graph_ablation"],
                seed=c["seed"],
                extra_eras=(),
                equal_updates=c["equal_updates"],
            )
        elif c["model"] == "gcn" and c["graph_ablation"] != "real":  # topology's road arm
            one(model="gcn", graph_ablation="real", seed=c["seed"], **recent)
        elif c["model"] == "treatment":  # the residual GCN on the same graph
            one(model="gcn", graph_ablation=c["graph_ablation"], seed=c["seed"], **recent)
    relabelled = [c for c in fitted if c["graph_ablation"] == "permuted"]
    assert sorted(c["graph_seed"] for c in relabelled) == list(experiments.GRAPH_SEEDS)
    assert {c["seed"] for c in relabelled} == {42}
    # the preflight's arms come first: the costliest recent-only and expanded fits
    assert stages["forecast"][2][0]["model"] == stages["expansion"][2][0]["model"] == "stgcn"


def test_an_earlier_preparation_is_reused_only_when_whole_and_for_the_same_eras(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    frame = pd.DataFrame({"segment_id": [1, 2, 3]})
    names = ["crashes", "segments", "speeds-recent"]
    for name in names:
        frame.to_parquet(processed / f"{name}.parquet", index=False)
    window = [{"recent": ["2024-07-01", "2026-04-01"]}, ["2018-02-28", "2026-04-01"]]
    record = tmp_path / "provenance.json"
    assert experiments.existing_tables(tmp_path, window, names) is None
    record.write_text(json.dumps({"window": window, "rows": dict.fromkeys(names, 3)}))
    assert experiments.existing_tables(tmp_path, window, names)["speeds-recent"].equals(frame)
    with pytest.raises(ValueError, match="not \\["):  # an era's grid is not listed
        experiments.existing_tables(tmp_path, window, [*names, "speeds-2018-2019"])
    with pytest.raises(ValueError, match="holds tables"):
        experiments.existing_tables(tmp_path, [{"recent": ["2025-03-01", "2025-05-01"]}], names)
    rows = {**dict.fromkeys(names, 3), "crashes": 4}
    record.write_text(json.dumps({"window": window, "rows": rows}))
    with pytest.raises(ValueError, match="3 rows"):  # rows went missing
        experiments.existing_tables(tmp_path, window, names)
    with pytest.raises(FileNotFoundError, match="provenance.json"):
        experiments.write_summary(tmp_path / "elsewhere", tmp_path, {}, {}, {})


def task(stage, name):
    return [arm["name"] for arm in experiments.STAGES[stage][2]].index(name)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """Every stage's first arm on mock tables, then the arms the pairs below need."""
    root = tmp_path_factory.mktemp("study")
    experiments.smoke(root, "cpu")
    small = dict(epochs=1, patience=1, events=8)
    for stage, name in (
        ("forecast", "forecast/gcn-real-seed42"),
        ("forecast", "forecast/stgcn-none-seed42"),
        ("topology", "topology/gcn-permuted43-seed42"),
        ("expansion", "expansion/gcn-real-seed42"),
        ("equal-updates", "equal-updates/stgcn-none-recent-seed42"),
        ("event", "event/holdout-pretrend"),
        ("event", "event/within-8-weeks"),
    ):
        experiments.run(stage, task(stage, name), root, None, "cpu", **small)
    experiments.run("report", 0, root, None, "cpu")
    return root


def test_the_graph_and_the_training_eras_change_the_estimates_and_not_the_cells(study):
    cell = ["scenario", "event_id", "road", "minutes"]
    road, wrong, more = (
        pd.read_parquet(study / arm / "cells.parquet").sort_values(["estimator", *cell])
        for arm in (
            "forecast/gcn-real-seed42",
            "topology/gcn-permuted43-seed42",
            "expansion/gcn-real-seed42",
        )
    )
    fixed = ["estimator", *cell, "origin", "hop", "true_effect"]
    for other in (wrong, more):
        assert road[fixed].reset_index(drop=True).equals(other[fixed].reset_index(drop=True))
        assert not np.allclose(road["estimated_effect"], other["estimated_effect"])
    assert set(wrong["graph_seed"]) == {43} and set(wrong["graph"]) == {"permuted"}
    null = road[(road["scenario"] == "B1-null") & (road["hop"] > 0)]
    assert len(null) and (null["true_effect"] == 0).all()
    recovery = pd.read_csv(study / "forecast/gcn-real-seed42/effect_recovery.csv")
    assert set(recovery["estimator"]) == {"corrected", "corrected-matched", "raw", "zero"}
    # B0 and B1 place the same events, so a residual estimator scores the same on both.
    shared = recovery[(recovery["support"] == "common") & (recovery["group"] == "pooled")]
    mae = shared.set_index(["scenario", "model", "estimator"])["mae_cell"]
    # (to float32 rounding: the treated and untreated speeds are float32)
    assert mae[("B0", "gcn", "corrected")] == pytest.approx(mae[("B1-null", "gcn", "corrected")])
    assert shared.groupby("scenario")["keys"].nunique().eq(1).all()

    # Expanded training is paired on the recent arm's exact cells, under each protocol. At
    # a fixed epoch count more windows are more updates; at equal updates they are not.
    paper = study / "paper"
    table = pd.read_csv(paper / "expansion.csv").query("scenario == 'B0'")
    gru = table[table["model"] == "stgcn"].set_index(["equal_updates", "training"])
    assert len(gru) == 4 and gru["keys"].nunique() == gru["cells"].nunique() == 1
    usual, budget = gru.loc[False], gru.loc[True]
    assert usual.loc["expanded", "train_windows"] > 4 * usual.loc["recent", "train_windows"]
    assert usual.loc["expanded", "updates"] > 4 * usual.loc["recent", "updates"]
    assert (
        budget["updates"].nunique() == 1
        and budget["updates"].iloc[0] == usual.loc["recent", "updates"]
    )
    assert (gru.xs("expanded", level="training")["forecast_mae_vs_recent"] != 0).all()
    assert set(table.loc[table["model"] == "gcn", "training"]) == {"recent", "expanded"}
    topology = pd.read_csv(paper / "topology.csv").set_index("arm")["keys"]
    assert list(topology["topology/gcn-permuted43-seed42"]) == list(
        topology["forecast/gcn-real-seed42"]
    )
    index = pd.read_csv(paper / "result_index.csv").set_index("artifact")["status"]
    assert index["study"] == "partial" and index["prepare arms"] == "missing"
    assert (index[["fig_topology.png", "fig_calibration.png"]] == "missing").all()
    assert index["fig_event_study.png"] == "ready" and (paper / "fig_event_study.png").is_file()
    assert not (paper / "fig_topology.png").exists()

    # Every era is studied and reported apart; the stricter location match keeps a subset.
    by_era = pd.read_csv(study / "event/matched/effect_by_era.csv")
    assert set(by_era["era"]) == {"recent", *experiments.HISTORY}
    whole = pd.read_csv(study / "event/matched/effect_uncertainty.csv")
    pooled = whole.query("block == 'event' and hop == 0 and minutes != minutes")["blocks"].item()
    assert pooled == by_era.loc[by_era["hop"] == 0, "events"].sum()
    near = pd.read_csv(study / "event/matched/effect_within_25m.csv").set_index("hop")["events"]
    assert 0 < near[0] < pooled
    support = pd.read_csv(study / "event/matched/availability.csv")
    assert (support["zero_speed"] <= support["observed"]).all() and (
        support["observed"] <= support["eligible"]
    ).all()
    assert (support["one_bus"] == 0).all() and (support["buses"] == 2 * support["observed"]).all()
    apart = [
        pd.read_csv(study / arm / "control_distance.csv").set_index("era")["p90_days"]
        for arm in ("event/matched", "event/within-8-weeks")
    ]
    assert (apart[1] <= 56).all() and (apart[0] > 56).any()


def test_one_completion_check_decides_the_report_and_what_is_resubmitted(study, monkeypatch):
    def pending(stage):
        return experiments.pending(study)[stage]

    def status():
        return results.collect(study, study / "paper", experiments.STAGES).set_index("artifact")[
            "status"
        ]

    first = task("forecast", "forecast/gcn-real-seed42")
    assert first not in pending("forecast") and pending("report") == [0]
    # A rerun reuses the arm's own checkpoint and scores the same; other settings or
    # another preparation refit.
    small = dict(epochs=1, patience=1, events=8)
    scored = study / "topology/gcn-downstream-seed42/cells.parquet"
    experiments.run(
        "topology", task("topology", "topology/gcn-downstream-seed42"), study, None, "cpu", **small
    )
    before = pd.read_parquet(scored)
    monkeypatch.setattr(experiments, "fit", None)
    downstream = task("topology", "topology/gcn-downstream-seed42")
    (scored.parent / "model.part").write_bytes(b"a save killed midway")
    (scored.parent / "cells.parquet").unlink()  # scoring alone is repeated, not training
    experiments.run("topology", downstream, study, None, "cpu", **small)
    assert pd.read_parquet(scored).equals(before)
    with pytest.raises(TypeError):
        experiments.run("topology", downstream, study, None, "cpu", **{**small, "epochs": 2})
    assert downstream in pending("topology")  # the failed rerun took its marker with it
    prepared = (study / "provenance.json").read_text()
    (study / "provenance.json").write_text(prepared + " ")
    assert not any(results.complete(study, "forecast", t, experiments.STAGES) for t in range(12))
    with pytest.raises(TypeError):
        experiments.run("topology", downstream, study, None, "cpu", **small)
    (study / "provenance.json").write_text(prepared)
    monkeypatch.undo()
    experiments.run("topology", downstream, study, None, "cpu", **small)
    assert downstream not in pending("topology")

    # A missing, short or unreadable output, or another preparation's summary, is not done:
    # the report leaves the arm out and the resubmission includes it.
    arm = study / "forecast/gcn-real-seed42"
    kept = {
        name: (arm / name).read_bytes()
        for name in ("cells.parquet", "synthetic_audit.csv", "summary.json")
    }
    record = json.loads(kept["summary.json"])
    for broken in (
        lambda: (arm / "cells.parquet").unlink(),
        lambda: (arm / "synthetic_audit.csv").write_text(
            kept["synthetic_audit.csv"].decode().split("\n", 1)[0] + "\n"
        ),
        lambda: (arm / "cells.parquet").write_bytes(kept["cells.parquet"][:100]),
        lambda: (arm / "summary.json").write_text(json.dumps({**record, "data": "another"})),
    ):
        broken()
        assert first in pending("forecast")
        assert status()["forecast arms"] == "partial"
        topology = pd.read_csv(study / "paper/topology.csv")
        assert "forecast/gcn-real-seed42" not in set(topology["arm"])
        for name, content in kept.items():
            (arm / name).write_bytes(content)
    assert first not in pending("forecast")

    # A report that cannot be built, or built but not installed, leaves the last one.
    paper = study / "paper"
    published = {file.name: file.read_bytes() for file in paper.iterdir()}
    rename = Path.rename

    def full_disk(self, target):
        if self.name == "paper.building":
            raise OSError("no space left")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", full_disk)
    with pytest.raises(OSError, match="no space left"):
        status()
    monkeypatch.undo()
    assert {file.name: file.read_bytes() for file in paper.iterdir()} == published
    # A failed rerun leaves no marker from the earlier success.
    shutil.rmtree(study / "processed")
    with pytest.raises(FileNotFoundError):
        experiments.run("event", 0, study, None, "cpu")
    assert not (study / ".done/event-0").exists() and 0 in pending("event")


def test_submission_pins_the_revision_and_queues_a_preflight_the_matrix_or_what_is_left(tmp_path):
    """submit.sh against stub Slurm: one archived revision, DATA_DIR/OUT_DIR obeyed; a
    preflight is five jobs and no more; a resume queues every arm not complete."""
    project = tmp_path / "project"
    for folder in ("hpc", "traffic_spillovers"):
        shutil.copytree(
            ROOT / folder, project / folder, ignore=shutil.ignore_patterns("__pycache__")
        )
    shutil.copy(ROOT / "run.py", project)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run([*git, *command], cwd=project, check=True)
    stubs, calls, active = tmp_path / "bin", tmp_path / "sbatch.tsv", tmp_path / "active"
    stubs.mkdir()
    active.write_text("")
    (stubs / "sbatch").write_text(
        f"#!/bin/bash\nn=$(( $(cat {tmp_path}/n 2>/dev/null || echo 1000) + 1 ))\n"
        f"echo $n > {tmp_path}/n\nprintf '%s\\t%s\\n' $n \"$*\" >> {calls}\necho $n\n"
    )
    (stubs / "squeue").write_text(f"#!/bin/bash\ncat {active}\n")
    (stubs / "uv").write_text(  # uv sync --locked --project DIR
        f'#!/bin/bash\necho "$*" >> {tmp_path}/uv.log\nmkdir -p "$4/.venv/bin"\n'
        f'printf \'#!/bin/bash\\nexec {sys.executable} "$@"\\n\' > "$4/.venv/bin/python"\n'
        'chmod +x "$4/.venv/bin/python"\n'
    )
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    out, data = tmp_path / "results", project / "archives"  # DATA_DIR relative to the checkout
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "OUT_DIR": str(out)}
    env["DATA_DIR"] = "archives"

    def submit(*flags):
        """Each queued stage's job id, tasks, throttle, dependencies and full call."""
        calls.write_text("")
        done = subprocess.run(
            ["bash", "hpc/submit.sh", *flags], cwd=project, env=env, capture_output=True, text=True
        )
        queued = {}
        for line in calls.read_text().splitlines():
            job, call = line.split("\t", 1)
            tasks, _, limit = re.search(r"--array=(\S+)", call).group(1).partition("%")
            terms = re.search(r"--dependency=(\S+)", call)
            after = dict(t.split(":", 1) for t in terms.group(1).split(",")) if terms else {}
            stage = re.search(r"--job-name=spill-(\S+)", call).group(1)
            queued[stage] = dict(job=job, tasks=tasks, limit=limit, after=after, call=call)
        return done, queued

    def bounded(queued):
        """Preparation first; the GPU arrays one after another, two tasks at a time, so no
        ordering Slurm may choose runs more than two GPU tasks of the study at once."""
        prepare = queued.get("prepare", {}).get("job")
        gpu = [q for stage, q in queued.items() if stages[stage][1] == "gpu"]
        for previous, job in zip([None, *gpu], gpu, strict=False):
            assert job["limit"] == "2" and "--gres=gpu:rtx_3090:1" in job["call"]
            assert job["after"].get("afterany") == (previous and previous["job"])
        for stage, job in queued.items():
            if stage not in ("prepare", "report"):
                assert job["after"].get("afterok") == prepare, stage
        others = [q["job"] for stage, q in queued.items() if stage not in ("prepare", "report")]
        assert queued["report"]["after"] == ({"afterany": ":".join(others)} if others else {})

    stages = experiments.STAGES
    done, queued = submit("--resume")
    assert done.returncode != 0 and "nothing to resume" in done.stderr and not out.exists()
    done, queued = submit("--preflight")
    assert done.returncode == 0, done.stderr
    revision = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=project, capture_output=True, text=True
    ).stdout.strip()
    assert (out / "src/REVISION").read_text().strip() == revision
    assert (out / "src/run.py").is_file() and data.is_dir() and not (project / "outputs").exists()
    assert "uv" not in (project / "hpc/job.sh").read_text()  # jobs never sync anything
    assert (tmp_path / "uv.log").read_text() == f"sync --locked --project {out}/src\n"
    assert list(queued) == ["prepare", "forecast", "expansion", "event", "report"]
    assert {stage: q["tasks"] for stage, q in queued.items()} == dict.fromkeys(queued, "0")
    bounded(queued)
    assert all(f"spill-{stage} {q['job']}\n" in done.stdout for stage, q in queued.items())
    done, queued = submit()
    assert done.returncode != 0 and "pass --resume" in done.stderr and not queued

    # Nothing finished, so a resume is the whole matrix, from the pinned script.
    done, queued = submit("--resume")
    assert done.returncode == 0, done.stderr
    assert list(queued) == list(stages)
    for stage, q in queued.items():
        assert q["tasks"] == ",".join(map(str, range(len(stages[stage][2])))), stage
        assert "--account=ml_at_uva" in q["call"], stage
        assert f" {out}/src/hpc/job.sh {stage} {out} {data} " in q["call"], stage
    bounded(queued)
    assert "--kill-on-invalid-dep=yes" in queued["forecast"]["call"]

    active.write_text("spill-forecast\n")
    done, queued = submit("--resume")
    assert done.returncode != 0 and "queued or running" in done.stderr and not queued
    active.write_text("")
    # A half-finished study: the preflight's arms complete, and four forecast arms each
    # broken a different way. Resubmission is the completion check's verdict.
    (out / "provenance.json").write_text("{}")
    digest = hashlib.sha256(b"{}").hexdigest()

    def finish(stage, t, data=digest):
        action, _, arms = stages[stage]
        folder = out / arms[t]["name"]
        folder.mkdir(parents=True, exist_ok=True)
        for name in results.FILES[action]:
            frame = pd.DataFrame({"x": [0]})
            if name.endswith(".parquet"):
                frame.to_parquet(folder / name)
            else:
                frame.to_csv(folder / name, index=False)
        rows = dict.fromkeys(results.FILES[action], 1)
        record = {"code": revision, "data": data, "rows": rows}
        (folder / "summary.json").write_text(json.dumps(record))
        (out / ".done" / f"{stage}-{t}").touch()
        return folder

    for stage in ("prepare", "forecast", "expansion", "event"):
        finish(stage, 0)
    (finish("forecast", 1) / "cells.parquet").unlink()
    (finish("forecast", 2) / "results.csv").write_text("x\n")
    finish("forecast", 3, data="another preparation")
    finish("forecast", 4)
    (out / ".done/forecast-4").unlink()
    finish("forecast", 5)
    done, queued = submit("--resume")
    assert done.returncode == 0, done.stderr
    assert list(queued) == [stage for stage in stages if stage != "prepare"]
    assert queued["forecast"]["tasks"] == "1,2,3,4,6,7,8,9,10,11"
    assert queued["expansion"]["tasks"] == "1,2,3,4,5" and queued["event"]["tasks"] == "1,2,3,4"
    bounded(queued)  # and with preparation done, nothing waits for it
    done, queued = submit("--preflight")  # again: only what it covers and has not finished
    assert list(queued) == ["report"] and queued["report"]["after"] == {}
    (project / "run.py").write_text("changed\n")
    subprocess.run([*git, "commit", "-qam", "change"], cwd=project, check=True)
    done, _ = submit("--resume")
    assert done.returncode != 0 and "use another OUT_DIR" in done.stderr
