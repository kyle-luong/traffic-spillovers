"""The guarantees the study rests on, then that the matrix runs, reports, schedules and resumes."""

import hashlib
import http.client
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from traffic_spillovers import causal, experiments, results
from traffic_spillovers.data import FREQ, _get, csv_to_parquet, dataset_manifest, mock_tables
from traffic_spillovers.events import (
    EXPOSURES,
    build_windows,
    crash_cells,
    crash_index,
    event_datasets,
    exposure_labels,
    fitted_cells,
    pre_event_stats,
    views,
)
from traffic_spillovers.graph import ablate_edges, build_edge_index, hop_rings
from traffic_spillovers.models import HistoricalMean, build_model, predict
from traffic_spillovers.synthetic import inject, matched_controls

ROOT = Path(__file__).resolve().parent
CFG = {**experiments.FROZEN, "static_features": ("length_m", "degree")}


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
    ids = np.arange(1, 6, dtype="int64")
    times = pd.date_range("2025-01-06", periods=30 * 144, freq=FREQ)
    grid = np.full((len(times), 5), 30.0, dtype="float32")
    for step in range(6):
        grid[2000 + step, 2] -= 8.0 * 0.7**step
        grid[2000 + step, [1, 3]] -= 8.0 * 0.7**step * 0.45
    speeds = pd.DataFrame(grid, index=times, columns=ids).rename_axis(
        index="time", columns="segment_id"
    )
    speeds = speeds.reset_index().melt(id_vars="time", var_name="segment_id", value_name="speed")
    speeds["segment_id"] = speeds["segment_id"].astype("int64")
    return {
        "speeds": speeds,
        "crashes": pd.DataFrame(
            {"crash_record_id": ["ONE"], "crash_time": [times[2000]], "segment_id": [3]}
        ),
        "segments": pd.DataFrame({"segment_id": ids, "length_m": np.ones(5, dtype="float32")}),
        "edges": pd.DataFrame({"src": [1, 2, 3, 4], "dst": [2, 3, 4, 5]}),
    }


# --- identity and exposure -----------------------------------------------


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


def test_hop_rings_nest_and_ablation_changes_only_which_road_is_which(line, built):
    rings = hop_rings(build_edge_index(line["edges"], np.arange(1, 6)), 5, 2)
    assert rings[0][2].tolist() == [2]
    assert set(rings[1][2]) == {1, 2, 3} and set(rings[2][2]) == {0, 1, 2, 3, 4}
    _, edge_index, _ = built
    permuted = ablate_edges(edge_index, 16, "permuted", 42)
    assert permuted.size() == edge_index.size() and not torch.equal(permuted, edge_index)
    real = sorted(np.bincount(edge_index.flatten().numpy(), minlength=16))
    assert sorted(np.bincount(permuted.flatten().numpy(), minlength=16)) == real
    assert ablate_edges(edge_index, 16, "none", 42).size(1) == 0


def test_exposure_spreads_two_hops_and_the_horizon_forward(line):
    edge_index = build_edge_index(line["edges"], np.arange(1, 6))
    times = pd.date_range("2025-01-06", periods=30 * 144, freq=FREQ)
    dirty = crash_cells(line["crashes"], times, np.arange(1, 6), edge_index, 2, 6)
    assert dirty[2000:2007].all() and not dirty[1999].any() and not dirty[2007].any()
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


# --- splits and normalisation ---------------------------------------------


def test_splits_are_chronological_and_embargoed(built):
    train, val, test = (built[0][n].origins.numpy() for n in ("train", "val", "test"))
    gap = CFG["history"] + CFG["horizon"]
    assert val.min() - train.max() >= gap and test.min() - val.max() >= gap


def test_normalisation_and_the_historical_mean_read_only_crash_free_cells(built):
    train = built[0]["train"]
    cut = int(train.origins.numpy()[-1]) + 1
    seen = train.values.numpy()[:cut][train.clean.numpy()[:cut]]
    seen = seen[np.isfinite(seen)]
    assert train.mean == pytest.approx(float(seen.mean())) and train.std == pytest.approx(
        float(seen.std())
    )
    values = train.values.numpy()
    assert float(values[np.isfinite(values)].mean()) < train.mean  # crashes would pull it down
    table = HistoricalMean(train).fit(train).table.numpy()
    assert table.max() <= float(train.encode(seen.max())) + 1e-5


# --- matching and weighting -----------------------------------------------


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


def test_a_matched_draw_ignores_the_seed_but_a_random_draw_does_not(built, tables, matched):
    sets, _, segment_ids = built
    stats = matched[2]

    def draw(seed, matched):
        return event_datasets(
            sets["train"], tables["crashes"], segment_ids, 5, seed, stats, match_pre_event=matched
        )[1]["origin"].tolist()

    assert draw(42, True) == draw(99, True) and draw(42, False) != draw(99, False)


def test_summarise_and_balance_weight_events_not_cells(built, tables, matched):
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
    sets, _, segment_ids = built
    events, pairs, stats = matched
    balance = causal.covariate_balance(
        sets["train"],
        events.rename(columns={"crash_record_id": "event_id"}),
        pairs.rename(columns={"crash_record_id": "event_id"}),
        tables["segments"],
        segment_ids,
        stats,
    )
    assert (
        balance.loc[balance.feature == "pre_level", "n_control"].iloc[0] == len(events) < len(pairs)
    )


# --- estimators ------------------------------------------------------------


def test_the_event_study_recovers_a_known_shock_and_its_placebo_is_flat(line):
    sets, edge_index = build_windows(line, {**CFG, "static_features": ()})
    train = sets["train"]
    stats = pre_event_stats(train.values.numpy(), train.history)
    events, pairs = event_datasets(
        train, line["crashes"], np.arange(1, 6), 5, 42, stats, held_out=False
    )
    events = events.rename(columns={"crash_record_id": "event_id"})
    pairs = pairs.rename(columns={"crash_record_id": "event_id"})
    did, _, _ = causal.event_study(train, events, pairs, edge_index, 2, stats)
    summary = causal.summarise(did).set_index(["hop", "minutes"])["effect"]
    assert summary[(0, 10)] == pytest.approx(-8.0, abs=1e-2) and summary[(0, 20)] == pytest.approx(
        -5.6, abs=1e-2
    )
    assert summary[(1, 10)] == pytest.approx(-3.6, abs=1e-2) and summary[(2, 10)] == pytest.approx(
        0.0, abs=1e-2
    )
    placebo = causal.pre_trends(train, events, pairs, edge_index, 2, 3)
    assert placebo["effect"].abs().max() == pytest.approx(0.0, abs=1e-6)


def test_placebo_share_is_a_ratio_that_flags_a_zero_effect():
    effect = pd.DataFrame(
        {"hop": [0, 1], "minutes": 10, "effect": [-0.4, -0.0], "low": 0, "high": 0, "events": 1}
    )
    placebo = pd.DataFrame({"hop": [0, 1], "minutes": 10, "effect": [-0.02, -0.018]})
    checked = causal.against_placebo(effect, placebo)
    assert checked.loc[0, "placebo_share"] == pytest.approx(0.05) and np.isinf(
        checked.loc[1, "placebo_share"]
    )


def test_the_residual_estimate_is_paired_within_crash_over_the_common_cohort():
    """Crash C has no observed control at this step, so it leaves the step rather
    than being differenced against other crashes' controls; A's four controls
    count once, through their mean."""
    event = pd.DataFrame(
        {"crash_record_id": ["A", "B", "C"], "minutes": 10, "effect": [-2.0, -4.0, -9.0]}
    )
    control = pd.DataFrame(
        {"crash_record_id": ["A"] * 4 + ["B"], "minutes": 10, "effect": [1.0] * 4 + [-1.0]}
    )
    row = causal.placebo_corrected(event, control).iloc[0]
    assert (row["events"], row["n"]) == (2, 3)
    assert (row["crash"], row["control"], row["effect"]) == (-3.0, 0.0, -3.0)
    assert row["high"] - row["low"] == pytest.approx(2 * 1.96 * pd.Series([-3.0, -3.0]).sem())
    frame = pd.DataFrame(
        {
            "event_id": ["A"] * 10 + ["B"],
            "road": [*range(10), 0],
            "minutes": 10,
            "estimated": [-1.0] * 10 + [-5.0],
            "true_effect": [-2.0] * 10 + [-4.0],
        }
    )
    truth = frame[["event_id", "road", "minutes", "true_effect"]].assign(hop=0)
    row = causal.effect_recovery(frame.drop(columns="true_effect"), truth).iloc[0]
    assert (
        row["estimated_mph"] - row["true_mph"] == pytest.approx(row["bias_mph"]) and row["n"] == 11
    )


# --- synthetic benchmark ---------------------------------------------------


def test_injection_never_reaches_an_input_and_truth_is_the_realised_effect(built):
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
    assert (truth["true_effect"] > truth["requested_effect"]).any() and np.nanmin(values) >= 0.0


def test_the_null_labels_outer_rings_zero_and_controls_are_untreated_and_unfitted(built):
    sets, edge_index, _ = built
    train, test = sets["train"], sets["test"]
    values, events, truth = inject(test, edge_index, {**CFG, "events": 5, "hop_decay": 0.0})
    assert set(truth["hop"]) == {0, 1, 2} and (truth.loc[truth.hop > 0, "true_effect"] == 0.0).all()
    trained = fitted_cells(train)
    pairs, windows = matched_controls(test, events, truth, trained, 5, 42)
    for road, t in zip(pairs["road"], pairs["origin"], strict=True):
        assert not trained[int(t) + 1 : int(t) + 1 + test.horizon, road].any()
    assert np.array_equal(windows.values.numpy(), test.values.numpy(), equal_nan=True)


def test_the_treatment_model_reads_the_head_its_exposure_names(tables):
    sets, edge_index = build_windows(tables, {**CFG, "static_features": ()}, label_exposure=True)
    train = sets["train"].factual()
    assert train.usable.all() and not sets["train"].usable.all()
    model = build_model("treatment_gcn", train).eval()
    batch = {k: v.unsqueeze(0) for k, v in train[0].items()}
    with torch.no_grad():
        outcomes = model.outcomes(batch["x"], batch["x_mask"], edge_index)
        chosen = predict(model, batch, edge_index)
    assert outcomes.shape[1] == len(EXPOSURES)
    assert torch.allclose(chosen, outcomes.gather(1, batch["exposure"].unsqueeze(1)).squeeze(1))


# --- the frozen study ---------------------------------------------------------


def test_the_frozen_settings_and_matrix_are_the_paper_settings(monkeypatch):
    f = experiments.FROZEN
    assert f["speed_window"] == ("2024-07-01", "2026-04-01")
    assert f["crash_window"] == ("2024-06-30", "2026-04-01")
    assert (f["history"], f["horizon"], f["controls"], f["hops"], f["leads"]) == (12, 6, 5, 2, 3)
    assert f["static_features"] == ("length_m", "degree", "betweenness")
    assert f["effect_model"] == "gcn" and f["injections"] == ("B0",)
    names = [arm["name"] for _, _, arms in experiments.STAGES.values() for arm in arms]
    assert len(names) == len(set(names)) == 28
    _, first = experiments.settings("forecast", 0)
    _, second = experiments.settings("forecast", 1)
    assert first["injections"] == tuple(experiments.SCENARIOS) and second["effect_model"] is None
    for task in range(12):
        assert experiments.settings("graph-ablation", task)[1]["static_features"] == ("length_m",)
    monkeypatch.setitem(experiments.STAGES["graph-ablation"][2][1], "neighbour_hops", 1)
    with pytest.raises(ValueError, match="graph-derived"):
        experiments.settings("graph-ablation", 1)


def test_an_earlier_preparation_is_reused_only_when_whole_and_for_the_same_window(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    frame = pd.DataFrame({"segment_id": [1, 2, 3]})
    names = ["speeds", "crashes", "segments", "edges", "crash_audit"]
    for name in names:
        frame.to_parquet(processed / f"{name}.parquet", index=False)
    rows = dict.fromkeys(names, 3)
    window = [["2024-07-01", "2026-04-01"], ["2024-06-30", "2026-04-01"]]
    record = tmp_path / "provenance.json"
    assert experiments.existing_tables(tmp_path, window) is None
    record.write_text(json.dumps({"window": window, "rows": rows}))
    assert experiments.existing_tables(tmp_path, window)["crash_audit"].equals(frame)
    record.write_text(json.dumps({"window": window, "rows": {**rows, "segments": 4}}))
    with pytest.raises(ValueError, match="3 rows"):  # rows went missing
        experiments.existing_tables(tmp_path, window)
    record.write_text(json.dumps({"window": window, "rows": {n: 3 for n in names[:4]}}))
    with pytest.raises(ValueError, match="five tables"):  # the audit table is not listed
        experiments.existing_tables(tmp_path, window)
    other = [["2025-03-01", "2025-05-01"], window[1]]
    record.write_text(json.dumps({"window": other, "rows": rows}))
    with pytest.raises(ValueError, match="holds tables"):
        experiments.existing_tables(tmp_path, window)
    record.write_text(json.dumps({"window": window, "rows": rows}))
    blob = (processed / "segments.parquet").read_bytes()
    (processed / "segments.parquet").write_bytes(blob[: len(blob) // 2])  # truncated file
    with pytest.raises(ValueError):
        experiments.existing_tables(tmp_path, window)
    with pytest.raises(FileNotFoundError, match="provenance.json"):
        experiments.write_summary(tmp_path / "elsewhere", tmp_path, {}, {})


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


def test_a_conversion_records_each_source_checksum_and_must_cover_every_month(tmp_path):
    source = tmp_path / "chicago-crashes_x.csv"
    source.write_text(
        "CRASH_RECORD_ID,CRASH_DATE,LATITUDE,LONGITUDE\nA,07/02/2024 08:15:00 AM,41.9,-87.6\n"
    )
    manifest = csv_to_parquet(
        [source], tmp_path / "crashes", "crashes", ("2024-07-01", "2024-08-01")
    )
    assert manifest["sha256_by_source"] == {
        source.name: hashlib.sha256(source.read_bytes()).hexdigest()
    }
    assert manifest["rows_by_source"] == {source.name: 1}
    assert (
        dataset_manifest(tmp_path / "crashes", "crashes", ("2024-07-01", "2024-08-01")) == manifest
    )
    window = ("2024-07-01", "2024-10-01")
    tmp_path = tmp_path / "speeds"
    tmp_path.mkdir()
    (tmp_path / "x.parquet").touch()
    rows = {"speeds_2024-07-01.csv": 5, "speeds_2024-08-01.csv": 5, "speeds_2024-09-01.csv": 5}
    manifest = {
        "kind": "speeds",
        "window": list(window),
        "rows_by_source": rows,
        "parquet_files": 1,
    }
    (tmp_path / "_conversion.json").write_text(json.dumps(manifest))
    assert dataset_manifest(tmp_path, "speeds", window)["rows_by_source"] == rows
    manifest["rows_by_source"] = {**rows, "speeds_2024-08-01.csv": 0}  # an interior month was empty
    (tmp_path / "_conversion.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="2024-08-01"):
        dataset_manifest(tmp_path, "speeds", window)
    with pytest.raises(ValueError, match="not a complete"):
        dataset_manifest(tmp_path, "speeds", ("2024-07-01", "2024-11-01"))


def test_the_matrix_runs_end_to_end_and_the_report_tells_the_truth(tmp_path):
    experiments.smoke(tmp_path, "cpu")
    paper = tmp_path / "paper"
    index = pd.read_csv(paper / "result_index.csv").set_index("artifact")["status"]
    assert index["forecast/seed42/results.csv"] == index["forecast/seed42/effect_estimate.csv"]
    assert index["event/effect_by_hop.csv"] == index["event/hop_effects.png"] == "ready"
    assert index["event-nozero/effect_by_hop.csv"] == "ready"
    assert index["audit/coverage_funnel.csv"] == "missing"  # no prepare on mock tables
    for stage in results.STACKED:  # the first arm of each ran
        assert index[f"paper/{stage}.csv"] == "partial" and (paper / f"{stage}.csv").is_file()
    assert not (paper / "fig_ablation.png").exists()  # one arm of twelve is not a figure
    recovery = pd.read_csv(tmp_path / "forecast/seed42/effect_recovery.csv")
    assert set(recovery["scenario"]) == set(experiments.SCENARIOS)
    assert set(recovery["estimator"]) == {"corrected", "raw"}
    summary = json.loads((tmp_path / "treatment/seed42/summary.json").read_text())
    assert summary["settings"]["neighbour_hops"] == 1 and summary["data"]["window"] == "mock"

    # A marker whose output is gone is missing, not ready; an output without its marker
    # does not count; another revision's arm makes everything incompatible; a broken
    # rebuild leaves the last report in place.
    (tmp_path / "event/effect_by_hop.csv").unlink()
    (tmp_path / ".done/event-nozero-0").unlink()
    index = results.collect(tmp_path, paper, experiments.STAGES).set_index("artifact")["status"]
    assert index["event/effect_by_hop.csv"] == index["event-nozero/effect_by_hop.csv"] == "missing"
    assert index["event/effect_duration.csv"] == "ready"
    summary = tmp_path / "matching/random-seed42/summary.json"
    record = json.loads(summary.read_text())
    summary.write_text(json.dumps({**record, "code": "elsewhere"}))
    assert set(results.collect(tmp_path, paper, experiments.STAGES)["status"]) == {"incompatible"}
    summary.write_text("not json")
    before = sorted(p.name for p in paper.iterdir())
    with pytest.raises(json.JSONDecodeError):
        results.collect(tmp_path, paper, experiments.STAGES)
    assert sorted(p.name for p in paper.iterdir()) == before
    # A rerun that fails leaves no marker from the earlier success.
    shutil.rmtree(tmp_path / "processed")
    with pytest.raises(FileNotFoundError):
        experiments.run("event", 0, tmp_path, None, "cpu")
    assert not (tmp_path / ".done/event-0").exists()


def test_submission_pins_the_revision_honours_the_directories_and_resumes_selectively(tmp_path):
    """submit.sh against stub Slurm: one archived revision, DATA_DIR/OUT_DIR obeyed,
    dependencies, GPU concurrency, done arms skipped, one report, refusals."""
    project = tmp_path / "project"
    shutil.copytree(
        ROOT,
        project,
        ignore=shutil.ignore_patterns("outputs", ".venv", "__pycache__", ".git", "*.zip", "paper"),
    )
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
    out, data = (
        tmp_path / "results",
        project / "archives",
    )  # DATA_DIR given relative to the checkout
    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "OUT_DIR": str(out),
        "DATA_DIR": "archives",
    }

    def submit(*flags):
        calls.write_text("")
        done = subprocess.run(
            ["bash", "hpc/submit.sh", *flags], cwd=project, env=env, capture_output=True, text=True
        )
        queued = {}
        for line in calls.read_text().splitlines():
            job, call = line.split("\t", 1)
            queued[call.split("--job-name=spill-")[1].split()[0]] = (job, call)
        return done, queued

    done, queued = submit()
    assert done.returncode == 0, done.stderr
    revision = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=project, capture_output=True, text=True
    ).stdout.strip()
    assert (out / "src/REVISION").read_text().strip() == revision
    assert (out / "src/data/chicago_road_network.graphml.gz").is_file()
    assert (out / "src/uv.lock").is_file() and data.is_dir() and not (project / "outputs").exists()
    assert (out / "src/.venv/bin/python").exists()  # the snapshot's own environment
    assert "uv" not in (project / "hpc/job.sh").read_text()  # jobs never sync anything
    assert (tmp_path / "uv.log").read_text() == f"sync --locked --project {out}/src\n"
    assert set(queued) == set(experiments.STAGES)
    for stage, (_, call) in queued.items():
        assert "--account=ml_at_uva" in call and f"hpc/job.sh {stage} {out} {data}" in call, stage
        assert ("--gres=gpu:rtx_3090:1" in call) == (experiments.STAGES[stage][1] == "gpu"), stage
    prepare = queued["prepare"][0]
    assert "--dependency" not in queued["prepare"][1]
    for stage in set(experiments.STAGES) - {"prepare", "report"}:
        assert f"--dependency=afterok:{prepare} --kill-on-invalid-dep=yes" in queued[stage][1]
    assert "--array=0,1,2%2" in queued["forecast"][1]
    assert "--array=0,1,2,3,4,5,6,7,8,9,10,11%2" in queued["graph-ablation"][1]
    assert "--array=0,1,2,3,4,5 " in queued["matching"][1]
    every = ":".join(job for s, (job, _) in queued.items() if s not in ("prepare", "report"))
    assert f"--dependency=afterany:{every}" in queued["report"][1]

    active.write_text("spill-forecast\n")
    done, queued = submit("--resume")
    assert done.returncode != 0 and "queued or running" in done.stderr and not queued
    active.write_text("")
    for name in ("prepare-0", "forecast-0", *(f"graph-ablation-{t}" for t in range(11))):
        (out / ".done" / name).touch()
    done, queued = submit("--resume")
    assert done.returncode == 0, done.stderr
    assert set(queued) == set(experiments.STAGES) - {"prepare"}
    assert (
        "--array=1,2%2" in queued["forecast"][1] and "--array=11%2" in queued["graph-ablation"][1]
    )
    assert "--dependency" not in queued["event"][1]
    assert (tmp_path / "uv.log").read_text() == f"sync --locked --project {out}/src\n" * 2
    (project / "README.md").write_text("changed\n")
    subprocess.run([*git, "commit", "-qam", "change"], cwd=project, check=True)
    done, _ = submit("--resume")
    assert done.returncode != 0 and "use another OUT_DIR" in done.stderr
