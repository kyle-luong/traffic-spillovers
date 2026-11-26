"""Checks for the guarantees the study rests on: leakage, exposure, identity,
weighting, estimator arithmetic, synthetic truth, frozen settings, provenance,
report truthfulness, and that the matrix runs, schedules and resumes."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from traffic_spillovers import causal, experiments, results
from traffic_spillovers.data import FREQ, dataset_manifest, mock_tables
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
from traffic_spillovers.graph import ablate_edges, build_edge_index, build_road_graph, hop_rings
from traffic_spillovers.models import HistoricalMean, build_model, predict
from traffic_spillovers.synthetic import inject, matched_controls

ROOT = Path(__file__).resolve().parent
CFG = {**experiments.FROZEN, "static_features": ("length_m", "degree")}


def _stats(data):
    return pre_event_stats(data.values.numpy(), data.history)


@pytest.fixture(scope="module")
def tables():
    return mock_tables(rows=4, cols=4, days=40, crashes=40, seed=7)


@pytest.fixture(scope="module")
def built(tables):
    return build_windows(tables, CFG)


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


def test_hop_rings_nest(line):
    rings = hop_rings(build_edge_index(line["edges"], np.arange(1, 6)), 5, 2)
    assert rings[0][2].tolist() == [2]
    assert set(rings[1][2]) == {1, 2, 3} and set(rings[2][2]) == {0, 1, 2, 3, 4}


def test_ablation_changes_only_which_road_is_which(built):
    _, edge_index = built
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
    sets, _ = built
    train = sets["train"]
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
    sets, _ = built
    train, val, test = (sets[n].origins.numpy() for n in ("train", "val", "test"))
    gap = CFG["history"] + CFG["horizon"]
    assert val.min() - train.max() >= gap and test.min() - val.max() >= gap


def test_normalisation_and_the_historical_mean_read_only_crash_free_cells(built):
    sets, _ = built
    train = sets["train"]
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


def test_a_control_is_the_same_road_a_clean_week_away_and_never_fitted(built, tables):
    sets, _ = built
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    events, pairs = event_datasets(train, tables["crashes"], segment_ids, 5, 42, _stats(train))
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


def test_a_matched_draw_ignores_the_seed_but_a_random_draw_does_not(built, tables):
    sets, _ = built
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    stats = _stats(sets["train"])

    def draw(seed, matched):
        return event_datasets(
            sets["train"], tables["crashes"], segment_ids, 5, seed, stats, match_pre_event=matched
        )[1]["origin"].tolist()

    assert draw(42, True) == draw(99, True) and draw(42, False) != draw(99, False)


def test_summarise_and_balance_weight_events_not_cells(built, tables):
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
    sets, _ = built
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    stats = _stats(train)
    events, pairs = event_datasets(train, tables["crashes"], segment_ids, 5, 42, stats)
    balance = causal.covariate_balance(
        train,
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
    stats = _stats(train)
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
    sets, edge_index = built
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
    sets, edge_index = built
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


# --- frozen configuration ---------------------------------------------------


def test_the_frozen_settings_are_the_paper_settings(monkeypatch):
    f = experiments.FROZEN
    assert f["speed_window"] == ("2024-07-01", "2026-04-01") and f["crash_window"] == (
        "2024-06-30",
        "2026-04-01",
    )
    assert (f["history"], f["horizon"], f["stride"], f["exposure_hops"]) == (12, 6, 1, 2)
    assert f["static_features"] == ("length_m", "degree", "betweenness")
    assert (f["epochs"], f["patience"], f["controls"], f["seed"], f["hops"], f["leads"]) == (
        20,
        4,
        5,
        42,
        2,
        3,
    )
    assert (f["events"], f["magnitude"], f["hop_decay"], f["shape"], f["duration"]) == (
        200,
        (4.0, 12.0),
        0.45,
        "decay",
        2.0,
    )
    assert (f["placement"], f["effect_model"], f["drop_zero_speed"]) == ("uniform", "gcn", False)
    assert f["injections"] == ("B0",) and experiments.SCENARIOS["B0"] == {}
    names = [arm["name"] for _, _, arms in experiments.STAGES.values() for arm in arms]
    assert len(names) == len(set(names)) == 28
    _, first = experiments.settings("forecast", 0)
    _, second = experiments.settings("forecast", 1)
    assert first["effect_model"] == "gcn" and first["injections"] == tuple(experiments.SCENARIOS)
    assert (
        second["effect_model"] is None and second["seed"] == 43 and "B0" not in second["injections"]
    )
    for task in range(12):
        _, arm = experiments.settings("graph-ablation", task)
        assert arm["static_features"] == ("length_m",) and arm["graph_seed"] == 42
    monkeypatch.setitem(experiments.STAGES["graph-ablation"][2][1], "neighbour_hops", 1)
    with pytest.raises(ValueError, match="graph-derived"):
        experiments.settings("graph-ablation", 1)


# --- preparation, provenance and the report -------------------------------


def test_preparation_needs_matching_digests_for_the_intended_window(tmp_path):
    cfg = experiments.FROZEN
    processed = tmp_path / "processed"
    processed.mkdir()
    names = ["speeds", "crashes", "segments", "edges", "crash_audit"]
    for name in names:
        (processed / f"{name}.parquet").write_bytes(name.encode())
    digests = {n: experiments.file_digest(processed / f"{n}.parquet") for n in names}
    window = [list(cfg["speed_window"]), list(cfg["crash_window"])]
    record = tmp_path / "provenance.json"
    record.write_text(json.dumps({"window": window, "tables": digests}))
    assert experiments.prepared(tmp_path, cfg)
    (processed / "speeds.parquet").write_bytes(b"")  # emptied or corrupted
    assert not experiments.prepared(tmp_path, cfg)
    (processed / "speeds.parquet").write_bytes(b"speeds")
    record.write_text(
        json.dumps({"window": [["2025-03-01", "2025-05-01"], window[1]], "tables": digests})
    )
    assert not experiments.prepared(tmp_path, cfg)  # another study's tables


def test_a_summary_cannot_be_written_without_provenance(tmp_path):
    with pytest.raises(FileNotFoundError, match="provenance.json"):
        experiments.write_summary(tmp_path, tmp_path, {}, {})


def test_a_conversion_must_cover_every_month_of_the_window(tmp_path):
    window = ("2024-07-01", "2024-10-01")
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
    manifest["rows_by_source"] = {
        **rows,
        "speeds_2024-08-01.csv": 0,
    }  # an interior month came back empty
    (tmp_path / "_conversion.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="2024-08-01"):
        dataset_manifest(tmp_path, "speeds", window)
    with pytest.raises(ValueError, match="not a complete"):
        dataset_manifest(tmp_path, "speeds", ("2024-07-01", "2024-11-01"))


def test_a_missing_frozen_graph_fails_instead_of_rebuilding(tmp_path):
    with pytest.raises(FileNotFoundError, match="frozen street network"):
        build_road_graph(tmp_path, np.array([1]), pd.DataFrame())


def _arm(run, name, stage, task, code="r1", tables="t1", outputs=True):
    folder = run / name
    folder.mkdir(parents=True, exist_ok=True)
    summary = {
        "settings": {"seed": 42, "graph_ablation": "real"},
        "code": code,
        "data": {"tables": tables},
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    if outputs:
        pd.DataFrame(
            {"model": ["gcn"], "estimator": ["corrected"], "group": ["pooled"], "value": ["all"],
             "effect_mae": [1.0], "bias_mph": [0.1]}
        ).to_csv(folder / "effect_recovery.csv", index=False)  # fmt: skip
        pd.DataFrame({"model": ["gcn"], "mae": [3.0]}).to_csv(folder / "results.csv", index=False)
    (run / ".done").mkdir(exist_ok=True)
    (run / ".done" / f"{stage}-{task}").touch()


def test_the_report_marks_partial_failed_incompatible_and_markers_without_output(tmp_path):
    run, out = tmp_path / "run", tmp_path / "run" / "paper"
    arms = experiments.STAGES["graph-ablation"][2]
    for task in range(6):
        _arm(run, arms[task]["name"], "graph-ablation", task)
    _arm(run, "event", "event", 0, outputs=False)  # a .done marker but no effect_by_hop.csv
    index = results.collect(run, out, experiments.STAGES).set_index("description")
    assert index.loc["real/self-only/rewired arms", "status"] == "partial"
    assert index.loc["real/self-only/rewired arms", "rows"] == 6
    assert index.loc["seven-model held-out forecast error", "status"] == "missing"
    assert index.loc["0/1/2-hop effects, available case", "status"] == "missing"
    assert not (out / "fig_ablation.png").exists() and not (out / "manifest.json").exists()
    for task in range(6, 12):
        _arm(run, arms[task]["name"], "graph-ablation", task)
    index = results.collect(run, out, experiments.STAGES).set_index("description")
    assert index.loc["real/self-only/rewired arms", "status"] == "ready"
    assert (out / "fig_ablation.png").is_file()
    # A failed rerun leaves stale output beside a .failed marker: excluded, stage failed.
    (run / ".failed").mkdir()
    (run / ".failed" / "graph-ablation-3").touch()
    index = results.collect(run, out, experiments.STAGES).set_index("description")
    assert index.loc["real/self-only/rewired arms", "status"] == "failed"
    assert index.loc["real/self-only/rewired arms", "rows"] == 11
    (run / ".failed" / "graph-ablation-3").unlink()
    _arm(run, arms[0]["name"], "graph-ablation", 0, code="r2")  # one arm from another revision
    assert set(results.collect(run, out, experiments.STAGES)["status"]) == {"incompatible"}
    # A broken rebuild leaves the previous report in place.
    (run / arms[1]["name"] / "summary.json").write_text("not json")
    before = sorted(p.name for p in out.iterdir())
    with pytest.raises(json.JSONDecodeError):
        results.collect(run, out, experiments.STAGES)
    assert sorted(p.name for p in out.iterdir()) == before and "result_index.csv" in before


def test_the_matrix_runs_end_to_end_and_the_index_reports_what_each_stage_reached(tmp_path):
    experiments.smoke(tmp_path, "cpu")
    paper = tmp_path / "run" / "paper"
    index = pd.read_csv(paper / "result_index.csv").set_index("description")
    for ready in (
        "seven-model held-out forecast error",
        "paired residual effect on real crashes",
        "0/1/2-hop effects, available case",
        "zero-speed sensitivity, event study",
    ):
        assert index.loc[ready, "status"] == "ready", ready
    assert index.loc["crash-to-road selection funnel", "status"] == "missing"  # no prepare on mock
    for stacked in (
        "known-effect recovery, Benchmarks 0-3 by seed",
        "real/self-only/rewired arms",
        "exposure-conditioned arms",
        "matching-rule sensitivity",
    ):
        assert index.loc[stacked, "status"] == "partial" and index.loc[stacked, "rows"] >= 1
    assert not (paper / "fig_ablation.png").exists()  # one of twelve arms is not a figure
    recovery = pd.read_csv(tmp_path / "run" / "forecast" / "seed42" / "effect_recovery.csv")
    assert set(recovery["scenario"]) == set(experiments.SCENARIOS)
    assert set(recovery["estimator"]) == {"corrected", "raw"}
    summary = json.loads((tmp_path / "run" / "forecast" / "seed42" / "summary.json").read_text())
    assert summary["data"]["window"] == "mock" and set(summary["injected"]) == set(
        experiments.SCENARIOS
    )
    summary = json.loads((tmp_path / "run" / "treatment" / "seed42" / "summary.json").read_text())
    assert summary["settings"]["neighbour_hops"] == 1 and summary["capacity"]["hidden"] == 64
    assert (tmp_path / "run" / ".done" / "treatment-0").is_file()


def test_submission_pins_the_revision_resumes_selectively_and_refuses_while_active(tmp_path):
    """submit.sh against stub Slurm: one archived revision per run, dependencies,
    GPU concurrency, completed arms skipped, failed arms retried, exactly one
    report, refusal while jobs are active, refusal from another revision."""
    project = tmp_path / "project"
    shutil.copytree(
        ROOT,
        project,
        ignore=shutil.ignore_patterns("outputs", ".venv", "__pycache__", ".git", "*.zip"),
    )
    (project / "data" / "chicago_road_network.graphml").touch()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], cwd=project, check=True)
    subprocess.run([*git, "add", "-A"], cwd=project, check=True)
    subprocess.run([*git, "commit", "-qm", "init"], cwd=project, check=True)
    stubs, calls, active = tmp_path / "bin", tmp_path / "sbatch.tsv", tmp_path / "active"
    stubs.mkdir()
    active.write_text("")
    (stubs / "sbatch").write_text(
        f"#!/bin/bash\nn=$(( $(cat {tmp_path}/n 2>/dev/null || echo 1000) + 1 ))\n"
        f"echo $n > {tmp_path}/n\n"
        f"printf '%s\\t%s\\n' $n \"$*\" >> {calls}\necho $n\n"
    )
    (stubs / "squeue").write_text(f"#!/bin/bash\ncat {active}\n")
    (stubs / "uv").write_text(
        f'#!/bin/bash\n[[ $1 == sync ]] && exit 0\nshift 3\nexec {sys.executable} "$@"\n'
    )
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}"}

    def submit(*flags):
        calls.write_text("")
        done = subprocess.run(
            ["bash", "hpc/submit.sh", "runA", *flags],
            cwd=project,
            env=env,
            capture_output=True,
            text=True,
        )
        queued = {}
        for line in calls.read_text().splitlines():
            job, call = line.split("\t", 1)
            queued[
                next(a.split("spill-runA-")[1] for a in call.split() if a.startswith("--job-name="))
            ] = (job, call)
        return done, queued

    done, queued = submit()
    assert done.returncode == 0, done.stderr
    revision = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=project, capture_output=True, text=True
    ).stdout.strip()
    src = project / "outputs/hpc/runA/src"
    assert (src / "REVISION").read_text().strip() == revision
    assert (src / "traffic_spillovers/experiments.py").is_file() and (src / "uv.lock").is_file()
    assert (src / "data/chicago-traffic-segments.json").is_file()
    assert (src / "data/chicago_road_network.graphml").is_symlink()
    assert (src / "data/parquet").is_symlink()
    assert set(queued) == set(experiments.STAGES)
    for stage, (_, call) in queued.items():
        assert "--account=ml_at_uva" in call and "--nodes" not in call, stage
        assert ("--gres=gpu:rtx_3090:1" in call) == (experiments.STAGES[stage][1] == "gpu"), stage
    prepare = queued["prepare"][0]
    assert "--dependency" not in queued["prepare"][1]
    for stage in experiments.STAGES:
        if stage not in ("prepare", "report"):
            assert f"--dependency=afterok:{prepare} --kill-on-invalid-dep=yes" in queued[stage][1]
    assert "--array=0,1,2%2" in queued["forecast"][1]
    assert "--array=0,1,2,3,4,5,6,7,8,9,10,11%2" in queued["graph-ablation"][1]
    assert "--array=0,1,2,3,4,5 " in queued["matching"][1]
    every = ":".join(job for s, (job, _) in queued.items() if s not in ("prepare", "report"))
    assert f"--dependency=afterany:{every}" in queued["report"][1]
    assert sum(1 for s in queued if s == "report") == 1

    active.write_text("spill-runA-forecast\n")
    done, queued = submit("--resume")
    assert done.returncode != 0 and "queued or running" in done.stderr and not queued
    active.write_text("")
    markers = project / "outputs/hpc/runA/run"
    for name in ("prepare-0", "forecast-0", "event-0", *(f"graph-ablation-{t}" for t in range(11))):
        (markers / ".done" / name).touch()
    (markers / ".failed" / "event-0").touch()
    (markers / ".done" / "event-0").unlink()  # a failed arm has no .done marker
    done, queued = submit("--resume")
    assert done.returncode == 0, done.stderr
    assert set(queued) == set(experiments.STAGES) - {"prepare"}
    assert (
        "--array=1,2%2" in queued["forecast"][1] and "--array=11%2" in queued["graph-ablation"][1]
    )
    assert "--dependency" not in queued["event"][1]
    (project / "README.md").write_text("changed\n")
    subprocess.run([*git, "commit", "-qam", "change"], cwd=project, check=True)
    done, _ = submit("--resume")
    assert done.returncode != 0 and "use a new name" in done.stderr
