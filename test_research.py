"""Offline checks for the guarantees the study rests on.

Each test protects a scientific or operational guarantee that would be hard to
notice if it broke: leakage, exposure radius, road identity, event weighting,
estimator arithmetic, synthetic ground truth, ablation fairness, frozen
settings, and that the matrix still runs end to end. Coverage is not a goal.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import causal
import results
import run
from data import FREQ, mock_tables, write_tables
from events import (
    EXPOSURES,
    build_windows,
    crash_cells,
    crash_index,
    event_datasets,
    exposure_labels,
    fitted_cells,
)
from graph import ablate_edges, build_edge_index, hop_rings
from models import HistoricalMean, build_model, predict
from synthetic import inject, matched_controls

ROOT = Path(__file__).resolve().parent
WINDOW = {"history": 12, "horizon": 6, "exposure_hops": 2, "stride": 1}


@pytest.fixture(scope="module")
def tables():
    return mock_tables(rows=4, cols=4, days=40, crashes=40, seed=7)


@pytest.fixture(scope="module")
def built(tables):
    return build_windows(tables, **WINDOW, static_features=("length_m", "degree"))


@pytest.fixture(scope="module")
def line_study():
    """Five roads in a line, constant 30 mph, one crash with a known shock.

    Baselines and control weeks are exactly 30, so the difference-in-differences
    has to return the injected shock itself: -8 on the crash road, -3.6 one hop
    out, zero two hops out, decaying 0.7 per step.
    """
    ids = np.arange(1, 6, dtype="int64")
    times = pd.date_range("2025-01-06", periods=30 * 144, freq=FREQ)
    grid = np.full((len(times), len(ids)), 30.0, dtype="float32")
    crash_bin = 2000
    for step in range(6):
        hit = 8.0 * 0.7**step
        grid[crash_bin + step, 2] -= hit
        grid[crash_bin + step, [1, 3]] -= hit * 0.45
    speeds = (
        pd.DataFrame(grid, index=times, columns=ids)
        .rename_axis(index="time", columns="segment_id")
        .reset_index()
        .melt(id_vars="time", var_name="segment_id", value_name="speed")
    )
    speeds["segment_id"] = speeds["segment_id"].astype("int64")
    return {
        "speeds": speeds,
        "crashes": pd.DataFrame(
            {
                "crash_record_id": ["ONE"],
                "crash_time": [times[crash_bin]],
                "segment_id": [3],
            }
        ),
        "segments": pd.DataFrame({"segment_id": ids, "length_m": np.ones(5, dtype="float32")}),
        "edges": pd.DataFrame({"src": [1, 2, 3, 4], "dst": [2, 3, 4, 5]}),
    }


# --- road and graph identity --------------------------------------------


def test_edge_index_indexes_sorted_segment_ids_and_drops_strangers():
    segment_ids = np.array([10, 20, 30, 40])
    edges = pd.DataFrame({"src": [10, 30, 20, 99, 40], "dst": [20, 40, 20, 10, 25]})
    index = build_edge_index(edges, segment_ids)
    assert index.tolist() == [[0, 2], [1, 3]]  # self loop and unknown ids gone


def test_a_crash_on_an_unknown_segment_is_rejected_not_snapped():
    """`searchsorted` alone would put segment 25 on road 30 and measure the
    effect on a road that never had the crash."""
    times = pd.date_range("2025-01-06", periods=4, freq=FREQ)
    crashes = pd.DataFrame(
        {
            "crash_record_id": ["A", "B", "C"],
            "crash_time": [times[1], times[2], pd.NaT],
            "segment_id": [25, 30, 30],
        }
    )
    _, roads, on_grid = crash_index(crashes, times, np.array([10, 20, 30, 40]))
    assert on_grid.tolist() == [False, True, False]  # unknown segment, then a NaT
    assert roads[1] == 2


def test_hop_rings_nest_so_exclusive_rings_partition_the_neighbourhood():
    edge_index = build_edge_index(
        pd.DataFrame({"src": [1, 2, 3, 4], "dst": [2, 3, 4, 5]}), np.arange(1, 6)
    )
    rings = hop_rings(edge_index, 5, 2)
    assert rings[0][2].tolist() == [2]
    assert set(rings[1][2]) == {1, 2, 3}
    assert set(rings[2][2]) == {0, 1, 2, 3, 4}
    for hop in (1, 2):
        assert set(rings[hop - 1][2]) < set(rings[hop][2])


def test_ablation_changes_only_which_road_is_which(built):
    """A permuted arm has to keep the arc count and degree sequence, or the gap
    against the real arm mixes topology with capacity."""
    _, edge_index = built
    permuted = ablate_edges(edge_index, 16, "permuted", seed=42)
    assert permuted.size() == edge_index.size()
    real = np.bincount(edge_index.flatten().numpy(), minlength=16)
    assert sorted(np.bincount(permuted.flatten().numpy(), minlength=16)) == sorted(real)
    assert not torch.equal(permuted, edge_index)
    assert ablate_edges(edge_index, 16, "none", 42).size(1) == 0


# --- exposure and contamination -----------------------------------------


def test_exposure_spreads_two_hops_and_the_horizon_forward(line_study):
    edge_index = build_edge_index(line_study["edges"], np.arange(1, 6))
    times = pd.date_range("2025-01-06", periods=30 * 144, freq=FREQ)
    dirty = crash_cells(line_study["crashes"], times, np.arange(1, 6), edge_index, 2, 6)
    assert dirty[2000:2007].all()  # the crash bin and six after it
    assert not dirty[1999].any() and not dirty[2007].any()
    # Undirected and two hops: every road of a five-road line is within two of
    # the middle one, and nothing outside the time span is touched.
    assert dirty[2000].all()


def test_exposure_labels_take_the_nearer_of_two_concurrent_crashes(line_study):
    edge_index = build_edge_index(line_study["edges"], np.arange(1, 6))
    times = pd.date_range("2025-01-06", periods=30 * 144, freq=FREQ)
    crashes = pd.DataFrame(
        {
            "crash_record_id": ["A", "B"],
            "crash_time": [times[2000], times[2000]],
            "segment_id": [1, 5],
        }
    )
    labels = exposure_labels(crashes, times, np.arange(1, 6), edge_index, 6)
    assert labels[2000].tolist() == [
        EXPOSURES.index("own"),
        EXPOSURES.index("hop1"),
        EXPOSURES.index("hop2"),
        EXPOSURES.index("hop1"),
        EXPOSURES.index("own"),
    ]


def test_no_training_cell_is_crash_contaminated(built):
    """`usable` has to be false wherever a window's lag or target span touches a
    contaminated cell: a fitted slowdown would sit inside the counterfactual."""
    sets, _ = built
    train = sets["train"]
    clean = train.clean.numpy()
    origins = train.origins.numpy()
    usable = train.usable.numpy()
    for row, origin in enumerate(origins[:40]):
        span = clean[origin - train.history + 1 : origin + train.horizon + 1]
        assert not usable[row][~span.all(axis=0)].any()


def test_a_contaminated_input_is_masked_and_zeroed_like_a_missing_one(built):
    sets, _ = built
    train = sets["train"]
    item = train[0]
    origin = int(train.origins[0])
    lag = slice(origin - train.history + 1, origin + 1)
    expected = torch.isfinite(train.values[lag]) & train.clean[lag]
    assert torch.equal(item["x_mask"], expected)
    assert (item["x"][..., 0][~expected] == 0).all()


# --- splits, embargo and normalisation ----------------------------------


def test_splits_are_chronological_and_embargoed(built):
    """Windows overlap at stride 1, so neighbouring targets would leak across a
    boundary without a gap of history + horizon windows."""
    sets, _ = built
    train, val, test = (sets[name].origins.numpy() for name in ("train", "val", "test"))
    assert train.max() < val.min() and val.max() < test.min()
    gap = WINDOW["history"] + WINDOW["horizon"]
    assert val.min() - train.max() >= gap
    assert test.min() - val.max() >= gap


def test_normalisation_reads_only_crash_free_training_cells(tables, built):
    sets, _ = built
    train = sets["train"]
    cut = int(train.origins.numpy()[-1]) + 1
    values = train.values.numpy()[:cut]
    clean = train.clean.numpy()[:cut]
    seen = values[clean]
    seen = seen[np.isfinite(seen)]
    assert train.mean == pytest.approx(float(seen.mean()))
    assert train.std == pytest.approx(float(seen.std()))
    # Including the crashed cells would pull the mean down measurably.
    everything = values[np.isfinite(values)]
    assert float(everything.mean()) < train.mean


def test_the_historical_mean_table_excludes_crashed_cells(built):
    """Otherwise the no-accident table contains the accident."""
    sets, edge_index = built
    train = sets["train"]
    fitted = HistoricalMean(train).fit(train)
    dirty = train.clean.numpy()[int(train.origins[0]) :].all()
    assert not dirty  # the fixture has contamination to exclude
    table = fitted.table.numpy()
    values = train.values.numpy()
    crash_free = values[train.clean.numpy() & np.isfinite(values)]
    assert table.max() <= float(train.encode(crash_free.max())) + 1e-5


# --- matching and event weighting ---------------------------------------


def test_a_control_is_the_same_road_a_clean_week_away(built, tables):
    sets, edge_index = built
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    events, pairs, _, _ = event_datasets(train, tables["crashes"], segment_ids, controls=5, seed=42)
    slot = train.slot.numpy()
    clean = train.clean.numpy()
    span = train.history + train.horizon
    origin_of = dict(zip(events["crash_record_id"], events["origin"], strict=True))
    for record, road, origin in zip(
        pairs["crash_record_id"], pairs["road"], pairs["origin"], strict=True
    ):
        event_origin = int(origin_of[record])
        assert slot[int(origin)] == slot[event_origin]
        assert abs(int(origin) - event_origin) >= span
        assert clean[int(origin) - train.history + 1 : int(origin) + train.horizon + 1, road].all()


def test_held_out_controls_never_reuse_a_fitted_cell(built, tables):
    """Otherwise the control arm reports in-sample residuals against the event
    arm's out-of-sample ones, and part of the gap is the model fitting itself."""
    sets, _ = built
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    _, pairs, _, _ = event_datasets(train, tables["crashes"], segment_ids, controls=5, seed=42)
    trained = fitted_cells(train)
    for road, origin in zip(pairs["road"], pairs["origin"], strict=True):
        assert not trained[int(origin) + 1 : int(origin) + 1 + train.horizon, road].any()


def test_a_matched_draw_ignores_the_seed_but_a_random_draw_does_not(built, tables):
    sets, _ = built
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())

    def draw(seed, matched):
        _, pairs, _, _ = event_datasets(
            train, tables["crashes"], segment_ids, 5, seed, match_pre_event=matched
        )
        return pairs["origin"].tolist()

    assert draw(42, True) == draw(99, True)
    assert draw(42, False) != draw(99, False)


def test_summarise_clusters_by_event_not_by_cell():
    """Cells inside one event are correlated and numerous, so cell-level
    intervals would shrink by roughly the square root of that count."""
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
    assert row["events"] == 2 and row["n"] == 40
    assert row["effect"] == pytest.approx(-2.0)
    # Two event means of -1 and -3: a cell-clustered interval would be ~8x tighter.
    assert row["high"] - row["low"] == pytest.approx(2 * 1.96 * 1.0, rel=1e-3)


def test_covariate_balance_weights_events_not_control_rows(built, tables):
    """An event with five controls would otherwise count five times, which
    understated the pre-event level imbalance threefold on the frozen data."""
    sets, _ = built
    train = sets["train"]
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    events, pairs, _, _ = event_datasets(train, tables["crashes"], segment_ids, 5, 42)
    frame = causal.covariate_balance(
        train,
        events.rename(columns={"crash_record_id": "event_id"}),
        pairs.rename(columns={"crash_record_id": "event_id"}),
        tables["segments"],
        segment_ids,
        columns=("length_m",),
    )
    control = frame.loc[frame.feature == "pre_level", "n_control"].iloc[0]
    assert control == events["crash_record_id"].nunique()
    assert control < len(pairs)


# --- the estimators ------------------------------------------------------


def test_the_event_study_recovers_a_known_shock_by_hop(line_study):
    sets, edge_index = build_windows(line_study, **WINDOW)
    train = sets["train"]
    segment_ids = np.arange(1, 6)
    events, pairs, _, _ = event_datasets(
        train, line_study["crashes"], segment_ids, controls=5, seed=42, held_out=False
    )
    assert len(events) == 1
    did = causal.event_study(
        train,
        events.rename(columns={"crash_record_id": "event_id"}),
        pairs.rename(columns={"crash_record_id": "event_id"}),
        edge_index,
        hops=2,
    )
    summary = causal.summarise(did).set_index(["hop", "minutes"])
    assert summary.loc[(0, 10), "effect"] == pytest.approx(-8.0, abs=1e-2)
    assert summary.loc[(1, 10), "effect"] == pytest.approx(-3.6, abs=1e-2)
    assert summary.loc[(2, 10), "effect"] == pytest.approx(0.0, abs=1e-2)
    # 0.7 per bin, so the second step is 70% of the first.
    assert summary.loc[(0, 20), "effect"] == pytest.approx(-8.0 * 0.7, abs=1e-2)


def test_the_placebo_runs_before_the_event_and_finds_nothing_there(line_study):
    sets, edge_index = build_windows(line_study, **WINDOW)
    train = sets["train"]
    events, pairs, _, _ = event_datasets(
        train, line_study["crashes"], np.arange(1, 6), controls=5, seed=42, held_out=False
    )
    placebo = causal.pre_trends(
        train,
        events.rename(columns={"crash_record_id": "event_id"}),
        pairs.rename(columns={"crash_record_id": "event_id"}),
        edge_index,
        hops=2,
        leads=3,
    )
    assert placebo["effect"].abs().max() == pytest.approx(0.0, abs=1e-6)


def test_placebo_share_flags_an_effect_it_cannot_separate():
    """A rounded-to-zero effect beside a nonzero placebo is the most
    unidentified row there is, and must not come back blank."""
    effect = pd.DataFrame({"hop": [0, 1], "minutes": [10, 10], "effect": [-0.4, -0.0]})
    placebo = pd.DataFrame({"hop": [0, 1], "minutes": [10, 10], "effect": [-0.02, -0.018]})
    checked = causal.against_placebo(effect, placebo)
    assert checked.loc[0, "placebo_share"] == pytest.approx(0.05)
    assert np.isinf(checked.loc[1, "placebo_share"])


def test_the_corrected_estimate_subtracts_the_control_arm_within_a_crash():
    """Both arms average within a crash first, so a crash that drew more
    controls does not weigh more."""
    event = pd.DataFrame(
        {"crash_record_id": ["A", "B"], "minutes": [10, 10], "effect": [-2.0, -4.0]}
    )
    control = pd.DataFrame(
        {
            "crash_record_id": ["A", "A", "A", "A", "B"],
            "minutes": [10] * 5,
            "effect": [1.0, 1.0, 1.0, 1.0, -1.0],
        }
    )
    row = causal.placebo_corrected(event, control).iloc[0]
    assert row["crash"] == pytest.approx(-3.0)
    assert row["control"] == pytest.approx(0.0)  # mean of 1.0 and -1.0, event-weighted
    assert row["effect"] == pytest.approx(-3.0)
    assert row["events"] == 2


def test_recovery_rows_compose_exactly():
    """`estimated_mph - true_mph` must equal `bias_mph`; cell-weighting one of
    the three made a row disagree with itself by up to 0.5 mph."""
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
    assert row["estimated_mph"] - row["true_mph"] == pytest.approx(row["bias_mph"])
    assert row["events"] == 2 and row["n"] == 11


# --- synthetic benchmark -------------------------------------------------


def test_injection_never_reaches_a_window_input(built):
    """`x` is identical in both arms by construction. That is what makes
    differencing them an algebraic identity rather than a result, and it is also
    why no injected effect can leak into a forecast."""
    sets, edge_index = built
    disruptions = inject(sets["test"], edge_index, events=5, hops=2, seed=42)
    history, horizon = sets["test"].history, sets["test"].horizon
    for origin in disruptions.events["origin"]:
        lag = slice(int(origin) - history + 1, int(origin) + 1)
        before = disruptions.untreated[lag]
        after = disruptions.values[lag]
        assert np.array_equal(before, after, equal_nan=True)
        # And the effect is confined to the horizon that follows.
        tail = slice(int(origin) + 1 + horizon, int(origin) + 1 + 2 * horizon)
        assert np.array_equal(disruptions.untreated[tail], disruptions.values[tail], equal_nan=True)


def test_truth_records_the_effect_realised_after_the_floor(built):
    """A label that disagreed with the array it describes would score every
    estimator wrong."""
    sets, edge_index = built
    disruptions = inject(sets["test"], edge_index, events=5, magnitude=(40.0, 60.0), seed=42)
    truth = disruptions.truth
    realised = (
        disruptions.values[truth["origin"] + truth["minutes"] // 10, truth["road"]]
        - disruptions.untreated[truth["origin"] + truth["minutes"] // 10, truth["road"]]
    )
    assert np.allclose(truth["true_effect"], realised, atol=1e-5)
    # A magnitude far past the floor has to clip, so realised beats requested.
    assert (truth["true_effect"] > truth["requested_effect"]).any()
    assert np.nanmin(disruptions.values) >= 0.0


def test_injected_events_cannot_enter_each_other_spans(built):
    sets, edge_index = built
    disruptions = inject(sets["test"], edge_index, events=20, seed=42)
    history, horizon = sets["test"].history, sets["test"].horizon
    origins = sorted(int(o) for o in disruptions.events["origin"])
    assert all(b - a >= history + horizon for a, b in zip(origins, origins[1:], strict=False))


def test_the_synthetic_null_labels_outer_rings_as_exactly_zero(built):
    """Benchmark 1: a real crash-road effect and a true zero one and two hops
    out, so any neighbour effect recovered there is spurious by construction."""
    sets, edge_index = built
    disruptions = inject(sets["test"], edge_index, events=5, hop_decay=0.0, hops=2, seed=42)
    truth = disruptions.truth
    assert set(truth["hop"]) == {0, 1, 2}  # labelled, not skipped
    assert (truth.loc[truth.hop > 0, "true_effect"] == 0.0).all()
    assert (truth.loc[truth.hop == 0, "true_effect"] < 0).any()


def test_a_synthetic_control_is_untreated_and_never_fitted(built):
    sets, edge_index = built
    train, test = sets["train"], sets["test"]
    disruptions = inject(test, edge_index, events=5, seed=42)
    trained = fitted_cells(train)
    pairs, windows = matched_controls(test, disruptions, trained, controls=5, seed=42)
    assert len(pairs)
    for road, origin in zip(pairs["road"], pairs["origin"], strict=True):
        assert not trained[int(origin) + 1 : int(origin) + 1 + test.horizon, road].any()
    assert np.array_equal(windows.values.numpy(), disruptions.untreated, equal_nan=True)


# --- treatment-aware heads -----------------------------------------------


def test_the_treatment_model_reads_the_head_its_exposure_names(tables):
    """Training supervises the factual state only, so the forward pass has to
    select exactly that head."""
    sets, edge_index = build_windows(tables, **WINDOW, label_exposure=True)
    train = sets["train"].factual()
    model = build_model("treatment_gcn", train, hidden=8, layers=1).eval()
    batch = {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in train[0].items()}
    batch["origin"] = train[0]["origin"].unsqueeze(0)
    with torch.no_grad():
        outcomes = model.outcomes(batch["x"], batch["x_mask"], edge_index)
        chosen = predict(model, batch, edge_index)
    assert outcomes.shape[1] == len(EXPOSURES)
    expected = outcomes.gather(1, batch["exposure"].unsqueeze(1)).squeeze(1)
    assert torch.allclose(chosen, expected)


# --- frozen settings and the matrix --------------------------------------


def test_the_frozen_settings_are_the_paper_settings():
    """A silent change here breaks every comparison across runs."""
    assert run.FROZEN["history"] == 12
    assert run.FROZEN["horizon"] == 6
    assert run.FROZEN["stride"] == 1
    assert run.FROZEN["exposure_hops"] == 2
    assert run.FROZEN["static_features"] == ("length_m", "degree", "betweenness")
    assert (run.FROZEN["epochs"], run.FROZEN["patience"]) == (20, 4)
    assert (run.FROZEN["hidden"], run.FROZEN["layers"], run.FROZEN["batch_size"]) == (64, 2, 64)
    assert (run.FROZEN["controls"], run.FROZEN["seed"]) == (5, 42)
    assert (run.FROZEN["hops"], run.FROZEN["leads"]) == (2, 3)
    assert run.FROZEN["events"] == 200
    assert tuple(run.FROZEN["magnitude"]) == (4.0, 12.0)
    assert run.FROZEN["hop_decay"] == 0.45
    assert (run.FROZEN["shape"], run.FROZEN["duration"]) == ("decay", 2.0)
    assert run.FROZEN["placement"] == "uniform"
    assert run.FROZEN["drop_zero_speed"] is False
    assert run.FROZEN["effect_model"] == "gcn"
    assert run.FROZEN["hops"] <= run.FROZEN["exposure_hops"]


def test_every_arm_resolves_and_writes_somewhere_of_its_own():
    seen = set()
    for stage, (_, shape, arms) in run.STAGES.items():
        assert shape in {"cpu", "gpu", "small"}
        for task in range(len(arms)):
            config = run.settings(stage, task)
            assert config["name"] not in seen, config["name"]
            seen.add(config["name"])
            assert set(config) - {"stage", "action", "name"} <= set(run.FROZEN)
    assert len(run.STAGES["graph-ablation"][2]) == 12
    assert len(run.STAGES["synthetic-scenarios"][2]) == 9
    assert len(run.STAGES["forecast-seeds"][2]) == 8
    assert len(run.STAGES["matching"][2]) == 6
    assert len(run.STAGES["treatment"][2]) == 3


def test_an_ablation_arm_drops_the_graph_derived_features():
    """`degree` and `betweenness` are not permuted, so an arm that kept them
    would hand the model features describing a graph it no longer has."""
    for task in range(len(run.STAGES["graph-ablation"][2])):
        config = run.settings("graph-ablation", task)
        assert config["static_features"] == ("length_m",)
        assert config["neighbour_hops"] == 0
        assert config["graph_seed"] == 42  # one topology draw across the arms


def test_the_submitter_reads_the_matrix_instead_of_restating_it():
    """Bash schedules experiments; it must not define their methodology."""
    submit = (ROOT / "hpc" / "submit.sh").read_text()
    job = (ROOT / "hpc" / "job.sh").read_text()
    assert "run.py stages" in submit
    assert "--dependency=" in submit and "afterok" in submit
    assert "--array=" in submit and "GPU_CONCURRENCY" in submit
    for setting in ("--history", "--epochs", "--hop-decay", "--static-features", "--controls"):
        assert setting not in submit and setting not in job
    # Resume, provenance and an exit status for every job.
    assert ".done" in submit and ".done" in job
    assert "commit.txt" in job and "exit-code.txt" in job and "packages.txt" in job


def test_the_stage_listing_matches_what_the_submitter_queues():
    listed = subprocess.run(
        [sys.executable, str(ROOT / "run.py"), "stages"],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    ).stdout.splitlines()
    assert len(listed) == len(run.STAGES)
    submit = (ROOT / "hpc" / "submit.sh").read_text()
    for line in listed:
        stage, shape, arms = line.split("\t")
        assert run.STAGES[stage][1] == shape
        assert int(arms) == len(run.STAGES[stage][2])
    for stage in run.STAGES:
        if stage not in {"smoke", "prepare", "report", "stages"}:
            assert stage in submit, stage


# --- end to end ----------------------------------------------------------


def test_the_matrix_runs_end_to_end_and_indexes_what_is_ready(tmp_path):
    """One pass of each action on mock tables, then the result index. A stage
    that did not run has to be reported missing, never substituted."""
    data = write_tables(mock_tables(rows=3, cols=3, days=90, crashes=60, seed=42), tmp_path / "d")
    quick = {
        **run.FROZEN,
        "static_features": ("length_m", "degree"),
        "models": ("persistence", "gcn"),
        "epochs": 1,
        "patience": 1,
        "hidden": 8,
        "events": 6,
        "name": "x",
    }
    out = tmp_path / "run"
    for action, stage in (("forecast", "main"), ("event", "event"), ("benchmark", "benchmark")):
        where = out / stage
        where.mkdir(parents=True)
        if action == "forecast":
            run.forecast(quick, data, where, "cpu")
        elif action == "event":
            run.event(quick, data, where)
        else:
            run.benchmark(quick, data, where, "cpu")
        assert (where / "summary.json").is_file()

    index = results.collect(out, out / "paper")
    ready = index.loc[index.status == "ready", "source"]
    assert any("main/results.csv" in s for s in ready)
    assert any("event/effect_by_hop.csv" in s for s in ready)
    assert any("benchmark/effect_recovery.csv" in s for s in ready)
    # event-nozero never ran, so it must still be identifiable as incomplete.
    missing = index.loc[index.status == "missing", "source"]
    assert any("event-nozero" in s for s in missing)
    assert (out / "paper" / "result_index.csv").is_file()


def test_a_forecast_arm_scores_the_cohort_it_trained_on(tmp_path):
    """The exposure-conditioned models relax `usable`, so their forecast MAE is
    not comparable with the others' and belongs in its own table."""
    tables = mock_tables(rows=3, cols=3, days=40, crashes=20, seed=1)
    sets, _ = build_windows(tables, **WINDOW, label_exposure=True)
    relaxed = sets["train"].factual()
    assert relaxed.usable.all()
    assert not sets["train"].usable.all()
    assert relaxed.num_roads == sets["train"].num_roads
    assert torch.equal(relaxed.origins, sets["train"].origins)
