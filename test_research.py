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
from traffic_spillovers.graph import (
    build_edge_index,
    directed_transitions,
    hop_rings,
    message_edges,
    proximity_edges,
)
from traffic_spillovers.models import HistoricalMean, balanced_loss, build_model, predict
from traffic_spillovers.synthetic import control_windows, inject, matched_controls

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


def test_hop_rings_nest_and_every_relabelling_is_a_distinct_reproducible_wrong_graph(line, built):
    rings = hop_rings(build_edge_index(line["edges"], np.arange(1, 6)), 5, 2)
    assert rings[0][2].tolist() == [2]
    assert set(rings[1][2]) == {1, 2, 3} and set(rings[2][2]) == {0, 1, 2, 3, 4}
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
    from the north): only the through movement and the turn are transitions."""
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
    found = set(map(tuple, directed_transitions(roads).to_numpy().tolist()))
    assert found == {(10, 20), (10, 30), (40, 20), (40, 11)}
    assert (20, 10) not in found and (10, 11) not in found and (40, 30) not in found


def test_the_proximity_graph_is_symmetric_and_ignores_road_connectivity(line):
    points = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [6.0, 0.0]])
    arcs = set(map(tuple, proximity_edges(points, 1).t().tolist()))
    assert arcs == {(0, 1), (1, 0), (1, 2), (2, 1), (3, 4), (4, 3)} or arcs == {
        (0, 1),
        (1, 0),
        (0, 2),
        (2, 0),
        (3, 4),
        (4, 3),
    }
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
        {"event_id": np.arange(40), "road": np.arange(40) // 20, "origin": 100 + np.arange(40)}
    )
    table = causal.interval_sensitivity(did, events, 500, 42)
    assert table.equals(causal.interval_sensitivity(did, events, 500, 42))
    hour = table[table["minutes"].isna()].set_index("block")
    width = hour["high"] - hour["low"]
    assert hour["blocks"].tolist() == [40, 2, 1] and hour["effect"].nunique() == 1
    assert width["week"] == 0 and width["road"] > 2 * width["event"] > 0
    assert len(table) == 3 * (1 + 3)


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


def synthetic_cells(roads_in_first_event):
    rng = np.random.default_rng(3)
    size = roads_in_first_event + 4
    return pd.DataFrame(
        {
            "scenario": "B0",
            "seed": 42,
            "model": "gcn",
            "estimator": "corrected",
            "event_id": ["A"] * roads_in_first_event + ["B"] * 4,
            "road": np.arange(size),
            "minutes": 10,
            "true_effect": np.r_[np.full(roads_in_first_event, -2.0), np.full(4, -6.0)],
            "estimated_effect": np.r_[np.full(roads_in_first_event, -1.0), np.full(4, -7.0)]
            + rng.normal(0, 1e-9, size),
        }
    )


def test_recovery_names_its_weighting_and_bias_never_exceeds_mae():
    keys = ["scenario", "seed", "model", "estimator"]
    few, many = (causal.recovery(synthetic_cells(n), keys).iloc[0] for n in (4, 40))
    for row in (few, many):
        assert abs(row["bias_cell"]) <= row["mae_cell"] <= row["rmse_cell"]
        assert abs(row["bias_event"]) <= row["mae_event"]
        assert row["estimated_event"] - row["true_event"] == pytest.approx(row["bias_event"])
    # ten times the roads in one event moves the cell-weighted bias, not the event-weighted
    assert few["bias_event"] == many["bias_event"] == 0.0 and few["mae_event"] == 1.0
    assert few["bias_cell"] == 0.0 and many["bias_cell"] == pytest.approx(0.818, abs=1e-3)
    noise = np.random.default_rng(4).normal(0, 3, (200, 2))
    cells = synthetic_cells(196).assign(true_effect=noise[:, 0], estimated_effect=noise[:, 1])
    row = causal.recovery(cells, keys).iloc[0]
    assert abs(row["bias_cell"]) <= row["mae_cell"] and abs(row["bias_event"]) <= row["mae_event"]


def test_common_cells_are_the_exact_intersection_and_carry_a_zero_predictor():
    full = synthetic_cells(4)
    partial = full.iloc[[0, 1, 4, 5]].assign(estimator="exposure-head")
    cells = pd.concat([full, partial], ignore_index=True)
    shared = causal.common_cells(cells, ["model", "estimator"])
    assert shared.groupby("estimator")["road"].apply(sorted).tolist() == [[0, 1, 4, 5]] * 2
    truth = full.drop(columns=["model", "estimator", "estimated_effect"]).assign(hop=0, origin=0)
    table = causal.recovery_table(cells.assign(hop=0, origin=0), truth)
    pooled = table[table["group"] == "pooled"].set_index(["support", "estimator"])
    assert pooled["cells"].to_dict() == {
        ("native", "corrected"): 8,
        ("native", "exposure-head"): 4,
        ("native", "zero"): 8,
        ("common", "corrected"): 4,
        ("common", "exposure-head"): 4,
        ("common", "zero"): 4,
    }
    assert pooled.loc[("common", "zero"), "mae_cell"] == 4.0  # the mean realised slowdown
    assert set(table["group"]) == {"pooled", "hop", "minutes", "magnitude"}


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
    stats = pre_event_stats(test.values.numpy(), test.history)
    both = pd.concat(
        matched_controls(test, events, truth, trained, 5, 42, stats, rule) for rule in (False, True)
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
        matched_controls(data, events, truth, nothing, 1, 42, stats, rule) for rule in (False, True)
    )
    keys = ["event_id", "road"]
    assert random[keys].equals(nearest[keys]) and not random["origin"].equals(nearest["origin"])
    assert nearest["level_gap"].abs().mean() < random["level_gap"].abs().mean()


def test_balanced_loss_weighs_exposure_states_not_cells():
    y, mask = torch.zeros(1, 1, 10), torch.ones(1, 1, 10, dtype=torch.bool)
    exposure = torch.tensor([0] * 9 + [1]).reshape(1, 1, 10)
    pred = torch.tensor([0.0] * 9 + [10.0]).reshape(1, 1, 10)
    assert float(balanced_loss(pred, y, mask, exposure)) == 5.0  # the plain mean is 1.0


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
    assert f["effect_model"] == "gcn" and tuple(experiments.SCENARIOS)[0] == "B0"
    assert (f["graph_ablation"], f["balance_exposure"], f["holdout_pretrend"]) == ("real", 0, 0)
    assert f["crash_distance_m"] == 50 and f["random_controls"] is False
    stages = experiments.STAGES
    names = [arm["name"] for _, _, arms in stages.values() for arm in arms]
    assert len(names) == len(set(names)) == 73
    _, second = experiments.settings("forecast", 1)
    assert second["effect_model"] is None and second["models"] == f["models"]
    # the original twelve ablation arms are untouched; every graph arm drops graph features
    original = [arm["name"] for arm in stages["graph-ablation"][2]]
    assert original[:3] == [f"graph-ablation/gcn-{t}-seed42" for t in ("real", "none", "permuted")]
    graph_arms = [
        experiments.settings(stage, task)[1]
        for stage in ("graph-ablation", "relabelling", "topology")
        for task in range(len(stages[stage][2]))
    ]
    assert all(arm["static_features"] == ("length_m",) for arm in graph_arms)
    assert all(arm["neighbour_hops"] == 0 for arm in graph_arms) and len(graph_arms) == 52
    # the crossed design: ten relabellings by three seeds, real and self-only at five seeds
    gcn = pd.DataFrame([arm for arm in graph_arms if arm["models"] == ("gcn",)])
    permuted = gcn[gcn["graph_ablation"] == "permuted"]
    assert len(permuted) == 30 and len(permuted.drop_duplicates(["graph_seed", "seed"])) == 30
    assert sorted(permuted["graph_seed"].unique()) == list(experiments.GRAPH_SEEDS)
    for topology in ("real", "none"):
        assert sorted(gcn.loc[gcn["graph_ablation"] == topology, "seed"]) == [42, 43, 44, 45, 46]
    # unique neural fits: what Rivanna trains
    neural = [
        (model, experiments.settings(stage, task)[1])
        for stage, (action, _, arms) in stages.items()
        if action == "forecast"
        for task in range(len(arms))
        for model in experiments.settings(stage, task)[1]["models"]
        if model not in ("persistence", "historical_mean")
    ]
    assert len(neural) == 82
    monkeypatch.setitem(experiments.STAGES["graph-ablation"][2][1], "neighbour_hops", 1)
    with pytest.raises(ValueError, match="graph-derived"):
        experiments.settings("graph-ablation", 1)


def test_an_earlier_preparation_is_reused_only_when_whole_and_for_the_same_window(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    frame = pd.DataFrame({"segment_id": [1, 2, 3]})
    names = ["speeds", "crashes", "segments", "edges", "directed_edges", "crash_audit"]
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
    record.write_text(json.dumps({"window": window, "rows": {n: 3 for n in names[:5]}}))
    with pytest.raises(ValueError, match="six tables"):  # the audit table is not listed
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


def test_the_matrix_runs_end_to_end_and_the_report_tells_the_truth(tmp_path, monkeypatch):
    experiments.smoke(tmp_path, "cpu")
    paper = tmp_path / "paper"
    index = pd.read_csv(paper / "result_index.csv").set_index("artifact")["status"]
    assert index["forecast/seed42/results.csv"] == index["forecast/seed42/effect_estimate.csv"]
    assert index["event/effect_by_hop.csv"] == index["event/hop_effects.png"] == "ready"
    assert index["event-nozero/effect_by_hop.csv"] == "ready"
    assert index["audit/coverage_funnel.csv"] == "missing"  # no prepare on mock tables
    for name in ("forecast", "recovery", "synthetic_controls", "topology", "robustness"):
        assert index[f"paper/{name}.csv"] == "partial" and (paper / f"{name}.csv").is_file()
    assert index["relabelling arms"] == "partial" and index["event arms"] == "ready"
    # one arm of a stage is not a figure; the event study has both of its arms
    assert index["paper/fig_topology.png"] == index["paper/fig_calibration.png"] == "missing"
    assert not (paper / "fig_topology.png").exists() and (paper / "fig_event_study.png").is_file()
    recovery = pd.read_csv(tmp_path / "forecast/seed42/effect_recovery.csv")
    assert set(recovery["scenario"]) == set(experiments.SCENARIOS)
    assert set(recovery["estimator"]) == {"corrected", "corrected-matched", "raw", "zero"}
    summary = json.loads((tmp_path / "treatment/seed42/summary.json").read_text())
    assert summary["settings"]["neighbour_hops"] == 1 and summary["data"]["window"] == "mock"

    # The message-passing graph changes the model and nothing else: a relabelled arm has
    # the road-graph arm's events, truth and scored cells, and different estimates.
    cell = ["scenario", "event_id", "road", "minutes"]
    road, wrong = (
        pd.read_parquet(tmp_path / arm / "cells.parquet").sort_values(["estimator", *cell])
        for arm in ("graph-ablation/gcn-real-seed42", "relabelling/gcn-permuted43-seed42")
    )
    fixed = ["estimator", *cell, "origin", "hop", "true_effect"]
    assert road[fixed].reset_index(drop=True).equals(wrong[fixed].reset_index(drop=True))
    assert not np.allclose(road["estimated_effect"], wrong["estimated_effect"])
    assert set(wrong["graph_seed"]) == {43} and set(wrong["graph"]) == {"permuted"}
    null = road[(road["scenario"] == "B1-null") & (road["hop"] > 0)]
    assert len(null) and (null["true_effect"] == 0).all()
    # A residual's error is the untreated forecast error whatever was injected, so the
    # same events under B0 and B1 score identically; only its matched control differs.
    shared = recovery[(recovery["support"] == "common") & (recovery["group"] == "pooled")]
    mae = shared.set_index(["scenario", "model", "estimator"])["mae_cell"]
    assert mae[("B0", "gcn", "raw")] == mae[("B1-null", "gcn", "raw")]
    assert shared.groupby("scenario")["cells"].nunique().eq(1).all()

    # A rerun reuses the arm's checkpoint instead of training, and scores the same.
    before = pd.read_parquet(tmp_path / "topology/gcn-downstream-seed42/cells.parquet")
    monkeypatch.setattr(experiments, "fit", None)
    experiments.run("topology", 0, tmp_path, None, "cpu", epochs=1, patience=1, events=8)
    after = pd.read_parquet(tmp_path / "topology/gcn-downstream-seed42/cells.parquet")
    assert after.equals(before)
    monkeypatch.undo()

    # The stricter location match keeps a subset of the same events.
    experiments.run("sensitivity", 1, tmp_path, None, "cpu")
    events = [
        pd.read_csv(tmp_path / arm / "effect_uncertainty.csv").query("block == 'event'")["blocks"]
        for arm in ("event", "sensitivity/within-25m")
    ]
    assert 0 < events[1].max() < events[0].max()

    # A marker whose output is gone is missing, not ready; an output without its marker
    # does not count; another revision's arm makes everything incompatible; a broken
    # rebuild leaves the last report in place.
    (tmp_path / "event/effect_by_hop.csv").unlink()
    (tmp_path / ".done/event-nozero-0").unlink()
    index = results.collect(tmp_path, paper, experiments.STAGES).set_index("artifact")["status"]
    assert index["event/effect_by_hop.csv"] == index["event-nozero/effect_by_hop.csv"] == "missing"
    assert index["event/effect_duration.csv"] == "ready" and index["event-nozero arms"] == "missing"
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
    assert (
        "--array=0,1,2,3,4,5 " in queued["matching"][1]
        and "--array=0,1 " in queued["sensitivity"][1]
    )
    assert f"--array={','.join(map(str, range(31)))}%2" in queued["relabelling"][1]
    assert f" {out}/src/hpc/job.sh topology {out} {data} cuda" in queued["topology"][1]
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
