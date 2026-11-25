"""Checks for the guarantees the study rests on: leakage, exposure, identity,
weighting, estimator arithmetic, synthetic truth, frozen settings, and that the
matrix still runs, schedules and resumes. Coverage is not a goal."""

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
from traffic_spillovers.data import FREQ, mock_tables
from traffic_spillovers.events import (
    EXPOSURES,
    build_windows,
    crash_cells,
    crash_index,
    event_datasets,
    exposure_labels,
    fitted_cells,
)
from traffic_spillovers.graph import ablate_edges, build_edge_index, build_road_graph, hop_rings
from traffic_spillovers.models import HistoricalMean, build_model, predict
from traffic_spillovers.synthetic import inject, matched_controls

ROOT = Path(__file__).resolve().parent
WINDOW = dict(history=12, horizon=6, exposure_hops=2, stride=1)


@pytest.fixture(scope="module")
def tables():
    return mock_tables(rows=4, cols=4, days=40, crashes=40, seed=7)


@pytest.fixture(scope="module")
def built(tables):
    return build_windows(tables, **WINDOW, static_features=("length_m", "degree"))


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
    gap = WINDOW["history"] + WINDOW["horizon"]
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
    events, pairs, _, _ = event_datasets(train, tables["crashes"], segment_ids, 5, 42)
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


def test_a_matched_draw_ignores_the_seed_but_a_random_draw_does_not(built, tables):
    sets, _ = built
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())

    def draw(seed, matched):
        return event_datasets(
            sets["train"], tables["crashes"], segment_ids, 5, seed, match_pre_event=matched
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
    segment_ids = np.sort(tables["segments"]["segment_id"].unique())
    events, pairs, _, _ = event_datasets(sets["train"], tables["crashes"], segment_ids, 5, 42)
    balance = causal.covariate_balance(
        sets["train"],
        events.rename(columns={"crash_record_id": "event_id"}),
        pairs.rename(columns={"crash_record_id": "event_id"}),
        tables["segments"],
        segment_ids,
    )
    assert (
        balance.loc[balance.feature == "pre_level", "n_control"].iloc[0] == len(events) < len(pairs)
    )


# --- estimators ------------------------------------------------------------


def test_the_event_study_recovers_a_known_shock_and_its_placebo_is_flat(line):
    sets, edge_index = build_windows(line, **WINDOW, static_features=())
    train = sets["train"]
    events, pairs, _, _ = event_datasets(
        train, line["crashes"], np.arange(1, 6), 5, 42, held_out=False
    )
    events = events.rename(columns={"crash_record_id": "event_id"})
    pairs = pairs.rename(columns={"crash_record_id": "event_id"})
    did, _, _ = causal.event_study(train, events, pairs, edge_index, 2)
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


def test_corrected_estimates_average_within_a_crash_and_compose_exactly():
    event = pd.DataFrame({"crash_record_id": ["A", "B"], "minutes": 10, "effect": [-2.0, -4.0]})
    control = pd.DataFrame(
        {"crash_record_id": ["A"] * 4 + ["B"], "minutes": 10, "effect": [1.0] * 4 + [-1.0]}
    )
    row = causal.placebo_corrected(event, control).iloc[0]
    assert (row["crash"], row["control"], row["effect"], row["events"]) == (-3.0, 0.0, -3.0, 2)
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
    values, events, truth, _ = inject(
        test, edge_index, 20, (40.0, 60.0), 2, 0.45, "decay", 2.0, "uniform", 42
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
    values, events, truth, _ = inject(
        test, edge_index, 5, (4.0, 12.0), 2, 0.0, "decay", 2.0, "uniform", 42
    )
    assert set(truth["hop"]) == {0, 1, 2} and (truth.loc[truth.hop > 0, "true_effect"] == 0.0).all()
    trained = fitted_cells(train)
    pairs, windows = matched_controls(test, events, truth, trained, 5, 42)
    for road, t in zip(pairs["road"], pairs["origin"], strict=True):
        assert not trained[int(t) + 1 : int(t) + 1 + test.horizon, road].any()
    assert np.array_equal(windows.values.numpy(), test.values.numpy(), equal_nan=True)


def test_the_treatment_model_reads_the_head_its_exposure_names(tables):
    sets, edge_index = build_windows(tables, **WINDOW, static_features=(), label_exposure=True)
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


def test_the_frozen_settings_are_the_paper_settings():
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
    assert f["hops"] <= f["exposure_hops"]
    names = [arm["name"] for _, _, arms in experiments.STAGES.values() for arm in arms]
    assert len(names) == len(set(names)) == 37
    for task in range(len(experiments.STAGES["graph-ablation"][2])):
        arm = experiments.settings("graph-ablation", task)
        assert (
            arm["static_features"] == ("length_m",)
            and arm["neighbour_hops"] == 0
            and arm["graph_seed"] == 42
        )


# --- operations ------------------------------------------------------------


def test_a_nested_arm_finds_the_run_provenance(tmp_path):
    (tmp_path / "provenance.json").write_text('{"tables": {"speeds": "abc"}}')
    out = tmp_path / "run" / "graph-ablation" / "gcn-real-seed42"
    out.mkdir(parents=True)
    experiments.write_summary(tmp_path, out, {"seed": 42}, {})
    assert json.loads((out / "summary.json").read_text())["data"] == {"tables": {"speeds": "abc"}}


def test_preparation_is_complete_only_with_provenance_and_every_table(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "speeds.parquet").touch()
    assert not experiments.prepared(tmp_path)  # a lone speeds.parquet proves nothing
    names = ["speeds", "crashes", "segments", "edges", "crash_audit"]
    (tmp_path / "provenance.json").write_text(json.dumps({"tables": dict.fromkeys(names, "x")}))
    assert not experiments.prepared(tmp_path)
    for name in names:
        (processed / f"{name}.parquet").touch()
    assert experiments.prepared(tmp_path)


def test_a_missing_frozen_graph_fails_instead_of_rebuilding(tmp_path):
    with pytest.raises(FileNotFoundError, match="frozen street network"):
        build_road_graph(tmp_path, tmp_path, pd.DataFrame())


def test_the_report_clears_stale_output_and_distinguishes_failed_from_missing(tmp_path):
    run = tmp_path / "run"
    (run / ".failed").mkdir(parents=True)
    (run / ".failed" / "event-0").touch()
    out = run / "paper"
    out.mkdir()
    (out / "stale.csv").write_text("old")
    index = results.collect(run, out).set_index("source")
    assert not (out / "stale.csv").exists()
    assert index.loc[str(run / "event/effect_by_hop.csv"), "status"] == "failed"
    assert index.loc[str(run / "main/results.csv"), "status"] == "missing"


def test_the_matrix_runs_end_to_end_and_indexes_what_is_ready(tmp_path):
    experiments.smoke(tmp_path, "cpu")
    index = pd.read_csv(tmp_path / "run" / "paper" / "result_index.csv")
    ready = set(index.loc[index.status == "ready", "description"])
    assert {
        "seven-model held-out forecast error",
        "0/1/2-hop effects, available case",
        "known-effect recovery, Benchmark 0",
        "real/self-only/rewired arms",
        "exposure-conditioned arms",
        "matching-rule sensitivity",
    } <= ready
    assert "zero-speed sensitivity, event study" in set(
        index.loc[index.status == "missing", "description"]
    )
    assert (tmp_path / "run" / "paper" / "fig_ablation.png").is_file()
    summary = json.loads((tmp_path / "run" / "treatment" / "seed42" / "summary.json").read_text())
    assert summary["settings"]["neighbour_hops"] == 1 and summary["capacity"]["hidden"] == 64


def test_submission_queues_the_dependency_graph_and_resume_is_selective(tmp_path):
    """submit.sh against stub Slurm binaries: prepare first, every experiment
    stage afterok prepare, one report afterany everything; then with .done
    markers only the unfinished array indices are queued and prepare is skipped."""
    project = tmp_path / "project"
    shutil.copytree(
        ROOT,
        project,
        ignore=shutil.ignore_patterns("outputs", ".venv", "__pycache__", ".git*", "paper"),
    )
    (project / "data" / "chicago_road_network.graphml").touch()
    stubs = tmp_path / "bin"
    stubs.mkdir()
    calls = tmp_path / "sbatch.tsv"
    (stubs / "sbatch").write_text(
        '#!/bin/bash\nfor a in "$@"; do [[ $a == --test-only ]] && exit 0; done\n'
        f"n=$(( $(cat {tmp_path}/n 2>/dev/null || echo 1000) + 1 )); echo $n > {tmp_path}/n\n"
        f"printf '%s\\t%s\\n' $n \"$*\" >> {calls}\necho $n\n"
    )
    for tool in ("squeue", "sacct"):
        (stubs / tool).write_text("#!/bin/bash\nexit 0\n")
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "MIN_FREE_GB": "0",
        "PYTHON": sys.executable,
    }

    def submit(*flags):
        calls.write_text("")
        subprocess.run(
            ["bash", "hpc/submit.sh", "--name", "runA", *flags],
            cwd=project,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        rows = [line.split("\t", 1) for line in calls.read_text().splitlines()]
        return {
            next(a[17:] for a in call.split() if a.startswith("--job-name=")): (job, call)
            for job, call in rows
        }

    queued = submit()
    assert "--dependency=" not in queued["prepare"][1]
    prepare = queued["prepare"][0]
    for stage in (
        "main",
        "event",
        "event-nozero",
        "benchmark",
        "graph-ablation",
        "treatment",
        "matching",
        "synthetic-scenarios",
    ):
        assert f"--dependency=afterok:{prepare}" in queued[stage][1], stage
    assert "--array=0,1,2,3,4,5,6,7,8,9,10,11%2" in queued["graph-ablation"][1]
    assert (
        "--array=0,1,2,3,4,5 " in queued["matching"][1]
        and "%" not in queued["matching"][1].split("--array=")[1].split()[0]
    )
    every = ":".join(
        job for stage, (job, _) in queued.items() if stage not in ("prepare", "report")
    )
    assert f"--dependency=afterany:{every}" in queued["report"][1]
    assert (project / "outputs" / "hpc" / "runA" / "src" / "REVISION").is_file()
    assert (
        project / "outputs" / "hpc" / "runA" / "src" / "traffic_spillovers" / "experiments.py"
    ).is_file()

    done = project / "outputs" / "hpc" / "runA" / "run" / ".done"
    for marker in ("prepare-0", "main-0", "event-0", *(f"graph-ablation-{t}" for t in range(11))):
        (done / marker).touch()
    resumed = submit("--resume")
    assert set(resumed) == {
        "event-nozero",
        "benchmark",
        "graph-ablation",
        "treatment",
        "matching",
        "synthetic-scenarios",
        "report",
    }
    assert "--array=11%2" in resumed["graph-ablation"][1]
    assert "--dependency=" not in resumed["benchmark"][1]  # prepare is done, so nothing to wait for
