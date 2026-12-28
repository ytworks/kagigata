"""観測・点・フレームの対応を保ち、欠測を除いて run ごとの寄与を揃える。"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kagigata.analysis.annotate import summarise_directions
from kagigata.analysis.candidates import candidate_groups
from kagigata.analysis.groups import FrameRecord, GroupedObservations
from kagigata.analysis.merge import merge_into
from kagigata.analysis.rank import rank_groups
from kagigata.analysis.snapshot import finalise
from kagigata.analysis.snapshot_score import group_metrics
from kagigata.config import Config
from kagigata.exports.csv_out import rows_for, write_csv
from kagigata.pharm.mapping import DirectionKind
from kagigata.runner.rows import read_rows


@pytest.mark.parametrize("observed", [False, True])
def test_bidentate_candidates_have_one_point_per_run_and_frame(observed: bool) -> None:
    merged: dict[tuple[Any, ...], GroupedObservations] = {}
    for run in ("r1", "r2"):
        source = GroupedObservations("A", 10, "ARG", "HBAcceptor", "two")
        source.series_by_run[run] = np.ones(1, dtype=bool)
        source.frames_by_run[run] = [0, 0]
        source.point_feature_atoms = {("Acceptor", (0,)), ("Acceptor", (1,))}
        source.points = [np.array([x, 0.0, 0.0]) for x in (-1.0, 1.0)]
        source.records = [
            FrameRecord(run, 0, 2.8, 165.0, True, tuple(point), observation_id=0, point_index=i)
            for i, point in enumerate(source.points)
        ]
        family = "Acceptor" if observed else "NegIonizable"
        [candidate] = candidate_groups(
            [source],
            features_by_atom={0: {family: (((0, 1), (0.5, 0.5)),)}},
            definitions={(family, (0, 1)): "centre"},
            restored={0: np.array(source.points)},
            run_id=run,
            n_frames=1,
        )
        assert source.frames_by_run[run] == [0, 0]
        assert [r.point_index for r in source.records] == [0, 1]
        assert candidate.frames_by_run[run] == [0]
        assert len(candidate.points_by_run[run]) == 1
        assert group_metrics(candidate)["n_pair_observations"] == int(observed)
        merge_into(merged, [candidate])
    [group] = merged.values()
    np.testing.assert_array_equal(group.points, np.zeros((2, 3)))
    assert group.point_runs == ["r1", "r2"]
    assert group.point_definitions == ["centre", "centre"]
    if observed:
        assert [r.point_index for r in group.records] == [0, 0, 1, 1]
        assert [r.observation_id for r in group.records] == [0] * 4
    else:
        assert not group.records
        assert all(not series.any() for series in group.series_by_run.values())


@pytest.mark.parametrize("explicit_runs", [False, True])
def test_group_and_site_directions_use_only_runs_with_usable_vectors(explicit_runs: bool) -> None:
    group = GroupedObservations("A", 10, "ARG", "HBAcceptor", "two")
    x, y, _ = np.eye(3)
    for run, directions in (("r1", [x, None, x, x, np.zeros(3)]), ("r2", [y]), ("r3", [None])):
        group.series_by_run[run] = np.ones(len(directions), dtype=bool)
        for direction in directions:
            point = np.zeros(3)
            group.points.append(point)
            group.points_by_run.setdefault(run, []).append(point)
            if explicit_runs:
                group.point_runs.append(run)
            group.point_directions.append(direction)
            if direction is not None:
                group.directions.append(direction)

    expected = {
        "direction_x": 0.7071,
        "direction_y": 0.7071,
        "direction_z": 0.0,
        "dir_cone_halfangle_deg": 45.0,
    }
    assert summarise_directions(group, DirectionKind.POLAR) == expected
    [ranked] = rank_groups([group], Config(), frame_interval_ns=0.01, md_ns_per_run=0.05)
    [site] = ranked.cluster.subsites
    assert {key: site.metrics[key] for key in expected} == expected
    # 直交する二軸が同じ重みなので、軸は一意に決まらない。
    assert summarise_directions(group, DirectionKind.AXIAL) == {"dir_cone_halfangle_deg": None}


def test_legacy_direction_vectors_without_corresponding_points_still_work() -> None:
    group = GroupedObservations("A", 10, "ARG", "HBAcceptor", "two")
    group.directions = [np.array([0.0, 1.0, 0.0])]
    assert summarise_directions(group, DirectionKind.POLAR)["direction_y"] == 1.0


def test_legacy_angle_list_with_only_one_measurement_has_no_deviation() -> None:
    group = GroupedObservations("A", 10, "ARG", "HBAcceptor", "two")
    group.series_by_run["r1"] = np.ones(2, dtype=bool)
    group.angles = [165.0, float("nan")]
    group.points = [np.zeros(3), np.zeros(3)]
    [ranked] = rank_groups([group], Config(), frame_interval_ns=0.01, md_ns_per_run=0.02)
    assert ranked.metrics["mean_angle_deg"] == 165.0
    assert ranked.metrics["sd_angle_deg"] is None


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("second_angle", [float("nan"), 165.0])
def test_angle_deviation_needs_two_finite_independent_observations(
    tmp_path: Path, snapshot: bool, second_angle: float
) -> None:
    group = GroupedObservations("A", 10, "ARG", "HBAcceptor", "two")
    group.series_by_run["r1"] = np.ones(1 if snapshot else 2, dtype=bool)
    for i, (observation, angle) in enumerate([(0, 165.0), (0, 165.0), (1, second_angle)]):
        frame = 0 if snapshot else observation
        group.points.append(np.zeros(3))
        group.point_runs.append("r1")
        group.distances.append(2.8 + observation)
        group.angles.append(angle)
        group.records.append(
            FrameRecord(
                "r1",
                frame,
                2.8 + observation,
                angle,
                True,
                (0, 0, 0),
                observation_id=observation,
                point_index=i,
            )
        )
    config = Config()
    ranked = rank_groups(
        [group], config, frame_interval_ns=0.01, md_ns_per_run=0 if snapshot else 0.02
    )
    [item] = ranked
    [site] = item.cluster.subsites
    for metrics in (item.metrics, site.metrics):
        assert metrics["mean_angle_deg"] == 165.0
        assert metrics["sd_angle_deg"] == (0.0 if np.isfinite(second_angle) else None)
        assert metrics["sd_distance_a"] == 0.5

    rows = rows_for(
        ranked,
        source_mode="snapshot" if snapshot else "small-molecule",
        reference_pdb="",
        n_poses=1,
        n_replicas=1,
        row_id="r1",
    )
    if snapshot:
        finalise(rows, ranked, config=config)
        assert rows[0]["n_pair_observations"] == 2
    [written] = read_rows(write_csv(tmp_path / "pharmacophores.csv", rows))
    if np.isfinite(second_angle):
        assert float(written["sd_angle_deg"]) == 0.0
    else:
        assert written["sd_angle_deg"] == ""
