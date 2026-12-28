"""出力 CSV・検索用の対応表・共起報告を、書き出した値で照合する。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from kagigata.analysis.snapshot import finalise
from kagigata.exports.csv_out import write_csv
from kagigata.exports.kagiana_query import select_points, write_queries_per_mode
from kagigata.exports.support import runs_observed
from kagigata.io.contract import output_csv_schema
from kagigata.io.versions import SNAPSHOT_SCORE_VERSION
from kagigata.runner.rows import read_rows


def _point(rank: int, x: float, **fields: Any) -> dict[str, Any]:
    return {
        "rank": rank,
        "source_mode": "small-molecule",
        "binding_mode_id": "pose_0",
        "interaction_id": f"contact{rank}",
        "interaction_type": "HBAcceptor",
        "protein_chain": "A",
        "protein_resseq": rank,
        "protein_icode": "",
        "protein_resname": "SER",
        "pharmacophore_type": "Acceptor",
        "ligand_feature_id": "acceptor",
        "occupancy_per_run": {"rep0": 0.5},
        "point_from_fdef": True,
        "point_atoms": f"O{rank}",
        "x": x,
        "y": 1.0,
        "z": 2.0,
        **fields,
    }


def test_json_columns_survive_rewriting_legacy_and_current_csv(tmp_path: Path) -> None:
    schema = output_csv_schema()
    assert schema["snapshot_score_version"] == SNAPSHOT_SCORE_VERSION
    columns = {column["name"]: column for column in schema["columns"]}
    assert columns["reproducibility_basis"]["dtype"] == "string"
    assert {name for name, column in columns.items() if column["dtype"] == "json"} == {
        "flags",
        "occupancy_per_run",
    }
    for key in ("protein_atoms", "ligand_atom_names"):
        assert "セミコロン" in columns[key]["description"]
    legacy = _point(1, 0, flags="one;two", occupancy_per_run="{'rep0': 0.3}")
    assert runs_observed(legacy) == {"rep0"}
    rows = [legacy, _point(2, 5.5), _point(3, 6.5, flags=["one", "two"])]
    for _ in range(2):
        rows = read_rows(write_csv(tmp_path / "points.csv", rows))
        assert [json.loads(row["flags"]) for row in rows] == [["one", "two"], [], ["one", "two"]]
        assert [json.loads(row["occupancy_per_run"]) for row in rows] == [
            {"rep0": 0.3},
            {"rep0": 0.5},
            {"rep0": 0.5},
        ]
        assert all(runs_observed(row) == {"rep0"} for row in rows)


def test_snapshot_csv_orders_subsites_and_candidates_after_scoring(tmp_path: Path) -> None:
    def row(identifier: str, score: float, parent: str = "") -> dict[str, Any]:
        return _point(
            1,
            0,
            source_mode="snapshot",
            interaction_id=identifier,
            snapshot_score=score,
            candidate_of=parent,
        )

    rows = [
        row("orphan", 1, "absent"),
        row("other", 0.25),
        row("candidate", 0.15, "site"),
        row("site-s0", 0.8),
        row("site-s1", 0.7),
    ]
    finalise(rows, [], config=object())
    path = write_csv(tmp_path / "points.csv", rows)
    assert "snapshot_rank_within_type" in path.read_text()
    saved = read_rows(path)
    assert [row["interaction_id"] for row in saved] == [
        "site-s0",
        "site-s1",
        "candidate",
        "other",
        "orphan",
    ]
    assert [row["snapshot_rank"] for row in saved] == ["1", "1", "1", "2", ""]
    assert all(not row["occupancy_per_run"] and json.loads(row["flags"]) == [] for row in saved)


@pytest.mark.parametrize(("axis", "missing"), [("x", "NaN"), ("y", None), ("z", "inf"), ("y", "")])
def test_invalid_coordinates_only_exclude_the_unusable_point(axis: str, missing: Any) -> None:
    invalid = _point(1, 0)
    invalid[axis] = missing
    uncertain = _point(2, 2, localized=False, frame_verdict="RED")
    assert select_points([invalid, uncertain], top_k=2) == [uncertain]


def test_unknown_chain_or_residue_number_cannot_borrow_a_zero() -> None:
    atoms = {("A", 0, ""): ("SER", {"OG"})}
    valid = _point(1, 0, protein_resseq=0, protein_atoms="OG")
    rows = [{**valid, "protein_chain": ""}, {**valid, "protein_resseq": ""}, valid]
    assert select_points(rows, top_k=3, input_atoms=atoms) == [valid]


@pytest.mark.parametrize("gap", [0.05, 0.18])
def test_folding_a_contact_preserves_evidence_for_a_second_site(tmp_path: Path, gap: float) -> None:
    """左の支持接触が交代する。後半だけ左右を違う原子が同時に担う。"""
    rows = [
        _point(
            1,
            0.0,
            point_atoms="O1|O2",
            r68=0.02,
            dir_kind="axial",
            direction_x=1,
            direction_y=0,
            direction_z=0,
            dir_cone_halfangle_deg=12,
        ),
        _point(2, gap, point_atoms="O1|O2", r68=0.5),
        _point(3, 5.5, point_atoms="O1|O2", r68=0.4),
    ]
    records = [
        dict(row, frame=frame, run_id="rep0", present=frame == hit, point_atoms=atom)
        for row, hit, atom in zip(rows, [0, 1, 1], ["O1", "O2", "O1"], strict=True)
        for frame in range(2)
    ]
    [report] = write_queries_per_mode(
        tmp_path, {0: rows}, top_k=4, records=records, frames_by_run={"rep0": 2}
    )
    assert report["cooccurrence_verified"]
    assert report["cooccurrence"]["n_frames_all_points"] == 1
    with Path(report["path"]).open() as handle:
        assert list(csv.reader(handle)) == [
            ["feature_type", "X", "Y", "Z"],
            ["Acceptor", "0.000", "1.000", "2.000"],
            ["Acceptor", "5.500", "1.000", "2.000"],
        ]
    with Path(report["map_path"]).open() as handle:
        first, second = csv.DictReader(handle)
    assert float(first["coord_tolerance_a"]) == 0.5
    assert float(second["coord_tolerance_a"]) == 0.4
    assert first["dir_kind"] == "axial"
    assert [first[f"direction_{axis}"] for axis in "xyz"] == ["1", "0", "0"]
    assert first["dir_cone_halfangle_deg"] == "12"


@pytest.mark.parametrize(
    "case",
    ["valid", "legacy", "other_pose", "missing_xyz", "wrong_run", "absent", "fraction", "inf"],
)
def test_snapshot_verification_uses_records_despite_blank_occupancy(
    tmp_path: Path, case: str
) -> None:
    rows = [
        _point(rank, x, source_mode="snapshot", occupancy_per_run="", snapshot_detected=True)
        for rank, x in [(1, 0.0), (2, 5.5)]
    ]
    records = [dict(row, frame=0, run_id="rep0", present=True) for row in rows]
    if case == "legacy":
        for record in records:
            record["ligand_atoms"] = record.pop("point_atoms")
    if case == "other_pose":
        records.append(dict(records[0], binding_mode_id="pose_1"))
    if case == "missing_xyz":
        records.append(dict(records[0], x=None))
    if case == "wrong_run":
        records[0]["run_id"] = "undeclared"
    if case == "absent":
        records[0]["present"] = False
    if case in ("fraction", "inf"):
        records[0]["frame"] = 0.5 if case == "fraction" else float("inf")
    [report] = write_queries_per_mode(
        tmp_path,
        {0: rows},
        top_k=4,
        records=records,
        frames_by_run={"rep0": 1},
        coord_tolerance_a=2.4,
    )
    assert report["n_points"] == 2
    with Path(report["map_path"]).open() as handle:
        assert [row["coord_tolerance_a"] for row in csv.DictReader(handle)] == ["2.4", "2.4"]
    valid = case in ("valid", "legacy")
    assert report["cooccurrence_verified"] is valid
    count = 1 if valid else None
    assert report["cooccurrence"]["n_runs_supporting"] == count
    assert report["cooccurrence"]["n_frames_all_points"] == count
    assert report["cooccurrence"]["per_run"]["rep0"]["n_frames_all_points"] == count


@pytest.mark.parametrize("csv_fallback", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_snapshot_centroid_cannot_replace_a_missing_definition(
    tmp_path: Path, csv_fallback: bool, missing: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from kagigata.io.frames import COVERAGE_NAME, FRAMES_NAME, write_coverage, write_frames
    from kagigata.runner.postrun import report

    rows = [
        _point(i, x, source_mode="snapshot", occupancy_per_run="", snapshot_detected=True)
        for i, x in [(1, 0.0), (2, 5.5)]
    ]
    first, second = [
        dict(row, run_id="rep0", frame=0, present=True, ligand_atoms=row["point_atoms"])
        for row in rows
    ]
    # 同じ鍵・座標・接触原子でも、明示的に定義原子の無い接触重心は証拠にならない。
    records = [dict(first, point_atoms=""), second]
    if not missing:
        records.append(first)
    out = tmp_path / "rows" / "r1" / "exports"
    out.mkdir(parents=True)
    declared = {"rep0": 1}
    [initial] = write_queries_per_mode(
        out, {0: rows}, top_k=4, records=records, frames_by_run=declared
    )
    write_csv(out / "pharmacophores.csv", rows)
    write_coverage(out / COVERAGE_NAME, declared, runs_by_mode={"pose_0": declared})
    if csv_fallback:
        monkeypatch.setitem(sys.modules, "pyarrow", None)
    write_frames(out / FRAMES_NAME, records)
    [reloaded] = report(tmp_path, query=True)["rows"][0]["query"]["per_mode"]
    for result in (initial, reloaded):
        assert result["n_points"] == 2
        assert result["cooccurrence_verified"] is (not missing)
        assert result["cooccurrence"]["n_frames_analysed"] == 1
        count = None if missing else 1
        assert result["cooccurrence"]["n_frames_all_points"] == count
        assert result["cooccurrence"]["per_run"]["rep0"]["n_frames_all_points"] == count


def _observations(run_id: str, *, snapshot: bool, paired: bool = False) -> Any:
    """1 構造は 2 点、軌道は 4:1 で 2 箇所を訪れる。後者は片方だけ非局在。"""
    import numpy as np

    from kagigata.analysis.groups import FrameRecord, GroupedObservations

    group = GroupedObservations("A", 10, "ARG", "HBAcceptor", "two")
    sites = [0, 1] if snapshot else [0] * 8 + [1] * 2
    group.series_by_run[run_id] = np.ones(1 if snapshot else len(sites), dtype=bool)
    for index, site in enumerate(sites):
        frame = 0 if snapshot else index
        delta = 0 if snapshot else (-1 if index % 2 else 1) * (1.7 if site else 0.1)
        x = (2.3 if snapshot else 20.0) * site
        position = np.array([x, delta, 0.0])
        group.points.append(position)
        group.points_by_run.setdefault(run_id, []).append(position)
        group.point_runs.append(run_id)
        group.point_directions.append(np.array([1.0 - site, float(site), 0.0]))
        group.point_atom_labels.append(f"O{site + 1}")
        group.point_definitions.append(f"definition{site}")
        group.point_fdef_flags.append(True)
        strict = paired or site == 0
        if strict:
            group.strict_frames.add((run_id, frame))
        distance = (2.8 if strict else 3.4) + (0.2 if run_id == "rep1" else 0)
        angle = 175.0 if strict else 140.0
        group.records.append(
            FrameRecord(
                run_id,
                frame,
                distance,
                angle,
                strict,
                tuple(position),
                protein_atoms="NH1",
                ligand_atoms="O1;O2" if paired else f"O{site + 1}",
                point_atoms=f"O{site + 1}",
                observation_id=0 if paired else index,
                point_index=index,
            )
        )
        group.distances.append(distance)
        group.angles.append(angle)
    return group


def test_merged_subsites_retain_individual_geometry_in_csv(tmp_path: Path) -> None:
    from kagigata.analysis.merge import merge_into
    from kagigata.analysis.rank import rank_groups
    from kagigata.config import Config
    from kagigata.exports.csv_out import rows_for

    merged = {}
    for run_id in ("rep0", "rep1"):
        merge_into(merged, [_observations(run_id, snapshot=False)])
    ranked = rank_groups(list(merged.values()), Config(), frame_interval_ns=0.01, md_ns_per_run=0.1)
    ranked[0].metrics["flags"] = "not_localized;frame_unreliable"
    rows = rows_for(
        ranked, source_mode="small-molecule", reference_pdb="", n_poses=1, n_replicas=2, row_id="r1"
    )
    major, minor = read_rows(write_csv(tmp_path / "pharmacophores.csv", rows))
    assert [float(row["subsite_occupancy"]) for row in (major, minor)] == [0.8, 0.2]
    assert [row["localized"] for row in (major, minor)] == ["True", "False"]
    assert "not_localized" not in json.loads(major["flags"])
    assert "not_localized" in json.loads(minor["flags"])
    for key in ("rmsf", "sigma_within_run"):
        assert [float(row[key]) for row in (major, minor)] == pytest.approx([0.1, 1.7])
    assert [float(row["mean_distance_a"]) for row in (major, minor)] == pytest.approx([2.9, 3.5])
    assert [float(row["mean_angle_deg"]) for row in (major, minor)] == [175, 140]
    assert [float(row["direction_x"]) for row in (major, minor)] == [1, 0]
    assert [float(row["direction_y"]) for row in (major, minor)] == [0, 1]
    assert [row["point_atoms"] for row in (major, minor)] == ["O1", "O2"]


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("csv_fallback", [False, True])
def test_snapshot_records_and_query_survive_postrun(
    tmp_path: Path,
    paired: bool,
    csv_fallback: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from kagigata.analysis.rank import rank_groups
    from kagigata.analysis.snapshot_score import group_metrics
    from kagigata.config import Config
    from kagigata.exports.csv_out import rows_for
    from kagigata.io.frames import (
        COVERAGE_NAME,
        FRAMES_NAME,
        frame_rows,
        read_frames,
        write_coverage,
        write_frames,
    )
    from kagigata.runner.postrun import report

    group = _observations("rep0", snapshot=True, paired=paired)
    assert group_metrics(group)["n_pair_observations"] == (1 if paired else 2)
    config = Config()
    ranked = rank_groups([group], config, frame_interval_ns=0.01, md_ns_per_run=0)
    rows = rows_for(
        ranked, source_mode="snapshot", reference_pdb="", n_poses=1, n_replicas=1, row_id="r1"
    )
    for row in rows:
        row["binding_mode_id"] = "pose_0"
    finalise(rows, ranked, config=config)
    assert [row["x"] for row in rows] == [0.0, 2.3]
    assert [row["Q_strict"] for row in rows] == [1.0, float(paired)]
    assert [row["direction_x"] for row in rows] == [1.0, 0.0]
    assert [row["mean_distance_a"] for row in rows] == [2.8, 2.8 if paired else 3.4]
    assert all(row["n_pair_observations"] == 1 and row["sd_distance_a"] == "" for row in rows)
    out = tmp_path / "rows" / "r1" / "exports"
    out.mkdir(parents=True)
    records = frame_rows([group], "pose_0")
    declared = {"rep0": 1}
    [initial] = write_queries_per_mode(
        out, {0: rows}, top_k=4, records=records, frames_by_run=declared
    )
    expected = [Path(initial[key]).read_bytes() for key in ("path", "map_path")]
    write_csv(out / "pharmacophores.csv", rows)
    write_coverage(out / COVERAGE_NAME, declared, runs_by_mode={"pose_0": declared})
    if csv_fallback:
        monkeypatch.setitem(sys.modules, "pyarrow", None)
    path = write_frames(out / FRAMES_NAME, records)
    assert [int(record["observation_id"]) for record in read_frames(path)] == [
        0,
        0 if paired else 1,
    ]
    [entry] = report(tmp_path, query=True, viewer=True)["rows"]
    [reloaded] = entry["query"]["per_mode"]
    assert reloaded["n_points"] == 2 and reloaded["cooccurrence_verified"]
    assert reloaded["cooccurrence"]["n_frames_all_points"] == 1
    assert [Path(reloaded[key]).read_bytes() for key in ("path", "map_path")] == expected
    assert entry["viewer"]["snapshot_score_version"] == SNAPSHOT_SCORE_VERSION
    write_frames(out / FRAMES_NAME, records[:1])
    [reloaded] = report(tmp_path, query=True)["rows"][0]["query"]["per_mode"]
    assert reloaded["n_points"] == 2 and not reloaded["cooccurrence_verified"]
    assert reloaded["cooccurrence"]["n_frames_all_points"] is None


def test_snapshot_flags_round_trip_without_md_warnings(tmp_path: Path) -> None:
    from kagigata.analysis.snapshot import redact_row

    hidden = _point(1, 0, source_mode="snapshot", snapshot_detected=False)
    assert not select_points([hidden], top_k=1)
    hidden["flags"] = ["no_ci_low_n_eff", "candidate_not_observed"]
    [row] = read_rows(write_csv(tmp_path / "points.csv", [hidden]))
    redact_row(row)
    [row] = read_rows(write_csv(tmp_path / "points.csv", [row]))
    assert json.loads(row["flags"]) == ["candidate_not_observed"]
