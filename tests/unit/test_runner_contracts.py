"""公開 CLI から再開・中断・後処理の契約を検める。GPU 不要。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from kagigata import jsonio
from kagigata.cli import main
from kagigata.config.schema import Config
from kagigata.errors import ErrorCode, ExitCode, RunDirConflict
from kagigata.files import atomic_write_json, read_json, sha256_of
from kagigata.inputs import validate_file
from kagigata.inputs.rows import PpiRow
from kagigata.runner import pipeline
from kagigata.runner.control import cancel
from kagigata.runner.jobs import MDJob, md_made_from
from kagigata.runner.rowloop import collect_rows
from kagigata.runner.rundir import RunDir
from kagigata.runner.supervisor import Supervisor

DATA = Path(__file__).parents[1] / "data"
TOUCHING = DATA / "complex_touching.pdb"


def _arguments(tmp_path: Path, mode: str = "ppi") -> list[str]:
    input_path = tmp_path / "inputs.csv"
    input_path.write_text(f"ID,PDB,LIGAND_CHAINS\nr,{TOUCHING},B\n")
    config = tmp_path / "config.yaml"
    config.write_text("retention:\n  min_free_gb: 0.01\n")
    return [
        "run",
        "--mode",
        mode,
        "--input",
        str(input_path),
        "--output",
        str(tmp_path / "out"),
        "--config",
        str(config),
    ]


@pytest.mark.parametrize(
    "force",
    [
        ["--no-resume"],
        ["--force-rerun", "md"],
        ["--force-rerun", " md "],
        ["--force-rerun", " md, md, "],
    ],
)
def test_force_does_not_change_the_next_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: list[str]
) -> None:
    args = _arguments(tmp_path)
    monkeypatch.setattr("kagigata.cli.resolve_pool", lambda *a, **kw: [SimpleNamespace(uuid="GPU")])
    submitted = []

    def capture(*args, **kwargs):
        submitted.append((kwargs["made_from"], kwargs["force"]))
        return {"rows": []}, ExitCode.OK

    monkeypatch.setattr(pipeline, "run_pipeline", capture)
    assert main([*args, *force]) == ExitCode.OK
    jsonio.reset_for_tests()
    assert main(args) == ExitCode.OK
    assert submitted == [(md_made_from(Config()), True), (md_made_from(Config()), False)]


@pytest.mark.parametrize(
    ("mode", "args"),
    [
        ("ppi", ["--force-rerun", "md,other"]),
        ("ppi", ["--force-rerun", "bogus"]),
        ("ppi", ["--force-rerun", " , "]),
        ("small-molecule", ["--force-rerun", " md , other "]),
        ("ppi", ["--max-runtime", "inf"]),
        ("snapshot", ["--no-mps"]),
        ("snapshot", ["--keep", "results"]),
    ],
)
def test_invalid_run_flags_do_not_create_output(
    tmp_path: Path,
    mode: str,
    args: list[str],
) -> None:
    assert main([*_arguments(tmp_path, mode), *args]) == ExitCode.USAGE
    assert not (tmp_path / "out").exists()


def test_md_rejection_preserves_every_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _arguments(tmp_path)
    root = tmp_path / "out"
    system = root / "rows/r/md/pose_0/system"
    system.mkdir(parents=True)
    atomic_write_json(
        system / "frame.json",
        {
            "input_pdb": str(TOUCHING),
            "input_pdb_sha256": "0" * 64,
            "atom_map": {},
            "input_positions": [],
            "n_topology_atoms": 0,
        },
    )
    atomic_write_json(system / "system.json", {})
    atomic_write_json(
        root / "manifest.json",
        {
            "mode": "ppi",
            "input": str(tmp_path / "inputs.csv"),
            "input_sha256": sha256_of(tmp_path / "inputs.csv"),
        },
    )
    (root / "resolved_config.yaml").write_text("seed: 10\n")
    (root / "plan.json").write_text("{}")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr("kagigata.cli.resolve_pool", lambda *a, **kw: [SimpleNamespace(uuid="GPU")])
    assert main(args) == ExitCode.CONFLICT
    assert {p: p.read_bytes() for p in before} == before


@pytest.mark.parametrize("completed", [0, 1])
def test_interruption_stops_inputs_and_following_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed: int
) -> None:
    started = []
    monkeypatch.setattr(pipeline, "head_poses", lambda row, *_: started.append(row.row_id) or [])
    monkeypatch.setattr(
        Supervisor,
        "run",
        lambda *args, **kw: {"n_done": completed, "n_interrupted": 1, "stopped": True},
    )
    monkeypatch.setattr(pipeline, "trajectory_inputs", lambda *_: pytest.fail("解析に進んだ"))
    rows = [PpiRow(2, "r", TOUCHING), PpiRow(3, "next", TOUCHING)]
    payload, code = pipeline.run_pipeline(rows, Config(), RunDir(tmp_path), "ppi", [], made_from={})
    assert code == ExitCode.INTERRUPTED
    assert started == ["r"]
    assert [item["code"] for item in payload["failed"]] == ["interrupted", "interrupted"]


def test_expired_deadline_in_the_only_row_does_not_submit(tmp_path: Path) -> None:
    supervisor = Supervisor(Config(), [], run_dir=tmp_path, deadline=0)
    job = MDJob("r", 0, 0, 1, 123, tmp_path / "job")
    summary = supervisor.run([job], {})
    assert summary["stopped"] and summary["n_interrupted"] == 1
    assert not job.state_path.exists()


@pytest.mark.parametrize(
    ("cases", "expected"),
    [
        (["no_pose", "no_contacts"], ExitCode.EMPTY),
        (["no_contacts", "ok"], ExitCode.PARTIAL),
        (["crash", "no_pose"], ExitCode.FAILURE),
    ],
)
def test_no_result_is_distinct_from_a_failure(
    tmp_path: Path,
    cases: list[str],
    expected: ExitCode,
) -> None:
    def run_one(row):
        if row.row_id == "no_pose":
            raise pipeline.PipelineError(ErrorCode.NO_STABLE_POSE, "ポーズ無し", "確認")
        if row.row_id == "crash":
            raise pipeline.PipelineError(ErrorCode.MD_FAILED, "計算失敗", "確認")
        return {"n_ranked": int(row.row_id == "ok")}

    _, code = collect_rows(
        [PpiRow(i, name, TOUCHING) for i, name in enumerate(cases)],
        mode="ppi",
        run_dir=RunDir(tmp_path),
        gpu_uuids=[],
        run_one=run_one,
    )
    assert code == expected


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "--reanalyze"],
        ["rank"],
        ["report", "--query"],
        ["gc", "--level", "results"],
    ],
)
def test_writers_exclude_each_other(tmp_path: Path, args: list[str]) -> None:
    with RunDir(tmp_path):
        assert main([*args, "--output", str(tmp_path)]) == ExitCode.CONFLICT
    with RunDir(tmp_path, postrun=True):
        assert cancel(tmp_path)["cancelled"] is False


def test_signed_ranges_and_nonfinite_durations(tmp_path: Path) -> None:
    csv = tmp_path / "inputs.csv"
    csv.write_text(
        "ID,PDB,LIGAND_CHAINS,LIGAND_RESID_RANGE,MD_NS\n"
        f"ok,{TOUCHING},B,-3--1,5\nbad,{TOUCHING},B,1-2-3,5\ninf,{TOUCHING},B,,inf\n"
    )
    report = validate_file(csv, "ppi")
    assert {issue.row_id for issue in report.errors} == {"bad", "inf"}
    assert [row.row_id for row in report.rows] == ["ok"]
    assert report.rows[0].ligand_resid_range == (-3, -1)


def test_same_path_can_be_replaced_without_restarting(tmp_path: Path) -> None:
    from kagigata.inputs.structure import read_structure

    pdb = tmp_path / "structure.pdb"
    pdb.write_bytes(TOUCHING.read_bytes())
    assert "B" in read_structure(pdb).chain_names
    pdb.write_bytes((DATA / "receptor.pdb").read_bytes())
    assert "B" not in read_structure(pdb).chain_names


def test_legacy_force_stamp_does_not_silently_archive_md(tmp_path: Path) -> None:
    from kagigata.runner.preflight import check_md_reusable

    directory = RunDir(tmp_path)
    row = PpiRow(2, "r", TOUCHING)
    state = directory.md_dir("r", 0, 0) / "job.json"
    atomic_write_json(state, {"made_from": {"force_rerun": 1234}, "completed_ns": 1})
    system = state.parent.parent / "system"
    atomic_write_json(
        system / "frame.json",
        {
            "input_pdb": str(TOUCHING),
            "input_pdb_sha256": sha256_of(TOUCHING),
            "atom_map": {},
            "input_positions": [],
            "n_topology_atoms": 0,
        },
    )
    atomic_write_json(system / "system.json", {})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "kagigata.runner.preflight.check_prep_conditions_unchanged", lambda *a, **kw: None
        )
        with pytest.raises(RunDirConflict, match=r"job\.json"):
            check_md_reusable([row], Config(), directory, force=False)
        check_md_reusable([row], Config(), directory, force=True)
    assert read_json(state)["completed_ns"] == 1


@pytest.mark.parametrize(
    "change",
    [
        {"receptor_chains": ("C",)},
        {"ligand_chains": ("A",)},
        {"ligand_resid_range": (1, 5)},
        {"cofactor_resnames": ("ZN",)},
    ],
)
def test_snapshot_checks_selection_before_reusing_burial(change: dict[str, object]) -> None:
    from dataclasses import replace

    from kagigata.inputs.rows import SnapshotRow
    from kagigata.prep.snapshot_reuse import check_snapshot_selection, snapshot_selection

    row = SnapshotRow(2, "r", TOUCHING, ligand_chains=("B",), receptor_chains=("A",))
    record = {
        "shape": "chains",
        "selection": snapshot_selection(row),
        "receptor_chains": ["A"],
        "ligand_chains": ["B"],
    }
    check_snapshot_selection(row, None, record)
    with pytest.raises(RunDirConflict):
        check_snapshot_selection(replace(row, **change), None, record)


def test_missing_snapshot_key_and_pdb_are_not_evidence_of_reuse(tmp_path: Path) -> None:
    from kagigata.prep.reference import (
        check_reference_unchanged,
        check_snapshot_conditions_unchanged,
    )

    with pytest.raises(RunDirConflict):
        check_snapshot_conditions_unchanged({"prep": {"ph": 7.4}}, Config(), row_id="r")
    with pytest.raises(RunDirConflict):
        check_reference_unchanged(
            SimpleNamespace(input_pdb_sha256=sha256_of(TOUCHING)),
            tmp_path / "gone.pdb",
            row_id="r",
            what="test",
        )


def test_pose_order_is_numeric_even_above_ten(tmp_path: Path) -> None:
    from kagigata.specs import LigandSpec, PoseSpec

    for index in [10, 2, 3]:
        d = tmp_path / f"pose_{index}" / "system"
        pipeline.save_pose_spec(
            PoseSpec(
                row_id="r",
                pose_index=index,
                receptor_chains=("A",),
                ligand=LigandSpec(kind="chain", chains=("B",)),
                system_dir=d,
                frame_dir=d,
            )
        )
    assert [p.pose_index for p in pipeline.load_pose_specs(tmp_path)] == [2, 3, 10]
