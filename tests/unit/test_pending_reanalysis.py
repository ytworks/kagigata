"""強制再計算の待機中に、完了した一部だけで既存の解析を上書きしない。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from kagigata.cli import main
from kagigata.config.schema import Config
from kagigata.errors import ErrorCode, ExitCode
from kagigata.files import atomic_write_json, read_json, sha256_of
from kagigata.frame.inputframe import build_input_frame
from kagigata.inputs.rows import PpiRow
from kagigata.io.frames import COVERAGE_NAME
from kagigata.runner.decimation import RECORD, REDUCED, reuse_decimated
from kagigata.runner.jobs import MDJob
from kagigata.runner.manifest import Manifest
from kagigata.runner.pipeline import save_pose_spec
from kagigata.runner.reset import JOURNAL, prepare_resets
from kagigata.runner.rundir import LOCK_NAME, RunDir
from kagigata.specs import LigandSpec, PoseSpec

DATA = Path(__file__).parents[1] / "data"


@pytest.fixture
def interrupted(tmp_path: Path) -> RunDir:
    """先頭行は正常。次の行は 1 本目が完了し、2 本目は旧試行の退避待ち。"""
    from openmm import app

    root = RunDir.create(tmp_path / "run")
    root.prepare()
    config = Config.model_validate({"md": {"ns": 0.4}, "analysis": {"n_jobs": 1}})
    root.write_resolved_config(config)
    pdb = DATA / "synthetic_complex_topology.pdb"
    source = tmp_path / "in.csv"
    source.write_text(f"ID,PDB,LIGAND_CHAINS,REPLICAS\nready,{pdb},B,1\nwaiting,{pdb},B,2\n")
    Manifest.for_run(mode="ppi", input_path=source, config=config.dump()).save(root.path)
    frame = build_input_frame(app.PDBFile(str(pdb)).topology, pdb)
    for name in ("ready", "waiting"):
        job = root.md_dir(name, 0, 0)
        system = job.parent / "system"
        system.mkdir(parents=True)
        frame.save(system)
        save_pose_spec(
            PoseSpec(
                row_id=name,
                pose_index=0,
                receptor_chains=("A",),
                ligand=LigandSpec(kind="chain", chains=("B",)),
                system_dir=system,
                frame_dir=system,
                provenance={"input_pdb": str(pdb), "input_pdb_sha256": sha256_of(pdb)},
            )
        )
        job.mkdir()
        shutil.copy(pdb, job / "subset_topology.pdb")
        shutil.copy(DATA / "synthetic_complex.xtc", job / "traj.000.xtc")
        MDJob(name, 0, 0, 0.4, 1, job).write_state(state="done", completed_ns=0.4)

    second = root.md_dir("waiting", 0, 1)
    pending = MDJob("waiting", 0, 1, 0.4, 2, second)
    pending.write_state(state="pending", reset_pending=True, completed_ns=0.4)
    (second / REDUCED).write_bytes(b"old reduced trajectory")
    atomic_write_json(second / RECORD, {"run_id": pending.job_id})
    exports = root.row_dir("waiting") / "exports"
    atomic_write_json(
        exports / COVERAGE_NAME, {"runs": {"waiting/pose_0/rep_0": 40, pending.job_id: 40}}
    )
    (exports / "pharmacophores.csv").write_text("old results\n")
    return root


def _contents(path: Path) -> dict[Path, str]:
    return {p: sha256_of(p) for p in path.rglob("*") if p.is_file() and p.name != LOCK_NAME}


def _analyze(root: RunDir, *options: str) -> int:
    return main(
        ["--progress", "none", "analyze", "--output", str(root.path), "--reanalyze", *options]
    )


@pytest.mark.parametrize("options", [(), ("--row", "waiting")])
def test_reanalysis_refuses_before_writing_any_row(
    interrupted: RunDir, capsys: pytest.CaptureFixture[str], options: tuple[str, ...]
) -> None:
    before = _contents(interrupted.path)
    assert _analyze(interrupted, *options) == ExitCode.CONFLICT
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == ErrorCode.MANIFEST_MISMATCH
    assert "run" in error["hint"] and "再開" in error["hint"]
    assert _contents(interrupted.path) == before
    assert reuse_decimated(interrupted.row_dir("waiting"), Config()) is None


def test_reanalysis_of_an_unaffected_row_remains_available(interrupted: RunDir) -> None:
    pytest.importorskip("prolif")
    waiting = interrupted.row_dir("waiting")
    before = _contents(waiting)
    assert _analyze(interrupted, "--row", "ready") == ExitCode.OK
    coverage = read_json(interrupted.row_dir("ready") / "exports" / COVERAGE_NAME)
    assert coverage["runs"] == {"ready/pose_0/rep_0": 40}
    assert _contents(waiting) == before


def test_reset_instruction_blocks_reanalysis_before_jobs_are_marked(
    interrupted: RunDir, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = PpiRow(2, "ready", DATA / "synthetic_complex_topology.pdb", replicas=1)

    def stop(job: MDJob, **fields: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(MDJob, "write_state", stop)
        with pytest.raises(KeyboardInterrupt):
            prepare_resets(interrupted.path, [row], Config())
    assert (interrupted.path / JOURNAL).is_file()
    assert read_json(interrupted.md_dir("ready", 0, 0) / "job.json")["state"] == "done"
    before = _contents(interrupted.path)
    assert _analyze(interrupted, "--row", "ready") == ExitCode.CONFLICT
    assert _contents(interrupted.path) == before


def test_reset_blocks_small_molecule_reanalysis_before_loading_poses(tmp_path: Path) -> None:
    """ポーズ記録に到達する前から、未完了の退避指示を優先して案内する。"""
    directory = RunDir.create(tmp_path / "out")
    config = Config()
    directory.write_resolved_config(config)
    source = tmp_path / "input.csv"
    receptor = DATA / "receptor.pdb"
    source.write_text(f"ID,PDB,SMILES,X,Y,Z,DX,DY,DZ\nr,{receptor},CCO,0,0,0,20,20,20\n")
    Manifest.for_run(mode="small-molecule", input_path=source, config=config.dump()).save(
        directory.path
    )
    job = MDJob("r", 0, 0, 1.0, 1, directory.md_dir("r", 0, 0))
    job.write_state(state="pending", reset_pending=True)
    before = _contents(directory.path)
    assert _analyze(directory) == ExitCode.CONFLICT
    assert _contents(directory.path) == before


@pytest.mark.parametrize(
    "command",
    [
        ("report", "--query"),
        ("rank",),
        ("gc", "--level", "results"),
        ("stage", "md-run", "--job-id", "waiting/pose_0/rep_1"),
    ],
)
def test_pending_attempts_protected_from_other_writers(interrupted: RunDir, command):
    before = _contents(interrupted.path)
    assert (
        main(["--progress", "none", *command, "--output", str(interrupted.path)])
        == ExitCode.CONFLICT
    )
    assert _contents(interrupted.path) == before
