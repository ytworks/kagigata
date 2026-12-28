"""強制 MD の退避範囲を、CLI の選択行・本数と通常再開の結果で検める。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kagigata import jsonio
from kagigata.cli import main
from kagigata.errors import ExitCode
from kagigata.files import atomic_write_json, read_json, sha256_of
from kagigata.frame.inputframe import InputFrame, _atoms_of_pdb
from kagigata.gpu import PooledGpu
from kagigata.io.frames import (
    COVERAGE_NAME,
    FRAMES_NAME,
    segment_identity,
    write_coverage,
    write_frames,
)
from kagigata.prep.system import effective_forcefields
from kagigata.runner import pipeline, supervisor
from kagigata.specs import LigandSpec, PoseSpec

PDB = Path(__file__).parents[1] / "data" / "complex_touching.pdb"


def _export(row, poses, inputs, config, directory, summary):
    """解析器の代わりに、実際に渡された軌道だけをフレーム記録にする。"""
    from mdtraj.formats import XTCTrajectoryFile

    root = directory.row_dir(row.row_id)
    out = root / "exports"
    out.mkdir(exist_ok=True)
    counts, segments, sampling = {}, {}, {}
    for rep in inputs[0]:
        run = rep.run_id
        paths = rep.trajectory if isinstance(rep.trajectory, list) else [rep.trajectory]
        segments[run] = [segment_identity(p, root) for p in paths]
        count = 0
        for path in paths:
            with XTCTrajectoryFile(str(path)) as f:
                count += len(f.read()[0])
        counts[run] = count
        sampling[run] = {
            "source_count": count,
            "source_indices": list(range(count)),
            "stride": 1,
            "source_interval_ps": 10,
            "effective_interval_ps": 10,
        }
    records = [{"run_id": key, "frame": i} for key, n in counts.items() for i in range(n)]
    frames = write_frames(out / FRAMES_NAME, records)
    write_coverage(out / COVERAGE_NAME, counts, segments, sampling=sampling)
    atomic_write_json(out / "provenance.json", {"config": config.model_dump(mode="json")})
    (out / "pharmacophores.csv").write_text("ID\n" + row.row_id + "\n")
    return {
        "row_id": row.row_id,
        "n_ranked": 1,
        "n_runs_analyzed": len(counts),
        "outputs": {
            "frames": str(frames),
            "provenance": str(out / "provenance.json"),
            "pharmacophores_csv": str(out / "pharmacophores.csv"),
        },
    }


@pytest.fixture
def batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """GPU・調製・MD 子プロセスと解析器だけを置換し、間引きも本物を通す。"""
    pytest.importorskip("mdtraj")
    from mdtraj.formats import XTCTrajectoryFile

    root = tmp_path / "out"
    source = tmp_path / "input.csv"
    source.write_text("ID,PDB,LIGAND_CHAINS\n" + "".join(f"{r},{PDB},B\n" for r in "abc"))
    config = tmp_path / "config.yaml"
    config.write_text("retention:\n  decimate_after_analysis: true\n  min_free_gb: 0.01\n")
    gpu = PooledGpu("0", 0, "GPU-test", 90.0, 0)
    monkeypatch.setattr("kagigata.cli.resolve_pool", lambda *_a, **_kw: [gpu])
    _, xyz = _atoms_of_pdb(PDB)
    frame = InputFrame(str(PDB), sha256_of(PDB), {i: i for i in range(len(xyz))}, xyz, len(xyz))

    def prepare(row, config, system):
        if not system.exists():
            frame.save(system)
            prep = config.prep.model_dump()
            atomic_write_json(
                system / "system.json",
                {
                    "prep": {**prep, "conditioning": {"thresholds": prep}},
                    "provenance": {
                        "forcefields": effective_forcefields(config),
                        "hmr_solute_only": config.md.hmr_solute_only,
                        "temperature_k": config.md.temperature_k,
                        "ligand_forcefield": "なし",
                        "solvation": {
                            "mode": "water",
                            "salt_molar": config.md.salt_molar,
                            "padding_a": config.md.padding_a,
                        },
                    },
                },
            )
        ligand = LigandSpec("chain", chains=("B",))
        return PoseSpec(row.row_id, 0, ("A",), ligand, system, system)

    launches = []
    stop = set()

    def popen(command, **kwargs):
        job = command[command.index("--job-id") + 1]
        row, pose, rep = job.split("/")
        folder = root / "rows" / row / "md" / pose / rep

        def finish():
            state = read_json(folder / "job.json")
            first = round(state["completed_ns"] * 100)
            launches.append((job, first))
            interrupted = job in stop
            stop.discard(job)
            end = 10 if interrupted else 20
            idx = np.arange(first, end)
            path = folder / ("traj.001.xtc" if first else "traj.000.xtc")
            with XTCTrajectoryFile(str(path), "w") as f:
                coords = np.repeat(xyz[None] / 10, len(idx), axis=0)
                f.write(coords.astype("f"), time=10.0 * idx, step=2500 * idx)
            (folder / "subset_topology.pdb").write_bytes(PDB.read_bytes())
            (folder / "state.xml.gz").write_bytes(job.encode())
            atomic_write_json(folder / "job.json", dict(state, completed_ns=end / 100))
            return 130 if interrupted else 0

        return SimpleNamespace(pid=1, poll=finish)

    monkeypatch.setattr("kagigata.stages.prep_ppi.prepare_pose", prepare)
    monkeypatch.setattr(supervisor, "subprocess", SimpleNamespace(Popen=popen, STDOUT=-2))
    monkeypatch.setattr(pipeline, "analyse_and_export", _export)

    def run(replicas, *args):
        jsonio.reset_for_tests()
        return main(
            [
                "--progress",
                "none",
                "run",
                "--mode",
                "ppi",
                "--input",
                str(source),
                "--output",
                str(root),
                "--config",
                str(config),
                "--allow-busy-gpus",
                "--ns",
                "0.2",
                "--replicas",
                str(replicas),
                *args,
            ]
        )

    return root, run, launches, stop


def _digests(root: Path) -> dict[Path, str]:
    return {p.relative_to(root): sha256_of(p) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    ("force", "extra"),
    [
        (["--force-rerun", "md"], []),
        (["--no-resume"], ["--seed", "123"]),
    ],
)
def test_resume_includes_unstarted_rows_but_not_unselected_rows(batch, force, extra):
    root, run, launches, stop = batch
    assert run(2) == ExitCode.OK
    untouched = root / "rows/c"
    before = _digests(untouched)
    launches.clear()
    stop.add("a/pose_0/rep_1")
    args = ["--rows", "a,b", *extra]
    assert run(2, *args, *force) == ExitCode.INTERRUPTED
    first = root / "rows/a/md/pose_0"
    prefix = first / "rep_1/traj.000.xtc"
    digest = sha256_of(prefix)
    assert run(2, *args) == ExitCode.OK
    assert launches == [
        ("a/pose_0/rep_0", 0),
        ("a/pose_0/rep_1", 0),
        ("a/pose_0/rep_1", 10),
        ("b/pose_0/rep_0", 0),
        ("b/pose_0/rep_1", 0),
    ]
    assert sha256_of(prefix) == digest
    assert _digests(untouched) == before
    for name in "ab":
        coverage = read_json(root / f"rows/{name}/exports" / COVERAGE_NAME)
        assert coverage["runs"] == {f"{name}/pose_0/rep_{i}": 20 for i in range(2)}
        for i in range(2):
            folder = root / f"rows/{name}/md/pose_0/rep_{i}"
            assert (folder / "previous.0/reduced.xtc").exists()
            assert not (folder / "previous.1").exists()


@pytest.mark.parametrize("replicas", [1, 2], ids=["2-to-1", "3-to-2-interrupted"])
def test_smaller_replica_count_does_not_leave_a_reduced_run_active(batch, replicas, capsys):
    root, run, launches, stop = batch
    args = ["--rows", "a"]
    assert run(replicas + 1, *args) == ExitCode.OK
    row = root / "rows/a"
    old = row / f"md/pose_0/rep_{replicas}"
    archived = _digests(old)
    assert Path("reduced.xtc") in archived
    launches.clear()
    expected = [("a/pose_0/rep_0", 0)]
    code = ExitCode.OK
    if replicas == 2:
        # 旧 coverage に rep_2 が残り、rep_1 は退避待ちのまま中断。
        stop.add("a/pose_0/rep_0")
        code = ExitCode.INTERRUPTED
        expected += [("a/pose_0/rep_0", 10), ("a/pose_0/rep_1", 0)]
    assert run(replicas, *args, "--force-rerun", "md") == code
    assert run(replicas, *args) == ExitCode.OK
    assert launches == expected
    wanted = {f"a/pose_0/rep_{i}": 20 for i in range(replicas)}
    assert read_json(row / "exports" / COVERAGE_NAME)["runs"] == wanted
    assert not (old / "job.json").exists()

    capsys.readouterr()
    jsonio.reset_for_tests()
    assert main(["status", "--output", str(root)]) == ExitCode.OK
    assert {job["job_id"] for job in json.loads(capsys.readouterr().out)["jobs"]} == wanted.keys()
    jsonio.reset_for_tests()
    assert main(["gc", "--output", str(root), "--level", "results"]) == ExitCode.OK
    assert not list(row.glob("md/pose_0/rep_*/traj.*.xtc"))
    (saved,) = root.glob(f"previous.*/{old.relative_to(root)}")
    assert _digests(saved) == archived


@pytest.mark.parametrize("cut", ["archive", "mark"])
def test_retry_partial_reset_before_any_dispatch(batch, monkeypatch, cut):
    """退避中・全行への指示の途中で止まった時点から、同じ範囲でだけ再開する。"""
    from kagigata.runner.jobs import MDJob
    from kagigata.runner.reset import JOURNAL

    root, run, launches, _ = batch
    rows = ["--rows", "a,b"]
    assert run(3, *rows) == ExitCode.OK
    launches.clear()
    removed = {name: _digests(root / f"rows/{name}/md/pose_0/rep_2") for name in "ab"}
    rename = Path.rename
    write = MDJob.write_state

    def fail_rename(path, target):
        if path == root / "rows/b/md/pose_0/rep_2":
            raise KeyboardInterrupt
        return rename(path, target)

    def fail_mark(job, **fields):
        if fields.get("reset_pending") and job.row_id == "b":
            raise KeyboardInterrupt
        write(job, **fields)

    with monkeypatch.context() as patch:
        if cut == "archive":
            patch.setattr(Path, "rename", fail_rename)
        else:
            patch.setattr(MDJob, "write_state", fail_mark)
        assert run(2, *rows, "--force-rerun", "md") == ExitCode.INTERRUPTED
    assert (root / JOURNAL).is_file() and not launches
    before = _digests(root)
    for replicas, args in [(1, rows), (2, ["--rows", "a"]), (2, [*rows, "--seed", "42"])]:
        assert run(replicas, *args) == ExitCode.CONFLICT
        assert _digests(root) == before

    assert run(2, *rows) == ExitCode.OK
    assert not (root / JOURNAL).exists()
    assert launches == [(f"{name}/pose_0/rep_{i}", 0) for name in "ab" for i in range(2)]
    for name in "ab":
        (saved,) = root.glob(f"previous.*/rows/{name}/md/pose_0/rep_2")
        assert _digests(saved) == removed[name]
        assert not list((root / "rows" / name).rglob("previous.1"))
    launches.clear()
    assert run(2, *rows) == ExitCode.OK
    assert not launches


def test_retired_replica_cannot_be_started_as_a_standalone_stage(batch):
    root, run, _, _ = batch
    assert run(2, "--rows", "a") == ExitCode.OK
    assert run(1, "--rows", "a", "--force-rerun", "md") == ExitCode.OK
    before = _digests(root)
    jsonio.reset_for_tests()
    assert (
        main(["stage", "md-run", "--job-id", "a/pose_0/rep_1", "--output", str(root)])
        == ExitCode.CONFLICT
    )
    assert _digests(root) == before


def test_second_force_keeps_the_original_retirement_evidence(batch):
    """縮小後の強制実行で再び中断しても、最初の退避先を特定できる。"""
    root, run, launches, stop = batch
    args = ("--rows", "a")
    assert run(3, *args) == ExitCode.OK
    old = _digests(root / "rows/a/md/pose_0/rep_2")
    for _ in range(2):
        stop.add("a/pose_0/rep_0")
        assert run(2, *args, "--force-rerun", "md") == ExitCode.INTERRUPTED
    launches.clear()
    assert run(2, *args) == ExitCode.OK
    assert launches == [("a/pose_0/rep_0", 10), ("a/pose_0/rep_1", 0)]
    (saved,) = root.glob("previous.*/rows/a/md/pose_0/rep_2")
    assert _digests(saved) == old


def test_failed_reset_does_not_create_jobs_for_a_later_row(batch, monkeypatch):
    """指示の配布中に書けなくなった場合、未着手行を増やして再開を妨げない。"""
    from kagigata.runner.jobs import MDJob
    from kagigata.runner.reset import JOURNAL

    root, run, launches, _ = batch
    assert run(1, "--rows", "a") == ExitCode.OK
    launches.clear()
    original = MDJob.write_state

    def fail(job, **fields):
        if fields.get("reset_pending") and job.row_id == "a":
            raise OSError("cannot write reset")
        original(job, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(MDJob, "write_state", fail)
        assert run(1, "--rows", "a,b", "--force-rerun", "md") == ExitCode.FAILURE
    assert (root / JOURNAL).is_file() and not launches
    assert not list((root / "rows/b").rglob("job.json"))
    assert run(1, "--rows", "a,b") == ExitCode.OK
    assert launches == [("a/pose_0/rep_0", 0), ("b/pose_0/rep_0", 0)]


def test_interrupt_does_not_collect_earlier_successes_before_resume(batch):
    root, run, launches, stop = batch
    selection = ["--rows", "a,b"]
    assert run(1, *selection) == ExitCode.OK
    stop.add("b/pose_0/rep_0")
    args = [*selection, "--keep", "results"]
    assert run(1, *args, "--force-rerun", "md") == ExitCode.INTERRUPTED
    first = root / "rows/a/md/pose_0/rep_0/traj.000.xtc"
    assert first.exists()
    launches.clear()
    assert run(1, *args) == ExitCode.OK
    assert launches == [("b/pose_0/rep_0", 10)]
    assert not first.exists()


def test_pending_originals_cannot_be_orphaned_by_implicit_shrink(batch):
    root, run, launches, stop = batch
    args = ["--rows", "a"]
    # 退避するのは、間引いていない通常の XTC。
    (root.parent / "config.yaml").write_text("retention:\n  min_free_gb: 0.01\n")
    assert run(2, *args) == ExitCode.OK
    stop.add("a/pose_0/rep_0")
    assert run(2, *args, "--force-rerun", "md") == ExitCode.INTERRUPTED
    before = _digests(root)
    launches.clear()
    assert run(1, *args) == ExitCode.CONFLICT
    assert not launches
    assert before == _digests(root)
    assert run(2, *args) == ExitCode.OK
    assert launches == [("a/pose_0/rep_0", 10), ("a/pose_0/rep_1", 0)]


@pytest.mark.parametrize("force_again", [False, True])
def test_resume_after_legacy_partial_reanalysis(batch, monkeypatch, force_again):
    """旧版は退避待ちの rep_1 をフレーム記録から消していた。"""
    root, run, launches, stop = batch
    args = ["--rows", "a"]
    assert run(2, *args) == ExitCode.OK
    classify = supervisor.Supervisor._classify

    def cancel_after_first(self, entry, code):
        state = classify(self, entry, code)
        self._cancel_path.touch()
        return state

    with monkeypatch.context() as patch:
        patch.setattr(supervisor.Supervisor, "_classify", cancel_after_first)
        assert run(2, *args, "--force-rerun", "md") == ExitCode.INTERRUPTED
    row = root / "rows/a"
    path = row / "exports" / COVERAGE_NAME
    coverage = read_json(path)
    for section in coverage.values():
        if isinstance(section, dict):
            section.pop("a/pose_0/rep_1", None)
    atomic_write_json(path, coverage)
    job = row / "md/pose_0/rep_1"
    state = read_json(job / "job.json")
    state.pop("reset_archives")
    atomic_write_json(job / "job.json", state)
    reduced = job / "reduced.xtc"
    old = reduced.read_bytes()
    reduced.write_bytes(old + b"changed")
    before = _digests(root)
    assert run(2, *args) == ExitCode.CONFLICT
    assert _digests(root) == before
    reduced.write_bytes(old)
    if force_again:
        stop.add("a/pose_0/rep_0")
        assert run(2, *args, "--force-rerun", "md") == ExitCode.INTERRUPTED
    launches.clear()
    assert run(2, *args) == ExitCode.OK
    assert launches == ([("a/pose_0/rep_0", 10)] if force_again else []) + [("a/pose_0/rep_1", 0)]
    assert (job / "previous.0/reduced.xtc").read_bytes() == old
    assert read_json(path)["runs"] == {"a/pose_0/rep_0": 20, "a/pose_0/rep_1": 20}


def test_partial_failure_with_pending_reset_preserves_other_rows(batch, monkeypatch):
    root, run, launches, _ = batch
    args = ["--rows", "a,b"]
    assert run(1, *args) == ExitCode.OK
    check = supervisor.Supervisor._check_resources

    def fail_later(self, job, *args, **kwargs):
        if job.row_id == "b":
            raise OSError("cannot inspect resources")
        check(self, job, *args, **kwargs)

    args.extend(["--keep", "results"])
    with monkeypatch.context() as patch:
        patch.setattr(supervisor.Supervisor, "_check_resources", fail_later)
        assert run(1, *args, "--force-rerun", "md") == ExitCode.PARTIAL
    first = root / "rows/a/md/pose_0/rep_0/traj.000.xtc"
    assert first.exists()
    launches.clear()
    assert run(1, *args) == ExitCode.OK
    assert launches == [("b/pose_0/rep_0", 0)]
    assert not first.exists()


def test_invalid_archive_history_rejected_before_retiring_jobs(batch):
    root, run, launches, stop = batch
    args = ["--rows", "a"]
    assert run(3, *args) == ExitCode.OK
    stop.add("a/pose_0/rep_0")
    assert run(3, *args, "--force-rerun", "md") == ExitCode.INTERRUPTED
    path = root / "rows/a/md/pose_0/rep_1/job.json"
    atomic_write_json(path, dict(read_json(path), reset_archives=[{}]))
    before = _digests(root / "rows")
    launches.clear()
    assert run(3, *args) == ExitCode.CONFLICT
    assert run(2, *args, "--force-rerun", "md") != ExitCode.OK
    assert not launches and not list(root.glob("previous.*"))
    assert _digests(root / "rows") == before
