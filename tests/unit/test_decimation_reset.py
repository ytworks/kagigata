"""間引き後の強制再計算で、投入済みと未投入のレプリカを混ぜない。"""

from __future__ import annotations

import signal
import sys
from pathlib import Path
from typing import Any

import pytest

from kagigata.config.schema import Config
from kagigata.errors import ResourceRefused, RunDirConflict
from kagigata.files import atomic_write_json, read_json, sha256_of
from kagigata.gpu import PooledGpu
from kagigata.inputs.rows import PpiRow
from kagigata.io.frames import COVERAGE_NAME
from kagigata.runner.decimation import RECORD, REDUCED, _conditions, reuse_decimated
from kagigata.runner.jobs import JobState, MDJob, Running, md_made_from
from kagigata.runner.supervisor import Supervisor


@pytest.fixture
def previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Config, PpiRow, Path, list[MDJob]]:
    """旧解析の縮小版だけがある 2 レプリカ。CPU だけで投入と退避を試す。"""
    monkeypatch.setattr("kagigata.runner.supervisor.free_disk_gb", lambda _: 1000.0)
    config = Config.model_validate({"resources": {"allow_busy_gpus": True}})
    row = PpiRow(2, "r", Path("unused.pdb"), replicas=2)
    directory = tmp_path / "rows" / row.row_id
    jobs = [
        MDJob("r", 0, i, 100.0, 123 + i, directory / "md" / "pose_0" / f"rep_{i}") for i in range(2)
    ]
    coverage = directory / "exports" / COVERAGE_NAME
    atomic_write_json(
        coverage,
        {
            "runs": {job.job_id: 10000 for job in jobs},
            "segments": {job.job_id: [{"path": "traj.000.xtc"}] for job in jobs},
        },
    )
    for job in jobs:
        job.write_state(state="done", completed_ns=100.0, made_from=md_made_from(config))
        reduced = job.job_dir / REDUCED
        reduced.write_bytes(job.job_id.encode())
        atomic_write_json(
            job.job_dir / RECORD,
            {
                "run_id": job.job_id,
                "source_count": 10000,
                "segments": [{"path": "traj.000.xtc"}],
                "sha256": sha256_of(reduced),
                "exports": {COVERAGE_NAME: sha256_of(coverage)},
                "result": {"row_id": row.row_id},
                "conditions": {**_conditions(config, row), "analysis": "47"},
            },
        )
    return config, row, directory, jobs


def _supervisor(directory: Path, config: Config, *, exit_code: int = 0) -> Supervisor:
    gpu = PooledGpu("0", 0, "GPU-test", 90.0, 0.0)
    return Supervisor(
        config,
        [gpu],
        run_dir=directory.parents[1],
        executable=[sys.executable, "-c", f"import sys; sys.exit({exit_code})", "--"],
    )


@pytest.mark.parametrize("completed", [True, False])
def test_resume_only_unfinished_attempts_after_forced_rerun(
    previous: tuple[Config, PpiRow, Path, list[MDJob]],
    monkeypatch: pytest.MonkeyPatch,
    completed: bool,
) -> None:
    config, row, directory, jobs = previous
    first, waiting = jobs
    conditions = md_made_from(config)
    before = (waiting.job_dir / RECORD).read_bytes()
    with pytest.raises(RunDirConflict, match="設定"):
        reuse_decimated(directory, config, row)
    runner = _supervisor(directory, config, exit_code=0 if completed else 130)
    classify = runner._classify

    def stop_after_first(entry: Running, code: int) -> JobState:
        result = classify(entry, code)
        if completed:
            runner._on_signal(signal.SIGTERM, None)
        return result

    monkeypatch.setattr(runner, "_classify", stop_after_first)
    assert runner.run(jobs, conditions, force=True)["stopped"]
    # 最初のジョブだけが新しい軌道を作った時点で中断。
    trajectory = first.job_dir / "traj.000.xtc"
    trajectory.write_bytes(b"current")
    first.write_state(completed_ns=100.0 if completed else 42.0)
    assert (waiting.job_dir / RECORD).read_bytes() == before
    assert not (waiting.job_dir / "previous.0").exists()
    assert waiting.read_state()["completed_ns"] == 100.0
    assert waiting.read_state()["state"] == "pending"
    assert waiting.read_state()["reset_pending"] is True
    assert reuse_decimated(directory, config, row) is None

    resumed = _supervisor(directory, config).run(jobs, conditions)
    assert resumed["done"] == ([waiting.job_id] if completed else [first.job_id, waiting.job_id])
    assert first.read_state()["attempts"] == (1 if completed else 2)
    assert trajectory.read_bytes() == b"current"
    for job in jobs:
        assert job.read_state()["reset_pending"] is False
        assert (job.job_dir / "previous.0" / REDUCED).read_bytes() == job.job_id.encode()
        assert not (job.job_dir / "previous.1").exists()
    assert _supervisor(directory, config).run(jobs, conditions)["n_skipped"] == 2


def test_interrupted_marking_has_not_launched_or_moved_anything(
    previous: tuple[Config, PpiRow, Path, list[MDJob]], monkeypatch: pytest.MonkeyPatch
) -> None:
    config, row, directory, jobs = previous
    conditions = md_made_from(config)

    def interrupt(**fields: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(jobs[-1], "write_state", interrupt)
        with pytest.raises(KeyboardInterrupt):
            _supervisor(directory, config).run(jobs, conditions, force=True)
    with pytest.raises(RunDirConflict) as error:
        reuse_decimated(directory, config, row)
    assert "--force-rerun md" in error.value.hint
    for job in jobs:
        assert not job.log_path.exists()
        assert (job.job_dir / REDUCED).read_bytes() == job.job_id.encode()
    assert _supervisor(directory, config).run(jobs, conditions, force=True)["n_done"] == 2


@pytest.mark.parametrize(
    "case", ["invalid_flag", "done", "wrong_id", "other_run", "extra", "unplanned"]
)
def test_unconfirmed_reset_never_bypasses_verification(
    previous: tuple[Config, PpiRow, Path, list[MDJob]], case: str
) -> None:
    config, row, directory, jobs = previous
    for job in jobs:
        job.write_state(state="pending", reset_pending=True)
    if case == "invalid_flag":
        jobs[0].write_state(reset_pending="false")
    elif case == "done":
        jobs[0].write_state(state="done")
    elif case == "wrong_id":
        jobs[0].write_state(job_id="other")
    elif case == "other_run":
        atomic_write_json(jobs[0].job_dir / RECORD, {"run_id": jobs[1].job_id})
    elif case == "extra":
        path = jobs[0].job_dir.parent / "rep_2"
        atomic_write_json(
            path / "job.json",
            {"state": "pending", "reset_pending": True, "job_id": "r/pose_0/rep_2"},
        )
        (path / REDUCED).write_bytes(b"unexpected")
    else:
        row = PpiRow(2, "r", row.pdb_path, replicas=1)
    before = {job.state_path: read_json(job.state_path) for job in jobs}
    with pytest.raises(RunDirConflict):
        reuse_decimated(directory, config, row)
    assert all(read_json(path) == state for path, state in before.items())


@pytest.mark.parametrize("case", ["disk", "mps", "stop"])
def test_force_checks_first_dispatch_before_marking_any_job(
    previous: tuple[Config, PpiRow, Path, list[MDJob]], monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    config, _, directory, jobs = previous
    if case == "mps":
        config = Config.model_validate({"resources": {"allow_busy_gpus": True, "mps": True}})
        monkeypatch.delenv("KAGIGATA_SKIP_MPS_CHECK", raising=False)
        monkeypatch.setattr(
            "kagigata.runner.supervisor.mps_daemon_reachable", lambda _: (False, "off")
        )
    elif case == "disk":
        monkeypatch.setattr("kagigata.runner.supervisor.free_disk_gb", lambda _: 0.0)
    before = {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    runner = _supervisor(directory, config)
    if case == "stop":
        runner.deadline = 0
        assert runner.run(jobs, md_made_from(config), force=True)["stopped"]
    else:
        with pytest.raises(ResourceRefused):
            runner.run(jobs, md_made_from(config), force=True)
    assert {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()} == before
