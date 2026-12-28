"""実行入口から CPU 配置・ドッキングの並列数・出力先ディスクの制約を検める。"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kagigata import jsonio
from kagigata.cli import main
from kagigata.config.schema import Config
from kagigata.errors import ErrorCode, ExitCode, ResourceRefused
from kagigata.inputs.rows import PpiRow, SmallMoleculeRow
from kagigata.runner import docking, pipeline, resources
from kagigata.runner.jobs import MDJob, md_made_from
from kagigata.runner.plan import build_plan
from kagigata.runner.rundir import RunDir

DATA = Path(__file__).parents[1] / "data" / "complex_touching.pdb"


def _args(tmp_path: Path, mode: str, limits: str) -> list[str]:
    source = tmp_path / "in.csv"
    source.write_text(f"ID,PDB,LIGAND_CHAINS\nr,{DATA},B\n")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(limits)
    return [
        "--mode",
        mode,
        "--input",
        str(source),
        "--output",
        str(tmp_path / "out"),
        "--config",
        str(cfg),
    ]


@pytest.mark.parametrize("mode", ["ppi", "snapshot"])
@pytest.mark.parametrize("reason", ["budget", "free"])
def test_disk_limit_precedes_run_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    reason: str,
) -> None:
    checked: list[Path] = []
    monkeypatch.setattr(resources, "free_disk_gb", lambda path: checked.append(path) or 0.0)
    monkeypatch.setattr("kagigata.cli.resolve_pool", lambda *a, **kw: [SimpleNamespace(uuid="gpu")])
    budget = "0.000001" if reason == "budget" else "100"
    args = _args(tmp_path, mode, f"retention:\n  max_project_gb: {budget}\n")
    assert main(["run", *args]) == ExitCode.RESOURCE
    root = tmp_path / "out"
    err = capsys.readouterr().err
    if reason == "free":
        assert checked == [root]
        assert ErrorCode.DISK_SPACE_LOW in err
    else:
        assert ErrorCode.DISK_BUDGET_EXCEEDED in err
    for name in ("manifest.json", "resolved_config.yaml", "rows", "plan.json"):
        assert not (root / name).exists()
    jsonio.reset_for_tests()
    assert main(["run", *args, "--dry-run"]) == ExitCode.OK


def test_validate_disk_uses_nearest_existing_output_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checked: list[Path] = []
    monkeypatch.setattr(
        "kagigata.inputs.checks.free_disk_gb", lambda path: checked.append(path) or 20.001
    )
    args = _args(tmp_path, "snapshot", "retention:\n  min_free_gb: 20.0\n")
    assert main(["validate", *args, "--check-disk", "--strict"]) == ExitCode.USAGE
    assert checked == [tmp_path.resolve()]
    assert not (tmp_path / "out").exists()


def test_budget_counts_previous_attempts_without_recounting_completed_job(tmp_path: Path) -> None:
    row = PpiRow(2, "r", DATA)
    cfg = Config(retention={"max_project_gb": 0.003, "min_free_gb": 0.001})
    plan = build_plan([row], cfg, "ppi", [])
    root = RunDir(tmp_path)
    d = root.md_dir("r", 0, 0)
    d.mkdir(parents=True)
    job = MDJob("r", 0, 0, 1, 0, d)
    job.write_state(state="done", made_from=md_made_from(cfg))
    resources.check_run_disk(root, cfg, plan, force=False)
    with pytest.raises(ResourceRefused):
        resources.check_run_disk(root, cfg, plan, force=True)
    (d / "previous.1").mkdir()
    with (d / "previous.1" / "traj.000.xtc").open("wb") as handle:
        handle.truncate(4 * 1024**2)
    with pytest.raises(ResourceRefused):
        resources.check_run_disk(root, cfg, plan, force=False)


def test_numa_intersects_allowed_cpus_before_pinning_child(monkeypatch: pytest.MonkeyPatch) -> None:
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    seen = []
    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
        nvmlDeviceGetCpuAffinity=lambda uuid, n: seen.append((uuid, n)) or [0b110, 0b10],
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {2, 7, bits + 1}, raising=False)
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda pid, cpus: seen.append((pid, cpus)), raising=False
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-example")
    resources.pin_md_process()
    assert seen == [("GPU-example", 2), (0, {2, bits + 1})]


@pytest.mark.parametrize("pin", [True, False])
def test_numa_opt_out_in_md_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: bool
) -> None:
    seen: list[int] = []
    monkeypatch.setattr(resources, "pin_md_process", lambda: seen.append(os.getpid()))
    monkeypatch.setattr("kagigata.runner.md_job.run_md_job", lambda *_: {})
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"resources:\n  numa_pin: {pin}\n")
    assert (
        main(
            [
                "stage",
                "md-run",
                "--output",
                str(tmp_path),
                "--job-id",
                "r/pose_0/rep_0",
                "--config",
                str(cfg),
            ]
        )
        == ExitCode.OK
    )
    assert seen == ([os.getpid()] if pin else [])


@pytest.mark.parametrize(
    ("available", "workers", "threads"), [(2, 1, 1), (11, 1, 4), (18, 2, 4), (100, 5, 4)]
)
def test_automatic_docking_budget_uses_half_the_cpuset(
    monkeypatch: pytest.MonkeyPatch, available: int, workers: int, threads: int
) -> None:
    cfg = Config()
    monkeypatch.setattr(docking, "_available_cpus", lambda: available)
    rows = [SmallMoleculeRow(i, f"r{i}", DATA) for i in range(5)]
    plan = build_plan(rows, cfg, "small-molecule", [])
    assert plan.docking is not None
    assert plan.to_payload()["docking"] == {
        "engine": "vina",
        "workers": workers,
        "threads_per_worker": threads,
        "cpu_budget": available // 2,
    }
    assert plan.docking.effective_config(cfg).docking.threads_per_worker == threads
    assert cfg.docking.threads_per_worker == 4


def _worker_sample(row: SmallMoleculeRow, config: Config, path: Path) -> Any:
    """spawn されたプロセスで親から隔離された環境を記録する。"""
    if row.row_id == "bad":
        return {"code": ErrorCode.NO_STABLE_POSE, "message": "empty", "hint": "check"}
    return [
        (
            row.row_id,
            os.getpid(),
            os.environ["OPENMM_CPU_THREADS"],
            os.environ["CUDA_VISIBLE_DEVICES"],
        )
    ]


def test_spawn_batch_is_bounded_and_preserves_row_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docking, "_prepare", _worker_sample)
    rows = [SmallMoleculeRow(i, name, DATA) for i, name in enumerate(("a", "bad", "c"))]
    cfg = Config(docking={"workers": 2, "threads_per_worker": 2, "cpu_budget": 4})
    batch = docking.DockingBatches(
        rows, cfg, RunDir(tmp_path), force=False, should_stop=lambda: False
    )
    row_id, pid, threads, visible = batch.poses(rows[0])[0]
    assert (row_id, threads, visible) == ("a", "2", "")
    assert pid != os.getpid()
    assert list(batch.prepared) == ["bad"]
    with pytest.raises(pipeline.PipelineError) as error:
        batch.poses(rows[1])
    assert error.value.code == ErrorCode.NO_STABLE_POSE
    assert batch.poses(rows[2])[0][0] == "c"


def test_reused_row_bypasses_docking_and_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    row = SmallMoleculeRow(2, "a", DATA)
    monkeypatch.setattr(pipeline, "reuse_decimated", lambda *a: {"row_id": "a", "reused": True})
    monkeypatch.setattr(docking.DockingBatches, "poses", lambda *a: pytest.fail("再調製した"))
    payload, code = pipeline.run_pipeline(
        [row], Config(), RunDir(tmp_path), "small-molecule", [], made_from={}
    )
    assert code == ExitCode.OK
    assert payload["rows"] == [{"row_id": "a", "reused": True}]


@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
def test_rank_does_not_accept_non_finite_weights(tmp_path: Path, value: str) -> None:
    assert (
        main(["rank", "--output", str(tmp_path), "--weights", f"occupancy={value}"])
        == ExitCode.USAGE
    )


@pytest.mark.parametrize(("cli_keep", "expected"), [(None, "analysis"), ("all", "all")])
def test_yaml_keep_and_cli_override_are_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_keep: str | None, expected: str
) -> None:
    args = _args(tmp_path, "ppi", "output:\n  keep: analysis\nretention:\n  min_free_gb: 0.01\n")
    if cli_keep:
        args.extend(["--keep", cli_keep])
    monkeypatch.setattr("kagigata.cli.resolve_pool", lambda *a, **kw: [SimpleNamespace(uuid="gpu")])
    monkeypatch.setattr(
        pipeline, "run_pipeline", lambda *a, **kw: ({"rows": [{"row_id": "r"}]}, ExitCode.OK)
    )
    seen = []
    monkeypatch.setattr(
        "kagigata.runner.postrun.collect_garbage_for_rows",
        lambda directory, level, row_ids: seen.append((level, row_ids)),
    )
    assert main(["run", *args, "--allow-busy-gpus"]) == ExitCode.OK
    from kagigata.runner.manifest import Manifest

    manifest = Manifest.load(tmp_path / "out")
    assert manifest and manifest.allowed_busy_gpus
    assert seen == [(expected, ["r"])]
