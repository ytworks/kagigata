"""間引きは完全な確定結果だけに限定し、復元できない時刻を補わない。"""

from pathlib import Path

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.errors import ExitCode, RunDirConflict
from kagigata.files import atomic_write_json, quarantine_attempt, read_json
from kagigata.io.frames import (
    COVERAGE_NAME,
    FRAMES_NAME,
    segment_identity,
    write_coverage,
    write_frames,
)
from kagigata.runner.decimation import (
    RECORD,
    REDUCED,
    decimate_after_success,
    require_originals,
    reuse_decimated,
)
from kagigata.runner.retention import PostRunError, collect_garbage


@pytest.fixture
def prepared(tmp_path):
    pytest.importorskip("mdtraj")
    from mdtraj.formats import XTCTrajectoryFile

    row = tmp_path / "rows" / "r"
    job = row / "md" / "pose_0" / "rep_0"
    job.mkdir(parents=True)
    config = Config.model_validate({"retention": {"decimate_after_analysis": True}})
    run = "r/pose_0/rep_0"
    count = 24
    atomic_write_json(job / "job.json", {"state": "done", "completed_ns": 0.24, "target_ns": 0.24})
    paths = []
    for i, (a, b) in enumerate([(0, 7), (7, count)]):
        p = job / f"traj.{i:03}.xtc"
        paths.append(p)
        with XTCTrajectoryFile(str(p), "w") as writer:
            ids = np.arange(a, b)
            writer.write(
                np.repeat(ids[:, None, None], 36, axis=1).reshape(-1, 12, 3).astype("f"),
                time=110.0 + 10 * ids,
                step=25 * ids,
                box=np.tile(np.eye(3), (len(ids), 1, 1)).astype("f"),
            )
    out = row / "exports"
    out.mkdir()
    frames = write_frames(out / FRAMES_NAME, [{"run_id": run, "frame": i} for i in range(count)])
    write_coverage(
        out / COVERAGE_NAME,
        {run: count},
        {run: [segment_identity(p, row) for p in paths]},
        sampling={
            run: {
                "source_count": count,
                "source_indices": list(range(count)),
                "stride": 1,
                "source_interval_ps": 10,
                "effective_interval_ps": 10,
            }
        },
    )
    (out / "provenance.json").write_text("{}")
    (out / "pharmacophores.csv").write_text("columns")
    payload = {
        "mode": "ppi",
        "n_rows": 1,
        "rows": [
            {
                "row_id": "r",
                "n_runs_analyzed": 1,
                "outputs": {
                    "frames": str(frames),
                    "provenance": str(out / "provenance.json"),
                    "pharmacophores_csv": str(out / "pharmacophores.csv"),
                },
            }
        ],
    }
    return config, payload, row, job, paths


def test_decimated_reuse_compares_effective_pose_count(tmp_path, prepared):
    from dataclasses import replace

    from kagigata.inputs.rows import SmallMoleculeRow

    config, payload, row, job, _ = prepared
    payload["mode"] = "small-molecule"
    request = SmallMoleculeRow(2, "r", tmp_path / "r.pdb", n_poses=1)
    decimate_after_success(tmp_path, config, payload, ExitCode.OK, fresh=True, rows=[request])
    assert read_json(job / RECORD)["conditions"]["config"]["docking"]["top_n"] == 1
    other = Config.model_validate({"docking": {"top_n": 3, "workers": 2}})
    assert reuse_decimated(row, other, request)["reused"]
    with pytest.raises(RunDirConflict):
        reuse_decimated(row, other, replace(request, n_poses=2))


def test_decimated_data_survives_rejected_analysis_upgrade(tmp_path, prepared):
    config, payload, row, job, _ = prepared
    decimate_after_success(tmp_path, config, payload, ExitCode.OK, fresh=True)
    cached = read_json(job / RECORD)
    cached["conditions"]["analysis"] = "47"
    cached["conditions"]["config"]["docking"] = config.docking.model_dump(mode="json")
    atomic_write_json(job / RECORD, cached)
    files = [job / REDUCED, job / RECORD, job / "job.json", *(row / "exports").glob("*")]
    before = {path: path.read_bytes() for path in files}
    with pytest.raises(RunDirConflict) as error:
        reuse_decimated(row, config)
    assert "--force-rerun md" in error.value.hint
    assert {path: path.read_bytes() for path in files} == before


def test_decimation_respects_boundaries_and_resume(tmp_path, prepared):
    from mdtraj.formats import XTCTrajectoryFile

    config, payload, row, job, paths = prepared
    decimate_after_success(tmp_path, config, payload, ExitCode.OK, fresh=True)
    assert not any(p.exists() for p in paths)
    info = read_json(job / RECORD)
    assert info["source_indices"] == [0, 10, 20]
    assert info["effective_interval_ps"] == 100
    with XTCTrajectoryFile(str(job / REDUCED), "r") as reader:
        xyz, times, steps, box = reader.read()
    np.testing.assert_allclose(times, [110, 210, 310])
    np.testing.assert_allclose(steps, [0, 250, 500])
    np.testing.assert_allclose(xyz[:, 0, 0], [0, 10, 20])
    np.testing.assert_allclose(box[:, 2, 2], 1)
    assert reuse_decimated(row, Config())["reused"]
    assert reuse_decimated(row, Config.model_validate({"docking": {"workers": 2}}))["reused"]
    with pytest.raises(RunDirConflict):
        reuse_decimated(row, Config.model_validate({"docking": {"scoring": "vinardo"}}))
    with pytest.raises(RunDirConflict, match="保存間隔"):
        require_originals(job)
    with pytest.raises(RunDirConflict):
        reuse_decimated(row, Config(seed=10))
    assert collect_garbage(tmp_path, "results", dry_run=True)["n_files"] == 1
    assert (job / REDUCED).is_file()
    (row / "exports" / "pharmacophores.csv").write_text("changed")
    with pytest.raises(RunDirConflict):
        reuse_decimated(row, config)
    collect_garbage(tmp_path, "results")
    assert not (job / REDUCED).exists()
    with pytest.raises(RunDirConflict):
        require_originals(job)


@pytest.mark.parametrize("case", ["prior", "default", "partial", "all", "stride", "snapshot"])
def test_never_decimate_implicitly(tmp_path, prepared, case):
    _, payload, _, job, paths = prepared
    overrides = {
        "retention": {"decimate_after_analysis": case != "default"},
        "output": {"keep": "all" if case == "all" else "analysis"},
        "analysis": {"stride": 2 if case == "stride" else 1},
    }
    if case == "stride":
        with pytest.raises(ValueError, match="stride"):
            Config.model_validate(overrides)
        assert all(p.exists() for p in paths)
        return
    if case == "snapshot":
        payload["mode"] = "snapshot"
    decimate_after_success(
        tmp_path,
        Config.model_validate(overrides),
        payload,
        ExitCode.PARTIAL if case == "partial" else ExitCode.OK,
        fresh=case != "prior",
    )
    assert all(p.exists() for p in paths)
    assert not (job / REDUCED).exists()


@pytest.mark.parametrize("case", ["missing", "replacement", "during_publish"])
def test_no_original_lost_before_commit(tmp_path, monkeypatch, prepared, case):
    config, payload, row, job, paths = prepared
    if case == "missing":
        (row / "exports" / COVERAGE_NAME).unlink()
    elif case == "replacement":
        paths[0].write_bytes(b"changed")
    else:

        def fail(*args):
            raise OSError("out of space")

        monkeypatch.setattr("kagigata.runner.decimation.atomic_write_json", fail)
    with pytest.raises(PostRunError):
        decimate_after_success(tmp_path, config, payload, ExitCode.OK, fresh=True)
    assert all(p.exists() for p in paths)
    assert not (job / RECORD).exists()
    require_originals(job)


def test_interrupted_deletion_never_reuses_only_tail(tmp_path, monkeypatch, prepared):
    config, payload, row, job, paths = prepared
    unlink = Path.unlink

    def stop(path, *args, **kw):
        if path == paths[-1]:
            raise KeyboardInterrupt
        unlink(path, *args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", stop)
        with pytest.raises(KeyboardInterrupt):
            decimate_after_success(tmp_path, config, payload, ExitCode.OK, fresh=True)
    assert [p.exists() for p in paths] == [False, True]
    assert (job / REDUCED).is_file()
    assert reuse_decimated(row, config)["reused"]
    with pytest.raises(RunDirConflict):
        require_originals(job)
    saved = quarantine_attempt(job)
    assert (saved / RECORD).exists() and (saved / REDUCED).exists()
    assert reuse_decimated(row, config) is None


def test_gc_rejects_changed_reduced(tmp_path, prepared):
    config, payload, _, job, _ = prepared
    decimate_after_success(tmp_path, config, payload, ExitCode.OK, fresh=True)
    (job / REDUCED).write_bytes(b"another generation")
    with pytest.raises(PostRunError):
        collect_garbage(tmp_path, "results")
    assert (job / REDUCED).exists()


def test_legacy_coverage_readable_but_never_authorizes_deletion(tmp_path, prepared):
    from kagigata.config.load import recorded_config_from
    from kagigata.runner.md_job import _analysis_covers

    _, _, row, job, paths = prepared
    config = recorded_config_from(
        {"retention": {"decimate_after_analysis": True}, "analysis": {"stride": 3}}, source="legacy"
    )
    assert not config.retention.decimate_after_analysis
    coverage_file = row / "exports" / COVERAGE_NAME
    coverage = read_json(coverage_file)
    coverage["format"] = 9
    del coverage["sampling"]
    atomic_write_json(coverage_file, coverage)
    assert _analysis_covers(job, 24)
    with pytest.raises(PostRunError, match="形式が古い"):
        collect_garbage(tmp_path, "results")
    assert all(p.exists() for p in paths)
