"""`kagigata status` の契約。

**核心は「何も書かない」こと。** これは見張るための口で、走っている run に並べて
何度でも呼ばれる。書くと、見張るだけの呼び出しが run を壊し得る。ロックも取らない
（取ると `run` がロック衝突で止まる）。

もう 1 つ守るのは、**`kill -9` されたジョブを「走っている」と報告しないこと**。
`job.json` には `running` と書き残されるので、pid の生死を見ないと、エージェントが
いつまでも待つ。

GPU も MD も要らない。
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kagigata.config.schema import Config
from kagigata.files import atomic_write_json
from kagigata.runner.rundir import RunDir
from kagigata.runner.status import estimate_remaining, status_report
from kagigata.runner.supervisor import JobState


def snapshot(root: Path) -> dict[str, tuple[int, int]]:
    """ディレクトリの中身（パス → (大きさ, mtime_ns)）。"""
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def make_run(tmp_path: Path, jobs: list[dict[str, object]]) -> RunDir:
    """ジョブの `job.json` だけを置いた run ディレクトリ。"""
    run_dir = RunDir.create(tmp_path / "run")
    run_dir.prepare()
    run_dir.write_resolved_config(Config(resources={"gpu_ids": "6,7"}))  # type: ignore[arg-type]
    for state in jobs:
        row_id = str(state.pop("row_id", "row1"))
        pose = int(state.pop("pose", 0))  # type: ignore[arg-type]
        replica = int(state.pop("replica", 0))  # type: ignore[arg-type]
        directory = run_dir.md_dir(row_id, pose, replica)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"job_id": f"{row_id}/pose_{pose}/rep_{replica}", **state}
        atomic_write_json(directory / "job.json", payload)
    # ロックは取らない状態にしておく（`status` が取らないことを見るため）。
    return run_dir


# --------------------------------------------------------------------------
# 何も書かない
# --------------------------------------------------------------------------
def test_status_writes_nothing(tmp_path: Path) -> None:
    """**最重要。** 見張るだけの呼び出しが run を変えないこと。"""
    run_dir = make_run(
        tmp_path,
        [
            {"state": str(JobState.DONE), "completed_ns": 20.0, "target_ns": 20.0},
            {"replica": 1, "state": str(JobState.PENDING), "target_ns": 20.0},
        ],
    )
    before = snapshot(run_dir.path)
    status_report(run_dir.path)
    status_report(run_dir.path)  # 何度呼んでも同じ
    assert snapshot(run_dir.path) == before


def test_status_does_not_take_the_lock(tmp_path: Path) -> None:
    """ロックを取らないこと。取ると `run` がロック衝突で止まる。"""
    run_dir = make_run(tmp_path, [{"state": str(JobState.PENDING), "target_ns": 20.0}])
    status_report(run_dir.path)
    assert not (run_dir.path / ".lock").exists()
    # ロックが取れること自体で確かめる（status が握っていたら失敗する）。
    run_dir.acquire()
    run_dir.release()


# --------------------------------------------------------------------------
# kill -9 されたジョブ
# --------------------------------------------------------------------------
def test_a_running_job_whose_pid_is_gone_is_marked(tmp_path: Path) -> None:
    """**`kill -9` されたジョブを「走っている」と言わないこと。**

    `job.json` には `running` と書き残される。pid の生死を見ないと、
    エージェントは終わらない run を待ち続ける。
    """
    dead_pid = 2**22  # 存在しない pid
    run_dir = make_run(
        tmp_path,
        [
            {
                "state": str(JobState.RUNNING),
                "pid": dead_pid,
                "completed_ns": 3.0,
                "target_ns": 20.0,
                "updated_at": 1.0,
            }
        ],
    )
    report = status_report(run_dir.path)
    (job,) = report["jobs"]
    assert job["state"] == str(JobState.RUNNING)
    assert job["pid_alive"] is False
    assert "再投入" in str(job["note"])


def test_a_running_job_with_a_live_pid_is_not_marked(tmp_path: Path) -> None:
    """生きているジョブに印を付けないこと（偽の警告を出さない）。"""
    import time

    run_dir = make_run(
        tmp_path,
        [
            {
                "state": str(JobState.RUNNING),
                "pid": os.getpid(),
                "completed_ns": 3.0,
                "target_ns": 20.0,
                "updated_at": time.time(),
            }
        ],
    )
    (job,) = status_report(run_dir.path)["jobs"]
    assert job["pid_alive"] is True
    assert "note" not in job


# --------------------------------------------------------------------------
# 壊れていても答える
# --------------------------------------------------------------------------
def test_missing_run_directory_gets_a_hint_not_a_crash(tmp_path: Path) -> None:
    report = status_report(tmp_path / "nope")
    assert report["exists"] is False
    assert report["hint"]


def test_an_unreadable_job_json_does_not_break_the_report(tmp_path: Path) -> None:
    """**壊れた run を調べる手段そのものを失わないこと。**"""
    run_dir = make_run(tmp_path, [{"state": str(JobState.DONE), "target_ns": 20.0}])
    broken = run_dir.md_dir("row1", 0, 1)
    broken.mkdir(parents=True, exist_ok=True)
    (broken / "job.json").write_text("{これは JSON ではない", encoding="utf-8")

    report = status_report(run_dir.path)
    states = {job["state"] for job in report["jobs"]}
    assert "unreadable" in states
    assert report["n_jobs"] == 2


def test_report_survives_an_unreadable_config(tmp_path: Path) -> None:
    """設定が読めなくても ETA 以外は返すこと。"""
    run_dir = make_run(tmp_path, [{"state": str(JobState.PENDING), "target_ns": 20.0}])
    run_dir.config_path.write_text("::: not yaml :::\n\t- [", encoding="utf-8")
    report = status_report(run_dir.path)
    assert report["exists"] is True
    assert report["n_jobs"] == 1
    assert "eta" not in report


# --------------------------------------------------------------------------
# ETA
# --------------------------------------------------------------------------
def test_eta_counts_equilibration_only_for_jobs_that_have_not_started() -> None:
    """平衡化は 1 ジョブ 1 回。始まっているジョブに二重に数えないこと。"""
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    fresh = estimate_remaining(
        [{"state": str(JobState.PENDING), "target_ns": 10.0, "completed_ns": 0.0}], config, 1
    )
    midway = estimate_remaining(
        [{"state": str(JobState.RUNNING), "target_ns": 10.0, "completed_ns": 5.0}], config, 1
    )
    assert fresh["remaining_ns"] > 10.0, "平衡化を数えていない"
    assert midway["remaining_ns"] == pytest.approx(5.0), "始まったジョブに平衡化を足している"


def test_eta_ignores_finished_jobs() -> None:
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    estimate = estimate_remaining(
        [{"state": str(JobState.DONE), "target_ns": 20.0, "completed_ns": 20.0}], config, 2
    )
    assert estimate["remaining_ns"] == 0.0
    assert estimate["estimated_hours"] == 0.0


def test_eta_states_what_it_assumed() -> None:
    """**仮定を併記すること。** 数字だけでは利用者が検算できない。"""
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    assumed = estimate_remaining(
        [{"state": str(JobState.PENDING), "target_ns": 20.0, "completed_ns": 0.0}], config, 2
    )["assumed"]
    assert assumed["backend"] == config.md.backend
    assert assumed["n_gpus"] == 2
    assert assumed["ns_per_day_per_gpu"] > 0
    assert assumed["system_atoms"] > 0


# --------------------------------------------------------------------------
# CLI から
# --------------------------------------------------------------------------
def test_cli_status_emits_one_json_object(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    from kagigata.cli import main

    run_dir = make_run(tmp_path, [{"state": str(JobState.DONE), "target_ns": 20.0}])
    code = main(["status", "--output", str(run_dir.path)])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)  # 1 個だけなのでこれが通る
    assert payload["ok"] is True
    assert payload["n_jobs"] == 1


def test_locked_is_true_while_a_run_holds_the_directory(tmp_path: Path) -> None:
    """**退行テスト。** `locked` が走行中に true になること。

    実測で踏んだ: `status` は `.lock` の存在を見ていたが、ロックの名前は
    `.kagigata.lock` なので**常に false だった**（2 ジョブが走っている run で
    `locked: false` と報告された）。

    ファイルの存在でも足りない — `kill -9` のあとも残るので、`flock` の
    持ち主が居るかを見る必要がある。
    """
    from kagigata.runner.rundir import RunDir
    from kagigata.runner.status import status_report

    directory = RunDir.create(tmp_path / "out")
    directory.prepare()
    assert status_report(directory.path)["locked"] is False, "誰も持っていないのに true"

    with directory:
        assert status_report(directory.path)["locked"] is True, "持っているのに false"

    # 外したら false に戻る。ロックファイル自体は残っていてよい。
    assert status_report(directory.path)["locked"] is False


def test_status_surfaces_a_pending_cancel_request(tmp_path: Path) -> None:
    """**中断が要求されていることを出す。**

    要求してから実際に止まるまでには猶予 120 秒かかる。その間 `status` が
    何も言わないと、呼び側は「効いていない」と判断して SIGKILL に走りうる —
    それは会計外のフレームを残す経路である。
    """
    from kagigata.runner.rundir import RunDir
    from kagigata.runner.status import status_report
    from kagigata.runner.supervisor import CANCEL_NAME

    directory = RunDir.create(tmp_path / "out")
    directory.prepare()
    assert "cancel_requested_seconds_ago" not in status_report(directory.path)

    (directory.path / CANCEL_NAME).write_text('{"requested_at": 0}', encoding="utf-8")
    report = status_report(directory.path)
    assert report["cancel_requested_seconds_ago"] > 0
    assert "kill -9" in report["cancel_note"], "何をしてはいけないかを言っていない"
