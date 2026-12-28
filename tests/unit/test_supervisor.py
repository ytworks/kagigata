"""MD ジョブのディスパッチ。

**GPU も MD も使わない。** 偽のジョブ（短いシェルコマンド）をスロットに流して、
スーパーバイザの振る舞いだけを見る。これがハウスルールのテスト方針（判定が
テスト対象のコードだけに依存する）に沿う形。

守るのは4つ。

1. **完了したジョブを飛ばす。** ただし設定が変わっていたら走らせる。
2. **pid が消えたジョブを再投入する。** `kill -9` からの復帰経路。
3. **GPU は UUID で渡す。** インデックスはコンテナ境界で意味が変わる。
4. **ログをジョブごとに分ける。** 並列のマージログは解析不能。
"""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from kagigata.config.schema import Config
from kagigata.errors import ExitCode, ResourceRefused
from kagigata.gpu import PooledGpu
from kagigata.runner.supervisor import (
    HEARTBEAT_STALE_SECONDS,
    JobState,
    MDJob,
    Supervisor,
    build_slots,
    needs_running,
)


@pytest.fixture(autouse=True)
def _available_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    # GPU と同じく、偽ジョブのディスク判定もテスト機の空き容量に依存させない。
    monkeypatch.setattr("kagigata.runner.supervisor.free_disk_gb", lambda _: 100.0)


def gpu(config_id: str, index: int = 0) -> PooledGpu:
    return PooledGpu(
        config_id=config_id,
        cuda_index=index,
        uuid=f"GPU-{config_id}0000-0000-0000-0000-000000000000",
        free_vram_gb=90.0,
        utilization_pct=0.0,
    )


def job(tmp_path: Path, name: str = "L1", pose: int = 0, replica: int = 0) -> MDJob:
    return MDJob(
        row_id=name,
        pose=pose,
        replica=replica,
        target_ns=20.0,
        seed=1234,
        job_dir=tmp_path / "rows" / name / "md" / f"pose_{pose}" / f"rep_{replica}",
    )


def supervisor(tmp_path: Path, pool: list[PooledGpu], **overrides: object) -> Supervisor:
    """偽のジョブを走らせるスーパーバイザ。"""
    config = Config(resources={"gpu_ids": "0", **overrides})  # type: ignore[arg-type]
    return Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        # 実際の MD ではなく、環境変数を書き出して即終了する偽ジョブ。
        executable=[
            sys.executable,
            "-c",
            "import os,sys;"
            "sys.stdout.write(os.environ.get('CUDA_VISIBLE_DEVICES','none'));"
            "sys.exit(0)",
            "--",
        ],
    )


# --------------------------------------------------------------------------
# スロット
# --------------------------------------------------------------------------
def test_slots_are_gpus_times_jobs_per_gpu() -> None:
    slots = build_slots([gpu("6"), gpu("7", 1)], jobs_per_gpu=2)
    assert len(slots) == 4
    assert len({slot.label for slot in slots}) == 4, "ラベルが衝突している"


def test_one_job_per_gpu_by_default() -> None:
    assert len(build_slots([gpu("6"), gpu("7", 1)], jobs_per_gpu=1)) == 2


# --------------------------------------------------------------------------
# 再開の判定
# --------------------------------------------------------------------------
def test_a_fresh_job_runs(tmp_path: Path) -> None:
    should, _reason = needs_running(job(tmp_path), {"md": {"ns": 20.0}})
    assert should


def test_a_done_job_with_the_same_settings_is_skipped(tmp_path: Path) -> None:
    made_from = {"md": {"ns": 20.0}}
    target = job(tmp_path)
    target.job_dir.mkdir(parents=True)
    target.write_state(state=str(JobState.DONE), made_from=made_from)

    should, reason = needs_running(target, made_from)
    assert not should
    assert "一致" in reason


def test_a_done_job_runs_again_when_settings_change(tmp_path: Path) -> None:
    """**設定が変わったら走らせる。** mtime ではなく内容で判定する。"""
    target = job(tmp_path)
    target.job_dir.mkdir(parents=True)
    target.write_state(state=str(JobState.DONE), made_from={"md": {"ns": 20.0}})

    should, reason = needs_running(target, {"md": {"ns": 50.0}})
    assert should
    assert "設定が変わった" in reason


def test_an_abandoned_job_is_requeued(tmp_path: Path) -> None:
    """**`kill -9` からの復帰経路。** pid が消えていれば再投入する。"""
    target = job(tmp_path)
    target.job_dir.mkdir(parents=True)
    # 存在しない pid を書く（大きな値を使う）
    target.write_state(state=str(JobState.RUNNING), pid=4_000_000)

    should, reason = needs_running(target, {})
    assert should
    assert "消えている" in reason


def test_a_live_job_is_left_alone(tmp_path: Path) -> None:
    """走っているジョブを二重に投入しない。"""
    target = job(tmp_path)
    target.job_dir.mkdir(parents=True)
    target.write_state(state=str(JobState.RUNNING), pid=os.getpid())

    should, reason = needs_running(target, {})
    assert not should
    assert str(os.getpid()) in reason


def test_a_stale_heartbeat_is_requeued(tmp_path: Path) -> None:
    """pid が生きていてもハートビートが古ければ見捨てられたとみなす。

    プロセスが固まった（CUDA のハングなど）場合に、永久に待たないため。
    """
    target = job(tmp_path)
    target.job_dir.mkdir(parents=True)
    target.write_state(state=str(JobState.RUNNING), pid=os.getpid())
    # 更新時刻を古くする
    state = target.read_state()
    state["updated_at"] = time.time() - HEARTBEAT_STALE_SECONDS - 10
    from kagigata.files import atomic_write_json

    atomic_write_json(target.state_path, state)

    should, _reason = needs_running(target, {})
    assert should


def test_an_interrupted_job_resumes_from_where_it_stopped(tmp_path: Path) -> None:
    target = job(tmp_path)
    target.job_dir.mkdir(parents=True)
    target.write_state(state=str(JobState.INTERRUPTED), completed_ns=7.4)

    should, reason = needs_running(target, {})
    assert should
    assert "7.4" in reason, "どこまで終わっていたかを伝えること"


def test_a_corrupt_state_file_is_requeued(tmp_path: Path) -> None:
    """半端な状態ファイルを完成品と誤認しない。"""
    target = job(tmp_path)
    target.job_dir.mkdir(parents=True)
    target.state_path.write_text("{ これは JSON ではない", encoding="utf-8")

    should, _reason = needs_running(target, {})
    assert should


# --------------------------------------------------------------------------
# 実際に流す（偽ジョブ）
# --------------------------------------------------------------------------
def test_jobs_run_and_are_marked_done(tmp_path: Path) -> None:
    jobs = [job(tmp_path, replica=index) for index in range(3)]
    result = supervisor(tmp_path, [gpu("6")]).run(jobs, {"md": {"ns": 20.0}})

    assert result["n_done"] == 3
    assert result["n_failed"] == 0
    for target in jobs:
        assert target.read_state()["state"] == str(JobState.DONE)


def test_the_gpu_uuid_is_passed_to_the_child(tmp_path: Path) -> None:
    """**UUID で渡す。** インデックスはホストとコンテナで別の意味を持つ。

    偽ジョブが `CUDA_VISIBLE_DEVICES` をログに書くので、それを読んで確かめる。
    """
    target = job(tmp_path)
    pool = [gpu("6")]
    supervisor(tmp_path, pool).run([target], {})
    log = target.log_path.read_text(encoding="utf-8")
    assert pool[0].uuid in log, f"UUID が渡っていない: {log!r}"


def test_each_job_gets_its_own_log(tmp_path: Path) -> None:
    """**並列のマージログは解析不能。** ジョブごとに分ける。"""
    jobs = [job(tmp_path, replica=index) for index in range(3)]
    supervisor(tmp_path, [gpu("6")]).run(jobs, {})
    paths = {target.log_path for target in jobs}
    assert len(paths) == 3
    for path in paths:
        assert path.exists()


def test_the_state_records_the_gpu_uuid(tmp_path: Path) -> None:
    """マニフェストに書くのは UUID。再開が別コンテナでも意味を保つため。"""
    target = job(tmp_path)
    pool = [gpu("6")]
    supervisor(tmp_path, pool).run([target], {})
    assert target.read_state()["gpu_uuid"] == pool[0].uuid


def test_attempts_are_counted(tmp_path: Path) -> None:
    target = job(tmp_path)
    runner = supervisor(tmp_path, [gpu("6")])
    runner.run([target], {})
    first = target.read_state()["attempts"]
    # 設定を変えて再投入
    runner.run([target], {"md": {"ns": 50.0}})
    assert target.read_state()["attempts"] == first + 1


def test_a_failing_job_is_recorded_with_its_log(tmp_path: Path) -> None:
    """失敗を黙って飲まない。ログの場所を返して、単体で追えるようにする。"""
    config = Config(resources={"gpu_ids": "0"})  # type: ignore[arg-type]
    runner = Supervisor(
        config,
        [gpu("6")],
        run_dir=tmp_path,
        executable=[sys.executable, "-c", "import sys;sys.exit(3)", "--"],
    )
    target = job(tmp_path)
    result = runner.run([target], {})

    assert result["n_failed"] == 1
    assert result["failed"][0]["returncode"] == 3
    assert result["failed"][0]["log"] == str(target.log_path)
    assert target.read_state()["state"] == str(JobState.FAILED)
    assert "終了コード 3" in target.read_state()["reason"]


def test_completed_jobs_are_skipped_on_a_second_run(tmp_path: Path) -> None:
    """**再開は未完了のみ再投入する。**"""
    jobs = [job(tmp_path, replica=index) for index in range(3)]
    made_from = {"md": {"ns": 20.0}}
    runner = supervisor(tmp_path, [gpu("6")])
    runner.run(jobs, made_from)

    again = runner.run(jobs, made_from)
    assert again["n_skipped"] == 3
    assert again["n_done"] == 0


def test_more_slots_let_jobs_overlap(tmp_path: Path) -> None:
    """スロットを増やせば並列に走る（偽ジョブなので時間では測らない）。"""
    runner = supervisor(tmp_path, [gpu("6"), gpu("7", 1)])
    assert len(runner.slots) == 2
    jobs = [job(tmp_path, replica=index) for index in range(4)]
    assert runner.run(jobs, {})["n_done"] == 4


# --------------------------------------------------------------------------
# 資源の見張り
# --------------------------------------------------------------------------
def test_low_disk_refuses_before_launching(tmp_path: Path) -> None:
    """**各ジョブの投入前に確かめる。** 共有ファイルシステムでは途中で尽きる。"""
    config = Config(
        resources={"gpu_ids": "0"},  # type: ignore[arg-type]
        retention={"min_free_gb": 10**9},  # 到達不能な下限
    )
    runner = Supervisor(config, [gpu("6")], run_dir=tmp_path)
    with pytest.raises(ResourceRefused) as caught:
        runner.run([job(tmp_path)], {})
    assert caught.value.exit_code == ExitCode.RESOURCE
    assert "gc" in caught.value.hint


def test_busy_gpu_refuses_at_dispatch(tmp_path: Path) -> None:
    """他ジョブは run の途中で現れる。だから投入のたびに確かめる。"""
    busy = PooledGpu(
        config_id="0",
        cuda_index=0,
        uuid="GPU-busy",
        free_vram_gb=0.5,  # 空き VRAM が下限を下回る
        utilization_pct=99.0,
    )
    config = Config(resources={"gpu_ids": "0"})  # type: ignore[arg-type]
    runner = Supervisor(config, [busy], run_dir=tmp_path)
    # NVML には触らず、プール自身の値で判定される経路を通す
    from kagigata.gpu import MachineGpu

    machine = [
        MachineGpu(
            index=0,
            uuid="GPU-busy",
            name="x",
            utilization_pct=99.0,
            memory_total_mb=97_887,
            memory_free_mb=512,
            compute_capability=(12, 0),
        )
    ]
    from kagigata.gpu import check_pool_is_free

    with pytest.raises(ResourceRefused):
        check_pool_is_free([busy], machine=machine)
    assert runner.config.resources.allow_busy_gpus is False


# --------------------------------------------------------------------------
# 中断 — 走っているジョブに実際にシグナルが届くこと
# --------------------------------------------------------------------------
def test_interrupt_actually_signals_running_jobs(tmp_path: Path) -> None:
    """**退行テスト。** 中断要求は投入を止めるだけで、走っているジョブに
    SIGTERM を送っていなかった。

    実 GPU で確かめたら、SIGINT の 42 秒後にジョブが**完走**していた
    （`md_stopping` は出るのに `md_done`）。20 ns の run だと Ctrl-C が
    20 分待ちになり、「中断してチェックポイントする」という約束が守られない。

    偽のジョブは SIGTERM を捕まえて 130 で終わる（実物と同じ作法）。
    """
    pool = [gpu("0")]
    config = Config(resources={"gpu_ids": "0", "allow_busy_gpus": True})  # type: ignore[arg-type]
    # SIGTERM を受けたら 130 で終わる。来なければ長く寝続ける。
    child = (
        "import signal,sys,time;"
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(130));"
        "sys.stderr.write('ready\\n');sys.stderr.flush();"
        "time.sleep(60)"
    )
    supervisor_under_test = Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        executable=[sys.executable, "-c", child, "--"],
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=1.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )

    # 別スレッドから中断を要求する（シグナルハンドラを経由せずに同じ状態にする）。
    import threading

    def request_stop() -> None:
        time.sleep(1.0)
        supervisor_under_test._on_signal(int(signal.SIGINT), None)

    threading.Thread(target=request_stop, daemon=True).start()

    started = time.monotonic()
    summary = supervisor_under_test.run([job], made_from={})
    elapsed = time.monotonic() - started

    assert elapsed < 20.0, f"中断に {elapsed:.1f} 秒かかった（子が走り続けている）"
    assert summary["stopped"] is True
    assert summary["n_interrupted"] == 1, summary
    assert job.read_state()["state"] == str(JobState.INTERRUPTED)


def test_a_job_that_ignores_sigterm_is_killed_after_the_grace_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """猶予を過ぎたら**プロセスグループごと** SIGKILL すること。

    これが無いと、SIGTERM を無視するジョブで run が終わらない。
    猶予は実物の 120 秒ではテストにならないので短くする。
    """
    import kagigata.runner.supervisor as module

    monkeypatch.setattr(module, "STOP_GRACE_SECONDS", 2)
    pool = [gpu("0")]
    config = Config(resources={"gpu_ids": "0", "allow_busy_gpus": True})  # type: ignore[arg-type]
    child = (
        "import signal,sys,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "sys.stderr.write('ready\\n');sys.stderr.flush();"
        "time.sleep(120)"
    )
    supervisor_under_test = Supervisor(
        config, pool, run_dir=tmp_path, executable=[sys.executable, "-c", child, "--"]
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=1.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )

    import threading

    threading.Thread(
        target=lambda: (
            time.sleep(0.5),
            supervisor_under_test._on_signal(int(signal.SIGINT), None),
        ),
        daemon=True,
    ).start()

    started = time.monotonic()
    summary = supervisor_under_test.run([job], made_from={})
    elapsed = time.monotonic() - started

    assert elapsed < 30.0, f"SIGKILL まで {elapsed:.1f} 秒かかった"
    assert summary["stopped"] is True
    # SIGKILL されたジョブは中断扱い（チェックポイントは書けていない）。
    assert summary["n_interrupted"] + summary["n_failed"] == 1, summary


def test_a_killed_supervisor_does_not_leave_orphans(tmp_path: Path) -> None:
    """**退行テスト。** スーパーバイザを `kill -9` したとき、子が孤児として
    走り続けないこと。

    実 GPU で確かめたら、親を `kill -9` した 8 秒後も 2 本の子が走り続け、
    GPU を 698 MiB ずつ掴んだままだった。`start_new_session=True` は
    「中断時にグループごと落とせる」と同時に「親が死んでも生き残る」を意味する。
    `PR_SET_PDEATHSIG` で、親が死んだ子に SIGTERM が届くようにした。

    ここではスーパーバイザ役を別プロセスに演じさせ、それを `kill -9` する。
    """
    import subprocess as sp
    import textwrap

    marker = tmp_path / "child_was_alive.txt"
    # 親役: 子を 1 つ起こして寝る。子役: SIGTERM を受けたら印を消して終わる。
    child_code = (
        "import signal,sys,time,pathlib;"
        f"p=pathlib.Path({str(marker)!r});"
        "p.write_text('alive');"
        "signal.signal(signal.SIGTERM, lambda *a: (p.unlink(missing_ok=True), sys.exit(130)));"
        "time.sleep(120)"
    )
    parent_code = textwrap.dedent(f"""
        import subprocess, sys, time
        sys.path.insert(0, {str(Path(__file__).resolve().parents[2] / "src")!r})
        from kagigata.runner.supervisor import _die_with_parent
        subprocess.Popen(
            [sys.executable, "-c", {child_code!r}],
            start_new_session=True,
            preexec_fn=_die_with_parent,
        )
        time.sleep(120)
    """)
    parent = sp.Popen([sys.executable, "-c", parent_code])
    try:
        for _ in range(100):  # 子が印を書くのを待つ
            if marker.exists():
                break
            time.sleep(0.1)
        assert marker.exists(), "子が起きていない（テストの前提が崩れている）"

        parent.kill()  # kill -9
        parent.wait(timeout=10)

        for _ in range(100):  # 子が SIGTERM を受けて片付けるのを待つ
            if not marker.exists():
                break
            time.sleep(0.1)
        assert not marker.exists(), (
            "親を kill -9 したのに子が走り続けている（孤児。GPU を掴んだままになる）"
        )
    finally:
        with contextlib.suppress(Exception):
            parent.kill()


def test_requesting_mps_without_a_daemon_is_refused(tmp_path: Path) -> None:
    """**MPS を要求してデーモンが居なければ止めること。**

    届かないと CUDA は黙って時分割に落ちる。実測ではそれが遅いだけでなく
    壊れた: 本番が支配する長さでスループットが 0.67 倍になり、
    **cuPotential が Xid 43（`CUDA_ERROR_LAUNCH_FAILED`）で 4 ジョブ同時に
    落ちた**。黙って遅くなるだけなら警告で済むが、壊れるなら止めるべき。
    """
    pool = [gpu("0")]
    config = Config(  # type: ignore[call-arg]
        resources={"gpu_ids": "0", "jobs_per_gpu": 2, "mps": True, "allow_busy_gpus": True}
    )
    supervisor_under_test = Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        executable=[sys.executable, "-c", "import sys;sys.exit(0)", "--"],
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=1.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )
    with pytest.raises(ResourceRefused) as caught:
        supervisor_under_test.run([job], made_from={})
    assert "MPS" in str(caught.value)
    assert "nvidia-cuda-mps-control" in caught.value.hint


def test_mps_with_a_reachable_daemon_proceeds(tmp_path: Path) -> None:
    """デーモンが居れば止めないこと（偽の拒否を出さない）。"""
    pipe = tmp_path / "mps"
    pipe.mkdir()
    (pipe / "control").write_text("")  # デーモンが作るソケットに見立てる

    pool = [gpu("0")]
    config = Config(  # type: ignore[call-arg]
        resources={"gpu_ids": "0", "jobs_per_gpu": 2, "mps": True, "allow_busy_gpus": True}
    )
    supervisor_under_test = Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        executable=[sys.executable, "-c", "import sys;sys.exit(0)", "--"],
    )
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = str(pipe)
    try:
        job = MDJob(
            row_id="row1",
            pose=0,
            replica=0,
            target_ns=1.0,
            seed=1,
            job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
        )
        summary = supervisor_under_test.run([job], made_from={})
        assert summary["n_done"] == 1, summary
    finally:
        os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)


# --------------------------------------------------------------------------
# cancel — run ディレクトリ経由の中断要求
# --------------------------------------------------------------------------
def test_a_cancel_request_file_stops_the_supervisor(tmp_path: Path) -> None:
    """**pid では中断できなかったので、run ディレクトリを媒体にする。**

    最初はロック `.kagigata.lock` に書かれた pid へ SIGINT を送る実装にしたが、
    実測で動かなかった:

        走っている run のロック          pid 1
        別コンテナから呼んだ cancel      os.getpid() == 1
        → 「自分自身を中断しようとしている」と誤認して拒否

    ロックが記録しているのは**コンテナの名前空間の pid** で、別のコンテナから
    見ると別のプロセスを指す。計画が GPU について指摘した問題（インデックスは
    ホストとコンテナで別の意味を持つ）と同型なので、対処も同型 —
    両者が共有している run ディレクトリを媒体にする。

    ここでは目印を先に置いておき、スーパーバイザが投入ループで見て
    自分の停止手順に入ることを確かめる。
    """
    from kagigata.runner.supervisor import CANCEL_NAME

    pool = [gpu("0")]
    config = Config(resources={"gpu_ids": "0", "allow_busy_gpus": True})  # type: ignore[arg-type]
    child = (
        "import signal,sys,time;"
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(130));"
        "sys.stderr.write('ready\\n');sys.stderr.flush();"
        "time.sleep(60)"
    )
    supervisor_under_test = Supervisor(
        config, pool, run_dir=tmp_path, executable=[sys.executable, "-c", child, "--"]
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=1.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )

    # **目印を置いてから走らせる。** シグナルを一切使わない経路であることが要点。
    (tmp_path / CANCEL_NAME).write_text('{"requested_at": 0}', encoding="utf-8")

    started = time.monotonic()
    summary = supervisor_under_test.run([job], made_from={})
    elapsed = time.monotonic() - started

    assert summary["stopped"] is True, "中断要求のファイルを見ていない"
    assert elapsed < 20.0, f"中断に {elapsed:.1f} 秒かかった"


def test_a_stale_cancel_request_is_cleared_before_resuming(tmp_path: Path) -> None:
    """**残った目印を消さないと、再開した run が即座に中断される。**

    目印は run ディレクトリに残るので、`run` が始まるときに消す必要がある。
    """
    from kagigata.runner.control import clear_cancel_request
    from kagigata.runner.supervisor import CANCEL_NAME

    marker = tmp_path / CANCEL_NAME
    marker.write_text('{"requested_at": 0}', encoding="utf-8")
    assert clear_cancel_request(tmp_path) is True
    assert not marker.exists()
    # 無いときに呼んでも落ちないこと（冪等）。
    assert clear_cancel_request(tmp_path) is False


def test_cancelling_a_run_that_is_not_running_leaves_no_marker(tmp_path: Path) -> None:
    """**走っていない run に目印を置いてはいけない。**

    置くと、次に同じディレクトリで再開したとき即座に中断される。
    冪等にしておくのは、エージェントが二度呼ぶのが普通だから。
    """
    from kagigata.runner.control import cancel
    from kagigata.runner.supervisor import CANCEL_NAME

    result = cancel(tmp_path)
    assert result["cancelled"] is False
    assert not (tmp_path / CANCEL_NAME).exists()


# --------------------------------------------------------------------------
# 失敗したジョブを別の GPU でやり直す
# --------------------------------------------------------------------------
def test_a_failed_job_is_retried_on_another_gpu(tmp_path: Path) -> None:
    """**退行テスト。計画 §8.2 のリトライが実装されていなかった。**

    「失敗時: 別スロットで 1 回リトライ → ジョブ失敗」と定められているのに、
    `attempts` を数えるだけで実際には投げ直していなかった。

    実測で踏んだ症状: GPU 7 が実負荷で `CUDA_ERROR_LAUNCH_FAILED` を返す状態に
    なり、barnase–barstar の run が 1 本失われた。あのとき GPU 6 は健全だったので、
    別スロットでやり直せば通っていた。

    **安価な事前検査では区別できないことも確かめた。** 3,000 原子の探針は
    stock CUDA でも cuPotential でも**壊れた GPU で通る**。37,266 原子の実系
    だけが落ちる。したがって「投入前に弾く」ことはできず、**落ちてから別の
    GPU でやり直す**のが唯一の手になる。

    ここでは 1 回目だけ失敗する子を使い、2 回目で成功することを見る。
    """
    pool = [gpu("0"), gpu("1")]
    config = Config(resources={"gpu_ids": "0,1", "allow_busy_gpus": True})  # type: ignore[arg-type]
    marker = tmp_path / "attempted"
    # 1 回目は 1 で落ちる。2 回目（目印がある）は 0 で終わる。
    child = (
        "import os,sys;"
        f"p={str(marker)!r};"
        "ok=os.path.exists(p);"
        "open(p,'a').close();"
        "sys.exit(0 if ok else 1)"
    )
    supervisor_under_test = Supervisor(
        config, pool, run_dir=tmp_path, executable=[sys.executable, "-c", child, "--"]
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=1.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )

    summary = supervisor_under_test.run([job], made_from={})
    assert summary["n_failed"] == 0, f"やり直していない: {summary}"
    assert supervisor_under_test._retried == {job.job_id}, "やり直しが記録されていない"


def test_a_job_is_retried_only_once(tmp_path: Path) -> None:
    """**無限に往復させない。** 2 回落ちたら失敗として記録すること。"""
    pool = [gpu("0"), gpu("1")]
    config = Config(resources={"gpu_ids": "0,1", "allow_busy_gpus": True})  # type: ignore[arg-type]
    supervisor_under_test = Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        executable=[sys.executable, "-c", "import sys;sys.exit(1)", "--"],
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=1.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )
    summary = supervisor_under_test.run([job], made_from={})
    assert summary["n_failed"] == 1, summary
    assert summary["failed"][0]["retried"] is True, "やり直したことが記録されていない"


def test_a_single_gpu_does_not_retry(tmp_path: Path) -> None:
    """**GPU が 1 枚ならやり直さない。** 同じ GPU で繰り返しても同じ結果になる。

    これは無駄な計算を避けるためで、実際に GPU 7 を外して 6 だけで走らせている
    いまの構成がこれに当たる。
    """
    pool = [gpu("0")]
    config = Config(resources={"gpu_ids": "0", "allow_busy_gpus": True})  # type: ignore[arg-type]
    supervisor_under_test = Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        executable=[sys.executable, "-c", "import sys;sys.exit(1)", "--"],
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=1.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )
    summary = supervisor_under_test.run([job], made_from={})
    assert summary["n_failed"] == 1
    assert supervisor_under_test._retried == set(), "1 枚なのにやり直した"


def test_a_changed_setting_quarantines_the_previous_attempt(tmp_path: Path) -> None:
    """**退行テスト。強制再計算が古い進捗を再開位置に使っていた。**

    レビュー指摘 [P1]: 完了した 10 ns のジョブで seed を替えると、
    `needs_running` は再投入を指示するのに、子は旧 `completed_ns=10` を読んで
    **積分を一度もせず DONE を返した**。`--force-rerun md` でも同じ経路に入り、
    **旧軌道に新しい seed の来歴が付く**。

    `made_from` が変わっていて進捗があるなら、旧セグメントとチェックポイントを
    **退避**して 0 から走らせる。消さずに退避するのは、何が起きたか後から
    追えるようにするため。
    """
    pool = [gpu("0")]
    config = Config(resources={"gpu_ids": "0", "allow_busy_gpus": True})  # type: ignore[arg-type]
    supervisor_under_test = Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        executable=[sys.executable, "-c", "import sys;sys.exit(0)", "--"],
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=10.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )
    job.job_dir.mkdir(parents=True)
    trajectory = job.job_dir / "traj.000.xtc"
    trajectory.write_bytes(b"old")
    (job.job_dir / "state.xml.gz").write_bytes(b"old")
    job.write_state(state=str(JobState.DONE), completed_ns=10.0, made_from={"md": {"seed": 1}})

    # 設定が変わった状態で走らせる。
    supervisor_under_test.run([job], made_from={"md": {"seed": 2}})

    assert not trajectory.exists(), "旧軌道が残っている（新しい来歴が付く）"
    moved = list(job.job_dir.glob("previous.*/traj.000.xtc"))
    assert moved, "旧軌道を退避していない（消すだけでは何が起きたか追えない）"
    assert float(job.read_state().get("completed_ns") or 0.0) == 0.0, "再開位置が 0 に戻っていない"


def test_an_unchanged_setting_keeps_the_previous_progress(tmp_path: Path) -> None:
    """**条件が一致した中断再開では退避しない**（偽の再計算をしない）。"""
    pool = [gpu("0")]
    config = Config(resources={"gpu_ids": "0", "allow_busy_gpus": True})  # type: ignore[arg-type]
    supervisor_under_test = Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        executable=[sys.executable, "-c", "import sys;sys.exit(0)", "--"],
    )
    job = MDJob(
        row_id="row1",
        pose=0,
        replica=0,
        target_ns=20.0,
        seed=1,
        job_dir=tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0",
    )
    job.job_dir.mkdir(parents=True)
    trajectory = job.job_dir / "traj.000.xtc"
    trajectory.write_bytes(b"partial")
    made_from = {"md": {"seed": 1}}
    job.write_state(state=str(JobState.INTERRUPTED), completed_ns=5.0, made_from=made_from)

    supervisor_under_test.run([job], made_from=made_from)

    assert trajectory.exists(), "中断再開なのに軌道を退避した"
    assert not list(job.job_dir.glob("previous.*")), "退避ディレクトリができている"


def test_a_plugin_crash_falls_back_to_stock_openmm(tmp_path: Path) -> None:
    """**プラグインのカーネルが落ちたら stock OpenMM でやり直す。**

    実測で踏んだ症状: 222,039 原子の膜系で
    `CudaNonbondedKernels.cu: unspecified launch failure` のあと
    `terminate called after throwing ... CUDA_ERROR_LAUNCH_FAILED (719)` で
    **プロセスが abort した**。C++ のデストラクタから投げるので子プロセスの
    Python では捕まえられず、親が落ち方を見て切り替えるしかない。同じ系が
    stock では完走するので、ここで諦めると「科学的な結論ではない失敗」が残る。

    やり直しは 1 回だけで、`--backend openmm` を渡すこと（記録と実際に走った
    構成が一致するように、設定の層で上書きする）。
    """
    pool = [gpu("0")]
    config = Config(resources={"gpu_ids": "0", "allow_busy_gpus": True})  # type: ignore[arg-type]
    assert config.md.backend == "cupotential", "前提（既定がプラグイン）が崩れている"

    job_dir = tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0"
    job_dir.mkdir(parents=True)
    # 子はログに CUDA の失敗を書いて異常終了する（実物の落ち方の写し）。
    crash = (
        "import sys;"
        "sys.stdout.write('[nv-plugin cupo] CUDA error "
        "CudaNonbondedKernels.cu:699: unspecified launch failure\\n');"
        "sys.stdout.flush();"
        "sys.exit(134)"
    )
    supervisor_under_test = Supervisor(
        config,
        pool,
        run_dir=tmp_path,
        executable=[sys.executable, "-c", crash, "--"],
    )
    job = MDJob(row_id="row1", pose=0, replica=0, target_ns=1.0, seed=1, job_dir=job_dir)
    summary = supervisor_under_test.run([job], made_from={})

    assert summary["n_failed"] == 1, summary
    assert job.job_id in supervisor_under_test._fallback_to_stock, (
        "プラグインの失敗なのに stock へ切り替えていない"
    )
    # GPU は 1 枚なので「別の GPU でやり直す」ではないこと（別の経路で通っていない）。
    assert job.job_id not in supervisor_under_test._retried


def test_a_plugin_crash_does_not_fall_back_when_already_stock(tmp_path: Path) -> None:
    """**設定が既に stock ならやり直さない。** 同じ構成で繰り返しても同じになる。"""
    pool = [gpu("0")]
    config = Config(
        resources={"gpu_ids": "0", "allow_busy_gpus": True},  # type: ignore[arg-type]
        md={"backend": "openmm"},  # type: ignore[arg-type]
    )
    job_dir = tmp_path / "rows" / "row1" / "md" / "pose_0" / "rep_0"
    job_dir.mkdir(parents=True)
    crash = (
        "import sys;"
        "sys.stdout.write('CUDA_ERROR_LAUNCH_FAILED\\n');"
        "sys.stdout.flush();"
        "sys.exit(134)"
    )
    supervisor_under_test = Supervisor(
        config, pool, run_dir=tmp_path, executable=[sys.executable, "-c", crash, "--"]
    )
    job = MDJob(row_id="row1", pose=0, replica=0, target_ns=1.0, seed=1, job_dir=job_dir)
    summary = supervisor_under_test.run([job], made_from={})
    assert summary["n_failed"] == 1
    assert job.job_id not in supervisor_under_test._fallback_to_stock


def test_force_once_does_not_reset_again_on_resume(tmp_path: Path) -> None:
    from kagigata.runner.jobs import md_made_from

    sup = supervisor(tmp_path, [gpu("0")], allow_busy_gpus=True)
    task = job(tmp_path)
    task.job_dir.mkdir(parents=True)
    trajectory = task.job_dir / "traj.000.xtc"
    trajectory.write_bytes(b"previous")
    canonical = md_made_from(Config())
    task.write_state(state="done", made_from=canonical, completed_ns=20.0, checkpoint_sha256="old")
    assert sup.run([task], canonical, force=True)["n_done"] == 1
    assert task.read_state()["made_from"] == canonical
    assert task.read_state()["checkpoint_sha256"] is None
    assert not trajectory.exists()
    trajectory.write_bytes(b"current")
    assert sup.run([task], canonical)["n_skipped"] == 1
    assert trajectory.read_bytes() == b"current"
    assert [p.read_bytes() for p in task.job_dir.glob("previous.*/traj.000.xtc")] == [b"previous"]


def test_one_running_job_honours_deadline(tmp_path: Path) -> None:
    sup = Supervisor(
        Config(resources={"allow_busy_gpus": True}),
        [gpu("0")],
        run_dir=tmp_path,
        deadline=time.monotonic() + 0.5,
        executable=[sys.executable, "-c", "import time; time.sleep(15)", "--"],
    )
    task = job(tmp_path)
    summary = sup.run([task], made_from={})
    assert summary["stopped"] and summary["n_interrupted"] == 1
    assert task.read_state()["state"] == "interrupted"
    assert task.read_state()["attempts"] == 1
