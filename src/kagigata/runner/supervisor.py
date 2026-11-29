"""MD ジョブのディスパッチ。**必須要件。**

`(ポーズ, レプリカ)` の独立ジョブをキューにし、GPU プールの数だけ並列に走らせる。

設計の要点:

**1 ジョブ 1 プロセス。** 逐次実行する長命ワーカーは segfault でキュー中のジョブを
巻き込む。CUDA OOM のあと CUDA 状態を確実にリセットする方法はプロセス終了だけ。
コストはプロセス＋CUDA コンテキスト起動の 5–15 秒 対 数十分の run で 1% 未満。

**`CUDA_VISIBLE_DEVICES` は UUID で渡す。** インデックスはコンテナ境界で意味が変わる
ので、UUID を渡せば読み替えが要らない。**OpenMM を import する前に**設定する必要が
あるので、子プロセスの環境に入れる（親で設定しても遅い）。

**ジョブは CLI サブコマンドとして起動する。** 失敗したジョブを AI エージェントが
単体で再実行・デバッグできる。

**ログはジョブごとに分ける。** 6 並列のマージログは解析不能。`status` が各ジョブの
ログパスを返すので、失敗したものだけ取れる。
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, ResourceRefused
from ..files import atomic_write_json, free_disk_gb, read_json
from ..gpu import PooledGpu, check_pool_is_free

#: 中断時に子プロセスへ猶予を与える秒数。チェックポイントを書く時間。
STOP_GRACE_SECONDS = 120

#: ハートビートが古いと判断する秒数。これを超えて更新が無ければ見捨てられたとみなす。
HEARTBEAT_STALE_SECONDS = 600


class JobState(StrEnum):
    """ジョブの状態。`job.json` が唯一の真実。"""

    PENDING = "pending"
    CLAIMED = "claimed"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    #: 中断された。チェックポイントから続けられる。
    INTERRUPTED = "interrupted"
    #: pid が消えた。再投入する。`kill -9` からの復帰経路。
    ABANDONED = "abandoned"


@dataclass
class MDJob:
    """投入する 1 ジョブ。"""

    row_id: str
    pose: int
    replica: int
    target_ns: float
    seed: int
    job_dir: Path

    @property
    def job_id(self) -> str:
        return f"{self.row_id}/pose_{self.pose}/rep_{self.replica}"

    @property
    def state_path(self) -> Path:
        return self.job_dir / "job.json"

    @property
    def log_path(self) -> Path:
        return self.job_dir / "job.log"

    def read_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"state": str(JobState.PENDING), "completed_ns": 0.0, "attempts": 0}
        try:
            return read_json(self.state_path)
        except (OSError, ValueError):
            # 壊れた状態ファイルは「分からない」として扱い、再投入する。
            return {"state": str(JobState.PENDING), "completed_ns": 0.0, "attempts": 0}

    def write_state(self, **fields: Any) -> None:
        state = self.read_state()
        state.update(fields)
        state.setdefault("job_id", self.job_id)
        state["updated_at"] = time.time()
        atomic_write_json(self.state_path, state)


@dataclass
class Slot:
    """GPU の 1 スロット。"""

    gpu: PooledGpu
    index: int

    @property
    def label(self) -> str:
        return f"{self.gpu.config_id}#{self.index}"


@dataclass
class Running:
    """走っているジョブ。"""

    job: MDJob
    slot: Slot
    process: subprocess.Popen[bytes]
    log: Any
    started_at: float = field(default_factory=time.time)


def build_slots(pool: list[PooledGpu], jobs_per_gpu: int) -> list[Slot]:
    """GPU プールからスロットを作る。"""
    return [Slot(gpu=gpu, index=index) for gpu in pool for index in range(jobs_per_gpu)]


def needs_running(job: MDJob, made_from: dict[str, Any]) -> tuple[bool, str]:
    """このジョブを走らせる必要があるか。

    **`done` かつ設定が一致するときだけ飛ばす。** mtime は見ない。
    pid が消えた `running` は `abandoned` として再投入する（`kill -9` からの復帰）。
    """
    state = job.read_state()
    current = str(state.get("state", JobState.PENDING))

    if current == str(JobState.DONE):
        if state.get("made_from") == made_from:
            return False, "完了していて設定も一致する"
        return True, "完了しているが設定が変わった"

    if current in (str(JobState.CLAIMED), str(JobState.RUNNING)):
        pid = state.get("pid")
        heartbeat = float(state.get("updated_at") or 0.0)
        alive = bool(pid) and _pid_alive(int(pid))
        stale = (time.time() - heartbeat) > HEARTBEAT_STALE_SECONDS
        if alive and not stale:
            return False, f"別のプロセス（pid {pid}）が走らせている"
        return True, f"pid {pid} が消えている（見捨てられたジョブを再投入）"

    if current == str(JobState.INTERRUPTED):
        done_ns = float(state.get("completed_ns") or 0.0)
        return True, f"中断から再開する（{done_ns:g} ns まで完了）"

    return True, f"状態 {current}"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # 別ユーザのプロセスだが生きている
    return True


class Supervisor:
    """ジョブキューを GPU スロットに流す。"""

    def __init__(
        self,
        config: Config,
        pool: list[PooledGpu],
        *,
        run_dir: Path,
        executable: list[str] | None = None,
    ) -> None:
        self.config = config
        self.pool = pool
        self.run_dir = run_dir
        self.slots = build_slots(pool, config.resources.jobs_per_gpu)
        # 既定はこの CLI 自身。ジョブを単体で再実行できるようにするため。
        self.executable = executable or [sys.executable, "-m", "kagigata.cli"]
        self._stopping = False
        self._second_signal = False

    # -- 実行 --------------------------------------------------------------
    def run(self, jobs: list[MDJob], made_from: dict[str, Any]) -> dict[str, Any]:
        """ジョブを全部流す。返すのは集計。"""
        queue = [job for job in jobs if needs_running(job, made_from)[0]]
        skipped = len(jobs) - len(queue)
        jsonio.progress(
            "md_queue",
            total=len(jobs),
            queued=len(queue),
            skipped=skipped,
            slots=len(self.slots),
        )

        running: list[Running] = []
        done: list[str] = []
        failed: list[dict[str, Any]] = []
        interrupted: list[str] = []

        previous = self._install_signal_handlers()
        try:
            while queue or running:
                while queue and len(running) < len(self.slots) and not self._stopping:
                    slot = self._free_slot(running)
                    if slot is None:
                        break
                    job = queue.pop(0)
                    self._check_resources(job, slot)
                    running.append(self._launch(job, slot, made_from))

                if not running:
                    if self._stopping:
                        interrupted.extend(job.job_id for job in queue)
                        break
                    continue

                finished = self._reap(running)
                for entry, code in finished:
                    running.remove(entry)
                    outcome = self._classify(entry, code)
                    if outcome == JobState.DONE:
                        done.append(entry.job.job_id)
                    elif outcome == JobState.INTERRUPTED:
                        interrupted.append(entry.job.job_id)
                    else:
                        failed.append(
                            {
                                "job_id": entry.job.job_id,
                                "returncode": code,
                                "log": str(entry.job.log_path),
                            }
                        )
                time.sleep(0.05)
        finally:
            self._restore_signal_handlers(previous)

        return {
            "n_jobs": len(jobs),
            "n_skipped": skipped,
            "n_done": len(done),
            "n_failed": len(failed),
            "n_interrupted": len(interrupted),
            "done": done,
            "failed": failed,
            "interrupted": interrupted,
            "stopped": self._stopping,
        }

    # -- 1 ジョブ ----------------------------------------------------------
    def _launch(self, job: MDJob, slot: Slot, made_from: dict[str, Any]) -> Running:
        job.job_dir.mkdir(parents=True, exist_ok=True)
        state = job.read_state()
        job.write_state(
            state=str(JobState.CLAIMED),
            pid=None,
            gpu_uuid=slot.gpu.uuid,
            made_from=made_from,
            attempts=int(state.get("attempts", 0)) + 1,
            target_ns=job.target_ns,
            seed=job.seed,
        )

        environment = dict(os.environ)
        # **UUID で渡す。** インデックスはコンテナ境界で意味が変わる。
        # 子プロセスが OpenMM を import する前に効かせる必要があるので、
        # 親の環境ではなく子の環境に入れる。
        environment["CUDA_VISIBLE_DEVICES"] = slot.gpu.uuid
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if self.config.resources.mps:
            environment.setdefault("CUDA_MPS_PIPE_DIRECTORY", str(self.run_dir / ".mps"))

        command = [
            *self.executable,
            "stage",
            "md-run",
            "--output",
            str(self.run_dir),
            "--job-id",
            job.job_id,
        ]
        log = job.log_path.open("ab")
        log.write(
            f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} "
            f"gpu={slot.gpu.uuid} slot={slot.label} ===\n".encode()
        )
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            # **プロセスグループを分ける。** 中断時にグループごと止められ、
            # 孤児を残さない。
            start_new_session=True,
        )
        job.write_state(state=str(JobState.RUNNING), pid=process.pid)
        jsonio.progress(
            "md_start", job=job.job_id, gpu=slot.gpu.uuid, pid=process.pid, ns=job.target_ns
        )
        return Running(job=job, slot=slot, process=process, log=log)

    def _free_slot(self, running: list[Running]) -> Slot | None:
        busy = {entry.slot.label for entry in running}
        for slot in self.slots:
            if slot.label not in busy:
                return slot
        return None

    def _reap(self, running: list[Running]) -> list[tuple[Running, int]]:
        finished: list[tuple[Running, int]] = []
        for entry in running:
            code = entry.process.poll()
            if code is None:
                continue
            entry.log.close()
            finished.append((entry, int(code)))
        return finished

    def _classify(self, entry: Running, code: int) -> JobState:
        """終了コードから状態を決める。"""
        job = entry.job
        if code == 0:
            job.write_state(state=str(JobState.DONE), pid=None, returncode=0)
            jsonio.progress(
                "md_done", job=job.job_id, seconds=round(time.time() - entry.started_at, 1)
            )
            return JobState.DONE
        if code in (130, -signal.SIGTERM, -signal.SIGINT):
            job.write_state(state=str(JobState.INTERRUPTED), pid=None, returncode=code)
            jsonio.progress("md_interrupted", job=job.job_id)
            return JobState.INTERRUPTED
        job.write_state(
            state=str(JobState.FAILED),
            pid=None,
            returncode=code,
            reason=f"終了コード {code}（ログ: {job.log_path}）",
        )
        jsonio.progress("md_failed", job=job.job_id, returncode=code, log=str(job.log_path))
        return JobState.FAILED

    # -- 資源の見張り ------------------------------------------------------
    def _check_resources(self, job: MDJob, slot: Slot) -> None:
        """**各ジョブの投入前に**確かめる。run の開始時だけでは足りない。

        他ジョブは run の途中で現れ、ディスクは途中で尽きる（4 ユーザと共有）。
        """
        free = free_disk_gb(self.run_dir)
        if free < self.config.retention.min_free_gb:
            raise ResourceRefused(
                ErrorCode.DISK_SPACE_LOW,
                f"空きが {free:.1f} GB で下限 {self.config.retention.min_free_gb:.1f} GB を"
                f"下回った（{job.job_id} の投入前）",
                "`kagigata gc` で軌道を消すか、output.keep を results にすること",
            )
        if not self.config.resources.allow_busy_gpus:
            check_pool_is_free(
                [slot.gpu],
                min_free_vram_gb=self.config.resources.min_free_vram_gb,
                max_foreign_utilization_pct=self.config.resources.max_foreign_utilization_pct,
            )

    # -- 中断 --------------------------------------------------------------
    def _install_signal_handlers(self) -> dict[int, Any]:
        previous: dict[int, Any] = {}
        for number in (signal.SIGINT, signal.SIGTERM):
            # メインスレッド以外では設定できない。テストから呼ぶときに起きる。
            with contextlib.suppress(ValueError):
                previous[number] = signal.signal(number, self._on_signal)
        return previous

    def _restore_signal_handlers(self, previous: dict[int, Any]) -> None:
        for number, handler in previous.items():
            with contextlib.suppress(ValueError):
                signal.signal(number, handler)

    def _on_signal(self, _number: int, _frame: Any) -> None:
        """**2 回目の中断で止めてはいけない。**

        ジョブがまだチェックポイントを書いている最中にロックを落とすと、
        半端な状態が残る（cuFEP が学んだ点）。
        """
        if self._stopping:
            self._second_signal = True
            jsonio.progress("md_stop_again", note="停止処理中。ジョブの書き込みを待つ")
            return
        self._stopping = True
        jsonio.progress("md_stopping", grace_seconds=STOP_GRACE_SECONDS)


__all__ = [
    "HEARTBEAT_STALE_SECONDS",
    "STOP_GRACE_SECONDS",
    "JobState",
    "MDJob",
    "Slot",
    "Supervisor",
    "build_slots",
    "needs_running",
]
