"""MD ジョブの型と、その状態の読み書き。`supervisor.py` から切り出した。

**`job.json` が唯一の真実**である（計画 §8.2）。状態機械:

    pending → claimed → running → done
                                ↘ failed (分類済み理由, 終端)
                                ↘ interrupted (チェックポイント済み, 再開可)
                                ↘ abandoned (pid 消失 → 再投入)

あちらが 600 行の上限に当たったときの継ぎ目で、区切りとしても自然である —
`supervisor.py` は「走らせる側」、ここは「走らせるものの型」。
従来どおり `runner.supervisor` からも import できる（再公開している）。
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..config.schema import Config
from ..errors import ErrorCode, RunDirConflict
from ..files import atomic_write_json, quarantine_attempt, read_json
from ..gpu import PooledGpu

#: ハートビートが古いと判断する秒数。これを超えて更新が無ければ見捨てられたとみなす。
HEARTBEAT_STALE_SECONDS = 600

#: `prctl(PR_SET_PDEATHSIG)` の番号（Linux）。
_PR_SET_PDEATHSIG = 1


def _die_with_parent() -> None:
    """子に「親が死んだら SIGTERM」を設定する（fork 後・exec 前に走る）。

    Linux 固有。`subprocess` はこれを露出しないので `prctl` を直接呼ぶ。
    失敗しても黙って続ける — **これは安全網であって、正常な終了経路ではない**
    （正常な中断は `_terminate_children` が送る SIGTERM）。設定できない環境では
    `kill -9` のとき孤児が残るだけで、再開の判定はハートビートで効く。
    """
    import ctypes.util

    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
    except Exception:  # pragma: no cover - 環境依存。失敗しても続ける
        pass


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


def mark_pending_resets(jobs: list[MDJob]) -> None:
    """最初の投入前に、待ち行列全体へ強制再計算の指示を残す。

    途中で止まっても、未投入の旧試行を「完了済み」として使い回さない。
    旧試行の進捗、条件、軌道にはそのジョブを投入するまで手を付けない。
    """
    for job in jobs:
        job.write_state(state=str(JobState.PENDING), reset_pending=True)


def pending_resets(jobs: dict[str, Path]) -> set[str]:
    """間引き済みの行で、退避待ちのジョブを保存記録から確認する。"""
    pending = set()
    for run, path in jobs.items():
        state = read_json(path / "job.json")
        status = JobState(state["state"])
        reset = state.get("reset_pending", False)
        if not isinstance(reset, bool) or state.get("job_id", run) != run:
            raise ValueError(f"{run}: ジョブの記録が不正")
        if reset:
            if status != JobState.PENDING or state.get("job_id") != run:
                raise ValueError(f"{run}: 退避の指示とジョブの状態が一致しない")
            pending.add(run)
    return pending


def md_made_from(config: Config) -> dict[str, Any]:
    """科学的な条件だけを保存形式に正規化する。強制実行は一回限りの指示。"""
    return config.model_dump(mode="json", include={"md", "prep", "membrane", "seed"})


def ensure_job_compatible(job: MDJob, config: Config) -> None:
    """単独で起動した stage でも他の設定の続きから計算しない。"""
    state = job.read_state()
    stored = state.get("made_from")
    expected = md_made_from(config)
    if stored == expected:
        return
    if stored is None and not state.get("completed_ns") and state.get("state") != "done":
        if job.job_dir.is_dir():
            job.write_state(made_from=expected)
        return
    # Supervisor が指示したバックエンドの代替は元の投入条件を保つ。
    if state.get("fallback_backend") == config.md.backend:
        expected["md"]["backend"] = "cupotential"
        if stored == expected:
            return
    raise RunDirConflict(
        ErrorCode.MANIFEST_MISMATCH,
        f"{job.job_id}: 保存された MD の実行条件を照合できない",
        "元の設定に戻すか、再計算するなら run --force-rerun md を使うこと",
    )


def needs_running(
    job: MDJob, made_from: dict[str, Any], *, force: bool = False
) -> tuple[bool, str]:
    """このジョブを走らせる必要があるか。

    **`done` かつ設定が一致するときだけ飛ばす。** mtime は見ない。
    pid が消えた `running` は `abandoned` として再投入する（`kill -9` からの復帰）。
    """
    state = job.read_state()
    current = str(state.get("state", JobState.PENDING))

    if current == str(JobState.DONE):
        if not force and state.get("made_from") == made_from:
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


def quarantine_previous_attempt(job: MDJob) -> Path | None:
    """前回の試行を退避する。実体は `files.quarantine_attempt`。

    最下層に置いてあるのは、投入時の判定（`stages/md.py`）も同じ処理を
    使うため（`stages/*` は `runner` を import しない規約）。
    """
    return quarantine_attempt(job.job_dir)
