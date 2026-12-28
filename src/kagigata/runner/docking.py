"""低分子の頭部だけを独立した CPU プロセスで並列実行する。"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, Interrupted, KagigataError
from ..inputs.rows import SmallMoleculeRow
from ..specs import PoseSpec
from .decimation import reuse_decimated
from .failure import PipelineError
from .rundir import RunDir


def _available_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


@dataclass(frozen=True)
class DockingPool:
    engine: str
    workers: int
    threads_per_worker: int
    cpu_budget: int

    @classmethod
    def resolve(cls, config: Config, n_rows: int) -> DockingPool:
        d = config.docking
        budget = d.cpu_budget or max(1, _available_cpus() // 2)
        threads = min(budget, d.threads_per_worker)
        workers = min(n_rows, d.workers, budget // threads)
        return cls(d.engine, workers, threads, budget)

    def effective_config(self, config: Config) -> Config:
        """小さいマシンでは Vina の 1 ワーカーだけでも自動予算を超え得る。"""
        if self.threads_per_worker == config.docking.threads_per_worker:
            return config
        block = config.docking.model_copy(update={"threads_per_worker": self.threads_per_worker})
        return config.model_copy(update={"docking": block})


def _worker_init(threads: int, progress: bool) -> None:
    # 子の CPU スレッド数を制限し、調製で親の GPU プールを使わない。
    jsonio.configure_progress(enabled=progress)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OPENMM_CPU_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(threads)


type _Prepared = list[PoseSpec] | dict[str, Any]


def _prepare(row: SmallMoleculeRow, config: Config, path: Path) -> _Prepared:
    from .pipeline import head_poses

    try:
        return head_poses(row, config, RunDir(path))
    except KagigataError as error:
        # 例外のコンストラクタは message だけでは復元できない。構造化した値で返す。
        return error.to_payload()
    except Exception as error:
        return {
            "code": ErrorCode.UNEXPECTED,
            "message": f"{type(error).__name__}: {error}",
            "hint": "入力とワーカーのログを確かめること",
        }


class DockingBatches:
    """先読みを最大 1 バッチに限り、行ループは入力順・行ごとの失敗を保つ。

    MD 子プロセスの fork 時にプールの管理スレッドが残らないよう、
    バッチごとにプールを閉じてから MD に進む。
    """

    def __init__(
        self,
        rows: Sequence[SmallMoleculeRow],
        config: Config,
        directory: RunDir,
        *,
        force: bool,
        should_stop: Callable[[], bool],
    ):
        self.pool = DockingPool.resolve(config, len(rows))
        self.config = self.pool.effective_config(config)
        self.directory = directory
        self.rows = rows
        self.force = force
        self.should_stop = should_stop
        self.starts = {row.row_id: i for i, row in enumerate(rows)}
        self.prepared: dict[str, _Prepared] = {}

    def poses(self, row: SmallMoleculeRow) -> list[PoseSpec]:
        if row.row_id not in self.prepared:
            if self.pool.workers <= 1:
                from .pipeline import head_poses

                return head_poses(row, self.config, self.directory)
            self._batch(self.starts[row.row_id])
        result = self.prepared.pop(row.row_id)
        if isinstance(result, dict):
            raise PipelineError(**result)
        return result

    def _batch(self, start: int) -> None:
        selected = []
        for i, row in enumerate(self.rows[start : start + self.pool.workers]):
            if self.should_stop():
                raise Interrupted("interrupted", "ドッキングを中断した", "同じ出力先で再開すること")
            # 先頭の行は run_row で照合済み。先読み先でも解析済みの行は調製しない。
            if (
                i
                and not self.force
                and reuse_decimated(self.directory.row_dir(row.row_id), self.config, row)
                is not None
            ):
                continue
            selected.append(row)
        with ProcessPoolExecutor(
            max_workers=len(selected),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=(self.pool.threads_per_worker, jsonio._progress_enabled),
        ) as pool:
            futures = {
                row.row_id: pool.submit(_prepare, row, self.config, self.directory.path)
                for row in selected
            }
            for row_id, future in futures.items():
                self.prepared[row_id] = future.result()
