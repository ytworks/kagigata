"""投入先での空き容量・既存データを含む予算と、子ジョブの CPU 配置。"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, ResourceRefused
from ..files import free_disk_gb, read_json
from .jobs import md_made_from
from .plan import RunPlan
from .rundir import RunDir


def _used_gb(directory: Path) -> float:
    """過去の退避分も含める。外のファイルを指すシンボリックリンクは辿らない。"""
    return (
        sum(
            path.stat().st_size
            for path in directory.rglob("*")
            if not path.is_symlink() and path.is_file()
        )
        / 1024**3
    )


def check_run_disk(directory: RunDir, config: Config, plan: RunPlan, *, force: bool) -> None:
    """ロック下で見積る。既存の出力・別の行・旧試行の退避も容量を使う。"""
    used = _used_gb(directory.path)
    needed = plan.disk_gb
    if not force:
        # 完了済みジョブを二重計上しない。設定変更は旧試行を退避するため全量必要。
        canonical = md_made_from(config)
        for job in plan.jobs:
            rep = directory.md_dir(job.row_id, job.pose, job.replica)
            if not (rep / "job.json").is_file():
                continue
            state = read_json(rep / "job.json")
            if state.get("made_from") != canonical or state.get("reset_pending"):
                continue
            estimate = plan.job_disk_gb.get(job.job_id, 0.0)
            if state.get("state") == "done":
                needed -= estimate
            else:
                current = sum(p.stat().st_size for p in rep.glob("traj.*.xtc")) / 1024**3
                needed -= min(current, estimate)
        for row_id, estimate in plan.snapshot_disk_gb.items():
            needed -= min(estimate, _used_gb(directory.row_dir(row_id)))
    needed = max(0.0, needed)
    budget = config.retention.max_project_gb
    if used + needed > budget:
        raise ResourceRefused(
            ErrorCode.DISK_BUDGET_EXCEEDED,
            f"{directory.path}: 既存 {used:.4g} GB と追加見積り {needed:.4g} GB の合計が"
            f" retention.max_project_gb={budget:g} を超える",
            "出力先を分けるか、計画を縮小するか、容量を確認して上限を見直すこと",
        )
    free = free_disk_gb(directory.path)
    limit = config.retention.min_free_gb
    if free - needed < limit:
        raise ResourceRefused(
            ErrorCode.DISK_SPACE_LOW,
            f"{directory.path}: 空き {free:.4g} GB から追加見積り {needed:.4g} GB を引くと"
            f" retention.min_free_gb={limit:g} を確保できない",
            "空き容量を増やすか、出力先を変えること",
        )


def _gpu_cpus(uuid: str, allowed: set[int]) -> set[int]:
    """NVML の複数ワードのマスクを親プロセスの cpuset と交差させる。"""
    import pynvml

    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        mask = pynvml.nvmlDeviceGetCpuAffinity(handle, 1 + max(allowed) // bits)
        return {cpu for cpu in allowed if mask[cpu // bits] & (1 << (cpu % bits))}
    finally:
        pynvml.nvmlShutdown()


def pin_md_process() -> None:
    """MD 子プロセスでのみ呼ぶ。非対応の OS や GPU では理由を記録して続ける。"""
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        if not uuid.startswith("GPU-") or "," in uuid:
            raise ValueError("単一 GPU の UUID が指定されていない")
        cpus = _gpu_cpus(uuid, os.sched_getaffinity(0))
        if not cpus:
            raise ValueError("GPU に近い CPU が許可リストに無い")
        os.sched_setaffinity(0, cpus)
    except Exception as error:  # NVML 非対応・権限不足も計算自体の失敗にはしない
        jsonio.progress("numa_pin_unavailable", gpu=uuid, reason=str(error))
    else:
        jsonio.progress("numa_pinned", gpu=uuid, cpus=sorted(cpus))
