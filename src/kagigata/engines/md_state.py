"""OpenMM の実効計算条件と、再開可能な状態の保存。"""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import Any

from ..errors import ErrorCode, RunDirConflict
from ..files import atomic_write_bytes, sha256_of

PREVIOUS = "state.previous.xml.gz"


def simulation_for(
    topology: Any, system: Any, integrator: Any, precision: str, *, cpu: bool = False
) -> Any:
    """本番と最小化で同じ精度を指定する。CPU は小系の検査専用。"""
    from openmm import Platform, app

    platform = Platform.getPlatformByName("CPU" if cpu else "CUDA")
    properties = {} if cpu else {"Precision": precision}
    simulation = app.Simulation(topology, system, integrator, platform, properties)
    if not cpu and platform.getPropertyValue(simulation.context, "Precision") != precision:
        raise RuntimeError(f"CUDA の実効精度が指定した {precision} と異なる")
    return simulation


def seed_barostats(system: Any, seed: int) -> None:
    """共有する stock 系を読み出した後、バックエンド変換前にこの run の種を与える。"""
    import openmm as mm

    for force in system.getForces():
        if isinstance(force, (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)):
            force.setRandomNumberSeed(seed)


def save_state(simulation: Any, checkpoint: Path) -> None:
    """新しい状態をアトミックに置き、job.json 確定まで前世代も保持する。"""
    stream = io.StringIO()
    simulation.saveState(stream)
    payload = gzip.compress(stream.getvalue().encode("utf-8"), mtime=0)
    if checkpoint.exists():
        atomic_write_bytes(checkpoint.with_name(PREVIOUS), checkpoint.read_bytes())
    atomic_write_bytes(checkpoint, payload)


def restore_committed(checkpoint: Path, digest: str | None) -> None:
    """状態の更新と job.json 更新の間で中断したとき、確定済みの世代へ戻す。"""
    if not digest or (checkpoint.is_file() and sha256_of(checkpoint) == digest):
        return
    previous = checkpoint.with_name(PREVIOUS)
    if previous.is_file() and sha256_of(previous) == digest:
        atomic_write_bytes(checkpoint, previous.read_bytes())
        return
    raise RunDirConflict(
        ErrorCode.RESUME_STATE_MISSING,
        f"{checkpoint} の内容が記録と一致しない",
        "保存した状態を復元するか、run --force-rerun md で再計算すること",
    )


def load_state(simulation: Any, checkpoint: Path) -> None:
    """拡張子が同じ旧形式の非圧縮 XML も読む。"""
    payload = checkpoint.read_bytes()
    if payload.startswith(b"\x1f\x8b"):
        payload = gzip.decompress(payload)
    simulation.loadState(io.StringIO(payload.decode("utf-8")))
