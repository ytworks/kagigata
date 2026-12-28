"""強制 MD の最初の投入で、選択行全体に一度だけ退避指示を配る。

配布中だけ run 直下の一時記録を保持する。全行の job.json に反映し終えるまで
ジョブは投入しない。以降は各 job.json の reset_pending だけで個別に再開する。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..config.schema import Config
from ..errors import ErrorCode, RunDirConflict
from ..files import atomic_write_json, read_json
from ..inputs.rows import PpiRow, SmallMoleculeRow, SnapshotRow
from .jobs import MDJob, md_made_from, needs_running
from .manifest import Manifest

JOURNAL = ".md-reset.json"
Row = PpiRow | SmallMoleculeRow | SnapshotRow


def _conflict(path: Path, reason: str) -> RunDirConflict:
    return RunDirConflict(
        ErrorCode.MANIFEST_MISMATCH,
        f"{path}: MD の退避が完了していない（{reason}）",
        "強制再実行の指定を外し、同じ入力・行・設定で run を再開して退避を完了すること",
    )


def _read(path: Path) -> dict[str, Any]:
    try:
        data = read_json(path)
        if not isinstance(data, dict):
            raise ValueError("記録の形式が違う")
        return data
    except (ValueError, OSError) as exc:
        raise _conflict(path, str(exc)) from exc


def require_dispatched(row_dir: Path) -> None:
    """配布中は未更新の job.json も旧試行。単独 stage にも開放しない。"""
    path = row_dir.parents[1] / JOURNAL
    if path.exists():
        rows = _read(path).get("rows")
        if not isinstance(rows, dict) or row_dir.name in rows:
            raise _conflict(row_dir, "全行への退避指示を記録中")


def require_no_pending_reset(row_dir: Path, *, for_gc: bool = False) -> None:
    """旧成果物と新しい軌道を混ぜない。ポーズ数や本数は旧来歴から推定しない。"""
    require_dispatched(row_dir)
    for path in (row_dir / "md").glob("pose_*/rep_*/job.json"):
        try:
            state = _read(path)
        except RunDirConflict:
            if for_gc:  # gc は読めないジョブ全体を保護し、他のジョブだけを掃除できる。
                continue
            raise
        if state.get("reset_pending", False) is not False:
            raise _conflict(path, "旧試行の退避待ち")


def _archive(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not re.fullmatch(r"previous\.[0-9a-f]{32}", name):
        raise _conflict(root, "退避先の記録が不正")
    return root / name / "rows"


def _job(row: str, path: Path) -> MDJob:
    try:
        pose = int(path.parent.name.removeprefix("pose_"))
        replica = int(path.name.removeprefix("rep_"))
        job = MDJob(row, pose, replica, 0.0, 0, path)
        if min(pose, replica) < 0 or job.job_id != f"{row}/{path.parent.name}/{path.name}":
            raise ValueError
    except ValueError as exc:
        raise _conflict(path, "ジョブ名が不正") from exc
    state = _read(job.state_path)
    if state.get("job_id", job.job_id) != job.job_id:
        raise _conflict(path, "ジョブ ID が一致しない")
    if state.get("reset_pending"):
        _archive_history(state, path)
    if not needs_running(job, {}, force=True)[0]:
        raise _conflict(path, "ほかのプロセスが実行中")
    return job


def _jobs(parent: Path, row: str) -> dict[str, MDJob]:
    jobs = {}
    for path in sorted((parent / row / "md").glob("pose_*/rep_*")):
        if path.is_dir():
            job = _job(row, path)
            jobs[job.job_id] = job
    return jobs


def _archive_history(state: dict[str, Any], path: Path) -> list[str]:
    stored = state.get("reset_archives", [])
    if not isinstance(stored, list) or not all(isinstance(name, str) for name in stored):
        raise _conflict(path, "退避履歴の形式が違う")
    return stored


def retired_runs(row_dir: Path, pending: set[str], jobs: dict[str, Path]) -> set[str]:
    """縮小前の coverage にだけ残る run は、この退避で実際に移したものに限る。"""
    result: set[str] = set()
    archives = set()
    for run in pending:
        archives.update(_archive_history(_read(jobs[run] / "job.json"), jobs[run]))
    for name in archives:
        result.update(_jobs(_archive(row_dir.parents[1], name), row_dir.name))
    return result


def _intent(
    root: Path, rows: list[Row], config: Config, archive: str
) -> tuple[dict[str, Any], list[tuple[MDJob, Path]], list[MDJob]]:
    """実在するジョブだけを使う。未調製のポーズや未作成のレプリカは作らない。"""
    manifest = Manifest.load(root)
    archived = _archive(root, archive)
    selected = {}
    moves = []
    active = []
    for row in rows:
        if isinstance(row, SnapshotRow):
            continue
        name = row.row_id
        count = row.replicas or config.md.replicas
        current = _jobs(root / "rows", name)
        moved = _jobs(archived, name)
        if current.keys() & moved.keys():
            raise _conflict(root, "退避先と現行の両方に同じジョブがある")
        selected[name] = {
            "replicas": count,
            "jobs": sorted(current.keys() | moved.keys()),
        }
        for job in (*current.values(), *moved.values()):
            if isinstance(row, PpiRow) and job.pose != 0:
                raise _conflict(job.job_dir, "対象外のポーズ")
            if job.replica < count:
                if job.job_id in moved:
                    raise _conflict(job.job_dir, "実行対象が退避済み")
                active.append(job)
            elif job.job_id in current:
                moves.append((job, archived / job.job_dir.relative_to(root / "rows")))
    return (
        {
            "input_sha256": manifest.input_sha256 if manifest else "",
            "made_from": md_made_from(config),
            "rows": selected,
            "archive": archive,
        },
        moves,
        active,
    )


def prepare_resets(root: Path, rows: list[Row], config: Config, *, recover: bool = False) -> None:
    """初回の資源確認後に呼ぶ。途中で止まった場合は同じ集合に限り冪等に完了する。"""
    path = root / JOURNAL
    saved = _read(path) if path.exists() else None
    if recover and saved is None:
        return
    archive = saved.get("archive") if saved is not None else f"previous.{uuid4().hex}"
    intent, moves, active = _intent(root, rows, config, archive)
    if saved is not None:
        if saved != intent:
            raise _conflict(path, "入力、設定または対象ジョブが違う")
    else:
        atomic_write_json(path, intent)
    # 退避したレプリカは以降の status、再解析、間引きの列挙に入らない。
    for job, dest in moves:
        dest.parent.mkdir(parents=True, exist_ok=True)
        job.job_dir.rename(dest)
    for job in active:
        state = job.read_state()
        # 縮小後に強制実行を重ねても、未投入のレプリカは縮小前の coverage に
        # 対応する。今回切り離した本数に加え、その退避先も検証に使う。
        history = state.get("reset_archives", []) if state.get("reset_pending") else []
        if archive in history:
            continue
        job.write_state(state="pending", reset_pending=True, reset_archives=[*history, archive])
    path.unlink()
