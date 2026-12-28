"""MD の再開条件を確認する。ロック取得後、設定やジョブの更新前に呼ぶ。"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..config.schema import Config
from ..errors import ErrorCode, RunDirConflict
from ..files import read_json
from ..inputs.rows import PpiRow, SmallMoleculeRow, SnapshotRow
from ..prep.reference import check_prep_conditions_unchanged, check_reference_unchanged
from .rundir import RunDir


def check_md_reusable(
    rows: Iterable[PpiRow | SmallMoleculeRow | SnapshotRow],
    config: Config,
    directory: RunDir,
    *,
    force: bool,
) -> None:
    """全対象行を先に見る。強制実行で作り直せるのは MD だけである。"""
    from ..frame.inputframe import FRAME_JSON, InputFrame
    from ..prep.cofactors import check_cofactors_reusable
    from ..prep.store import META_JSON, SYSTEM_DIRNAME

    for row in rows:
        if isinstance(row, SnapshotRow):
            continue
        md = directory.row_dir(row.row_id) / "md"
        if not md.exists():
            continue
        if isinstance(row, SmallMoleculeRow):
            from ..prep.reference import check_smallmol_reusable

            check_smallmol_reusable(row, config, md)
        else:
            system = md / "pose_0" / SYSTEM_DIRNAME
            if (system / META_JSON).is_file() and (system / FRAME_JSON).is_file():
                try:
                    frame = InputFrame.load(system)
                    meta = read_json(system / META_JSON)
                except (OSError, ValueError, KeyError) as error:
                    raise _unreadable(system) from error
                check_reference_unchanged(
                    frame, row.pdb_path, row_id=row.row_id, what="保存した系と原子対応"
                )
                check_prep_conditions_unchanged(None, config, row_id=row.row_id, meta=meta)
                check_cofactors_reusable(row, system)
            elif any(md.glob("pose_0/rep_*/job.json")):
                raise _unreadable(system)
        for path in md.glob("pose_*/rep_*/job.json"):
            try:
                state = read_json(path)
            except (OSError, ValueError) as error:
                raise _unreadable(path) from error
            if not isinstance(state, dict):
                raise _unreadable(path)
            stored = state.get("made_from")
            if force or state.get("reset_pending"):
                continue
            # 旧版の強制実行は時刻しか残さない。run 全体の最新設定からは
            # 個々のジョブの設定を復元できないため、勝手に退避して再計算しない。
            has_progress = state.get("completed_ns") or state.get("state") == "done"
            if has_progress and row.cofactor_resnames:
                check_cofactors_reusable(
                    row, path.parent.parent / SYSTEM_DIRNAME, job_dir=path.parent
                )
            valid = (
                isinstance(stored, dict)
                and set(stored) == {"md", "prep", "membrane", "seed"}
                and all(isinstance(stored[key], dict) for key in ("md", "prep", "membrane"))
            )
            if not valid and (stored is not None or has_progress):
                raise RunDirConflict(
                    ErrorCode.MANIFEST_MISMATCH,
                    f"{path} に実行条件の記録が無く、再開できない",
                    "別の出力先を使うか、旧試行を退避して再計算するなら "
                    "run --force-rerun md を指定すること",
                )


def _unreadable(path: Path) -> RunDirConflict:
    return RunDirConflict(
        ErrorCode.MANIFEST_MISMATCH,
        f"再開に必要な記録を読み取れない: {path}",
        "元の記録を復元するか、別の出力先を使うこと",
    )
