"""両モードに共通の検査。

ここに置くのは「ID」「PDB」「数値の任意列」「鎖の存在」「ディスク」。
モード固有の検査は `checks_smallmol.py` と `checks_ppi.py` にあり、互いを import
しない（どちらもこのモジュールと `report.py` だけに依存する）。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config.schema import Config
from ..errors import ErrorCode
from ..files import free_disk_gb
from .report import Issue, ValidationReport
from .rows import ID_PATTERN
from .structure import StructureInfo, StructureReadError, read_structure

#: 1 run あたりのディスク見積り（約 1,400 原子 × 2,000 フレーム ≈ 17 MB）に余裕を見た値。
PER_RUN_GB = 0.025


def check_id(
    row_id: str, row_number: int, seen_ids: dict[str, int], report: ValidationReport
) -> bool:
    """ID が空でなく、ファイル名に使えて、一意であること。

    文字を制限するのは ID が run ディレクトリの名前になるため。`../` を書かれたときに
    外へ書き出さないための防御でもある。
    """
    if not row_id:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                "ID が空",
                "行を区別できる一意な ID を書くこと",
                row=row_number,
                column="ID",
            )
        )
        return False
    if not ID_PATTERN.match(row_id):
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"ID {row_id!r} に使えない文字が入っている",
                "英数字で始め、英数字と . _ - だけを使うこと（64 文字以内）。"
                "ID は run ディレクトリの名前になる",
                row=row_number,
                column="ID",
                row_id=row_id,
            )
        )
        return False
    if row_id in seen_ids:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"ID {row_id!r} が {seen_ids[row_id]} 行目と重複している",
                "ID を一意にすること（出力はこれで区別される）",
                row=row_number,
                column="ID",
                row_id=row_id,
            )
        )
        return False
    seen_ids[row_id] = row_number
    return True


def check_pdb(
    record: dict[str, str], row_number: int, row_id: str, report: ValidationReport
) -> StructureInfo | None:
    """PDB が存在して読めること。読めたら以降の構造的な検査に使う。"""
    raw = (record.get("PDB") or "").strip()
    if not raw:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                "PDB が空",
                "入力構造のパスを書くこと",
                row=row_number,
                column="PDB",
                row_id=row_id,
            )
        )
        return None
    path = Path(raw)
    if not path.exists():
        report.add(
            Issue(
                ErrorCode.INPUT_NOT_FOUND,
                f"PDB が無い: {path}",
                "パスを確かめること（CSV からの相対ではなく実行時の作業ディレクトリ基準）",
                row=row_number,
                column="PDB",
                row_id=row_id,
            )
        )
        return None
    try:
        return read_structure(path)
    except StructureReadError as error:
        report.add(
            Issue(
                ErrorCode.INVALID_RECEPTOR,
                f"PDB を読めない: {error}",
                "構造ファイルが壊れていないか確かめること",
                row=row_number,
                column="PDB",
                row_id=row_id,
            )
        )
        return None


#: 数値の任意列と、その条件。(列名, 変換, 条件, 条件の説明)
_NUMERIC_OPTIONAL: tuple[tuple[str, Callable[[str], Any], Callable[[Any], bool], str], ...] = (
    ("MD_NS", float, lambda v: v > 0, "正の値"),
    ("REPLICAS", int, lambda v: v >= 1, "1 以上の整数"),
    ("N_POSES", int, lambda v: v >= 1, "1 以上の整数"),
)


def check_numeric_optionals(
    record: dict[str, str], row_number: int, row_id: str, report: ValidationReport
) -> dict[str, Any] | None:
    """行ごとに MD の長さなどを上書きする任意列。空なら設定の値を使う。"""
    values: dict[str, Any] = {}
    ok = True
    for column, caster, condition, why in _NUMERIC_OPTIONAL:
        raw = (record.get(column) or "").strip()
        if not raw:
            continue
        try:
            value = caster(raw)
        except ValueError:
            report.add(
                Issue(
                    ErrorCode.INPUT_ROW_INVALID,
                    f"{column} が数値でない: {raw!r}",
                    f"{column} には{why}を書くこと",
                    row=row_number,
                    column=column,
                    row_id=row_id,
                )
            )
            ok = False
            continue
        if not condition(value):
            report.add(
                Issue(
                    ErrorCode.INPUT_ROW_INVALID,
                    f"{column} が {value} になっている",
                    f"{column} には{why}を書くこと",
                    row=row_number,
                    column=column,
                    row_id=row_id,
                )
            )
            ok = False
            continue
        values[column] = value
    return values if ok else None


def check_chains_exist(
    chains: tuple[str, ...],
    structure: StructureInfo,
    row_number: int,
    row_id: str,
    column: str,
    report: ValidationReport,
) -> bool:
    """指定した鎖が PDB に実在すること。"""
    available = set(structure.chain_names)
    missing = [name for name in chains if name not in available]
    if not missing:
        return True
    report.add(
        Issue(
            ErrorCode.INVALID_CHAINS,
            f"PDB に無い鎖を指定している: {', '.join(missing)}"
            f"（あるのは {', '.join(sorted(available))}）",
            "PDB に実在する鎖を指定すること",
            row=row_number,
            column=column,
            row_id=row_id,
        )
    )
    return False


def warn_about_metals(
    structure: StructureInfo, row_number: int, row_id: str, report: ValidationReport
) -> None:
    """ポケット内の金属を警告する。

    金属は通常の非結合パラメータでは流れ出し、目的の相互作用の幾何を壊す。
    プロダクトは直せないが、見えるようにはできる。
    """
    if not structure.metals:
        return
    report.add(
        Issue(
            ErrorCode.INVALID_RECEPTOR,
            f"金属が入っている: {', '.join(name for name, _ in structure.metals)}",
            "金属は通常の非結合パラメータでは流れ出し、目的の相互作用の幾何を壊す。"
            "拘束または専用パラメータの指定が要る",
            severity="warning",
            row=row_number,
            column="PDB",
            row_id=row_id,
        )
    )


def check_disk(config: Config, n_rows: int, report: ValidationReport) -> None:
    """投入前にディスクを見る。

    run の開始時だけでは足りない（共有ファイルシステムなので途中で消える）ので、
    MD ジョブ側でも検査する。ここはあくまで入口の確認。
    """
    runs = n_rows * config.docking.top_n * config.md.replicas
    needed = runs * PER_RUN_GB
    try:
        free = free_disk_gb(Path.cwd())
    except OSError:
        return
    if free - needed < config.retention.min_free_gb:
        report.add(
            Issue(
                ErrorCode.DISK_SPACE_LOW,
                f"見積り {needed:.1f} GB（{runs} run）に対し空きが {free:.1f} GB しかない"
                f"（下限 {config.retention.min_free_gb:.1f} GB を確保できない）",
                "空きを作るか、docking.top_n か md.replicas を下げるか、"
                "output.keep を results にすること",
                severity="warning",
            )
        )


__all__ = [
    "PER_RUN_GB",
    "check_chains_exist",
    "check_disk",
    "check_id",
    "check_numeric_optionals",
    "check_pdb",
    "warn_about_metals",
]
