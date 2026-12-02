"""入力 CSV を1パスで検証する。**何も書かない。**

設計の要点は3つ。

1. **全ての問題をまとめて返す。** 最初の誤りで止めると、利用者は直して走らせ直すのを
   何度も繰り返す。AI エージェントにとっては特に高くつく。だから例外を投げず、
   見つけた全てを報告に積んで返し、終了コードは呼び出し側（CLI）が決める。
2. **何も書かない。** 拒否で終わったとき run ディレクトリが無傷であることを単体テストで
   保証する。計算に入る前の門である。
3. **全ての問題に対処法を付ける。** `Issue` が空の hint を受け付けない。

このモジュールは組み立て役で、検査そのものは `checks*.py` にある
（`checks_smallmol` と `checks_ppi` は互いを import しない）。
"""

from __future__ import annotations

import csv
from pathlib import Path

from ..config.schema import Config
from ..errors import ErrorCode
from . import checks, checks_ppi, checks_smallmol
from .report import Issue, ValidationReport
from .rows import COLUMNS_BY_MODE, Mode, PpiRow, SmallMoleculeRow


def validate_file(
    path: str | Path,
    mode: Mode,
    config: Config | None = None,
    *,
    strict: bool = False,
    check_disk: bool = False,
) -> ValidationReport:
    """CSV を読んで全行を検査する。例外は投げない。"""
    settings = config or Config()
    report = ValidationReport(mode=mode, path=Path(path), strict=strict)

    table = _read_table(Path(path), report)
    if table is None:
        return report

    header, records = table
    _check_header(header, mode, report)
    if report.errors:
        # ヘッダが壊れているなら行の検査は意味を持たない（全行が同じ誤りを出し、
        # 本当の問題が埋もれる）。
        return report

    report.n_rows = len(records)
    seen_ids: dict[str, int] = {}
    for offset, record in enumerate(records):
        parsed = _validate_row(record, offset + 2, mode, settings, seen_ids, report)
        if parsed is not None:
            report.rows.append(parsed)

    if check_disk:
        checks.check_disk(settings, len(report.rows), report)
    return report


def _read_table(
    path: Path, report: ValidationReport
) -> tuple[list[str], list[dict[str, str]]] | None:
    """CSV を文字列のまま読む。

    pandas を使わないのは型推論を通さないため。識別子 `00123` が `123` になって
    返ってこないようにする（ankyra の規約）。
    """
    if not path.exists():
        report.add(
            Issue(
                ErrorCode.INPUT_NOT_FOUND,
                f"入力ファイルが無い: {path}",
                "パスを確かめること",
            )
        )
        return None
    try:
        # utf-8-sig にするのは、Excel が書いた CSV の BOM で1列目の名前が
        # 壊れるのを防ぐため。
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            records = [dict(row) for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        report.add(
            Issue(
                ErrorCode.INVALID_INPUT_CSV,
                f"CSV として読めない: {type(error).__name__}: {error}",
                "UTF-8 の CSV であることを確かめること",
            )
        )
        return None

    if not header:
        report.add(
            Issue(
                ErrorCode.INVALID_INPUT_CSV,
                "ヘッダ行が無い",
                "1行目に列名を書くこと（`kagigata schema input-smallmol` が一覧する）",
            )
        )
        return None
    if not records:
        report.add(
            Issue(
                ErrorCode.INVALID_INPUT_CSV,
                "データ行が1行も無い",
                "ヘッダの下に1行以上書くこと",
            )
        )
        return None
    return header, records


def _check_header(header: list[str], mode: Mode, report: ValidationReport) -> None:
    """必須列の有無と、モードの取り違えを見る。"""
    required, optional = COLUMNS_BY_MODE[mode]
    present = set(header)

    missing = [name for name in required if name not in present]
    if missing:
        report.add(
            Issue(
                ErrorCode.INVALID_INPUT_CSV,
                f"必須列が無い: {', '.join(missing)}",
                f"ヘッダに {', '.join(required)} を含めること",
                row=1,
            )
        )

    # **モードの取り違えを名指しで報告する。** `--mode` を必須にしているのは、
    # ヘッダからの自動判定が惜しい間違いに対して不可解なエラーを出すから。
    # ただし明らかな不整合はそうと言ってやる。
    other_mode: Mode = "ppi" if mode == "small-molecule" else "small-molecule"
    other_required, _ = COLUMNS_BY_MODE[other_mode]
    foreign = [name for name in other_required if name in present and name not in required]
    if foreign and missing:
        report.add(
            Issue(
                ErrorCode.MODE_MISMATCH,
                f"--mode {mode} なのに {other_mode} の列がある: {', '.join(foreign)}",
                f"`--mode {other_mode}` を指定するか、列を {mode} のものに直すこと",
                row=1,
            )
        )

    unknown = sorted(present - set(required) - set(optional))
    if unknown:
        report.add(
            Issue(
                ErrorCode.INVALID_INPUT_CSV,
                f"知らない列がある: {', '.join(unknown)}",
                "綴りを確かめること。未知の列は黙って無視せず警告にする"
                "（無視すると、設定したつもりの値が効かないまま計算が走る）",
                severity="warning",
                row=1,
            )
        )


def _validate_row(
    record: dict[str, str],
    row_number: int,
    mode: Mode,
    config: Config,
    seen_ids: dict[str, int],
    report: ValidationReport,
) -> SmallMoleculeRow | PpiRow | None:
    """1行を検査する。**途中で返らず全部の検査を通す**（問題をまとめて返すため）。"""
    row_id = (record.get("ID") or "").strip()
    ok = checks.check_id(row_id, row_number, seen_ids, report)

    structure = checks.check_pdb(record, row_number, row_id, report)
    if structure is None:
        ok = False

    overrides = checks.check_numeric_optionals(record, row_number, row_id, report)
    if overrides is None:
        ok = False
        overrides = {}

    if mode == "small-molecule":
        built: SmallMoleculeRow | PpiRow | None = checks_smallmol.build_row(
            record, row_number, row_id, structure, overrides, config, report
        )
    else:
        built = checks_ppi.build_row(
            record, row_number, row_id, structure, overrides, config, report
        )

    return built if (ok and built is not None) else None


__all__ = ["Issue", "ValidationReport", "validate_file"]
