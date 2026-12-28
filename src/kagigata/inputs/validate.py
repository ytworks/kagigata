"""入力 CSV を1パスで検証する。**何も書かない。**

設計の要点は3つ。

1. **全ての問題をまとめて返す。** 最初の誤りで止めると、利用者は直して走らせ直すのを
   何度も繰り返す。AI エージェントにとっては特に高くつく。だから例外を投げず、
   見つけた全てを報告に積んで返し、終了コードは呼び出し側（CLI）が決める。
2. **何も書かない。** 拒否で終わったとき run ディレクトリが無傷であることを単体テストで
   保証する。計算に入る前の門である。
3. **全ての問題に対処法を付ける。** `Issue` が空の hint を受け付けない。

このモジュールは組み立て役で、検査そのものは `checks*.py` にある
（`checks_smallmol` / `checks_ppi` / `checks_snapshot` は互いを import しない）。
"""

from __future__ import annotations

import csv
from pathlib import Path

from ..config.schema import Config
from ..errors import ErrorCode
from . import checks, checks_ppi, checks_smallmol, checks_snapshot
from .report import Issue, ValidationReport
from .rows import (
    COLUMNS_BY_MODE,
    EXACTLY_ONE_BY_MODE,
    REFUSED_BY_MODE,
    Mode,
    PpiRow,
    SmallMoleculeRow,
    SnapshotRow,
)


def validate_file(
    path: str | Path,
    mode: Mode,
    config: Config | None = None,
    *,
    strict: bool = False,
    check_disk: bool = False,
    config_for_row: dict[str, Config] | None = None,
) -> ValidationReport:
    """CSV を読んで全行を検査する。例外は投げない。"""
    settings = config or Config()
    report = ValidationReport(mode=mode, path=Path(path), strict=strict)

    table = _read_table(Path(path), report)
    if table is None:
        return report

    header, records = table
    if not _check_header(header, mode, report):
        # **列の構成が壊れているときだけ**行の検査を飛ばす（全行が同じ誤りを出し、
        # 本当の問題が埋もれる）。余分な列を拒否しただけなら飛ばさない — 行は
        # ちゃんと読めるので、1 パスで全部返すという約束を守る。
        return report

    report.n_rows = len(records)
    seen_ids: dict[str, int] = {}
    for offset, record in enumerate(records):
        row_id = (record.get("ID") or "").strip()
        row_settings = (config_for_row or {}).get(row_id, settings)
        start = len(report.issues)
        parsed = _validate_row(record, offset + 2, mode, row_settings, seen_ids, report)
        if parsed is not None and not any(
            issue.severity == "error" for issue in report.issues[start:]
        ):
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


def _signature(mode: str) -> tuple[str, ...]:
    """そのモードを名乗る列。必須列と「ちょうど 1 つ」の組を合わせたもの。

    モードの取り違えを名指しするのに使う。`LIGAND_SDF` は snapshot の必須列では
    なく「ちょうど 1 つ」の片方なので、必須列だけを見ると
    **`--mode ppi` に SDF の CSV を渡した人に何も言えない**。
    """
    required, _ = COLUMNS_BY_MODE[mode]
    return required + EXACTLY_ONE_BY_MODE.get(mode, ())


def _check_header(header: list[str], mode: Mode, report: ValidationReport) -> bool:
    """必須列の有無と、モードの取り違えを見る。

    返すのは**行の検査に進めるか**。進めないのは「列の構成が壊れている」ときだけで、
    具体的には必須列が無い・「ちょうど 1 つ」の組がどちらも無い・モードの取り違え。
    そのときは全行が同じ誤りを出すので、本当の問題が埋もれる。

    **余分な列を拒否しただけでは止めない。** 行はちゃんと読めるのだから、
    止めると「`MD_NS` を消して流し直したら今度は界面が無いと言われた」という
    往復になる（1 パスで全部返すという約束の意味がそこにある）。
    """
    fatal = False
    required, optional = COLUMNS_BY_MODE[mode]
    exactly_one = EXACTLY_ONE_BY_MODE.get(mode, ())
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
        fatal = True

    # **「ちょうど 1 つ」はヘッダで 1 回見る。** 行ごとの検査でも見るが、どちらの列も
    # ヘッダに無いのは行の問題ではなくファイルの問題なので、行数ぶん繰り返さない。
    if exactly_one and not (present & set(exactly_one)):
        report.add(
            Issue(
                ErrorCode.INVALID_INPUT_CSV,
                f"{' か '.join(exactly_one)} のどちらかが要る（どちらも無い）",
                f"{exactly_one[0]} に配置済み配位子の SDF を、"
                f"または {exactly_one[1]} にリガンドとして見る鎖を書くこと",
                row=1,
            )
        )
        fatal = True

    # **満たせない列は黙って解決せず拒否する。** 汎用の「未知の列」警告では弱い —
    # `MD_NS` を書いた人は MD が走ると思っているし、`CHAIN` を書いた人は受容体鎖を
    # 指定したと思っている。どちらも黙って無視されるのが最悪である。
    refused = REFUSED_BY_MODE.get(mode, {})
    for name in header:
        if name in refused:
            reason, hint = refused[name]
            report.add(Issue(ErrorCode.INVALID_INPUT_CSV, reason, hint, row=1, column=name))

    # **モードの取り違えを名指しで報告する。** `--mode` を必須にしているのは、
    # ヘッダからの自動判定が惜しい間違いに対して不可解なエラーを出すから。
    # ただし明らかな不整合はそうと言ってやる。
    mine = set(_signature(mode))
    candidates = [
        (other, [name for name in _signature(other) if name in present and name not in mine])
        for other in COLUMNS_BY_MODE
        if other != mode
    ]
    foreign = sorted({name for _other, names in candidates for name in names})
    if foreign and missing:
        # **候補が複数なら全部挙げる。** 1 つに絞ると推測になる（`LIGAND_CHAINS` は
        # ppi と snapshot の両方が名乗る列である）。
        named = [other for other, names in candidates if names]
        report.add(
            Issue(
                ErrorCode.MODE_MISMATCH,
                f"--mode {mode} なのに他のモードの列がある: {', '.join(foreign)}"
                f"（{' / '.join(named)} の列）",
                f"`--mode {named[0]}` などを指定するか、列を {mode} のものに直すこと",
                row=1,
            )
        )
        fatal = True

    unknown = sorted(present - set(required) - set(optional) - set(refused))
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
    return not fatal


def _validate_row(
    record: dict[str, str],
    row_number: int,
    mode: Mode,
    config: Config,
    seen_ids: dict[str, int],
    report: ValidationReport,
) -> SmallMoleculeRow | PpiRow | SnapshotRow | None:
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

    built: SmallMoleculeRow | PpiRow | SnapshotRow | None
    if mode == "small-molecule":
        built = checks_smallmol.build_row(
            record, row_number, row_id, structure, overrides, config, report
        )
    elif mode == "ppi":
        built = checks_ppi.build_row(
            record, row_number, row_id, structure, overrides, config, report
        )
    else:
        built = checks_snapshot.build_row(
            record, row_number, row_id, structure, overrides, config, report
        )

    return built if (ok and built is not None) else None


__all__ = ["Issue", "ValidationReport", "validate_file"]
