"""run ディレクトリの中の**行の場所**と、出力 CSV の読み方。

`runner/postrun.py` から切り出してある（1 モジュール 600 行の上限）。
`postrun` と `rerank` の両方が使うので、どちらからも下向きに参照できる
ところに置く。**何も書かない。**
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .retention import PostRunError

#: 出力が置かれる場所（run ディレクトリから見た相対）。
ROWS_DIRNAME = "rows"
EXPORTS_DIRNAME = "exports"
CSV_NAME = "pharmacophores.csv"
PYMOL_NAME = "pharmacophores.pml"
QUERY_NAME = "kagiana_query.csv"


@dataclass(frozen=True)
class RowOutputs:
    """1 行ぶんの出力の場所。"""

    row_id: str
    exports_dir: Path
    csv_path: Path


def find_rows(run_dir: str | Path) -> list[RowOutputs]:
    """run ディレクトリの中の行を見つける。**何も書かない。**

    成果物は行ごとに `rows/<ID>/exports/` に出る。`run` を通さずにここだけを
    叩く利用者が居るので、無いときは名指しで落ちる。
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise PostRunError(
            "no_run_dir",
            f"{root} が無い",
            "`kagigata run --output` で作ったディレクトリを渡すこと",
        )
    found: list[RowOutputs] = []
    for row_dir in sorted((root / ROWS_DIRNAME).glob("*")):
        if not row_dir.is_dir():
            continue
        csv_path = row_dir / EXPORTS_DIRNAME / CSV_NAME
        if csv_path.exists():
            found.append(
                RowOutputs(row_id=row_dir.name, exports_dir=csv_path.parent, csv_path=csv_path)
            )
    if not found:
        raise PostRunError(
            "no_results",
            f"{root} に {CSV_NAME} が無い",
            f"`{root}/{ROWS_DIRNAME}/<ID>/{EXPORTS_DIRNAME}/` に出力があるか確かめること",
        )
    return found


def read_rows(csv_path: str | Path) -> list[dict[str, Any]]:
    """出力 CSV を行の辞書として読む。先頭のコメント行（`#`）は飛ばす。"""
    path = Path(csv_path)
    with path.open(encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def read_versions(csv_path: str | Path) -> dict[str, str]:
    """出力 CSV のヘッダが名乗る版と**モード**。

    無い鍵は入らない。**現在の定数で埋めない** — レビュー指摘 [P2]: 3D ビューアが
    現在の定数を書いていたので、解析版 18 の CSV から作ったページが「解析版 42」と
    自称した。旧版とは残基帰属の扱いが違うので、どの版で測ったかを後から
    確かめられなくなる。
    """
    found: dict[str, str] = {}
    try:
        with Path(csv_path).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.startswith("#"):
                    break
                for field in line.lstrip("#").split():
                    name, _, value = field.partition("=")
                    # **`mode` も読む。** 行が 0 件の成果物では、行から
                    # モードを取れない（レビュー指摘 2 巡目 [P2]: 接触 0 件の
                    # 行を `report` で書き直すと、絵が MD の約束に戻った）。
                    # ヘッダは成果物の自己記述なので、行が無くても残っている。
                    if (
                        name
                        in (
                            "analysis_version",
                            "ranking_version",
                            "snapshot_score_version",
                            "mode",
                        )
                        and value
                    ):
                        found[name] = value
    except OSError:
        return {}
    return found


def read_analysis_version(csv_path: str | Path) -> str:
    """出力 CSV が**どの解析版で作られたか**（ヘッダコメントから）。無ければ空。

    レビュー指摘 [P1]: 過去版の成果物を `report --query` に渡すと、その版の
    誤った帰属のまま「検証済みの必須点」を再出力した。実測 — 解析版 18 の
    PPI 成果物から 4 点が `cooccurrence_verified=true` で出て、第 3 点の対応表は
    `L:LEU505`（入力の 505 は HIS、LEU は 505A）、第 1 点には LEU に存在しない
    `CB;CE2` が入った。版を見て、帰属を直した版より古ければ未検証に倒す。
    """
    path = Path(csv_path)
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.startswith("#"):
                    break
                for field in line.lstrip("#").split():
                    name, _, value = field.partition("=")
                    if name == "analysis_version" and value:
                        return value
    except OSError:
        return ""
    return ""


__all__ = [
    "CSV_NAME",
    "EXPORTS_DIRNAME",
    "PYMOL_NAME",
    "QUERY_NAME",
    "ROWS_DIRNAME",
    "RowOutputs",
    "find_rows",
    "read_analysis_version",
    "read_rows",
    "read_versions",
]
