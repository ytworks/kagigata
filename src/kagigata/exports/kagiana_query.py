"""kagiana 用のファーマコフォアクエリ。

対になるツール [kagiana](https://github.com/ytworks/kagiana)（鍵穴）の
`pharm3d --pharmacophore` が読む形式そのままで書く:

    feature_type,X,Y,Z
    Donor,-3.606,0.408,0.856
    Acceptor,4.101,0.237,-0.398

**`feature_type` は RDKit の feature family 名でなければならない。** kagiana は
fdef が定義する族名を要求し、綴り違いは「ヒット 0 件」ではなく入力エラーになる。
だから `pharm/mapping.py` の語彙をそのまま使っている。

**kagiana は全点一致を要求する。** 点を多く出すとヒットが出なくなるので、上位 K 点に
絞る（既定 4）。全部出すのは「何にも一致しないクエリ」を作ることに等しい。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ..files import atomic_write
from ..io.schema import PHARMACOPHORE_TYPES

#: kagiana の feature-point CSV の列。
COLUMNS = ("feature_type", "X", "Y", "Z")

#: kagiana が読めない種。ハロゲンは fdef に族が無いので寄せ先を使う。
#: 寄せ方は `pharm/mapping.py` が持つ判断と揃える。
UNSUPPORTED: dict[str, str] = {}


def select_points(rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """クエリに出す点を選ぶ。

    選び方は「ティア順→順位順」で、**同じ残基から複数の点を出さない**。同じ残基の
    別サブサイトを両方入れると、全点一致の条件を同時に満たせなくなる（リガンドは
    1 つの基を 2 箇所に置けない）。
    """
    chosen: list[dict[str, Any]] = []
    seen_features: set[tuple[Any, Any]] = set()
    for row in sorted(rows, key=lambda item: item.get("rank") or 10**9):
        if row.get("x") in ("", None):
            continue
        if str(row.get("pharmacophore_type", "")) not in PHARMACOPHORE_TYPES:
            continue
        # 同じ (残基, リガンドフィーチャ) から 2 点出さない。
        key = (row.get("protein_resseq"), row.get("ligand_feature_id"))
        if key in seen_features:
            continue
        seen_features.add(key)
        chosen.append(row)
        if len(chosen) >= top_k:
            break
    return chosen


def write_query(path: str | Path, rows: list[dict[str, Any]], top_k: int = 4) -> tuple[Path, int]:
    """クエリ CSV を書く。返すのは (パス, 書いた点の数)。"""
    target = Path(path)
    chosen = select_points(rows, top_k)
    with atomic_write(target, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in chosen:
            writer.writerow(
                [
                    row["pharmacophore_type"],
                    f"{float(row['x']):.3f}",
                    f"{float(row['y']):.3f}",
                    f"{float(row['z']):.3f}",
                ]
            )
    return target, len(chosen)


__all__ = ["COLUMNS", "select_points", "write_query"]


def write_queries_per_mode(
    exports_dir: Any, rows_by_pose: dict[int, list[dict[str, Any]]], *, top_k: int
) -> list[dict[str, Any]]:
    """**結合モードごとに** kagiana のクエリを出す。

    レビュー指摘 [P1]: 全ポーズの行を 1 つの `write_query` に渡していた。
    順位はポーズごとに 1 から振り直されるので、上位 2 点に**別々のポーズの
    1 位**が入る。kagiana は全点一致を要求するので、**実際には共存しなかった点が
    同一分子への必須条件になる**。

    ポーズが 1 つなら従来どおり `kagiana_query.csv`。複数あるときは
    `kagiana_query.pose_<n>.csv` を出し、どれを使うかは利用者が決める
    （こちらが「正しいポーズ」を選んではいけない。それは MD が答える問いでは
    なく、利用者の仮説である）。
    """
    from pathlib import Path

    directory = Path(exports_dir)
    written: list[dict[str, Any]] = []
    poses = sorted(rows_by_pose)
    for pose_index in poses:
        rows = rows_by_pose[pose_index]
        if not rows:
            continue
        name = "kagiana_query.csv" if len(poses) == 1 else f"kagiana_query.pose_{pose_index}.csv"
        path, n_points = write_query(directory / name, rows, top_k=top_k)
        written.append(
            {
                "path": str(path),
                "binding_mode_id": f"pose_{pose_index}",
                "n_points": n_points,
                "top_k": top_k,
            }
        )
    return written
