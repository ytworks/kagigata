"""投入構造 1 つの行から、測っていない数値を落とす。**唯一の絞り口。**

## なぜ `analysis/rank.py` を分岐させないか

あのモジュールの docstring は「スコアは物理量ではない」から始まる MD についての
一貫した主張で、`if mode == "snapshot"` を足すと**全ての行の前提が二重になる**。
だから `rank_groups` は今までどおり走らせ（計算するのはスナップショットが残す量
そのもの — 距離・点・クラスタ・fdef の印）、**そのあとで落とす**。

退化した値を計算して捨てるのは無駄に見えるが、1 行あたり 1 ms 程度である。
代わりに得られるのは「MD の数値が 1 つも動かない」という保証で、
`ANALYSIS_VERSION` と `RANKING_VERSION` を上げなくてよい根拠がそこにある。

## 2 か所で落とす（どちらも同じ表を読む）

1. `finalise` — `analyse_and_export` が `rows_for` のあとに呼ぶ。本線。
2. `redact_row` — `exports/csv_out.rows_for` の各行の最後。**保険。**
   `rank_groups → rows_for` を直に呼ぶ経路（テストと `rank` の一部）があるので、
   行自身の `source_mode` を見て効くようにしてある。候補の行の印が落ちた
   という過去の壊れ方（`_mark_candidate` が `csv_out` に在る理由）と同じ形である。

落とす列の表は `io/single_frame.py` にあり、**既定は「空にする」**。あとで
判断せずに足された列は、未獲得の数値を漏らすのではなく消える。
"""

from __future__ import annotations

from typing import Any, Final

from ..io.single_frame import BLANK
from ..io.vocabulary import SNAPSHOT_MODE

#: 検出されたことを残す列。`occupancy` を空にする代わりにこれが持つ。
#:
#: **`occupancy = 1.0` を出さない理由。** あれは `core=True` でファイル中で最も
#: 読まれる数であり、全行 1.00 は持続性指標の最大値として読まれる。しかも
#: 消費先が 4 つ（2D 図の辺の太さ・ビューアのつまみ・`.pml` のラベル・
#: 候補の行の印）あり、それぞれ別の形で悪化させる。
DETECTED_COLUMN = "snapshot_detected"

#: `flags` から落とす印。**測っていない量について主張する印である。**
#:
#: `flags` は列としては `measured`（候補の印や帰属の不定はそのまま意味を持つ）だが、
#: 中身に MD 由来の印が混ざる。1 フレームでは:
#:
#: - `lifetime_mostly_censored` が**全行に必ず付く**（1 つのエピソードが
#:   最初と最後のフレームに触るので定義上すべて打ち切り）。空にした寿命について
#:   主張する印になる
#: - `no_ci_low_n_eff` は「区間を出していない」の注記だが、スナップショットでは
#:   `n_eff` の概念自体が無い（指標の系列が存在しない）
#: - `pose_drifted` / `frame_unreliable` は動く機会と重ね合わせを前提にしている
#: - `not_localized` は多峰性の検査を通ったことを含意する（1 点では検査が走らない）
MD_ONLY_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "lifetime_mostly_censored",
        "no_ci_low_n_eff",
        "pose_drifted",
        "frame_unreliable",
        "not_localized",
    }
)


def is_snapshot_row(row: dict[str, Any]) -> bool:
    """その行が投入構造 1 つから出たものか。**行自身が名乗る値で見る。**"""
    return str(row.get("source_mode") or "") == SNAPSHOT_MODE


def was_detected(row: dict[str, Any]) -> bool:
    """この接触が観測されたか。**モードに依らない述語。**

    候補の行の印（`alternative_point_definition` / `candidate_not_observed`）は
    「観測されたか」で決まる。MD では `occupancy > 0` がそれを表すが、
    スナップショットでは `occupancy` を空にするので、同じ問いに 2 つの出所で答える:
    `snapshot_detected` が既に書かれていればそれ、無ければ占有率。

    **ここを分けないと検索クエリから候補の行が静かに消える** —
    `exports/query_points._unusable_reason` が `candidate_not_observed` の行を
    落とすので、全候補が未観測の印を付けられると実在の候補まで落ちる。
    """
    value = row.get(DETECTED_COLUMN)
    if isinstance(value, bool):
        return value
    text = str(value if value is not None else "").strip().lower()
    if text in ("true", "false"):
        return text == "true"
    try:
        return float(row.get("occupancy") or 0.0) > 0.0
    except (TypeError, ValueError):  # pragma: no cover - 占有率は必ず数値で入る
        return False


def redact_row(row: dict[str, Any]) -> None:
    """1 行から、測っていない数値を落とす。**スナップショットの行だけ。**

    **検出の事実を先に取り出してから空にする。** 順序を逆にすると
    `snapshot_detected` が全行 `False` になる（一度そうなった。`rows_for` が
    行ごとに空にするので、あとの工程からは占有率が見えない）。

    `BLANK` の列を空文字にする。削除ではなく空にするのは、出力 CSV の列の集合が
    モードで変わらないこと（`extrasaction="ignore"` と `dict.fromkeys` の前提）を
    保つためである。**何度呼んでも同じ結果になる**（2 つの入口があるので要る性質）。
    """
    if not is_snapshot_row(row):
        return
    if not str(row.get(DETECTED_COLUMN) if row.get(DETECTED_COLUMN) is not None else "").strip():
        row[DETECTED_COLUMN] = was_detected(row)
    for name in BLANK:
        if name in row:
            row[name] = ""
    if "flags" in row:
        row["flags"] = strip_md_flags(row.get("flags"))


def strip_md_flags(flags: Any) -> str:
    """`flags` から MD 由来の印を落とす。**順序は保つ。**

    空にした列について主張する印を残すと、列が空であることの意味が壊れる
    （`lifetime_mostly_censored` は 1 フレームでは全行に必ず付く）。
    """
    text = str(flags if flags is not None else "").strip()
    if not text:
        return ""
    kept = [part for part in text.split(";") if part.strip() and part.strip() not in MD_ONLY_FLAGS]
    return ";".join(kept)


def finalise(rows: list[dict[str, Any]], ranked: list[Any]) -> None:
    """ポーズ 1 つぶんの行を仕上げる。本線の絞り口。

    順位と幾何スコアは別の版定数を持つので、ここには入れない（`docs/protocol.md`
    の「スナップショットモードで主張できないこと」）。
    """
    del ranked  # いまは行だけで足りる（スコアが入ると ranked から読む）
    for row in rows:
        redact_row(row)


__all__ = [
    "DETECTED_COLUMN",
    "MD_ONLY_FLAGS",
    "finalise",
    "is_snapshot_row",
    "redact_row",
    "strip_md_flags",
    "was_detected",
]
