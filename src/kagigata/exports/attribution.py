"""記録を**どの点に割り当てるか**。同一性と共起がここを共有する。

`support.py` から切り出してある（1 モジュール 600 行の上限）。

**1 つの規則にまとめてあるのが要点。** レビュー指摘 [P1] 5 巡: 「この記録は
どの点を支持したのか」を 2 か所で別々に決めていた。同一性の判定だけ「近い方の
座標」に直し、**共起の集計は半径だけで足し続けていた**ので、1.318 Å 離れた
ピリダジンの N1 と N2（交互に結合、同時成立は 0/12）が **12/12** と報告された
（`r68=0` で半径が既定 1.5 Å になり、相手側の記録が両方の点に入った）。

割り当ては 1 回だけ作り、同一性も支持フレームもそれを読む。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .cooccurrence import Occupancy, _row_key, _tolerance_of


def centre_of(row: dict[str, Any]) -> tuple[float, float, float] | None:
    """その行の座標。読めないときは `None`。"""
    try:
        return (float(row["x"]), float(row["y"]), float(row["z"]))
    except (KeyError, TypeError, ValueError):
        return None


@dataclass
class Place:
    """**1 つの座標**と、そこに割り当てられた記録。

    `rows` はこの座標を出した行（順位順。`rows[0]` が代表）。
    `by_frame` は (run, フレーム) → そのフレームでこの座標を担った定義原子。
    """

    centre: tuple[float, float, float]
    rows: list[dict[str, Any]] = field(default_factory=list)
    by_frame: dict[tuple[str, int], frozenset[str]] = field(default_factory=dict)

    @property
    def frames(self) -> set[tuple[str, int]]:
        """この座標が成立していた (run, フレーム)。"""
        return set(self.by_frame)

    @property
    def radius(self) -> float:
        """この座標の広がり（`r68`、無ければ既定）。"""
        return max(_tolerance_of(self.rows[0]), 0.0)

    def absorb(self, other: Place) -> None:
        """同じフィーチャと判定した座標を畳む。**行だけを引き継ぐ。**

        フレームは引き継がない。**畳んだあとに割り当てをやり直す**
        （`attribute`）ので、記録は 1 件ずつ採用座標との距離で判定される。

        レビュー指摘 [P1]: 相手の座標（＝その行の点の**平均位置**）が自分の
        半径内かで、そのフレームを**丸ごと**採用していた。実測（ハイドロキノン
        18 フレーム）— O2 の H 結合はフレーム 14・15 だけで、その両方で O1 の
        実座標は採用した O1 の中心から 1.75 Å（半径 1.50 の外）なので共起は
        0/18 なのに、後半の接触の**平均**が 1.30 Å で半径内だったため 2/18 と
        報告した。逆向きも再現する（平均 1.80 Å、フレーム 14・15 の実座標
        1.20 Å で、本当は 2/18 なのに 0/18）。**平均ではなく各フレームの実座標**
        で照合する。
        """
        self.rows.extend(other.rows)


def places_of(rows: list[dict[str, Any]]) -> list[Place]:
    """同じ鍵の行たちを**座標ごと**にまとめる（記録はまだ見ない）。

    `rows` は 1 つの点同一性キー（族 + リガンド側の残基）に属する適格な行で、
    順位順に並んでいること。同じ座標の行は 1 つの `Place` に入る。
    """
    places: list[Place] = []
    for row in rows:
        centre = centre_of(row)
        if centre is None:
            continue
        for place in places:
            if place.centre == centre:
                place.rows.append(row)
                break
        else:
            places.append(Place(centre=centre, rows=[row]))
    return places


def attribute(places: list[Place], occupancy: Occupancy | None) -> None:
    """記録を**1 件ずつ**、最も近い座標へ割り当てる（`by_frame` を作り直す）。

    ## 割り当ては「渡された座標の中で最も近いもの」

    半径だけで決めると、近接した別々のフィーチャの記録が**両方の点に入る**
    （実測: 1.318 Å 離れたピリダジンの N1 と N2 で、交互結合なのに共起 12/12）。
    等距離のときは両方に数える（どちらとも言えないので捨てない）。

    半径は「その座標の広がり」なので、**最も近い座標の半径の外なら誰にも
    割り当てない**（別の場所で成立したフレームを支持に数えない。実測: リガンドが
    7.5 Å 平行移動した後の記録を数えて 0/12 を 4/12 と報告した）。

    **同一性を決めたあとにもう一度呼ぶ。** 畳んだ座標の行の記録も、採用した
    中心と半径に対して 1 件ずつ判定されるようになる（レビュー指摘 [P1]:
    平均位置で丸ごと採否していたので過大にも過小にも出た）。
    """
    for place in places:
        place.by_frame.clear()
    if occupancy is None or not places:
        return
    radius = {index: place.radius for index, place in enumerate(places)}
    seen: set[tuple[str, ...]] = set()
    for place in places:
        for row in place.rows:
            key = _row_key(row)
            if key in seen:
                continue
            seen.add(key)
            for entry in occupancy.entries(key) or ():
                for index in _nearest(entry.point, places, radius):
                    target = places[index]
                    at = (entry.run_id, entry.frame)
                    target.by_frame[at] = target.by_frame.get(at, frozenset()) | entry.atoms


def _nearest(
    point: tuple[float, float, float],
    places: list[Place],
    radius: dict[int, float],
) -> list[int]:
    """その記録を割り当てる座標の添字（等距離なら複数）。半径の外なら空。"""
    gaps = [sum((point[axis] - place.centre[axis]) ** 2 for axis in range(3)) for place in places]
    least = min(gaps)
    return [
        index
        for index, gap in enumerate(gaps)
        if gap == least and gap <= radius[index] * radius[index]
    ]
