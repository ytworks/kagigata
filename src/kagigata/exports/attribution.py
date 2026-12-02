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
        """同じフィーチャと判定した座標を畳む。

        **行は必ず引き継ぐ**（支持接触として記録の欠落を見るため）。
        **フレームは、相手の座標が自分の許容半径の中にあるときだけ**引き継ぐ。

        レビュー指摘 [P2]: 畳んだ接触の記録を無条件に足していたので、**別の場所で
        成立したフレーム**を書き出した座標の支持に数えた（リガンドが 7.5 Å
        平行移動した入力で、実際には 0/12 の組を 4/12 と報告した）。逆に、
        ゆらぎで割れただけの近い座標の記録は数えないと取りこぼす（代表の
        選び方で共起数が変わる）。境目は**この座標の広がり**である。
        """
        self.rows.extend(other.rows)
        gap = sum((other.centre[axis] - self.centre[axis]) ** 2 for axis in range(3))
        if gap > self.radius * self.radius:
            return
        for at, atoms in other.by_frame.items():
            self.by_frame[at] = self.by_frame.get(at, frozenset()) | atoms


def places_of(
    rows: list[dict[str, Any]],
    occupancy: Occupancy | None,
) -> list[Place]:
    """同じ鍵の行たちを**座標ごと**にまとめ、記録を近い座標へ割り当てる。

    `rows` は 1 つの点同一性キー（族 + リガンド側の残基）に属する適格な行で、
    順位順に並んでいること。

    ## 割り当ては「その鍵の全ての座標の中で最も近いもの」

    半径だけで決めると、近接した別々のフィーチャの記録が**両方の点に入る**
    （実測: 1.318 Å 離れたピリダジンの N1 と N2 で、交互結合なのに共起 12/12）。
    どの座標を支持した記録かは、**その鍵が持つ座標の中で最も近いもの**で決まる。
    等距離のときは両方に数える（どちらとも言えないので捨てない）。

    半径は「その座標の広がり」なので、**最も近い座標の半径の外なら誰にも
    割り当てない**（別のサブサイトのフレームを混ぜない）。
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
    if occupancy is None or not places:
        return places

    radius = {index: max(_tolerance_of(place.rows[0]), 0.0) for index, place in enumerate(places)}
    seen: set[tuple[str, ...]] = set()
    for place in places:
        for row in place.rows:
            key = _row_key(row)
            if key in seen:
                continue
            seen.add(key)
            for entry in occupancy.entries(key) or ():
                best = _nearest(entry.point, places, radius)
                for index in best:
                    target = places[index]
                    at = (entry.run_id, entry.frame)
                    target.by_frame[at] = target.by_frame.get(at, frozenset()) | entry.atoms
    return places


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
