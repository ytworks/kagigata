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
from math import dist, isfinite
from typing import Any

from .cooccurrence import Occupancy, Occupied, _row_key, _tolerance_of

#: 水素とその同位体の綴りの頭文字（重水素 `D`、三重水素 `T`）。
#:
#: レビュー指摘 [P2]: `H` 始まりだけを水素としていたので、**重水素化した
#: リガンド**（原子名 `D8` / `D11`）で供与重原子が決まらず、版 33 の成果物から
#: Donor の片方が消えた。
_HYDROGEN_HEADS = ("H", "D", "T")


def is_hydrogen_name(name: str, resname: str) -> bool:
    """その原子名が水素（同位体を含む）か。PDB の綴りで判断する。

    `H`, `HA`, `1HB`, `HD21` のほか、**重水素 `D8` と三重水素 `T1`** も水素と
    する（同位体標識したリガンドで使われる）。

    **残基名と同じ綴りは水素にしない。** 単独の金属イオンは原子名が残基名と
    同じなので（`HG` = 水銀、`HO` = ホルミウム、`DY` = ジスプロシウム、
    `TB` = テルビウム）、そこで取り違えない。
    """
    stripped = name.strip().upper().lstrip("0123456789")
    if not stripped.startswith(_HYDROGEN_HEADS):
        return False
    return name.strip().upper() != resname.strip().upper()


#: 構成原子が**1 個**の fdef 定義。RDKit の `BaseFeatures.fdef` から取る。
_SINGLE_ATOM_DEFINITIONS = {
    "SingleAtomAcceptor",
    "SingleAtomDonor",
    "PosN",
    "HalogenAcceptor",
    "ThreeWayAttach",
    "Nitro2",
    "ChainTwoWayAttach",
}


def _single_atom_of(row: dict[str, Any]) -> set[frozenset[str]]:
    """`point_atoms` が無い旧成果物から定義を復元する（**単原子の定義だけ**）。

    レビュー指摘 [P2]: 解析版 33 の成果物には `point_atoms` 列が無いので
    「判定できない」として畳み、**毎フレーム観測された O2 の点が消えた**
    （元のクエリは O1・O2 の 2 点・共起 12/12）。旧 CSV には
    `point_definition = SingleAtomAcceptor` と `ligand_atom_names = O1 / O2` が
    残っている。

    **単原子の定義なら、座標を決めた原子は接触原子そのもの**である（これは
    推測ではなく定義の性質）。だから接触原子が 1 個に決まっている行に限り、
    それを定義として使える。複数原子の定義（環など）では接触原子は部分集合に
    なり得るので復元しない。
    """
    if str(row.get("point_definition") or "") not in _SINGLE_ATOM_DEFINITIONS:
        return set()
    resname = str(row.get("ligand_resname") or "")
    # **重原子だけを見る。** ProLIF の H 結合ドナーの接触原子は**水素を含む**
    # （レビュー指摘 [P2]: 版 33 の `ligand_atom_names` が `H8;O1` だったので
    # 「原子が 1 個」を満たさず、毎フレーム観測された O2 の点が消えた）。
    # 座標を決めるのは供与重原子である（版 12 で同じ判断をしている）。
    heavy = {
        name.strip()
        for name in str(row.get("ligand_atom_names") or "").split(";")
        if name.strip() and not is_hydrogen_name(name, resname)
    }
    return {frozenset(heavy)} if len(heavy) == 1 else set()


def heavy_atoms(names: Any, resname: str) -> set[str]:
    """原子名の並びから**重原子だけ**を取る（水素とその同位体を除く）。"""
    found: set[str] = set()
    for name in names or ():
        label = str(name).strip()
        if label and not is_hydrogen_name(label, resname):
            found.add(label)
    return found


def single_atom_definition(row: dict[str, Any], names: Any) -> frozenset[str] | None:
    """`names` から**単原子の定義**を復元する。できなければ `None`。

    `point_atoms` を持たない旧成果物のための経路である。**単原子フィーチャなら
    座標を決めた原子は接触原子そのもの**なので（これは推測ではなく定義の性質）、
    接触原子の重原子が 1 個に決まっている行では定義として使える。

    環など複数原子の定義では接触原子は部分集合になり得るので復元しない。
    数えるのは重原子だけで、ProLIF の H 結合ドナーの接触原子は水素（同位体を
    含む）を伴う（実測: 版 33 の `H8;O1` / `D8;O1`）。
    """
    if str(row.get("point_definition") or "") not in _SINGLE_ATOM_DEFINITIONS:
        return None
    heavy = heavy_atoms(names, str(row.get("ligand_resname") or ""))
    return frozenset(heavy) if len(heavy) == 1 else None


def defining_atoms(entry: Occupied, row: dict[str, Any]) -> frozenset[str]:
    """その記録が**その座標を決めた**定義原子。

    新しい記録は `point_atoms` を持つ。持たない旧記録では、**単原子の定義に
    限って**そのフレームの接触原子から復元する（レビュー指摘 [P2]: 版 33 の
    Parquet にはフレームごとの原子名と座標が残っているのに読んでいなかったので、
    反転するリガンドの Donor が 1 点に潰れた）。
    """
    if entry.atoms or entry.contact_centroid:
        return entry.atoms
    recovered = single_atom_definition(row, entry.contact_atoms)
    return recovered if recovered else frozenset()


def centre_of(row: dict[str, Any]) -> tuple[float, float, float] | None:
    """その行の座標。読めないときは `None`。"""
    try:
        centre = (float(row["x"]), float(row["y"]), float(row["z"]))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return centre if all(isfinite(value) for value in centre) else None


@dataclass
class Place:
    """**1 つの座標**と、そこに割り当てられた記録。

    `rows` はこの座標を出した行（順位順。`rows[0]` が代表）。
    `by_frame` は (run, フレーム) → そのフレームでこの座標を担った定義原子。
    """

    centre: tuple[float, float, float]
    rows: list[dict[str, Any]] = field(default_factory=list)
    by_frame: dict[tuple[str, int], frozenset[str]] = field(default_factory=dict)
    #: `r68` が空の行に使う宣言半径（`snapshot.coord_tolerance_a`）。
    #: **ここが共起の判定そのものを決める**ので、絵だけに届けても足りない
    #: （レビュー指摘 2 巡目 [P2]: HTML と PyMOL には 3.0 Å が届くのに、
    #: 検索クエリは 1.5 Å のままだった。実測で、点の記録を 2.0 Å 動かすと
    #: 1.5 でも 3.0 でも共起 0/1 になる）。
    coord_tolerance_a: float | None = None

    @property
    def frames(self) -> set[tuple[str, int]]:
        """この座標が成立していた (run, フレーム)。"""
        return set(self.by_frame)

    @property
    def radius(self) -> float:
        """この座標の広がり（`r68`、無ければ**設定の宣言半径**）。"""
        return max(_tolerance_of(row, self.coord_tolerance_a) for row in self.rows)

    def absorb(self, other: Place) -> None:
        """同一性の判定が終わるまで、各フレームで観測した定義原子を全て持つ。

        共起を数える前に `attribute` が採用座標で割り当てをやり直す。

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
        for at, atoms in other.by_frame.items():
            self.by_frame[at] = self.by_frame.get(at, frozenset()) | atoms


def places_of(rows: list[dict[str, Any]], *, coord_tolerance_a: float | None = None) -> list[Place]:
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
            # 復元誤差の範囲にある同じ定義の接触は、同時に比較できるよう
            # 最初の割り当て前にまとめる。異なる定義の近接点は分けておく。
            if place.centre == centre or (
                dist(place.centre, centre) <= 0.1
                and _definitions_of_place(place) & definitions_of(row)
            ):
                place.rows.append(row)
                break
        else:
            places.append(Place(centre=centre, rows=[row], coord_tolerance_a=coord_tolerance_a))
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
                # 同じ対称クラスの接触でも、fdef に当たらない原子の重心は
                # 検索点を支持しない。近さでの割り当てや旧形式の復元に回さない。
                if entry.contact_centroid:
                    continue
                atoms = defining_atoms(entry, row)
                for index in _belongs_to(entry, atoms, places, radius):
                    target = places[index]
                    at = (entry.run_id, entry.frame)
                    target.by_frame[at] = target.by_frame.get(at, frozenset()) | atoms


def _belongs_to(
    entry: Occupied,
    atoms: frozenset[str],
    places: list[Place],
    radius: dict[int, float],
) -> list[int]:
    """その記録を割り当てる座標の添字。

    **定義原子が一意に決まるなら、それで対応を決める** — 距離だけで決めると、
    リガンドが動いたときに**別の原子の点**に入る（レビュー指摘 [P1]: 実測で
    後半 6 フレームの N1 が N2 の中心から 0.418 Å になり、N1 の接触が N2 に
    入って共起 18/18 が 12/18 になった）。距離はそのあと、**その座標自身の
    半径**との検査に使う。

    定義原子に一致する座標が**複数**あるときは、**その候補の中で**距離を比べる。
    レビュー指摘 [P1]: 候補が複数だと全点から最近傍を選んでいたので、**定義の
    違う点**に入った（実測: 1,2,3-トリアジンで左右の点を担う原子が `N1|N3`、
    中央が常に `N2`。0.90 Å 移動後に片端の窒素の記録が中央の点から 0.45 Å に
    なり、そちらへ割り当てて共起 18/18 が 12/18 になった）。

    定義原子がどの座標にも一致しないとき（旧記録で定義が取れないなど）だけ、
    全点から最も近い座標に割り当てる。
    """
    if atoms:
        owners = [
            index for index, place in enumerate(places) if atoms in _definitions_of_place(place)
        ]
        if owners:
            return _nearest(entry.point, places, radius, candidates=owners)
    return _nearest(entry.point, places, radius)


def _definitions_of_place(place: Place) -> set[frozenset[str]]:
    """その座標の行が挙げるフィーチャ定義（`point_atoms`、無ければ復元）。"""
    return {definition for row in place.rows for definition in definitions_of(row)}


def definitions_of(row: dict[str, Any] | Place) -> set[frozenset[str]]:
    """1 行または統合後の全行が挙げる定義。環の部分一致は同一視しない。"""
    if isinstance(row, Place):
        return _definitions_of_place(row)
    found: set[frozenset[str]] = set()
    for definition in str(row.get("point_atoms") or "").split("|"):
        atoms = frozenset(name.strip() for name in definition.split("+") if name.strip())
        if atoms:
            found.add(atoms)
    if not found:
        recovered = single_atom_definition(row, str(row.get("ligand_atom_names") or "").split(";"))
        if recovered:
            found.add(recovered)
    return found


def _nearest(
    point: tuple[float, float, float],
    places: list[Place],
    radius: dict[int, float],
    candidates: list[int] | None = None,
) -> list[int]:
    """その記録を割り当てる座標の添字（等距離なら複数）。半径の外なら空。

    `candidates` を渡すと**その中だけ**で比べる。定義原子が一致する点が複数
    あるとき、定義の違う点を候補に入れてはいけない（レビュー指摘 [P1]）。
    """
    among = candidates if candidates is not None else list(range(len(places)))
    if not among:
        return []
    gaps = {
        index: sum((point[axis] - places[index].centre[axis]) ** 2 for axis in range(3))
        for index in among
    }
    least = min(gaps.values())
    return [
        index
        for index in among
        if gaps[index] == least and gaps[index] <= radius[index] * radius[index]
    ]
