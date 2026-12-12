"""調製の**再現性**と、補った水素の置き方。

2 つのことをしている。どちらも「最小化しない経路」のために在る:

1. **乱数を固定する**（`deterministic_placement` / `openmm_seed`）。水素の初期
   配置は `random.random()` で決まり、そのあとの局所最小化は CPU のスレッド数ぶん
   非決定的で、補完原子の緩和は OpenMM の積分器の乱数を使う。**3 つを別々に
   固定しないと構造が動く**（実測で順に 0.00027 nm、10 pm 級、6.09 Å）。
2. **平面の N–H の向きを化学で決める**（`align_planar_nh`）。PDBFixer が置いた
   向きが化学的に妥当でないことがあり、**既知の水素結合が検出下限を割る**。
   対象は「重原子 2 つ・水素 1 つ」の窒素 — 主鎖アミド・Trp NE1・His ND1/NE2・
   Arg NE。名前の表ではなく**幾何で選ぶ**（表にしたら主鎖アミドが漏れた）。

MD の経路には当てない（最小化と平衡化で水素が落ち着くので、ここで動かすと
既存の軌道の出発構造が変わる）。当てる理由は「最小化しない」ことそのものである。
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def _identity_of(atom: Any) -> tuple[str, int, str, str, str]:
    """原子の同一性（鎖・残基番号・挿入コード・残基名・原子名）。

    番号ではなくこれで追うのは、`addMissingHydrogens` が**トポロジを作り直す**
    ためである。
    """
    residue = atom.residue
    return (
        str(getattr(residue.chain, "id", "") or "A").strip() or "A",
        int(residue.id),
        str(getattr(residue, "insertionCode", "") or "").strip(),
        str(residue.name).strip(),
        str(atom.name).strip(),
    )


def hydrogen_identities(topology: Any) -> frozenset[tuple[str, int, str, str, str]]:
    """いま在る水素の同一性（鎖・残基番号・挿入コード・残基名・原子名）。

    **`addMissingHydrogens` の前に取る。** あれはトポロジを作り直すので番号では
    追えない。入力 PDB にあった水素と、調製が足した水素を**区別するため**に要る
    （`align_planar_nh` の `keep`）。
    """
    return frozenset(
        _identity_of(atom)
        for atom in topology.atoms()
        if atom.element is not None and atom.element.symbol == "H"
    )


def align_planar_nh(
    topology: Any,
    positions: Any,
    keep: frozenset[tuple[str, int, str, str, str]] = frozenset(),
) -> list[str]:
    """平面の N–H を**外角二等分線**に置き直す。返すのは直した原子の名前。

    `positions` をその場で書き換える。**重原子は 1 原子も動かさない。**

    `keep` は**動かしてはいけない水素**の同一性（`hydrogen_identities`）。
    入力 PDB にあった水素は**測った値**なので触らない（レビュー指摘 7 巡目 [P2]。
    実測: 中性子・X 線で精密化した 3INS を水素ごと渡すと、B:Leu6 の主鎖 H が
    入力位置から 0.250 Å 動き、N–H…O が 139.65° から 160.41° に変わって
    `Q_strict` が 0 から 1、スコアが 0.784382 から 1.0、順位が 7 から 3 になり、
    **上位 4 検索点の 1 点が疎水点から Donor に入れ替わった**）。
    直すのは**調製が足した水素だけ**である。

    調製は最小化をしないので、補った水素の向きは PDBFixer が置いたままになる。
    それが化学的に妥当でないことがあり、**既知の水素結合が検出下限を割る**
    （レビュー指摘 5 巡目 [P1]。実測: MDM2–p53 で p53 Trp23 のインドール NH →
    MDM2 Leu54 の主鎖 O は重原子 N–O が 2.831 Å なのに、HE1 が環平面から
    0.545 Å 外れていて N–H…O が **101.11°**。検出下限 130° を割るので接触表にも
    検索クエリにも出なかった。外角二等分線に置くと **149.98°** になり、
    順位 1 で戻る。シード 1・2・3 でも検出されなかったので、種の引きの問題では
    ない）。

    芳香平面の N–H は sp2 で**環平面内**にあり、2 つの環内隣接原子がなす角の
    外側を二等分する向きを取る。結合長は調製が置いた値をそのまま使う
    （向きだけを決める。長さは別の判断である）。

    **MD の経路には当てない**（`align_planar_nh=False` が既定）。あちらは最小化と
    平衡化で水素が落ち着くので、ここで動かすと既存の軌道の出発構造が変わる。
    当てる理由は「最小化しない」ことそのものである。
    """
    import numpy as np
    from openmm import unit

    coordinates = np.array(positions.value_in_unit(unit.nanometer), dtype=float)
    hydrogen_of: dict[int, list[int]] = {}
    heavy_of: dict[int, list[int]] = {}
    for first, second in topology.bonds():
        for atom, other in ((first, second), (second, first)):
            if atom.element is None or atom.element.symbol == "H":
                continue
            if other.element is not None and other.element.symbol == "H":
                hydrogen_of.setdefault(atom.index, []).append(other.index)
            else:
                heavy_of.setdefault(atom.index, []).append(other.index)

    by_index = {atom.index: atom for atom in topology.atoms()}
    fixed: list[str] = []
    for atom in topology.atoms():
        if atom.element is None or atom.element.symbol != "N":
            continue
        hydrogens = hydrogen_of.get(atom.index) or []
        neighbours = heavy_of.get(atom.index) or []
        # **判定は幾何だけで行う。重原子 2 つ・水素 1 つ。**
        #
        # はじめは残基と原子名の表（`TRP:NE1`, `HIS:ND1` …）で平面の N–H だけを
        # 選んでいたが、**主鎖アミドの N–H が漏れた**（レビュー指摘 6 巡目 [P1]:
        # 1YCR の p53 Phe19 の主鎖 NH → MDM2 Gln72 側鎖 O が、補完した H が
        # ペプチド平面から 0.598 Å 外れて N–H…O が 114.51°。検出下限 130° を
        # 割って出なかった）。
        #
        # この形（重原子 2・水素 1）の窒素は sp2 で平面にあり、2 つの重原子が
        # なす角の外側を二等分する向きを取る。主鎖アミド・Trp NE1・His ND1/NE2・
        # Arg NE がすべてこれで、**名前の表より広く、しかも推測が少ない**。
        #
        # 水素 2 つの窒素（Arg NH1/NH2・Asn ND2・Gln NE2）は回転の自由度が
        # あるので二等分線では決まらない。触らない。
        # プロリンの主鎖 N は水素 0 なので外れる。
        if len(hydrogens) != 1 or len(neighbours) != 2:
            continue
        # **入力 PDB にあった水素は動かさない。** あれは測った値である
        # （中性子・X 線で精密化した構造を水素ごと渡す利用者がいる）。
        # 直すのは調製が足した水素だけ。
        if keep and _identity_of(by_index[hydrogens[0]]) in keep:
            continue
        centre = coordinates[atom.index]
        first = coordinates[neighbours[0]] - centre
        second = coordinates[neighbours[1]] - centre
        first_norm, second_norm = np.linalg.norm(first), np.linalg.norm(second)
        if first_norm <= 0.0 or second_norm <= 0.0:
            continue
        bisector = -(first / first_norm + second / second_norm)
        length = float(np.linalg.norm(bisector))
        if length <= 1e-6:  # pragma: no cover - 一直線の環は無い
            continue
        hydrogen = hydrogens[0]
        bond = float(np.linalg.norm(coordinates[hydrogen] - centre))
        coordinates[hydrogen] = centre + bisector / length * bond
        fixed.append(
            f"{str(atom.residue.name).strip()}{atom.residue.id}"
            f".{str(getattr(atom.residue.chain, 'id', '') or 'A').strip()}:{atom.name.strip()}"
        )

    if fixed:
        from openmm import Vec3

        # **その場で書き換える。** `fixer.positions` は nm の `Quantity` なので、
        # 同じ単位で代入し直す（このあとの経路がこの値をそのまま読む）。
        positions[:] = unit.Quantity([Vec3(*row) for row in coordinates], unit.nanometer)
    return fixed


def openmm_seed(seed: int) -> int:
    """OpenMM の積分器に渡せる種。**0 を返さない。**

    `setRandomNumberSeed(0)` は「毎回違う種を選ぶ」の意味なので、0 に落ちると
    固定したつもりで固定されない。符号付き 32 ビットに収めたうえで 1 以上にする
    （`seed_for` は大きな正の整数を返す）。
    """
    return (int(seed) % (2**31 - 2)) + 1


@contextmanager
def deterministic_placement(seed: int | None) -> Iterator[None]:
    """水素付加を再現可能にする。**グローバル状態は必ず戻す。**

    触るのは 2 つで、どちらも実測で必要だった（`prepare_protein` の docstring）:

    1. Python 標準の `random` のグローバル状態（OpenMM の `addHydrogens` が
       `random.random()` で初期配置を決める）
    2. CPU プラットフォームの `Threads`（そのあとの局所最小化がスレッド数ぶん
       非決定的で、同じ種でも 10 pm 級の差が残る）

    `seed` が `None` なら何もしない（MD の経路は従来どおり）。
    """
    if seed is None:
        yield
        return

    from openmm import Platform

    cpu = Platform.getPlatformByName("CPU")
    state = random.getstate()
    try:
        threads = cpu.getPropertyDefaultValue("Threads")
    except Exception:  # pragma: no cover - 古い版には鍵が無い
        threads = None
    try:
        random.seed(seed)
        if threads is not None:
            cpu.setPropertyDefaultValue("Threads", "1")
        yield
    finally:
        random.setstate(state)
        if threads is not None:
            cpu.setPropertyDefaultValue("Threads", threads)


__all__ = [
    "align_planar_nh",
    "deterministic_placement",
    "hydrogen_identities",
    "openmm_seed",
]
