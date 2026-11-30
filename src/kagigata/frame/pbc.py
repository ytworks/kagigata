"""周期境界の後始末。**書き出し時に一度だけ行う。**

## なぜ要るか（実測で踏んだ）

OpenMM は分子ごとに箱の中へ畳む。**別々の分子は独立に畳まれる**ので、接触している
2 本の鎖が別の周期イメージに置かれ得る。実測:

    グリコフォリン A の膜貫通二量体（鎖 A と B は共有結合で繋がっていない）
      トポロジ（第 1 フレーム）    A-B 最接近 2.18 Å、4.5 Å 以内に 993 ペア
      軌道のフレーム               A-B 最接近 61.05 Å、4.5 Å 以内に 0 ペア
      系の広がり 76×78×120 Å が箱 60×63×88 Å を超えている

結果として ProLIF は**相互作用を 1 つも見つけず**、界面のある系が「何も無い」と
報告された。**ProLIF は箱を知らない**ので、ここで直すしかない。

**インスリンでこれが露見しなかった理由。** あちらは A 鎖と B 鎖がジスルフィドで
繋がった 1 分子なので、畳まれるときも一緒に動いた。つまり「たまたま通っていた」
のであって、正しかったわけではない。共有結合で繋がっていない PPI では必ず踏む。

## 何をするか

1. **分子を連結する** — 各分子を、結合でつながった原子が箱をまたがないように置く。
2. **リガンドを受容体の隣にイメージする** — リガンド分子の重心が受容体の重心に
   最も近い周期イメージを選ぶ（cuFEP の `ligand_next_to_protein` と同じ考え）。

**書き出し時に一度だけ**行うのは、解析のたびにやり直すと箱の情報を軌道に持ち回る
必要があり、しかも解析の入口が増えるぶん忘れやすいため（計画 §2 の判断 1）。
"""

from __future__ import annotations

from typing import Any

import numpy as np


def molecule_indices(topology: Any) -> list[np.ndarray]:
    """結合でつながった原子のまとまり（分子）。

    Union-Find で連結成分を取る。水が数千個あっても一度だけなので十分速い。
    """
    n_atoms = topology.getNumAtoms()
    parent = list(range(n_atoms))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first, second in topology.bonds():
        left, right = find(first.index), find(second.index)
        if left != right:
            parent[left] = right

    groups: dict[int, list[int]] = {}
    for index in range(n_atoms):
        groups.setdefault(find(index), []).append(index)
    return [np.array(members, dtype=int) for members in groups.values()]


def bond_graph(topology: Any) -> dict[int, list[int]]:
    """原子番号 → 共有結合でつながった原子番号の一覧。

    `make_whole` が**結合に沿って**展開するために要る。原子の並び順ではなく
    結合を辿るので、PDB の原子行を入れ替えても結果が変わらない。
    """
    adjacency: dict[int, list[int]] = {}
    for first, second in topology.bonds():
        adjacency.setdefault(first.index, []).append(second.index)
        adjacency.setdefault(second.index, []).append(first.index)
    return adjacency


def make_whole(
    positions: np.ndarray,
    box: np.ndarray,
    molecules: list[np.ndarray],
    adjacency: dict[int, list[int]] | None = None,
) -> np.ndarray:
    """各分子を、箱をまたがないように置き直す。

    **結合に沿って展開する。** `adjacency`（`bond_graph`）を渡すと、各原子を
    **結合した隣の原子**の近いイメージへ移す（幅優先）。

    レビュー指摘 [P1]: 以前は原子の並び順に「直前の原子」を基準にしていた。
    インスリン 4INS の A/B 鎖で原子行の並びだけを変えると、結合していない
    原子（25.79 Å 離れている）を基準に展開してしまい、**A7–B7 の S–S が
    1.966 Å から 46.588 Å** になった（鎖間 4.5 Å 以内の重原子対が 254 組から
    0 組）。こちらの実測でも 2.001 → 47.477 Å を再現した。座標は構造のように
    見えるので、出力を見ても気付けない。

    `adjacency` を渡さないときは並び順に展開する（結合情報を持たない合成
    フィクスチャ用）。**本番の経路は必ず渡すこと** — 渡さない経路は原子の
    並びに依存する。
    """
    fixed = np.array(positions, dtype=float, copy=True)
    inverse = np.linalg.inv(box)
    for members in molecules:
        if len(members) < 2:
            continue
        if adjacency is None:
            anchor = fixed[members[0]].copy()
            for index in members[1:]:
                shift = np.round((fixed[index] - anchor) @ inverse)
                fixed[index] -= shift @ box
                # 基準を更新する。長い分子で基準から離れすぎないようにする。
                anchor = fixed[index]
            continue
        # **結合を辿って展開する。** 起点は成分の最小番号（決定的）。
        inside = {int(index) for index in members}
        start = min(inside)
        seen = {start}
        queue = [start]
        while queue:
            current = queue.pop()
            for neighbour in adjacency.get(current, ()):  # 結合した原子だけ
                if neighbour in seen or neighbour not in inside:
                    continue
                shift = np.round((fixed[neighbour] - fixed[current]) @ inverse)
                if np.any(shift != 0):
                    fixed[neighbour] -= shift @ box
                seen.add(neighbour)
                queue.append(neighbour)
        # 結合が無くて辿れなかった原子（孤立した原子）は起点に寄せる。
        for index in sorted(inside - seen):
            shift = np.round((fixed[index] - fixed[start]) @ inverse)
            if np.any(shift != 0):
                fixed[index] -= shift @ box
    return fixed


def image_near(
    positions: np.ndarray,
    box: np.ndarray,
    mobile: np.ndarray,
    reference_centre: np.ndarray,
) -> np.ndarray:
    """`mobile` の原子群を、その重心が `reference_centre` に最も近いイメージへ移す。

    **分子ごとに動かす**のではなく、渡された原子群をまとめて 1 つの剛体として
    動かす。リガンドが複数の鎖（PPI）でも、鎖の間の相対位置を壊さない。
    """
    fixed = np.array(positions, dtype=float, copy=True)
    if len(mobile) == 0:
        return fixed
    inverse = np.linalg.inv(box)
    centre = fixed[mobile].mean(axis=0)
    shift = np.round((centre - reference_centre) @ inverse)
    if np.any(shift != 0):
        fixed[mobile] -= shift @ box
    return fixed


#: 近傍イメージの候補（各軸 -1 / 0 / +1）。重心で選んだあとの詰めに使う。
_NEIGHBOUR_SHIFTS: np.ndarray = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float
)


def _nearest_distance(left: np.ndarray, right: np.ndarray) -> float:
    """2 つの原子群の最接近距離。"""
    if len(left) == 0 or len(right) == 0:
        return float("inf")
    return float(np.min(np.linalg.norm(left[:, None, :] - right[None, :, :], axis=-1)))


def image_components_near(
    positions: np.ndarray,
    box: np.ndarray,
    components: list[np.ndarray],
    placed_indices: np.ndarray,
) -> np.ndarray:
    """**成分ごとに**、既に置いた原子群に最も近いイメージへ移す。

    レビュー指摘 [P1]: リガンド側をまとめて 1 つの剛体として動かしていたので、
    **独立した 2 本の鎖が別々の周期像にあると、片方しか戻せなかった**。
    実測 — 3 鎖の配置で C だけを箱ベクトル 1 本分動かすと、A–C の最接近が
    2.68 Å から 104.67 Å になった（物理的には同じ配座なのに、下流が読む界面が
    1 つ消える）。レビューの実測では 3.06 Å → 66.50 Å。

    成分（共有結合でつながる単位）ごとに像を選び、**置いた成分も次の成分の
    基準に加える**ので、受容体との接触と成分間の配置の両方が再現される。

    選び方は 2 段。まず重心で近いイメージへ寄せ（何箱離れていても戻る）、
    次に隣接 27 イメージの中から**最接近距離が最小**のものを採る（重心だけでは、
    端で接触している細長い鎖で取り違える）。
    """
    fixed = np.array(positions, dtype=float, copy=True)
    inverse = np.linalg.inv(box)
    placed = [np.asarray(placed_indices, dtype=int)]
    for members in components:
        if len(members) == 0:
            continue
        anchors = np.concatenate(placed) if placed else np.empty(0, dtype=int)
        if len(anchors) == 0:
            placed.append(np.asarray(members, dtype=int))
            continue
        # 1 段目: 重心で近いイメージへ。
        reference = fixed[anchors].mean(axis=0)
        centre = fixed[members].mean(axis=0)
        fixed[members] -= np.round((centre - reference) @ inverse) @ box
        # 2 段目: 隣接イメージの中で最接近が最小のものを採る。
        reference_atoms = fixed[anchors]
        best_shift = None
        best_distance = float("inf")
        for shift in _NEIGHBOUR_SHIFTS:
            candidate = fixed[members] - shift @ box
            distance = _nearest_distance(candidate, reference_atoms)
            if distance < best_distance - 1e-9:
                best_distance, best_shift = distance, shift
        if best_shift is not None and np.any(best_shift != 0):
            fixed[members] -= best_shift @ box
        placed.append(np.asarray(members, dtype=int))
    return fixed


def fix_frame(
    positions: np.ndarray,
    box: np.ndarray,
    molecules: list[np.ndarray],
    ligand_indices: np.ndarray,
    receptor_indices: np.ndarray,
    adjacency: dict[int, list[int]] | None = None,
) -> np.ndarray:
    """1 フレームの後始末。分子を連結し、**全成分を接触の近い順に**置き直す。

    ## 役割（受容体／リガンド）で順番を決めてはいけない

    レビュー指摘 [P1]: 「受容体を揃えてからリガンドを置く」としたので、
    **受容体の 2 成分が互いに接触していない**とき（間にリガンドが挟まる配置）、
    受容体同士を近づける像がリガンドとの界面を壊した。実測 — A が B と C の
    両方に接触し B–C は接触していない配置で、A をリガンド・B/C を受容体に
    すると **A–B が 3.00 → 7.00 Å**（レビューの溶媒和 3 鎖系では全溶質保存で
    A–C が 3.057 → 39.918 Å、4.5 Å 以内の重原子対が 10 組から 0 組）。

    だから役割を見ない。**全成分を「置いた側への最小像距離が最も近いもの」から
    順に置く**（Prim 法の順序）。接触は最短距離なので、入力にあった接触から
    順に確定していくことになり、受容体・リガンドの役割を入れ替えても、
    保存範囲を変えても同じ配置になる。
    """
    # **連結は結合に沿って行う**（原子の並び順に依存させない。`make_whole`）。
    whole = make_whole(positions, box, molecules, adjacency)
    if len(ligand_indices) == 0 or len(receptor_indices) == 0:
        return whole

    wanted = {int(index) for index in ligand_indices} | {int(index) for index in receptor_indices}
    components = [
        np.array(sorted(wanted & {int(index) for index in members}), dtype=int)
        for members in molecules
    ]
    components = [members for members in components if len(members)]
    assigned = {int(index) for members in components for index in members}
    # 分子の一覧に出てこない原子（単原子イオンなど）は 1 つずつ置く。
    components.extend(np.array([index], dtype=int) for index in sorted(wanted - assigned))
    components.sort(key=lambda members: (-len(members), int(members[0])))
    if len(components) < 2:
        return whole

    # **成分数が多い系（膜の脂質など）は上位だけを一緒に解く。** 接触として
    # 意味があるのは大きい成分（鎖・配位子）で、残りは置いた側へ 1 つずつ寄せる。
    # 全対を毎フレーム解くと脂質数百成分で現実的な速度にならない。
    jointly, remaining = components[:_JOINT_COMPONENT_LIMIT], components[_JOINT_COMPONENT_LIMIT:]
    fixed = _place_by_closest_contact(whole, box, jointly)
    if remaining:
        placed = np.concatenate(jointly)
        fixed = image_components_near(fixed, box, remaining, placed)
    return fixed


#: 接触の近い順に一緒に解く成分の数。これを超える分は置いた側へ寄せるだけ。
_JOINT_COMPONENT_LIMIT = 32


def _place_by_closest_contact(
    positions: np.ndarray, box: np.ndarray, components: list[np.ndarray]
) -> np.ndarray:
    """**最小像距離が最も近い成分から**順に、その像へ置く。

    最初に置くのは最大成分（決定的）。以後は、未配置の成分 × 隣接 27 像の中で
    「置いた側への最小距離」が最小の組を選んで確定する。接触は最短距離なので、
    入力にあった接触が順に再現される。
    """
    fixed = np.array(positions, dtype=float, copy=True)
    inverse = np.linalg.inv(box)
    placed = [components[0]]
    pending = list(components[1:])
    while pending:
        best = (float("inf"), 0, None)  # (距離, 候補の添字, シフト)
        anchors = fixed[np.concatenate(placed)]
        for order, members in enumerate(pending):
            # まず重心で寄せる（何箱離れていても戻る）。その近傍 27 像を見る。
            centre = fixed[members].mean(axis=0)
            coarse = np.round((centre - anchors.mean(axis=0)) @ inverse) @ box
            for shift in _NEIGHBOUR_SHIFTS:
                candidate = fixed[members] - coarse - shift @ box
                distance = _nearest_distance(candidate, anchors)
                if distance < best[0] - 1e-9:
                    best = (distance, order, coarse + shift @ box)
        _distance, order, shift = best
        members = pending.pop(order)
        if shift is not None and np.any(shift != 0):
            fixed[members] -= shift
        placed.append(members)
    return fixed


def minimum_image_distances(left: np.ndarray, right: np.ndarray, box: np.ndarray) -> np.ndarray:
    """`left` の各原子から `right` までの**最小像距離**（最短のもの）。

    周期境界を考慮しない距離で近接を判定すると、**同じ物理配置でも鎖の
    周期像を変えるだけで「近づいていない」**ことになる（レビュー指摘 [P1]:
    保存範囲外の鎖が近づいた警告が、箱 1 個分動かすと消えた）。
    """
    if len(left) == 0 or len(right) == 0:
        return np.full(len(left), np.inf)
    inverse = np.linalg.inv(box)
    delta = np.asarray(left, dtype=float)[:, None, :] - np.asarray(right, dtype=float)[None, :, :]
    # 箱の基底に移して -0.5〜0.5 に畳み、戻してから距離を取る。
    fractional = delta @ inverse
    fractional -= np.round(fractional)
    wrapped = fractional @ box
    return np.min(np.linalg.norm(wrapped, axis=-1), axis=1)


def box_matrix(vectors: Any) -> np.ndarray:
    """OpenMM の箱ベクトルを `(3, 3)` の行列（nm）にする。"""
    from openmm import unit

    if unit.is_quantity(vectors):
        return np.asarray(vectors.value_in_unit(unit.nanometer), dtype=float)
    return np.array(
        [[value.x, value.y, value.z] for value in vectors],
        dtype=float,
    )


__all__ = [
    "bond_graph",
    "box_matrix",
    "fix_frame",
    "image_components_near",
    "image_near",
    "make_whole",
    "minimum_image_distances",
    "molecule_indices",
]
