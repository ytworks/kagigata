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


def make_whole(positions: np.ndarray, box: np.ndarray, molecules: list[np.ndarray]) -> np.ndarray:
    """各分子を、箱をまたがないように置き直す。

    分子の最初の原子を基準に、残りをそこに最も近いイメージへ移す。直鎖状に長い
    分子（脂質など）では基準からの距離が半箱を超え得るので、**累積的に**基準を
    更新しながら進む。
    """
    fixed = np.array(positions, dtype=float, copy=True)
    inverse = np.linalg.inv(box)
    for members in molecules:
        if len(members) < 2:
            continue
        anchor = fixed[members[0]].copy()
        for index in members[1:]:
            shift = np.round((fixed[index] - anchor) @ inverse)
            fixed[index] -= shift @ box
            # 基準を更新する。長い分子で基準から離れすぎないようにする。
            anchor = fixed[index]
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
) -> np.ndarray:
    """1 フレームの後始末。分子を連結し、**両側を成分ごとに**置き直す。

    **受容体も成分ごとに置く。** レビュー指摘 [P1]: リガンド側だけを成分ごとに
    置いていたので、**受容体が独立した 2 鎖のとき**に同じ物理配置から違う界面が
    出た。実測 — 3 鎖 A/B/C で A を受容体にすると C の周期像を変えても A–C は
    2.68 Å のままだが、**B/C を受容体・A をリガンド**にすると A–C が
    104.67 Å になった（レビューでは A–B が 3.05 → 81.90 Å）。受容体の成分が
    別々の像にあると、リガンドはそのうち片方の界面にしか合わせられない。

    順番は「受容体の最大成分を基準に受容体を揃える」→「その全体を基準に
    リガンドを置く」。どちらも `image_components_near` で、置いた成分を次の
    基準に加えるので、成分間の配置も再現される。
    """
    whole = make_whole(positions, box, molecules)
    if len(ligand_indices) == 0 or len(receptor_indices) == 0:
        return whole

    def components_of(indices: np.ndarray) -> list[np.ndarray]:
        """共有結合でつながる成分に割る。大きい順（決定的）。"""
        wanted = {int(index) for index in indices}
        found = [
            np.array(sorted(wanted & {int(index) for index in members}), dtype=int)
            for members in molecules
        ]
        found = [members for members in found if len(members)]
        assigned = {int(index) for members in found for index in members}
        leftover = sorted(wanted - assigned)
        # 分子の一覧に出てこない原子（単原子イオンなど）は 1 つずつ置く。
        found.extend(np.array([index], dtype=int) for index in leftover)
        found.sort(key=lambda members: (-len(members), int(members[0])))
        return found

    receptor_parts = components_of(np.asarray(receptor_indices, dtype=int))
    fixed = whole
    if len(receptor_parts) > 1:
        # 最大成分を基準に、残りの受容体成分を近いイメージへ。
        fixed = image_components_near(fixed, box, receptor_parts[1:], receptor_parts[0])
    return image_components_near(
        fixed,
        box,
        components_of(np.asarray(ligand_indices, dtype=int)),
        np.asarray(receptor_indices, dtype=int),
    )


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
    "box_matrix",
    "fix_frame",
    "image_components_near",
    "image_near",
    "make_whole",
    "minimum_image_distances",
    "molecule_indices",
]
