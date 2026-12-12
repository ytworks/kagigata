"""原子の集合どうしがどれだけ近いか。入力検証が「界面が無い」を言うための計算。

**なぜ分けてあるか。** 検証が見たい近さが 3 通りあり、どれも同じ近傍探索に乗る:

1. 2 つの鎖集合の接触数（PPI。界面があるか）
2. 点の集合と鎖集合の接触数（配置済み配位子。ポケットに入っているか）
3. 点の集合と鎖集合の最短距離（配置済み配位子。**めり込んでいないか**）

2 と 3 は**別の座標系の SDF を渡された**ときに効く。入力 PDB と違う座標系の
配位子は、遠くに落ちる（1 と 2 が 0 になる）か、タンパク質の内部に入る
（3 が化学的にあり得ない値になる）。片方だけ見ると、もう片方を素通りさせる。

`inputs/structure.py` から切り出した（あちらが 600 行の上限に近く、近傍探索は
構造の読み取りとは別の関心である）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: **鎖の指定は `StructureInfo.heavy_atoms` と同じ意味にする。**
#: `None` が「全鎖」、`()` が「どの鎖も選ばない」（空集合）。ここを取り違えると、
#: `RECEPTOR_CHAINS` が空の行で受容体が空集合になり、界面の検査が**常に失敗する**。
#:
#: この距離以内を「接触」と数える（Å）。
#:
#: `checks_ppi` の界面判定と**同じ値を共有する**。別々に持つと、PPI では界面と
#: 認めた近さが低分子では認められない、という食い違いが静かに生まれる。
DEFAULT_CONTACT_CUTOFF_A = 5.0

#: 「界面を作っている」とみなす重原子接触の最小数。
#:
#: **PPI と配置済み配位子で同じ値を使う。** 別々に持つと、PPI では界面と認めた
#: 近さが低分子では認められない（あるいは逆）という食い違いが静かに生まれる。
#: 10 対という値は PPI の検証で先に決まったもので、根拠はそちらと同じ
#: 「MD を流し終えてから『相互作用ゼロ』として気付くより、ここで落とす」。
MIN_INTERFACE_CONTACTS = 10


def _pairs_within(left: np.ndarray, right: np.ndarray, cutoff_a: float) -> int:
    """2 つの点集合のあいだで、距離が `cutoff_a` 以内の対の数。"""
    if left.size == 0 or right.size == 0:
        return 0
    try:
        from scipy.spatial import cKDTree
    except ImportError:  # pragma: no cover - 環境の問題
        # scipy が無ければ素朴に数える。入力検証なので速度より通ることを優先。
        distances = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=-1)
        return int(np.count_nonzero(distances <= cutoff_a))

    neighbours = cKDTree(left).query_ball_tree(cKDTree(right), r=cutoff_a)
    return int(sum(len(hits) for hits in neighbours))


def _closest(left: np.ndarray, right: np.ndarray) -> float:
    """2 つの点集合のあいだの最短距離。**どちらかが空なら `inf`。**

    0.0 を返してはいけない — 「原子が無い」と「原子が重なっている」は逆の意味で、
    0.0 だと呼び手が後者と読む。
    """
    if left.size == 0 or right.size == 0:
        return float("inf")
    try:
        from scipy.spatial import cKDTree
    except ImportError:  # pragma: no cover - 環境の問題
        distances = np.linalg.norm(left[:, None, :] - right[None, :, :], axis=-1)
        return float(distances.min())

    distances, _ = cKDTree(right).query(left, k=1)
    return float(np.min(distances))


def count_interface_contacts(
    info: Any,
    left: tuple[str, ...] | None,
    right: tuple[str, ...] | None,
    cutoff_a: float = DEFAULT_CONTACT_CUTOFF_A,
) -> int:
    """2つの鎖集合のあいだの重原子接触の数。

    0 に近いなら、その2つは界面を作っていない。MD を流し終えてから
    「相互作用ゼロ」として気付くより、ここで落とす。
    """
    return _pairs_within(info.heavy_atoms(left), info.heavy_atoms(right), cutoff_a)


def count_contacts_near(
    info: Any,
    chains: tuple[str, ...] | None,
    points: np.ndarray,
    cutoff_a: float = DEFAULT_CONTACT_CUTOFF_A,
) -> int:
    """点の集合と鎖集合のあいだの重原子接触の数。

    配置済みの配位子がポケットに入っているかを見る。`count_interface_contacts` と
    **同じカットオフ・同じ数え方**にしてある（片側が鎖ではなく点であるだけ）。
    """
    return _pairs_within(np.asarray(points, dtype=float), info.heavy_atoms(chains), cutoff_a)


def min_distance_to(info: Any, chains: tuple[str, ...] | None, points: np.ndarray) -> float:
    """点の集合と鎖集合の重原子のあいだの最短距離（Å）。どちらかが空なら `inf`。

    **化学的にあり得ない近さを捕まえる。** 重原子どうしの H 結合が約 2.6 Å、
    Zn–O の配位が約 2.0 Å なので、それより大きく下回るなら原子が重なっている
    （別の座標系の配位子を渡された形）。
    """
    return _closest(np.asarray(points, dtype=float), info.heavy_atoms(chains))


__all__ = [
    "DEFAULT_CONTACT_CUTOFF_A",
    "MIN_INTERFACE_CONTACTS",
    "count_contacts_near",
    "count_interface_contacts",
    "min_distance_to",
]
