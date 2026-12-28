"""原子群から点と方向を作る。

純粋な幾何なので完全に単体テストできる。ここで押さえる落とし穴は2つ。

**1. 方向の平均は種類で変える。** 芳香環の法線は符号に意味が無い軸なので、
単純なベクトル平均をすると**裏返る環が打ち消し合ってゼロになる**。配向テンソル
（外積の平均）の主軸を取る。

**2. 点の取り方を混ぜない。** `HBDonor` はリガンド側に (重原子, 水素) の2原子が
返るので、重心を取ると水素側へ 0.3 Å 超ずれる（実測）。規則は `mapping.py` が持ち、
ここはそれに従うだけ。
"""

from __future__ import annotations

import numpy as np

from ..stats.cluster import run_weights
from .mapping import DirectionKind, PointRule


def point_from_atoms(
    positions: np.ndarray,
    atom_indices: np.ndarray | list[int],
    rule: PointRule,
    *,
    is_hydrogen: np.ndarray | list[bool] | None = None,
    feature_indices: np.ndarray | list[int] | None = None,
) -> np.ndarray:
    """規則に従って 1 点を作る。

    `is_hydrogen` は `HEAVY_ATOM` のときに要る（どれが水素か）。
    `feature_indices` は `FEATURE_CENTROID` のときに要る（フィーチャ全体の原子）。
    """
    positions = np.asarray(positions, dtype=float)
    indices = np.asarray(list(atom_indices), dtype=int)
    if indices.size == 0:
        raise ValueError("原子が1つも渡されていない")

    if rule is PointRule.HEAVY_ATOM:
        if is_hydrogen is None:
            raise ValueError("HEAVY_ATOM には is_hydrogen が要る")
        flags = np.asarray(is_hydrogen, dtype=bool)
        heavy = np.array([i for i in indices if not flags[i]], dtype=int)
        if heavy.size == 0:
            raise ValueError("重原子が1つも無い（水素だけの相互作用はあり得ない）")
        # 重原子が複数ある場合（起こらないはずだが）は重心にする。
        return positions[heavy].mean(axis=0)

    if rule is PointRule.FEATURE_CENTROID:
        chosen = (
            np.asarray(list(feature_indices), dtype=int)
            if feature_indices is not None and len(list(feature_indices)) > 0
            else indices
        )
        return positions[chosen].mean(axis=0)

    # RING_CENTROID と GROUP_CENTROID はどちらも参加原子の重心。
    # 分けてあるのは意味が違うため（環かどうかで方向の扱いが変わる）。
    return positions[indices].mean(axis=0)


def ring_normal(positions: np.ndarray, ring_indices: np.ndarray | list[int]) -> np.ndarray:
    """環の法線（単位ベクトル）。符号は決めない（軸として扱う）。

    最小二乗平面の法線 = 共分散行列の最小固有値に対応する固有ベクトル。
    """
    points = np.asarray(positions, dtype=float)[np.asarray(list(ring_indices), dtype=int)]
    if len(points) < 3:
        raise ValueError(f"法線には 3 点以上が必要（{len(points)} 点）")
    centred = points - points.mean(axis=0)
    _u, _s, vectors = np.linalg.svd(centred)
    normal = vectors[-1]
    return normal / np.linalg.norm(normal)


def orient_towards(vector: np.ndarray, target: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """軸の符号を「相手の方向」に揃える。

    環の法線そのものには符号が無いが、**相手に向く側に揃えておくと**
    フレーム間で比べられるようになる（揃えないと ± が混ざって平均が壊れる）。
    """
    vector = np.asarray(vector, dtype=float)
    towards = np.asarray(target, dtype=float) - np.asarray(origin, dtype=float)
    return vector if float(np.dot(vector, towards)) >= 0.0 else -vector


def mean_direction(
    vectors: np.ndarray,
    kind: DirectionKind,
    weights: np.ndarray | None = None,
    *,
    runs: list[str] | None = None,
) -> tuple[np.ndarray | None, float | None]:
    """方向の平均と、ばらつき（円錐の半角、度）。

    `AXIAL` では**単純なベクトル平均をしない**。符号に意味が無いので、裏返った
    ベクトルが打ち消し合ってゼロになる。配向テンソル `mean(v vᵀ)` の最大固有値に
    対応する固有ベクトルを取れば、符号に依らず軸が出る。

    `runs` を渡した場合は有効な方向を持つ run の寄与を等しくする。
    個別に重みを指定する場合は `weights` だけを渡す。
    """
    if kind is DirectionKind.NONE:
        return None, None

    array = np.asarray(vectors, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or len(array) == 0:
        return None, None

    norms = np.linalg.norm(array, axis=1, keepdims=True)
    usable = (norms[:, 0] > 1e-9) & np.isfinite(norms[:, 0])
    if not usable.any():
        return None, None
    unit = array[usable] / norms[usable]

    if runs is not None:
        # 無効な方向を除いた後で各 run の寄与を揃える。
        if weights is not None:
            raise ValueError("方向の重みと run は同時に指定できない")
        w = run_weights([run for run, ok in zip(runs, usable, strict=True) if ok])
    else:
        w = np.ones(len(unit)) if weights is None else np.asarray(weights)[usable]
    w = w / w.sum()
    mean = np.average(unit, axis=0, weights=w)
    if kind is DirectionKind.POLAR:
        length = float(np.linalg.norm(mean))
        if length < 1e-9:
            # 向きが揃っていない。方向を主張できない。
            return None, 90.0
        axis = mean / length
        # 平均ベクトルの長さ（= 揃い具合）から円錐半角を出す。
        cone = float(np.degrees(np.arccos(np.clip(length, -1.0, 1.0))))
        return axis, round(cone, 3)

    # AXIAL: 配向テンソルの主軸。
    tensor = np.einsum("i,ij,ik->jk", w, unit, unit)
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    if np.isclose(eigenvalues[-1], eigenvalues[-2]):
        return None, None
    axis = eigenvectors[:, -1]
    orientation = float(axis @ mean)
    if orientation < 0 or (orientation == 0 and axis[np.argmax(abs(axis))] < 0):
        axis = -axis
    axis = axis / np.linalg.norm(axis)
    # 各ベクトルと軸の角度（符号を無視）の二乗平均から半角を出す。
    cosines = np.abs(unit @ axis)
    angles = np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))
    return axis, round(float(np.sqrt(np.average(angles**2, weights=w))), 3)


def position_statistics(points: np.ndarray) -> dict[str, float]:
    """点群の中心と広がり。出力列 `x/y/z`, `rmsf`, `r68`, `r90` の元。"""
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or len(array) == 0:
        raise ValueError(f"(n, 3) の点群が必要: {array.shape}")
    centre = array.mean(axis=0)
    distances = np.linalg.norm(array - centre, axis=1)
    return {
        "x": float(centre[0]),
        "y": float(centre[1]),
        "z": float(centre[2]),
        "rmsf": float(np.sqrt(np.mean(distances**2))),
        "r68": float(np.percentile(distances, 68)),
        "r90": float(np.percentile(distances, 90)),
        "anisotropy": _anisotropy(array - centre),
    }


def _anisotropy(centred: np.ndarray) -> float:
    """点群の非等方性（0 = 等方、1 に近い = 一方向に伸びる）。

    H 結合の点群は結合の向きに伸びるので、等方ガウスを仮定した半径だけでは
    形を伝えられない。
    """
    if len(centred) < 3:
        return 0.0
    covariance = (centred.T @ centred) / len(centred)
    eigenvalues = np.linalg.eigvalsh(covariance)
    total = float(eigenvalues.sum())
    if total <= 1e-12:
        return 0.0
    largest = float(eigenvalues[-1])
    return float(round(1.0 - (total - largest) / (2.0 * largest), 4)) if largest > 0 else 0.0


__all__ = [
    "mean_direction",
    "orient_towards",
    "point_from_atoms",
    "position_statistics",
    "ring_normal",
]
