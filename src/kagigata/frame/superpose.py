"""Kabsch 重ね合わせ。純粋な数値計算なので、完全に単体テストできる。

**向きの約束。** `kabsch(mobile, reference)` は、`mobile @ rotation.T + translation` が
`reference` に最も近くなる回転と並進を返す。この向きを間違えると座標が鏡像になったり
変換が逆に当たったりして、**数 Å ずれた「もっともらしい」答え**が出る。だから
`superpose` を通す経路だけを使い、呼び出し側で行列を組み立てない。

**反射を潰す。** SVD から素朴に作った行列は行列式が -1 になり得る（鏡像）。分子では
鏡像は別の分子なので、必ず det=+1 に直す。ここを忘れると、ごく稀に、そして気付き
にくい形で壊れる。
"""

from __future__ import annotations

import numpy as np


def kabsch(mobile: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`mobile` を `reference` に重ねる回転と並進を返す。

    どちらも (n, 3)。返り値 `(rotation, translation)` は
    `mobile @ rotation.T + translation ≈ reference` を満たす。
    """
    mobile = np.asarray(mobile, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if mobile.shape != reference.shape:
        raise ValueError(f"形が違う: {mobile.shape} と {reference.shape}")
    if mobile.ndim != 2 or mobile.shape[1] != 3:
        raise ValueError(f"(n, 3) が必要: {mobile.shape}")
    if len(mobile) < 3:
        raise ValueError(
            f"重ね合わせには 3 点以上が必要（{len(mobile)} 点が渡された）。"
            "点が少ないと回転が一意に決まらない"
        )

    if not (np.isfinite(mobile).all() and np.isfinite(reference).all()):
        raise ValueError("基準原子の座標が有限でない")
    mobile_centre = mobile.mean(axis=0)
    reference_centre = reference.mean(axis=0)
    centred_mobile = mobile - mobile_centre
    centred_reference = reference - reference_centre

    correlation = centred_mobile.T @ centred_reference
    left, singular, right = np.linalg.svd(correlation)
    # 同一平面上でも回転は決まるが、共線な点では軸周りの回転が決まらない。
    if singular[1] <= singular[0] * 1e-12:
        raise ValueError("基準原子が共線または同一点のため回転が決まらない")

    # 反射を潰す。分子では鏡像は別の分子なので det=+1 でなければならない。
    sign = np.sign(np.linalg.det(right.T @ left.T))
    correction = np.diag([1.0, 1.0, sign if sign != 0 else 1.0])
    rotation = right.T @ correction @ left.T

    translation = reference_centre - mobile_centre @ rotation.T
    return rotation, translation


def apply_transform(
    coordinates: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """`kabsch` が返した変換を座標に当てる。"""
    return np.asarray(coordinates, dtype=float) @ rotation.T + translation


def rmsd(left: np.ndarray, right: np.ndarray) -> float:
    """2 組の座標の RMSD（重ね合わせはしない）。"""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != right.shape:
        raise ValueError(f"形が違う: {left.shape} と {right.shape}")
    return float(np.sqrt(np.mean(np.sum((left - right) ** 2, axis=1))))


def superpose(
    frame: np.ndarray,
    core_indices: np.ndarray,
    core_reference: np.ndarray,
) -> tuple[np.ndarray, float]:
    """1 フレームを参照座標系に戻す。

    `core_indices` が指す原子だけで変換を求め、**全原子にそれを当てる**。
    これが「局所フィット」の意味で、ポケットの外が動いてもポケットの座標が
    ずれないようにしている。

    返すのは (復元した全原子座標, コアのフィット RMSD)。RMSD は座標の品質であり、
    出力列 `local_frame_rmsd` になる。
    """
    frame = np.asarray(frame, dtype=float)
    core_indices = np.asarray(core_indices, dtype=int)
    core_reference = np.asarray(core_reference, dtype=float)

    if len(core_indices) != len(core_reference):
        raise ValueError(
            f"コアの原子数 {len(core_indices)} と参照座標の数 {len(core_reference)} が合わない"
        )

    rotation, translation = kabsch(frame[core_indices], core_reference)
    restored = apply_transform(frame, rotation, translation)
    fit_rmsd = rmsd(restored[core_indices], core_reference)
    return restored, fit_rmsd


__all__ = ["apply_transform", "kabsch", "rmsd", "superpose"]
