"""切断端に置く中性キャップ（ACE / NME）の幾何。

`conditioning.py` から切り出してある（1 モジュール 600 行の上限）。
あちらは「入力テキストをどう整えるか」、こちらは「キャップの原子をどこに置くか」。

**重原子だけ置く。** 水素は `addMissingHydrogens` が付ける（ff14SB に
`ACE` / `NME` のテンプレートがあり、OpenMM の `hydrogens.xml` にも項目がある）。
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np

from ..inputs.structure import SourceResidue

#: ACE の向き（下流残基の φ に相当するねじれ）の候補（度）。
#: 本当の φ は未観測なので決められない。衝突が最も少ない向きを選ぶ。
ACE_TORSIONS: Final[tuple[int, ...]] = tuple(range(-180, 180, 30))

#: キャップの内部座標（結合長 Å・結合角 度）。ff14SB の平衡値。
NME_N_BOND: Final = 1.329
NME_N_ANGLE: Final = 116.2
NME_CH3_BOND: Final = 1.449
NME_CH3_ANGLE: Final = 121.9
ACE_C_BOND: Final = 1.335
ACE_C_ANGLE: Final = 121.7
ACE_CH3_BOND: Final = 1.508
ACE_CH3_ANGLE: Final = 116.6
ACE_O_BOND: Final = 1.229
ACE_O_ANGLE: Final = 122.9


def place_atom(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond: float,
    angle_deg: float,
    torsion_deg: float,
) -> np.ndarray:
    """`a-b-c` に続く原子 `d` を内部座標から置く（NeRF）。

    `bond` は `c-d`、`angle_deg` は `b-c-d`、`torsion_deg` は二面角 `a-b-c-d`。
    """
    bc_hat = (c - b) / np.linalg.norm(c - b)
    normal = np.cross(b - a, bc_hat)
    length = np.linalg.norm(normal)
    if length < 1e-8:
        raise ValueError("a-b-c が一直線なので向きが決まらない")
    normal = normal / length
    in_plane = np.cross(normal, bc_hat)
    angle, torsion = math.radians(angle_deg), math.radians(torsion_deg)
    return c + (
        -bond * math.cos(angle) * bc_hat
        + bond * math.sin(angle) * math.cos(torsion) * in_plane
        + bond * math.sin(angle) * math.sin(torsion) * normal
    )


def dihedral(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """二面角 `a-b-c-d`（度）。"""
    b1_hat = (c - b) / np.linalg.norm(c - b)
    v = (a - b) - np.dot(a - b, b1_hat) * b1_hat
    w = (d - c) - np.dot(d - c, b1_hat) * b1_hat
    return math.degrees(math.atan2(float(np.dot(np.cross(b1_hat, v), w)), float(np.dot(v, w))))


def nme_atoms(residue: SourceResidue) -> dict[str, np.ndarray] | None:
    """`residue` の C 末端側に置く NME の重原子。置けなければ None。

    N は**本来の次残基の N と同じ sp2 位置**に置く（O の二面角から 180 度回す）。
    CH3 はトランスアミドで決まるので、向きの自由度は無い。
    """
    try:
        n, ca, c, o = (residue.atoms[name] for name in ("N", "CA", "C", "O"))
    except KeyError:
        return None
    try:
        amide = place_atom(n, ca, c, NME_N_BOND, NME_N_ANGLE, dihedral(n, ca, c, o) + 180.0)
        methyl = place_atom(ca, c, amide, NME_CH3_BOND, NME_CH3_ANGLE, 180.0)
    except ValueError:
        return None
    return {"N": amide, "CH3": methyl}


def ace_atoms(residue: SourceResidue, torsion_deg: float) -> dict[str, np.ndarray] | None:
    """`residue` の N 末端側に置く ACE の重原子。置けなければ None。

    `torsion_deg` は下流残基の φ に相当する向き（未観測なので候補から選ぶ）。
    O と CH3 はトランスペプチドの平面で決まる。
    """
    try:
        n, ca, c = (residue.atoms[name] for name in ("N", "CA", "C"))
    except KeyError:
        return None
    try:
        carbonyl = place_atom(c, ca, n, ACE_C_BOND, ACE_C_ANGLE, torsion_deg)
        methyl = place_atom(ca, n, carbonyl, ACE_CH3_BOND, ACE_CH3_ANGLE, 180.0)
        oxygen = place_atom(ca, n, carbonyl, ACE_O_BOND, ACE_O_ANGLE, 0.0)
    except ValueError:
        return None
    return {"CH3": methyl, "C": carbonyl, "O": oxygen}


__all__ = [
    "ACE_TORSIONS",
    "ace_atoms",
    "dihedral",
    "nme_atoms",
    "place_atom",
]
