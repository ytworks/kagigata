"""膜タンパク質の配向。膜面はどこか、を構造から推定する。

**これは cuFEP（同一オーナー、Apache-2.0）の `src/cufep/prep/orient.py` を
取り込んで適応したものである。** 取り込んだのは 2 つの手法（transfer energy と
hydrophobic slab）と合意の判定で、落としたのは `memembed`（AmberTools の外部
コマンドで、入っていない環境が普通）。

## なぜ 2 手法の合意を要求するか

PDB の座標系は任意なので、膜面は構造から推定するしかない。しかし**推定が外れた
ときの壊れ方が悪い**: 膜が斜めに入り、タンパク質が膜を貫通しないまま平衡化が
進んで、「なぜか結果が変わる」という形で現れる。1 手法だけでは外れたことに
気付けないので、**2 手法が一致しないなら拒否して利用者に決めさせる**。

`membrane.orientation: input` は推定を飛ばす。OPM / PDBTM 由来の構造は既に
配向済み（膜法線が z、膜中心が z=0）なので、それが最も確実である。

法線の上下は任意でよい（対称な二重膜を作るので）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import ErrorCode, KagigataError
from ..inputs.structure import AMINO_ACID_NAMES

#: 疎水性残基。膜の中に入るべきもの。
HYDROPHOBIC = frozenset({"PHE", "GLY", "ILE", "LEU", "MET", "VAL", "TRP", "TYR", "ALA", "CYS"})

#: 側鎖の最大露出面積（Å²、Tien et al. 2013）。相対露出度の分母。
MAX_SASA = {
    "ALA": 129,
    "ARG": 274,
    "ASN": 195,
    "ASP": 193,
    "CYS": 167,
    "GLN": 225,
    "GLU": 223,
    "GLY": 104,
    "HIS": 224,
    "ILE": 197,
    "LEU": 201,
    "LYS": 236,
    "MET": 224,
    "PHE": 240,
    "PRO": 159,
    "SER": 155,
    "THR": 172,
    "TRP": 285,
    "TYR": 263,
    "VAL": 174,
}

#: プロトン化状態つきの残基名を標準名に戻す。
CANONICAL = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "CYX": "CYS",
    "CYM": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
}

#: アミノ酸として扱う残基名。**定義は 1 か所**（`inputs/structure.py`）に置く —
#: 入力検証も「この残基は力場まで届くか」を同じ集合で判定する。
#: 内容は従来の `frozenset(MAX_SASA) | frozenset(CANONICAL)` と同じ。
AMINO_ACIDS = AMINO_ACID_NAMES

#: 「溶媒に露出している」と見なす相対 SASA。埋没した残基は見ない
#: （タンパク質の内部はどこでも疎水的なので、入れると判定が鈍る）。
EXPOSED_FRACTION = 0.20

#: 試す膜の厚み（nm）。
THICKNESSES_NM = (2.4, 2.8, 3.2, 3.6)

#: 2 手法が「一致した」と見なす差。
MAX_TILT_DIFFERENCE_DEG = 15.0
MAX_DEPTH_DIFFERENCE_NM = 0.5

#: 水 → 炭化水素の移行エネルギーの原子溶媒化パラメータ（kcal/mol/Å²）。
_SIGMA = {"C": -0.022, "S": -0.010, "N": 0.053, "O": 0.057}

#: 荷電側鎖の末端原子は膜の中で特に不利。
_CHARGED = {
    ("LYS", "NZ"): 0.25,
    ("ARG", "NH1"): 0.25,
    ("ARG", "NH2"): 0.25,
    ("ARG", "NE"): 0.15,
    ("ASP", "OD1"): 0.25,
    ("ASP", "OD2"): 0.25,
    ("GLU", "OE1"): 0.25,
    ("GLU", "OE2"): 0.25,
}

#: 界面の幅（nm）。シグモイドの立ち上がり。
_INTERFACE_NM = 0.09


class OrientationError(KagigataError):
    """膜の配向を決められない。"""


@dataclass
class Orientation:
    """推定した膜面。"""

    method: str
    normal: np.ndarray
    centre_nm: np.ndarray
    thickness_nm: float
    score: float = 0.0

    def difference(self, other: Orientation) -> tuple[float, float]:
        """(法線の傾きの差（度、向きは無視）, 法線方向の中心のずれ（nm）)。"""
        left = self.normal / np.linalg.norm(self.normal)
        right = other.normal / np.linalg.norm(other.normal)
        tilt = float(np.degrees(np.arccos(min(1.0, abs(float(left @ right))))))
        return tilt, float(abs((self.centre_nm - other.centre_nm) @ right))

    def to_payload(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "normal": [round(float(v), 4) for v in self.normal],
            "centre_nm": [round(float(v), 4) for v in self.centre_nm],
            "thickness_nm": round(float(self.thickness_nm), 3),
            "score": round(float(self.score), 4),
        }


def _sphere_points(n: int) -> np.ndarray:
    """半球上のほぼ一様な方向（フィボナッチ格子）。"""
    index = np.arange(n) + 0.5
    z = 1.0 - index / n
    phi = np.pi * (1.0 + 5.0**0.5) * index
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), z], axis=1)


def _canonical(name: str) -> str:
    return CANONICAL.get(name, name)


def _exposed_residues(
    topology: Any, positions_nm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Cα 座標, 疎水性か, 溶媒に露出しているか)。"""
    import mdtraj

    indices = np.array(
        [atom.index for atom in topology.atoms() if atom.residue.name in AMINO_ACIDS],
        dtype=int,
    )
    subset = mdtraj.Topology.from_openmm(topology).subset(indices)
    trajectory = mdtraj.Trajectory(positions_nm[indices][None, :, :], subset)
    sasa = mdtraj.shrake_rupley(trajectory, mode="residue")[0] * 100.0

    alpha_carbons: list[np.ndarray] = []
    names: list[str] = []
    for residue in subset.residues:
        atom = next((a for a in residue.atoms if a.name == "CA"), None)
        alpha_carbons.append(
            trajectory.xyz[0, atom.index] if atom is not None else np.full(3, np.nan)
        )
        names.append(_canonical(residue.name))
    coordinates = np.asarray(alpha_carbons, dtype=float)
    relative = np.array(
        [value / MAX_SASA.get(name, 200.0) for value, name in zip(sasa, names, strict=True)]
    )
    usable = np.isfinite(coordinates[:, 0])
    return (
        coordinates[usable],
        np.array([name in HYDROPHOBIC for name in names])[usable],
        (relative > EXPOSED_FRACTION)[usable],
    )


def slab_orientation(
    topology: Any, positions_nm: np.ndarray, n_directions: int = 1200
) -> Orientation:
    """露出した疎水性残基を内側、露出した極性残基を外側に分ける板を探す。

    **埋没した残基は見ない。** タンパク質の内部はどこでも疎水的なので、入れると
    方向が決まらない。スコアは「板の中か」と「疎水性か」の Matthews 相関。
    """
    coordinates, hydrophobic, exposed = _exposed_residues(
        topology, np.asarray(positions_nm, dtype=float)
    )
    centre = coordinates.mean(axis=0)
    centred = coordinates - centre
    inside_wanted = exposed & hydrophobic
    outside_wanted = exposed & ~hydrophobic
    n_inside, n_outside = int(inside_wanted.sum()), int(outside_wanted.sum())
    if n_inside < 5 or n_outside < 5:
        raise OrientationError(
            ErrorCode.INVALID_RECEPTOR,
            f"溶媒に露出した残基が少なすぎて疎水板を探せない"
            f"（疎水 {n_inside}、極性 {n_outside}、どちらも 5 以上が必要）",
            "膜タンパク質でない構造ではないか確かめること。"
            "既に配向済みなら membrane.orientation: input を使うこと",
        )

    best = (-2.0, np.array([0.0, 0.0, 1.0]), 0.0, THICKNESSES_NM[0])
    for normal in _sphere_points(n_directions):
        projection = centred @ normal
        sorted_inside = np.sort(projection[inside_wanted])
        sorted_outside = np.sort(projection[outside_wanted])
        centres = np.arange(projection.min(), projection.max() + 1e-9, 0.1)
        for thickness in THICKNESSES_NM:
            low, high = centres - 0.5 * thickness, centres + 0.5 * thickness
            true_positive = np.searchsorted(sorted_inside, high) - np.searchsorted(
                sorted_inside, low
            )
            false_positive = np.searchsorted(sorted_outside, high) - np.searchsorted(
                sorted_outside, low
            )
            false_negative = n_inside - true_positive
            true_negative = n_outside - false_positive
            denominator = np.sqrt(
                (true_positive + false_positive)
                * (true_positive + false_negative)
                * (true_negative + false_positive)
                * (true_negative + false_negative)
            ).astype(float)
            correlation = np.where(
                denominator > 0,
                (true_positive * true_negative - false_positive * false_negative)
                / np.maximum(denominator, 1e-9),
                -1.0,
            )
            best_index = int(np.argmax(correlation))
            if correlation[best_index] > best[0]:
                best = (
                    float(correlation[best_index]),
                    normal,
                    float(centres[best_index]),
                    thickness,
                )
    score, normal, offset, thickness = best
    return Orientation("slab", normal, centre + offset * normal, thickness, score=score)


def _transfer_weights(topology: Any, positions_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """原子ごとの (座標, 移行エネルギーの重み)。重みが 0 の原子は落とす。"""
    import mdtraj

    atoms = [
        atom
        for atom in topology.atoms()
        if atom.residue.name in AMINO_ACIDS
        and atom.element is not None
        and atom.element.symbol != "H"
    ]
    indices = np.array([atom.index for atom in atoms], dtype=int)
    subset = mdtraj.Topology.from_openmm(topology).subset(indices)
    accessible = (
        mdtraj.shrake_rupley(mdtraj.Trajectory(positions_nm[indices][None], subset), mode="atom")[0]
        * 100.0
    )
    sigma = np.array(
        [
            _CHARGED.get(
                (_canonical(atom.residue.name), atom.name),
                _SIGMA.get(atom.element.symbol, 0.0),
            )
            for atom in atoms
        ]
    )
    weights = accessible * sigma
    keep = np.abs(weights) > 1e-6
    return positions_nm[indices][keep], weights[keep]


def _transfer_search(
    coordinates: np.ndarray,
    weights: np.ndarray,
    normals: np.ndarray,
    half_thicknesses: Any,
    step: float,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    origin = coordinates.mean(axis=0)
    centred = coordinates - origin
    best: tuple[float, np.ndarray | None, float, float] = (np.inf, None, 0.0, 0.0)
    for normal in normals:
        projection = centred @ normal
        centres = np.arange(projection.min() + 0.5, projection.max() - 0.5 + 1e-9, step)
        if len(centres) == 0:
            continue
        distance = np.abs(projection[None, :] - centres[:, None])
        for half in half_thicknesses:
            energy = (weights[None, :] / (1.0 + np.exp((distance - half) / _INTERFACE_NM))).sum(
                axis=1
            )
            best_index = int(np.argmin(energy))
            if energy[best_index] < best[0]:
                best = (
                    float(energy[best_index]),
                    normal,
                    float(centres[best_index]),
                    float(half),
                )
    energy, normal, offset, half = best
    if normal is None:
        raise OrientationError(
            ErrorCode.INVALID_RECEPTOR,
            "移行エネルギーの探索ができない（タンパク質が小さすぎる）",
            "膜タンパク質でない構造ではないか確かめること",
        )
    return energy, normal, origin + offset * normal, 2.0 * half


def transfer_energy_orientation(topology: Any, positions_nm: np.ndarray) -> Orientation:
    """水 → 膜の移行エネルギーを最小にする板（簡略化した PPM 風のモデル）。

    露出した炭素・硫黄は膜の中が有利、窒素・酸素は不利。荷電側鎖の末端は特に不利。
    粗い探索のあと、見つかった方向のまわりを細かく探す。
    """
    coordinates, weights = _transfer_weights(topology, np.asarray(positions_nm, dtype=float))
    _energy, normal, _centre, _thickness = _transfer_search(
        coordinates, weights, _sphere_points(900), (1.0, 1.2, 1.4, 1.6, 1.8), 0.1
    )
    # 見つかった方向のまわり（12 度の円錐）を細かく探す。**種を固定する。**
    generator = np.random.default_rng(0)
    perturbation = generator.normal(size=(400, 3)) * np.tan(np.radians(12.0)) / 2.0
    candidates = normal[None, :] + perturbation - (perturbation @ normal)[:, None] * normal[None, :]
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
    energy, normal, centre, thickness = _transfer_search(
        coordinates,
        weights,
        np.vstack([normal[None, :], candidates]),
        np.arange(1.0, 1.85, 0.1),
        0.05,
    )
    return Orientation("transfer", normal, centre, thickness, score=energy)


def consensus_orientation(topology: Any, positions_nm: np.ndarray) -> Orientation:
    """**2 手法以上が一致した**配向。一致しなければ拒否する。

    一致の基準は「法線の差が 15 度未満、法線方向の中心のずれが 5 Å 未満」。
    移行エネルギーの結果を優先する（一致した組に入っているとき）。

    **一致しないときに適当に 1 つ選んではいけない。** 外れた配向は膜を斜めに
    入れ、タンパク質が膜を貫通しないまま平衡化が進む。それは「なぜか結果が
    変わる」という形で現れるので、ここで止めて利用者に決めさせる。
    """
    positions_nm = np.asarray(positions_nm, dtype=float)
    found: list[Orientation] = []
    failures: list[str] = []
    for method in (transfer_energy_orientation, slab_orientation):
        try:
            found.append(method(topology, positions_nm))
        except OrientationError as error:
            failures.append(f"{method.__name__}: {error.message}")

    agreeing: list[tuple[int, int]] = []
    comparisons: list[dict[str, Any]] = []
    for left in range(len(found)):
        for right in range(left + 1, len(found)):
            tilt, depth = found[left].difference(found[right])
            agrees = tilt < MAX_TILT_DIFFERENCE_DEG and depth < MAX_DEPTH_DIFFERENCE_NM
            comparisons.append(
                {
                    "pair": [found[left].method, found[right].method],
                    "tilt_deg": round(tilt, 2),
                    "depth_offset_a": round(10 * depth, 2),
                    "agrees": agrees,
                }
            )
            if agrees:
                agreeing.append((left, right))

    if not agreeing:
        raise OrientationError(
            ErrorCode.INVALID_RECEPTOR,
            "膜の配向を決める手法（"
            + (", ".join(item.method for item in found) or "どれも失敗")
            + "）が一致しない",
            "既に配向済みの構造（膜法線が z、膜中心が z=0。OPM データベースなど）を"
            "渡して membrane.orientation: input にすること。"
            "または membrane.orientation に transfer / slab を明示すること",
            details={"comparisons": comparisons, "failures": failures},
        )

    members = {index for pair in agreeing for index in pair}
    preferred = next((i for i in members if found[i].method == "transfer"), None)
    chosen = found[preferred if preferred is not None else min(members)]
    if chosen.thickness_nm <= 0:
        chosen.thickness_nm = next(
            (item.thickness_nm for item in found if item.thickness_nm > 0), 3.0
        )
    chosen.method = f"consensus({chosen.method})"
    return chosen


def orientation_matrix(normal: np.ndarray) -> np.ndarray:
    """`normal` を +z に写す回転（行が新しい x, y, z 軸）。"""
    unit = np.asarray(normal, dtype=float)
    unit = unit / np.linalg.norm(unit)
    helper = np.array([1.0, 0.0, 0.0]) if abs(unit[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    first = np.cross(unit, helper)
    first /= np.linalg.norm(first)
    second = np.cross(unit, first)
    return np.stack([first, second, unit])


def orient_positions(positions_nm: np.ndarray, orientation: Orientation) -> np.ndarray:
    """膜法線を z、膜中心を原点にした座標。"""
    rotation = orientation_matrix(orientation.normal)
    return (np.asarray(positions_nm, dtype=float) - orientation.centre_nm) @ rotation.T


__all__ = [
    "AMINO_ACIDS",
    "EXPOSED_FRACTION",
    "HYDROPHOBIC",
    "MAX_DEPTH_DIFFERENCE_NM",
    "MAX_SASA",
    "MAX_TILT_DIFFERENCE_DEG",
    "THICKNESSES_NM",
    "Orientation",
    "OrientationError",
    "consensus_orientation",
    "orient_positions",
    "orientation_matrix",
    "slab_orientation",
    "transfer_energy_orientation",
]
