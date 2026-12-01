"""脂質二重膜を入れる。**既定では入らない**（`membrane.enabled`）。

**自動判定しない。** 膜タンパク質かどうかを構造から推測すると、外したときに
「なぜか結果が変わる」という最悪の形で間違える。利用者が決める。

膜が入ると変わることが 5 つあり、どれも外せない（計画 §6.6）:

1. **配向が要る。** `addMembrane` は膜法線が z であることを前提にする。PDB の
   座標系は任意なので、推定するか（`orient.py`、2 手法の合意）、既に配向済みの
   構造を受け取る（`orientation: input`）。
2. **バロスタットが変わる。** 等方ではなく `MonteCarloMembraneBarostat`
   （膜面内と法線方向を別に扱う）。`engines/backend.py` が持っている。
3. **箱が直方体になる。** 立方体のパディングは使えない。
4. **平衡化が長い。** 脂質の再配列は遅く、短いと膜の面積が落ち着かないまま
   本番に入る。`membrane.equilibration_ns`（既定 10 ns）。
5. **脂質は剛直コアに入れてはいけない**（動くので座標系が揺れる）。かつ
   **脂質との接触は出力から除く**（設計の制約にならない接触で順位が埋まる）。

本モジュールは 1 と 5 を受け持つ。2〜4 は `backend.py` / `config` / `md.py`。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, KagigataError

#: 脂質として扱う残基名。**出力から除く判定と、剛直コアに入れない判定**の両方に使う。
LIPID_RESNAMES = frozenset(
    {
        # **lipid21 / lipid17 が置く 3 文字の名前。** PDB の残基名は 3 文字なので、
        # `addMembrane(lipidType="POPC")` が作る残基は **`POP`** になる。
        # 4 文字の名前だけを並べていたら脂質を 1 つも認識できず、
        # 実測で 108 残基あるのに `n_lipid_residues: 0` になった。
        "POP",
        "POE",
        "POS",
        "POG",
        "POA",
        "DOP",
        "DPP",
        "DMP",
        "DLP",
        # 4 文字で来る場合（力場や変換経路による）。
        "POPC",
        "POPE",
        "POPS",
        "POPG",
        "POPA",
        "POPI",
        "DOPC",
        "DOPE",
        "DOPS",
        "DPPC",
        "DMPC",
        "DLPC",
        # コレステロール。
        "CHL",
        "CHL1",
        "CHOL",
        # 頭部と尾部に分かれる力場のための断片名。
        "PA",
        "PC",
        "PE",
        "PG",
        "PS",
        "OL",
        "ST",
        "MY",
        "PH-",
    }
)

#: 水・イオンの残基名（脂質ではないが、これも出力の対象にしない）。
SOLVENT_RESNAMES = frozenset({"HOH", "WAT", "TIP3", "SOL", "NA", "CL", "K", "MG", "ZN", "CA"})


class MembraneError(KagigataError):
    """膜を作れない。"""


def is_lipid(residue_name: str) -> bool:
    return residue_name.strip().upper() in LIPID_RESNAMES


def oriented_positions(topology: Any, positions: Any, config: Config) -> tuple[Any, dict[str, Any]]:
    """膜法線を z に向けた座標と、その記録を返す。

    `membrane.orientation`:

    - `input` — 何もしない。**既に配向済みの構造を信じる**（OPM / PDBTM 由来なら
      これが最も確実）。
    - `auto` — 2 手法の合意を要求する（`orient.py`）。一致しなければ拒否する。
    - `transfer` / `slab` — その 1 手法だけを使う。利用者が明示したとき。
    """
    from openmm import Vec3, unit

    from .orient import (
        consensus_orientation,
        orient_positions,
        slab_orientation,
        transfer_energy_orientation,
    )

    mode = config.membrane.orientation
    if mode == "input":
        return positions, {
            "orientation": "input",
            "note": (
                "入力が既に配向済みであることを前提にした"
                "（膜法線が z、膜中心が z=0）。推定していない"
            ),
        }

    positions_nm = np.asarray(
        positions.value_in_unit(unit.nanometer) if unit.is_quantity(positions) else positions,
        dtype=float,
    )
    methods = {
        "auto": consensus_orientation,
        "transfer": transfer_energy_orientation,
        "slab": slab_orientation,
    }
    if mode not in methods:
        raise MembraneError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"membrane.orientation が {mode!r} は不明",
            f"{', '.join(sorted(methods))} または input のどれかにすること",
        )

    orientation = methods[mode](topology, positions_nm)
    rotated = orient_positions(positions_nm, orientation)
    jsonio.progress(
        "membrane_orientation",
        method=orientation.method,
        thickness_nm=round(orientation.thickness_nm, 3),
        z_span_nm=round(float(rotated[:, 2].max() - rotated[:, 2].min()), 3),
    )
    return (
        [Vec3(*row) for row in rotated] * unit.nanometer,
        {"orientation": mode, **orientation.to_payload()},
    )


def membrane_quality(
    topology: Any, positions: Any, thickness_nm: float | None = None
) -> dict[str, Any]:
    """作った膜の素性。**provenance に残す。**

    脂質が入ったか、タンパク質が膜を貫通しているかを数字で残す。目で見ない運用
    （AI エージェントが駆動する）では、これが唯一の手掛かりになる。

    **貫通の判定は疎水コアの厚みと比べる。** 一度、脂質の z 方向の全長と比べて
    `spans_membrane: False` を出したが、それは誤りだった — 脂質の頭部は TM
    ヘリックスより外に広がるので、正しく膜を貫通している系でも偽になる
    （実測: 脂質 6.05 nm 対 タンパク質 5.85 nm）。比べるべきは
    `orient.py` が当てた疎水板の厚み（この系で 2.4 nm）である。
    """
    from openmm import unit

    coordinates = np.asarray(
        positions.value_in_unit(unit.nanometer) if unit.is_quantity(positions) else positions,
        dtype=float,
    )
    lipid_z: list[float] = []
    protein_z: list[float] = []
    n_lipid_residues = 0
    for residue in topology.residues():
        name = residue.name.strip().upper()
        indices = [atom.index for atom in residue.atoms()]
        if not indices:
            continue
        if is_lipid(name):
            n_lipid_residues += 1
            lipid_z.extend(coordinates[indices, 2].tolist())
        elif name not in SOLVENT_RESNAMES:
            protein_z.extend(coordinates[indices, 2].tolist())

    report: dict[str, Any] = {
        "n_lipid_residues": n_lipid_residues,
        "n_atoms": topology.getNumAtoms(),
    }
    if lipid_z:
        report["lipid_z_span_nm"] = round(float(max(lipid_z) - min(lipid_z)), 3)
    if protein_z:
        report["protein_z_span_nm"] = round(float(max(protein_z) - min(protein_z)), 3)
    if protein_z and thickness_nm and thickness_nm > 0:
        half = thickness_nm / 2.0
        # **疎水コアを貫いているか。** 脂質の全長ではなく、当てた板の厚みと比べる。
        report["hydrophobic_thickness_nm"] = round(float(thickness_nm), 3)
        report["protein_beyond_core_top_nm"] = round(float(max(protein_z) - half), 3)
        report["protein_beyond_core_bottom_nm"] = round(float(-half - min(protein_z)), 3)
        report["spans_membrane"] = bool(max(protein_z) > half and min(protein_z) < -half)
    return report


def lipid_atom_indices(topology: Any) -> np.ndarray:
    """脂質の原子番号。剛直コアから外すために要る。

    **脂質は動く。** 入れると重ね合わせの土台が揺れて、ポケットの座標がずれる。
    """
    return np.array(
        [atom.index for atom in topology.atoms() if is_lipid(atom.residue.name)],
        dtype=int,
    )


def lipid_chains(topology: Any) -> tuple[str, ...]:
    """脂質が属する鎖。**出力から除く判定に使う。**

    脂質はリガンドの周りに大量にあり、設計の制約にならない接触で順位付けが
    埋まる（`membrane.exclude_lipid_interactions`、既定 true）。
    """
    found: set[str] = set()
    for residue in topology.residues():
        if is_lipid(residue.name):
            found.add(str(residue.chain.id or "").strip())
    return tuple(sorted(found))


__all__ = [
    "LIPID_RESNAMES",
    "SOLVENT_RESNAMES",
    "MembraneError",
    "is_lipid",
    "lipid_atom_indices",
    "lipid_chains",
    "membrane_quality",
    "oriented_positions",
]
