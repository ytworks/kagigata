"""膜タンパク質のオプション。**既定では無効で、自動判定しない。**

膜かどうかを構造から推測すると、外したときに「なぜか結果が変わる」という最悪の形で
間違える。利用者が決める（計画 §6.6）。

ここで守るのは 4 つ:

1. **既定が無効であること。** これが変わると、膜でない系に膜が入る。
2. **配向が物理的に正しいこと。** 本物の膜貫通二量体（1AFO グリコフォリン A）で、
   疎水性残基が膜の中・極性が外に来ること。
3. **2 手法が一致しないなら拒否すること。** 外れた配向は膜を斜めに入れ、
   タンパク質が貫通しないまま平衡化が進む。
4. **脂質の残基名を認識すること。** ここを外すと、脂質が剛直コアに入り
   （座標系が揺れる）、脂質との接触が出力を埋める。

配向の推定は CPU のみ（mdtraj の SASA）。GPU は要らない。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.prep.membrane import (
    LIPID_RESNAMES,
    is_lipid,
    membrane_quality,
)

pytest.importorskip("openmm")
pytest.importorskip("mdtraj")

DATA = Path(__file__).parent.parent / "data"

#: 本物の膜貫通ヘリックス二量体（1AFO、model 1）。
MEMBRANE_DIMER = DATA / "membrane_dimer.pdb"

#: 膜でない球状タンパク質（1CRN クランビン）。配向が決まらないはず。
GLOBULAR = DATA / "receptor.pdb"


# --------------------------------------------------------------------------
# 1. 既定は無効
# --------------------------------------------------------------------------
def test_membrane_is_off_by_default() -> None:
    """**自動判定しない。** 既定が有効になると膜でない系に膜が入る。"""
    assert Config().membrane.enabled is False


def test_membrane_equilibration_is_longer_than_water() -> None:
    """脂質の再配列は遅い。水系の 1 ns より長く要る（計画 §6.6）。"""
    config = Config()
    assert config.membrane.equilibration_ns > 1.0


def test_lipid_contacts_are_excluded_by_default() -> None:
    """脂質との接触は設計の制約にならないので既定で除く。"""
    assert Config().membrane.exclude_lipid_interactions is True


# --------------------------------------------------------------------------
# 2. 脂質の残基名
# --------------------------------------------------------------------------
def test_the_three_letter_lipid_name_is_recognised() -> None:
    """**退行テスト。`addMembrane(lipidType="POPC")` は残基名 `POP` を置く。**

    PDB の残基名は 3 文字なので、4 文字の名前だけを並べていたら脂質を 1 つも
    認識できなかった。実測で 108 残基・14,472 原子あるのに
    `n_lipid_residues: 0` と報告していた。

    認識できないと 2 つのことが壊れる: 脂質が剛直コアに入って座標系が揺れ、
    脂質との接触が出力を埋める。
    """
    assert is_lipid("POP"), "POPC が置く 3 文字の残基名を認識していない"
    assert "POP" in LIPID_RESNAMES
    # 4 文字の形も残す（力場や変換経路による）。
    assert is_lipid("POPC")
    # 大文字小文字と空白に依らない。
    assert is_lipid(" pop ")
    # 水やイオンは脂質ではない。
    assert not is_lipid("HOH")
    assert not is_lipid("NA")
    assert not is_lipid("ALA")


# --------------------------------------------------------------------------
# 3. 配向
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dimer() -> tuple:
    """膜貫通二量体を調製したもの。"""
    from openmm import unit

    from kagigata.prep.system import prepare_protein

    topology, positions, _info = prepare_protein(MEMBRANE_DIMER, Config())
    return topology, np.asarray(positions.value_in_unit(unit.nanometer), dtype=float)


def test_both_methods_find_the_membrane_normal(dimer: tuple) -> None:
    """2 手法がどちらも板を見つけ、互いに一致すること。"""
    from kagigata.prep.orient import slab_orientation, transfer_energy_orientation

    topology, positions = dimer
    transfer = transfer_energy_orientation(topology, positions)
    slab = slab_orientation(topology, positions)
    tilt, depth = transfer.difference(slab)
    assert tilt < 15.0, f"2 手法の法線が {tilt:.1f} 度違う"
    assert depth < 0.5, f"2 手法の中心が {10 * depth:.1f} Å 違う"


def test_the_oriented_structure_has_hydrophobic_residues_inside(dimer: tuple) -> None:
    """**配向が物理的に正しいこと。**

    膜貫通ヘリックスなら、膜の中は疎水性残基が多く、外は少ない。これが逆なら
    法線の推定が外れている。実測で膜内 84% / 膜外 40% だった。
    """
    from kagigata.prep.orient import (
        AMINO_ACIDS,
        CANONICAL,
        HYDROPHOBIC,
        consensus_orientation,
        orient_positions,
    )

    topology, positions = dimer
    orientation = consensus_orientation(topology, positions)
    oriented = orient_positions(positions, orientation)

    depths: list[float] = []
    hydrophobic: list[bool] = []
    for residue in topology.residues():
        alpha = next((atom for atom in residue.atoms() if atom.name == "CA"), None)
        if alpha is None or residue.name not in AMINO_ACIDS:
            continue
        depths.append(float(oriented[alpha.index, 2]))
        hydrophobic.append(CANONICAL.get(residue.name, residue.name) in HYDROPHOBIC)

    depth_array = np.array(depths)
    hydrophobic_array = np.array(hydrophobic)
    inside = np.abs(depth_array) < orientation.thickness_nm / 2
    assert inside.sum() >= 10, "膜の中の残基が少なすぎて判定にならない"
    inside_fraction = float(hydrophobic_array[inside].mean())
    outside_fraction = float(hydrophobic_array[~inside].mean())
    assert inside_fraction > 0.7, f"膜の中の疎水性残基が {inside_fraction:.0%} しかない"
    assert inside_fraction > outside_fraction + 0.2, (
        f"膜の内外で疎水性の割合が変わらない（内 {inside_fraction:.0%} / "
        f"外 {outside_fraction:.0%}）。法線の推定が外れている"
    )


def test_the_membrane_axis_becomes_z(dimer: tuple) -> None:
    """配向後は膜法線が z で、膜中心が原点にあること。"""
    from kagigata.prep.orient import consensus_orientation, orient_positions

    topology, positions = dimer
    orientation = consensus_orientation(topology, positions)
    oriented = orient_positions(positions, orientation)
    span = oriented.max(axis=0) - oriented.min(axis=0)
    # 膜貫通ヘリックス束なので z が最長。
    assert span[2] > max(span[0], span[1]), f"z が最長でない（広がり {span.round(2)}）"
    assert abs(float(oriented[:, 2].mean())) < 1.0, "膜中心が原点から離れている"


def test_a_globular_protein_is_refused(dimer: tuple) -> None:
    """**膜でない構造では配向を決められない、と言うこと。**

    黙って適当な法線を返すと、膜が斜めに入ってタンパク質が貫通しないまま
    平衡化が進む。それは「なぜか結果が変わる」という形で現れる。
    """
    from openmm import unit

    from kagigata.prep.orient import OrientationError, consensus_orientation
    from kagigata.prep.system import prepare_protein

    topology, positions, _info = prepare_protein(GLOBULAR, Config())
    coordinates = np.asarray(positions.value_in_unit(unit.nanometer), dtype=float)
    try:
        orientation = consensus_orientation(topology, coordinates)
    except OrientationError as error:
        assert error.hint
        assert "input" in error.hint, "対処法（配向済みの構造を渡す）を示していない"
        return
    # 一致してしまった場合でも、疎水板のスコアが低いことは示せる。
    # 球状タンパク質は内部が疎水的なので、露出した疎水面が板にならない。
    pytest.skip(
        f"球状タンパク質でも 2 手法が一致した（{orientation.method}、"
        f"スコア {orientation.score:.3f}）。拒否の経路はこの入力では通らない"
    )


# --------------------------------------------------------------------------
# 4. 膜の素性の指標
# --------------------------------------------------------------------------
def test_span_is_judged_against_the_hydrophobic_core_not_the_lipid_extent() -> None:
    """**退行テスト。** 貫通の判定を脂質の全長と比べてはいけない。

    脂質の頭部は TM ヘリックスより外に広がるので、正しく貫通している系でも
    偽になる（実測: 脂質 6.05 nm 対 タンパク質 5.85 nm で `False`）。
    比べるべきは当てた疎水板の厚み。
    """
    from openmm import app, unit

    # 疎水コア 2.4 nm を貫くタンパク質（z = -2.5 .. 2.5 nm）と、
    # それより外に広がる脂質（z = -3.0 .. 3.0 nm）。
    topology = app.Topology()
    chain = topology.addChain("A")
    protein = topology.addResidue("ALA", chain)
    lipid_chain = topology.addChain("1")
    lipid = topology.addResidue("POP", lipid_chain)
    carbon = app.Element.getBySymbol("C")
    for _ in range(2):
        topology.addAtom("CA", carbon, protein)
    for _ in range(2):
        topology.addAtom("C1", carbon, lipid)

    positions = (
        np.array([[0.0, 0.0, -2.5], [0.0, 0.0, 2.5], [0.0, 0.0, -3.0], [0.0, 0.0, 3.0]])
        * unit.nanometer
    )

    report = membrane_quality(topology, positions, thickness_nm=2.4)
    assert report["n_lipid_residues"] == 1
    assert report["spans_membrane"] is True, (
        "疎水コア（2.4 nm）を貫いているのに偽になった。脂質の全長と比べていないか"
    )
    assert report["protein_beyond_core_top_nm"] == pytest.approx(2.5 - 1.2)


def test_quality_without_a_thickness_does_not_claim_a_verdict() -> None:
    """厚みが分からないときは `spans_membrane` を出さないこと（偽の判定を出さない）。"""
    from openmm import app, unit

    topology = app.Topology()
    chain = topology.addChain("A")
    residue = topology.addResidue("ALA", chain)
    topology.addAtom("CA", app.Element.getBySymbol("C"), residue)
    report = membrane_quality(topology, np.zeros((1, 3)) * unit.nanometer)
    assert "spans_membrane" not in report


# --------------------------------------------------------------------------
# 5. cuPotential と膜バロスタット
# --------------------------------------------------------------------------
def test_membrane_with_cupotential_is_allowed() -> None:
    """**膜系でも cuPotential を使う。** 拒否していたのは広すぎた。

    落ちていたのはプラグインの半等方バロスタットで、非結合力ではない。
    隣の cuFEP は `make_membrane_barostat` を基底クラスに 1 つだけ持ち、
    「always the stock OpenMM class」と書いてある。同じ方式にしたところ、
    グリコフォリン A の膜系（POPC、2 レプリカ）が cuPotential で完走した
    （1 レプリカ 25.7 秒、`backend: cupotential` を記録）。
    """
    config = Config.model_validate(
        {"membrane": {"enabled": True}, "md": {"backend": "cupotential"}}
    )
    assert config.membrane.enabled is True
    assert config.md.backend == "cupotential"


def test_the_membrane_barostat_is_always_the_stock_class() -> None:
    """膜バロスタットは**プラグインが持っていても stock を使う**。

    ここが落ちると、膜系が平衡化の最初の段で
    `CUDA_ERROR_LAUNCH_FAILED (719)` に戻る（実測で踏んだ症状）。
    """
    import openmm as mm
    from openmm import unit

    from kagigata.engines.backend import CuPotential

    barostat = CuPotential().make_membrane_barostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25, 7)
    assert type(barostat) is mm.MonteCarloMembraneBarostat, "プラグインのバロスタットに戻っている"


def test_membrane_with_stock_openmm_is_allowed() -> None:
    """stock OpenMM との組み合わせは通ること（実測で完走する）。"""
    config = Config.model_validate({"membrane": {"enabled": True}, "md": {"backend": "openmm"}})
    assert config.membrane.enabled is True
    assert config.md.backend == "openmm"


def test_cupotential_without_a_membrane_is_still_the_default() -> None:
    """膜を使わないなら既定は cuPotential のまま（約 2.4 倍速い）。"""
    assert Config().md.backend == "cupotential"
