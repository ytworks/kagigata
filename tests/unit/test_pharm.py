"""リガンド側ファーマコフォアの同定と幾何。

守るのは3つ。

1. **対応表の規約。** 取り違えると出力の化学的な意味が反転する。
2. **対称等価原子の畳み込み。** 畳まないと1つのファーマコフォアが占有率半分の
   2 行に割れ、どちらも報告ティアを下回って消える。
3. **方向の平均。** 芳香環の法線は単純なベクトル平均をすると打ち消し合う。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kagigata.io.schema import INTERACTION_TYPES, PHARMACOPHORE_TYPES
from kagigata.pharm.mapping import (
    EXCLUDED,
    MAPPINGS,
    DirectionKind,
    PointRule,
    mapping_for,
    residue_group,
)
from kagigata.pharm.points import (
    mean_direction,
    orient_towards,
    point_from_atoms,
    position_statistics,
    ring_normal,
)

Chem = pytest.importorskip("rdkit.Chem", reason="科学スタックのある環境でのみ回す")


def mol(smiles: str):
    return Chem.AddHs(Chem.MolFromSmiles(smiles))


def atoms_of(molecule, element: str) -> list[int]:
    return [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == element]


# --------------------------------------------------------------------------
# 対応表
# --------------------------------------------------------------------------
def test_donor_and_acceptor_are_from_the_ligands_point_of_view() -> None:
    """**実測で確認した規約**（test_prolif_conventions.py）。

    取り違えると `Donor` と書くべきところに `Acceptor` が出る。
    """
    assert mapping_for("HBDonor").pharmacophore_type == "Donor"
    assert mapping_for("HBAcceptor").pharmacophore_type == "Acceptor"
    assert mapping_for("HBDonor").role == "ligand_donates"


def test_donor_point_is_the_heavy_atom() -> None:
    """`HBDonor` は (重原子, 水素) の2原子を返すので、重心を取ると水素側へずれる。"""
    assert mapping_for("HBDonor").point_rule is PointRule.HEAVY_ATOM


def test_aromatic_point_is_the_ring_centroid() -> None:
    for name in ("PiStacking", "FaceToFace", "EdgeToFace", "PiCation"):
        assert mapping_for(name).point_rule is PointRule.RING_CENTROID
        assert mapping_for(name).pharmacophore_type == "Aromatic"


def test_charged_groups_use_the_group_centroid() -> None:
    """**片方の酸素を使ってはいけない。** どちらが返るかはフレームごとに変わる。"""
    for name in ("Cationic", "Anionic", "CationPi"):
        assert mapping_for(name).point_rule is PointRule.GROUP_CENTROID


def test_hydrophobic_uses_the_whole_feature() -> None:
    """接触した1原子だけだと、同じ基の別の原子が接触したフレームで点が飛ぶ。"""
    assert mapping_for("Hydrophobic").point_rule is PointRule.FEATURE_CENTROID


def test_ring_directions_are_axial() -> None:
    """環の法線は符号に意味が無い軸。平均の取り方が違う。"""
    for name in ("PiStacking", "FaceToFace", "EdgeToFace", "PiCation"):
        assert mapping_for(name).direction is DirectionKind.AXIAL


def test_hbond_directions_are_polar() -> None:
    assert mapping_for("HBDonor").direction is DirectionKind.POLAR
    assert mapping_for("HBAcceptor").direction is DirectionKind.POLAR


def test_every_mapped_type_is_an_rdkit_feature_family() -> None:
    """**kagiana が読める語彙であること。** 独自の名前を混ぜると渡らなくなる。"""
    for mapping in MAPPINGS:
        assert mapping.pharmacophore_type in PHARMACOPHORE_TYPES, mapping.interaction


def test_every_mapping_appears_in_the_output_vocabulary() -> None:
    """出力スキーマと対応表がずれていないこと。"""
    mapped = {mapping.interaction for mapping in MAPPINGS}
    assert mapped == set(INTERACTION_TYPES), (
        f"対応表と出力スキーマがずれている: 表のみ {mapped - set(INTERACTION_TYPES)}, "
        f"スキーマのみ {set(INTERACTION_TYPES) - mapped}"
    )


def test_excluded_interactions_are_refused_with_a_reason() -> None:
    """黙って落とすのではなく理由を持つ。"""
    assert "VdWContact" in EXCLUDED
    with pytest.raises(KeyError, match="採用していない"):
        mapping_for("VdWContact")


def test_an_unknown_interaction_says_what_to_do() -> None:
    """ProLIF が新しい相互作用を追加したときに、黙って落とさない。"""
    with pytest.raises(KeyError, match="MAPPINGS に足す"):
        mapping_for("SomeNewInteraction")


def test_stacking_subtypes_are_kept_apart() -> None:
    """FaceToFace と EdgeToFace は環の置き方が違うので潰さない。"""
    assert mapping_for("FaceToFace").subtype == "FaceToFace"
    assert mapping_for("EdgeToFace").subtype == "EdgeToFace"


def test_residue_groups_cover_the_standard_amino_acids() -> None:
    """PPI でどの残基を模倣すべきかが分かるようにする。"""
    for resname, (group, family) in (
        ("ARG", ("guanidinium", "PosIonizable")),
        ("ASP", ("carboxylate", "NegIonizable")),
        ("TRP", ("indole", "Aromatic")),
        ("LEU", ("isobutyl", "Hydrophobe")),
    ):
        assert residue_group(resname) == (group, family)


def test_unknown_residue_does_not_guess() -> None:
    """非標準残基に種を推測で付けると、出力の意味が静かに狂う。"""
    group, family = residue_group("XYZ")
    assert group == ""
    assert family == "Hydrophobe"


# --------------------------------------------------------------------------
# **対称等価原子の畳み込み** — 畳まないと行が割れて消える
# --------------------------------------------------------------------------
def test_carboxylate_oxygens_fold() -> None:
    """**看板の例。** グラフ対称だけでは畳めない（`=O` と `[O-]` は非等価）。

    畳まないと、フレームごとにどちらが H 結合に参加したかで別フィーチャになり、
    1 つのファーマコフォアが占有率半分の 2 行に割れる。
    """
    from kagigata.pharm.symmetry import fold, key_for

    molecule = mol("CC(=O)[O-]")
    oxygens = atoms_of(molecule, "O")
    assert len(oxygens) == 2
    assert key_for(molecule, [oxygens[0]]) == key_for(molecule, [oxygens[1]])
    assert set(fold(molecule, [oxygens[0]])) == set(oxygens)


def test_graph_symmetry_alone_would_not_fold_the_carboxylate() -> None:
    """**なぜ共鳴の表が要るのかの裏取り。**

    RDKit の canonical rank は 2 つの酸素に違う順位を付ける。これだけに頼ると
    畳めない（実際に最初の実装がそうなっていた）。
    """
    molecule = mol("CC(=O)[O-]")
    oxygens = atoms_of(molecule, "O")
    ranks = list(Chem.CanonicalRankAtoms(molecule, breakTies=False))
    assert ranks[oxygens[0]] != ranks[oxygens[1]], (
        "グラフ対称で畳めてしまうなら、共鳴の表は不要になる"
    )


@pytest.mark.parametrize(
    ("name", "smiles", "element", "expected_atoms"),
    [
        ("ニトロ", "c1ccccc1[N+](=O)[O-]", "O", 2),
        ("スルホナート", "CS(=O)(=O)[O-]", "O", 3),
        ("グアニジニウム", "CCCNC(=[NH2+])N", "N", 2),
        ("リン酸", "COP(=O)([O-])[O-]", "O", 3),
    ],
)
def test_resonance_groups_fold(name: str, smiles: str, element: str, expected_atoms: int) -> None:
    from kagigata.pharm.symmetry import equivalence_classes

    molecule = mol(smiles)
    indices = atoms_of(molecule, element)
    classes = equivalence_classes(molecule)
    groups: dict[int, list[int]] = {}
    for index in indices:
        groups.setdefault(classes[index], []).append(index)
    largest = max(len(members) for members in groups.values())
    if name == "グアニジニウム":
        assert classes[indices[0]] != classes[indices[1]] == classes[indices[2]]
    assert largest >= expected_atoms, f"{name}: {expected_atoms} 原子が畳まれていない"


def test_phenyl_ring_folds_equivalent_positions() -> None:
    """グラフ対称の側。ortho 同士・meta 同士は畳まれ、位置の違いは保たれる。"""
    from kagigata.pharm.symmetry import equivalence_classes

    molecule = mol("Cc1ccccc1")
    carbons = atoms_of(molecule, "C")
    classes = equivalence_classes(molecule)
    distinct = {classes[index] for index in carbons}
    # メチル・ipso・ortho・meta・para の 5 種
    assert len(distinct) == 5


def test_methyl_hydrogens_fold() -> None:
    from kagigata.pharm.symmetry import equivalence_classes

    molecule = mol("CC")
    hydrogens = atoms_of(molecule, "H")
    classes = equivalence_classes(molecule)
    assert len({classes[index] for index in hydrogens}) == 1


def test_different_features_keep_different_keys() -> None:
    """**畳みすぎてもいけない。** 別の基が同じキーになると、別物が平均される。"""
    from kagigata.pharm.symmetry import key_for

    molecule = mol("OCCN")
    oxygen = atoms_of(molecule, "O")[0]
    nitrogen = atoms_of(molecule, "N")[0]
    assert key_for(molecule, [oxygen]) != key_for(molecule, [nitrogen])


def test_keys_are_stable_across_calls() -> None:
    from kagigata.pharm.symmetry import key_for

    molecule = mol("CC(=O)[O-]")
    oxygen = atoms_of(molecule, "O")[0]
    assert key_for(molecule, [oxygen]) == key_for(molecule, [oxygen])


def test_bad_smarts_in_the_table_is_caught() -> None:
    """表の綴り間違いを黙って通さない。"""
    from kagigata.pharm import symmetry

    original = symmetry.RESONANCE_GROUPS
    symmetry.RESONANCE_GROUPS = (("this is not smarts((", (0, 1)),)  # type: ignore[assignment]
    try:
        with pytest.raises(ValueError, match="SMARTS"):
            symmetry.equivalence_classes(mol("CC"))
    finally:
        symmetry.RESONANCE_GROUPS = original  # type: ignore[assignment]


# --------------------------------------------------------------------------
# 点の取り方
# --------------------------------------------------------------------------
def test_heavy_atom_rule_ignores_the_hydrogen() -> None:
    """**重心を取ると水素側へ 0.5 Å ずれる。** 実測で確認した差。"""
    positions = np.array([[0.0, 0, 0], [1.0, 0, 0]])  # N, H
    point = point_from_atoms(positions, [0, 1], PointRule.HEAVY_ATOM, is_hydrogen=[False, True])
    assert np.allclose(point, [0, 0, 0])
    assert not np.allclose(point, positions.mean(axis=0))


def test_heavy_atom_rule_needs_the_flags() -> None:
    with pytest.raises(ValueError, match="is_hydrogen"):
        point_from_atoms(np.zeros((2, 3)), [0, 1], PointRule.HEAVY_ATOM)


def test_hydrogen_only_interaction_is_refused() -> None:
    """水素だけの相互作用はあり得ない。黙って水素の位置を返さない。"""
    with pytest.raises(ValueError, match="重原子が1つも無い"):
        point_from_atoms(np.zeros((2, 3)), [0, 1], PointRule.HEAVY_ATOM, is_hydrogen=[True, True])


def test_group_centroid_averages_the_atoms() -> None:
    positions = np.array([[0.0, 0, 0], [2.0, 0, 0]])
    point = point_from_atoms(positions, [0, 1], PointRule.GROUP_CENTROID)
    assert np.allclose(point, [1.0, 0, 0])


def test_feature_centroid_uses_the_whole_feature() -> None:
    """接触したのは1原子でも、点は基全体の重心にする。"""
    positions = np.array([[0.0, 0, 0], [2.0, 0, 0], [4.0, 0, 0]])
    point = point_from_atoms(positions, [0], PointRule.FEATURE_CENTROID, feature_indices=[0, 1, 2])
    assert np.allclose(point, [2.0, 0, 0])


def test_no_atoms_is_refused() -> None:
    with pytest.raises(ValueError, match="原子が1つも"):
        point_from_atoms(np.zeros((2, 3)), [], PointRule.GROUP_CENTROID)


# --------------------------------------------------------------------------
# 環の法線と方向の平均
# --------------------------------------------------------------------------
def test_ring_normal_of_a_planar_ring() -> None:
    """xy 平面の環なら法線は z 軸。"""
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(6)], axis=1)
    normal = ring_normal(ring, range(6))
    assert abs(abs(float(normal[2])) - 1.0) < 1e-9


def test_ring_normal_needs_three_points() -> None:
    with pytest.raises(ValueError, match="3 点以上"):
        ring_normal(np.zeros((2, 3)), [0, 1])


def test_axial_mean_survives_flipping() -> None:
    """**これが軸と極の違い。** 単純なベクトル平均は裏返る環で打ち消し合う。"""
    vectors = np.array([[0.0, 0, 1.0]] * 10 + [[0.0, 0, -1.0]] * 10)

    axis, cone = mean_direction(vectors, DirectionKind.AXIAL)
    assert axis is not None
    assert abs(abs(float(axis[2])) - 1.0) < 1e-9, "軸が出ていない"
    assert cone == pytest.approx(0.0, abs=1e-6), "全部同じ軸なのでばらつきは 0"

    # 極として扱うと打ち消し合って方向を主張できない
    polar, _ = mean_direction(vectors, DirectionKind.POLAR)
    assert polar is None


def test_polar_mean_averages_directions() -> None:
    vectors = np.array([[1.0, 0, 0], [1.0, 0, 0], [0.0, 1.0, 0]])
    axis, cone = mean_direction(vectors, DirectionKind.POLAR)
    assert axis is not None
    assert float(axis[0]) > float(axis[1]) > 0.0
    assert cone is not None and cone > 0.0


def test_direction_none_returns_nothing() -> None:
    vectors = np.array([[1.0, 0, 0]])
    assert mean_direction(vectors, DirectionKind.NONE) == (None, None)


def test_scattered_axes_report_a_wide_cone() -> None:
    """ばらついた軸は「向きが決まらない」と伝わること。"""
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(200, 3))
    _axis, cone = mean_direction(vectors, DirectionKind.AXIAL)
    assert cone is not None and cone > 30.0


def test_orient_towards_flips_the_axis() -> None:
    """符号を相手の方向に揃える。揃えないと ± が混ざって平均が壊れる。"""
    origin = np.array([0.0, 0, 0])
    target = np.array([0.0, 0, 5.0])
    assert np.allclose(orient_towards(np.array([0.0, 0, 1.0]), target, origin), [0, 0, 1])
    assert np.allclose(orient_towards(np.array([0.0, 0, -1.0]), target, origin), [0, 0, 1])


# --------------------------------------------------------------------------
# 位置の統計
# --------------------------------------------------------------------------
def test_position_statistics_of_a_tight_cloud() -> None:
    rng = np.random.default_rng(1)
    points = rng.normal(scale=0.2, size=(500, 3))
    stats = position_statistics(points)
    assert abs(stats["x"]) < 0.1
    assert stats["rmsf"] == pytest.approx(0.2 * np.sqrt(3), rel=0.2)
    assert stats["r68"] <= stats["r90"]


def test_anisotropy_detects_an_elongated_cloud() -> None:
    """H 結合の点群は結合の向きに伸びる。等方を仮定した半径だけでは形が伝わらない。"""
    rng = np.random.default_rng(2)
    isotropic = position_statistics(rng.normal(scale=0.3, size=(500, 3)))
    elongated = position_statistics(rng.normal(scale=[2.0, 0.1, 0.1], size=(500, 3)))
    assert elongated["anisotropy"] > isotropic["anisotropy"]


def test_position_statistics_refuses_a_bad_shape() -> None:
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        position_statistics(np.zeros((5, 2)))


# --------------------------------------------------------------------------
# 解析経路が畳み込みを実際に使っているか
# --------------------------------------------------------------------------
def test_the_analysis_path_folds_equivalent_atoms_into_one_feature() -> None:
    """**退行テスト。`stages/analyze.py` が畳み込みを使っていなかった。**

    レビュー指摘 [P1]: `_feature_id` は原子番号をそのまま並べていた。そのため
    **等価な水素が入れ替わるだけで別フィーチャになる**。アミジンの 2 つの NH2 が
    交互にドナーになると、占有率 1.0 の 1 行ではなく**占有率 0.5 の 2 行**になり、
    core ティアの下限 0.5 に届かずにどちらも消える。

    畳み込み自体（`pharm/symmetry.py`）は前から動いていた。壊れていたのは
    **解析がそれを呼んでいなかった**こと。だから検査するのは解析側の入口。
    """
    from dataclasses import dataclass

    import numpy as np
    from rdkit import Chem

    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import _feature_id, _symmetry_classes_by_atom
    from kagigata.stages.analyze import TrajectoryInput

    # ベンザミジン。2 つの NH2 は共鳴等価で、どちらがドナーになるかはフレームで変わる。
    molecule = Chem.AddHs(Chem.MolFromSmiles("NC(=[NH2+])c1ccccc1"))

    @dataclass
    class _Template:
        molecule: object
        parent_indices: np.ndarray

    # 部分集合トポロジでは番号がずれている（タンパク質が先に来る）ので、
    # ずらした番号で渡して写像も検査する。
    offset = 500
    template = _Template(
        molecule=molecule,
        parent_indices=np.arange(molecule.GetNumAtoms()) + offset,
    )
    classes = _symmetry_classes_by_atom(template)
    assert classes, "等価クラスの写像が作れていない"

    nitrogens = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "N"]
    assert len(nitrogens) == 2, "アミジンの窒素が 2 つ見えていない"

    inputs = TrajectoryInput(
        run_id="rep0",
        topology=Path("x.pdb"),
        trajectory=Path("x.xtc"),
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=False,
    )

    def feature_for(nitrogen: int) -> str:
        observation = Observation(
            frame=0,
            interaction="HBDonor",
            protein_chain="A",
            protein_resseq=189,
            protein_resname="ASP",
            ligand_atoms=(nitrogen + offset,),
            protein_atoms=(1,),
        )
        return _feature_id(observation, inputs, classes)

    left, right = feature_for(nitrogens[0]), feature_for(nitrogens[1])
    assert left == right, (
        f"等価な窒素が別フィーチャになっている（{left} と {right}）。"
        "占有率が半分ずつの 2 行に割れ、どちらも core に届かない"
    )
    assert left.startswith("c"), "畳めたのに原子番号のキーに落ちている"

    # 芳香環の炭素は窒素とは別フィーチャであること（畳みすぎていない）。
    carbon = next(
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if atom.GetSymbol() == "C" and atom.GetIsAromatic()
    )
    assert feature_for(carbon) != left, "窒素と芳香炭素が同じフィーチャになっている"


def test_the_feature_id_falls_back_visibly_when_it_cannot_fold() -> None:
    """**畳めないことを黙らない。** 接頭辞で区別が付くこと。

    `c` は対称を畳んだキー、`a` は原子番号そのまま。混ざると「畳めている」と
    「畳めていない」が出力から区別できなくなる。
    """
    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import _feature_id
    from kagigata.stages.analyze import TrajectoryInput

    inputs = TrajectoryInput(
        run_id="rep0",
        topology=Path("x.pdb"),
        trajectory=Path("x.xtc"),
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=False,
    )
    observation = Observation(
        frame=0,
        interaction="HBDonor",
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        ligand_atoms=(7,),
        protein_atoms=(1,),
    )
    assert _feature_id(observation, inputs, {}).startswith("a")
    # 写像に無い原子が混ざっているときも落ちる（半分だけ畳むと嘘になる）。
    assert _feature_id(observation, inputs, {9: 0}).startswith("a")


def test_the_hydrophobic_point_is_the_whole_feature_not_the_contacting_atom() -> None:
    """**退行テスト。`FEATURE_CENTROID` が何もしていなかった。**

    レビュー指摘 [P1]: 規則は「その原子が属する RDKit フィーチャ全体の重心」と
    定義されているのに、渡していたのは **ProLIF が報告した接触原子そのまま**
    だった。つまり参加原子の重心（= `GROUP_CENTROID`）と同じで、規則が
    無効だった。

    害は**点が環の縁を回ること**。フェニル環の疎水接触では、フレームごとに
    近づいた炭素が違う。環全体の重心なら動かないが、接触原子の重心は
    半径ぶん動く。`r68` が広がり、出てくるのは「環がどこかにある」という
    弱い制約になる。

    ベンゼンを平面に置いて、別の炭素が接触した 2 フレームで**同じ点**が
    出ることを見る。
    """
    from dataclasses import dataclass

    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import _fdef_features_by_atom, _point_for
    from kagigata.pharm.mapping import PointRule

    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(molecule, randomSeed=0xF00D)
    coordinates = molecule.GetConformer().GetPositions()

    @dataclass
    class _Template:
        molecule: object
        parent_indices: np.ndarray

    template = _Template(molecule=molecule, parent_indices=np.arange(molecule.GetNumAtoms()))
    features = _fdef_features_by_atom(template)
    assert features, "fdef のフィーチャが引けていない"

    carbons = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "C"]
    is_hydrogen = np.array([atom.GetSymbol() == "H" for atom in molecule.GetAtoms()])

    def point(contacting: int) -> np.ndarray:
        observation = Observation(
            frame=0,
            interaction="Hydrophobic",
            protein_chain="A",
            protein_resseq=220,
            protein_resname="CYS",
            ligand_atoms=(contacting,),
            protein_atoms=(0,),
        )
        result = _point_for(
            PointRule.FEATURE_CENTROID,
            coordinates,
            observation,
            is_hydrogen,
            features,
            "Hydrophobe",
        )
        assert result is not None
        # 環の疎水は `LumpedHydrophobe` で計算される（点が飛ばないため）。
        assert result[1] == "LumpedHydrophobe", result[1]
        return result[0]

    # 環の反対側の炭素が接触した 2 フレーム。環全体の重心なら同じ点になる。
    near, far = point(carbons[0]), point(carbons[3])
    assert np.allclose(near, far, atol=1e-6), (
        f"接触した原子で点が動いている（{near} と {far}）。"
        "フレームごとに環の縁を回るので r68 が広がる"
    )

    # **広げないとどうなるか**を同時に固定する（この差が退行の中身）。
    without_pair = _point_for(
        PointRule.FEATURE_CENTROID,
        coordinates,
        Observation(
            frame=0,
            interaction="Hydrophobic",
            protein_chain="A",
            protein_resseq=220,
            protein_resname="CYS",
            ligand_atoms=(carbons[0],),
            protein_atoms=(0,),
        ),
        is_hydrogen,
        None,
        "Hydrophobe",
    )
    assert without_pair is not None
    without = without_pair[0]
    assert not np.allclose(without, near, atol=1e-6), (
        "フィーチャに広げても結果が変わらない。この検査が何も守っていない"
    )


def test_the_feature_centroid_does_not_cross_families() -> None:
    """**族の合わないフィーチャに広げない。**

    芳香環の炭素は `Aromatic` と `Hydrophobe` の両方に属する。族を見ずに
    広げると、疎水の点が別の族のフィーチャの重心になり**意味が変わる**。
    ここでは存在しない族を要求して、広がらないことを見る。
    """
    from dataclasses import dataclass

    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import _fdef_features_by_atom, _point_for
    from kagigata.pharm.mapping import PointRule

    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(molecule, randomSeed=0xF00D)
    coordinates = molecule.GetConformer().GetPositions()

    @dataclass
    class _Template:
        molecule: object
        parent_indices: np.ndarray

    template = _Template(molecule=molecule, parent_indices=np.arange(molecule.GetNumAtoms()))
    features = _fdef_features_by_atom(template)
    is_hydrogen = np.array([atom.GetSymbol() == "H" for atom in molecule.GetAtoms()])
    carbon = next(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "C")
    observation = Observation(
        frame=0,
        interaction="Hydrophobic",
        protein_chain="A",
        protein_resseq=220,
        protein_resname="CYS",
        ligand_atoms=(carbon,),
        protein_atoms=(0,),
    )
    # ベンゼンに `ZnBinder` のフィーチャは無いので、広がらずに接触原子のまま。
    unchanged_pair = _point_for(
        PointRule.FEATURE_CENTROID, coordinates, observation, is_hydrogen, features, "ZnBinder"
    )
    assert unchanged_pair is not None
    unchanged, used_family = unchanged_pair
    assert used_family == "", "合わない族のフィーチャを使っている"
    assert np.allclose(unchanged, coordinates[carbon], atol=1e-6), (
        "族が合わないフィーチャに広げている"
    )


def test_the_point_matches_what_the_fdef_defines_weights_included() -> None:
    """**kagiana と同じ座標を出すこと。** レビュー指摘 [P1] の検算。

    kagiana（鍵穴）は同じ fdef からファーマコフォア点を置く。族名が合っていても
    **座標が違えば全点一致のクエリは当たらない** — 出力が設計制約として使えない。

    fdef のフィーチャは原子ごとに**重み**を持ち、RDKit の `GetPos()` は
    重み付き重心を返す。素の重心で代用できるかを実測で確かめた結果、
    **酢酸イオンの `ZnBinder5` は 0.70 Å ずれる**（4 原子のうち酸素 2 つだけに
    重み 0.5）。だから重みを使う。

    ここでは RDKit 自身の `GetPos()` を真値として突き合わせる。
    """
    import os
    from dataclasses import dataclass

    import numpy as np
    from rdkit import Chem, RDConfig
    from rdkit.Chem import AllChem, ChemicalFeatures

    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import _fdef_features_by_atom, _fdef_point

    @dataclass
    class _Template:
        molecule: object
        parent_indices: np.ndarray

    factory = ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )

    checked = 0
    for smiles, family in (
        ("CC(=O)[O-]", "ZnBinder"),  # 重みが一様でない唯一の実例
        ("CC(=O)[O-]", "NegIonizable"),
        ("NC(=[NH2+])c1ccccc1", "PosIonizable"),
        # `Hydrophobe` は意図して `LumpedHydrophobe` に寄せるので、ここでは
        # その族名で突き合わせる（寄せ先の座標が fdef と一致すること）。
        ("c1ccccc1", "LumpedHydrophobe"),
    ):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(molecule, randomSeed=7) == 0
        coordinates = molecule.GetConformer().GetPositions()
        features = _fdef_features_by_atom(
            _Template(molecule=molecule, parent_indices=np.arange(molecule.GetNumAtoms()))
        )

        # 真値は RDKit の `GetPos()`。同族が複数あるときは原子数の多い方
        # （`_fdef_point` の選び方と同じ）。
        candidates = [f for f in factory.GetFeaturesForMol(molecule) if f.GetFamily() == family]
        if not candidates:
            continue
        truth_feature = max(candidates, key=lambda f: len(f.GetAtomIds()))
        truth = np.array(list(truth_feature.GetPos()))
        member = int(truth_feature.GetAtomIds()[0])

        observation = Observation(
            frame=0,
            interaction="Cationic",
            protein_chain="A",
            protein_resseq=1,
            protein_resname="ASP",
            ligand_atoms=(member,),
            protein_atoms=(0,),
        )
        found = _fdef_point(coordinates, observation, features, family)
        assert found is not None, f"{smiles} の {family} で点が出ない"
        ours, used_family = found
        assert used_family == family, f"{family} を頼んだのに {used_family} を使っている"
        assert np.allclose(ours, truth, atol=1e-6), (
            f"{smiles} の {family}: fdef の点と {float(np.linalg.norm(ours - truth)):.3f} Å ずれた"
        )
        checked += 1
    assert checked >= 3, f"検算できた族が {checked} 件しかない"


def test_the_weighted_point_differs_from_the_plain_centroid() -> None:
    """**重みを無視できないことを固定する。**

    差がゼロなら上のテストは「素の重心でも通る」ことしか示していない。
    実測した 0.70 Å の差をここで固定し、**重みを落とす退行**を捕まえる。
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.pharm.features import fdef_feature_weights

    molecule = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=7) == 0
    coordinates = molecule.GetConformer().GetPositions()
    features = fdef_feature_weights(molecule)
    found = next(
        by_family["ZnBinder"] for by_family in features.values() if "ZnBinder" in by_family
    )
    # 候補は原子数の多い順に全部来る（原子順への依存を断つため）。
    atoms, weights = found[0]

    weighted = np.asarray(weights) @ coordinates[list(atoms)]
    plain = coordinates[list(atoms)].mean(axis=0)
    gap = float(np.linalg.norm(weighted - plain))
    assert gap > 0.5, f"重みの効果が {gap:.3f} Å しかない（実測は 0.70 Å）"
    # 重みは正規化されていること（和が 1）。
    assert abs(sum(weights) - 1.0) < 1e-9


def test_a_residues_backbone_and_side_chain_are_different_ppi_features() -> None:
    """**退行テスト。PPI で同じ残基の主鎖と側鎖が 1 つのフィーチャになっていた。**

    レビュー指摘 [P1] `analysis/grouping.py:216`: PPI の識別子は残基名・番号・
    鎖だけだったので、**同じ Lys の主鎖 N と側鎖 NZ が同じ相手に供与すると
    単一のフィーチャ**になった。設計上はまったく別の指示である（主鎖の
    水素結合は側鎖の改変では消せない）。しかも 2 つを平均すると、**どちらの
    原子でもない点**が出る — Lys の主鎖 N と NZ は 5 Å 以上離れている。
    """
    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import _feature_id, _residue_group_suffix
    from kagigata.stages.analyze import TrajectoryInput

    inputs = TrajectoryInput(
        run_id="rep0",
        topology=Path("x.pdb"),
        trajectory=Path("x.xtc"),
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=True,
    )

    names = {10: "N", 11: "CA", 17: "NZ"}

    def names_of(indices: object) -> list[str]:
        return [names[int(i)] for i in indices]  # type: ignore[union-attr]

    def feature(atom: int) -> str:
        observation = Observation(
            frame=0,
            interaction="HBDonor",
            protein_chain="A",
            protein_resseq=54,
            protein_resname="LEU",
            ligand_atoms=(atom,),
            protein_atoms=(1,),
            ligand_chain="B",
            ligand_resseq=8,
            ligand_resname="LYS",
        )
        suffix = _residue_group_suffix(observation, names_of, None, "Donor")
        return _feature_id(observation, inputs, None, suffix)

    backbone, side_chain = feature(10), feature(17)
    assert backbone != side_chain, (
        f"Lys8 の主鎖と側鎖が同じフィーチャ（{backbone}）。平均するとどちらの原子でもない点が出る"
    )
    assert backbone.endswith(":backbone"), backbone
    assert side_chain.endswith(":NZ"), side_chain
    # 残基の同定は残っていること（どの残基を模倣すべきかが分かる、という価値）。
    assert backbone.startswith("LYS8.B") and side_chain.startswith("LYS8.B")


def test_symmetric_side_chain_atoms_stay_one_ppi_feature() -> None:
    """**畳みすぎないこと。** Asp の OD1/OD2 は 1 つの官能基である。

    官能基の切り方を fdef のフィーチャに合わせてあるので、対称等価な原子は
    フィーチャが覆って自動的に畳まれる。原子名を素に並べると
    `OD1` と `OD2` の 2 行に割れ、占有率が半分ずつになる（低分子側で直した
    のと同じ退行を PPI 側で作ることになる）。
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import (
        _fdef_features_by_atom,
        _residue_group_suffix,
        _symmetry_classes_by_atom,
    )

    # 酢酸イオンをアスパラギン酸側鎖の代わりに使う（カルボキシラートの化学は同じ）。
    molecule = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=7) == 0

    class _Template:
        molecule = None
        parent_indices = None

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())
    features = _fdef_features_by_atom(template)

    oxygens = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "O"]
    assert len(oxygens) == 2
    names = {oxygens[0]: "OD1", oxygens[1]: "OD2", 0: "CB", 1: "CG"}

    def names_of(indices: object) -> list[str]:
        return [names.get(int(i), "") for i in indices]  # type: ignore[union-attr]

    # 残基内の対称畳み込み（`_group_observations` が渡すのと同じ役割）。
    # ここでは分子全体が 1 残基なので、クラスが同じ原子をすべて集める。
    classes = _symmetry_classes_by_atom(template)
    assert classes, "対称クラスが作れていない"

    def equivalent_in_residue(indices: object) -> list[int]:
        wanted = [int(i) for i in indices]  # type: ignore[union-attr]
        numbers = {classes[i] for i in wanted if i in classes}
        return sorted({i for i, n in classes.items() if n in numbers} | set(wanted))

    def suffix(atom: int) -> str:
        observation = Observation(
            frame=0,
            interaction="HBAcceptor",
            protein_chain="A",
            protein_resseq=27,
            protein_resname="LYS",
            ligand_atoms=(atom,),
            protein_atoms=(1,),
            ligand_chain="B",
            ligand_resseq=39,
            ligand_resname="ASP",
        )
        return _residue_group_suffix(
            observation, names_of, features, "Acceptor", equivalent_in_residue
        )

    first, second = suffix(oxygens[0]), suffix(oxygens[1])
    assert first == second, (
        f"カルボキシラートの 2 つの酸素が別フィーチャ（{first} と {second}）。"
        "占有率が半分ずつの 2 行に割れる"
    )


def test_a_family_the_fdef_does_not_define_gets_no_query_point() -> None:
    """**退行テスト。fdef に無い族の点を必須条件として出していた。**

    レビュー指摘 [P1] `analysis/grouping.py:365`: fdef のフィーチャが引けない
    ときは接触原子の重心に落ちるが、`pharmacophore_type` は対応表の族名の
    まま出ていた。実測 — **フェノキシドには `BaseFeatures.fdef` の
    `NegIonizable` が 0 件**（あるのは `Aromatic` / `Hydrophobe` /
    `LumpedHydrophobe` だけ）。kagiana は同じ fdef で候補分子のフィーチャを
    探すので、**その族が無い化学には原理的に当たらない点**になる。

    接触そのものは実在するので CSV の行は残す。**検索用の点から外す**のが
    正しい切り分け（レビューの完了条件もそう書いてある）。
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import _fdef_features_by_atom, _point_for
    from kagigata.exports.kagiana_query import select_points
    from kagigata.pharm.mapping import PointRule

    molecule = Chem.AddHs(Chem.MolFromSmiles("[O-]c1ccccc1"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=3) == 0
    coordinates = molecule.GetConformer().GetPositions()

    class _Template:
        molecule = None
        parent_indices = None

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())
    features = _fdef_features_by_atom(template)

    # 前提: フェノキシドに NegIonizable が無いこと。
    assert not any("NegIonizable" in by_family for by_family in features.values()), (
        "フェノキシドに NegIonizable がある（この退行テストの前提が崩れている）"
    )

    oxygen = next(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "O")
    observation = Observation(
        frame=0,
        interaction="Anionic",
        protein_chain="A",
        protein_resseq=27,
        protein_resname="LYS",
        ligand_atoms=(oxygen,),
        protein_atoms=(0,),
    )
    is_hydrogen = np.array([atom.GetSymbol() == "H" for atom in molecule.GetAtoms()])

    found = _point_for(
        PointRule.GROUP_CENTROID,
        coordinates,
        observation,
        is_hydrogen,
        features,
        "NegIonizable",
    )
    assert found is not None, "接触の点そのものは出ること（行は残す）"
    _point, used_family = found
    assert used_family == "", (
        f"fdef に無い族を使ったと報告している（{used_family}）。検索用の点から外す根拠が立たない"
    )

    # クエリの選択は `point_from_fdef` で外す。
    rows = [
        {
            "rank": 1,
            "pharmacophore_type": "NegIonizable",
            "point_from_fdef": False,
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "protein_resseq": 27,
            "ligand_feature_id": "a1",
        },
        {
            "rank": 2,
            "pharmacophore_type": "Aromatic",
            "point_from_fdef": True,
            "x": 1.0,
            "y": 0.0,
            "z": 0.0,
            "protein_resseq": 56,
            "ligand_feature_id": "c2",
        },
    ]
    chosen = select_points(rows, top_k=4)
    assert [row["pharmacophore_type"] for row in chosen] == ["Aromatic"], (
        "fdef に無い族の点がクエリに入っている（どの分子も満たせない必須条件）"
    )


def test_the_query_reads_point_from_fdef_as_a_string_too() -> None:
    """`report --query` は CSV から読み直すので bool が文字列になる。

    文字列を落とすと、**再出力したクエリだけ点が消える**（`run` の経路とは
    違う結果になる）。kagiana_query の `_rank_of` で同じ形の退行を踏んだので、
    こちらも固定する。
    """
    from kagigata.exports.kagiana_query import select_points

    def row(value: object) -> dict[str, object]:
        return {
            "rank": "1",
            "pharmacophore_type": "Donor",
            "point_from_fdef": value,
            "x": "1.0",
            "y": "0.0",
            "z": "0.0",
            "protein_resseq": "189",
            "ligand_feature_id": "c0",
        }

    assert len(select_points([row("True")], top_k=4)) == 1
    assert len(select_points([row("true")], top_k=4)) == 1
    assert len(select_points([row(True)], top_k=4)) == 1
    assert len(select_points([row("False")], top_k=4)) == 0
    assert len(select_points([row("")], top_k=4)) == 0


def test_the_query_does_not_ask_one_group_to_sit_in_two_places() -> None:
    """**同一モード内でも点は共起しなければならない。**

    レビュー指摘（指摘 1 の残り）: kagiana は**全点一致**を要求するので、
    同じリガンドフィーチャの点を 2 つ出すと「1 つの基を 2 箇所に置け」という
    条件になり、**どの分子も満たせない**。以前は (残基, フィーチャ) の組で
    見ていたので、同じフィーチャが別の残基と組んだ 2 点が両方入れた —
    時間的に交互に起きている接触でも、クエリでは同時に要求される。
    """
    from kagigata.exports.kagiana_query import select_points

    def row(rank: int, resseq: int, feature: str) -> dict[str, object]:
        return {
            "rank": rank,
            "pharmacophore_type": "Donor",
            "point_from_fdef": True,
            "x": float(rank),
            "y": 0.0,
            "z": 0.0,
            "protein_resseq": resseq,
            "ligand_feature_id": feature,
            "frame_verdict": "GREEN",
            "localized": True,
        }

    # 同じフィーチャ c0 が、別の残基（189 と 220）と組んでいる 2 点。
    chosen = select_points([row(1, 189, "c0"), row(2, 220, "c0"), row(3, 57, "c1")], top_k=4)
    features = [item["ligand_feature_id"] for item in chosen]
    assert features == ["c0", "c1"], f"同じ基を 2 箇所に置く条件が出ている: {features}"


def test_the_query_keeps_points_that_are_merely_uncertain() -> None:
    """**不確かさで点を落とさない**（オーナーの要求仕様 2026-12-01）。

    以前は `frame_verdict=RED` と `localized=False` の点を外していた。どちらも
    「測った不確かさ」であって、点を出せない理由ではない:

    - `frame_verdict=RED` は入力 PDB への重ね合わせ残差が 2 Å 以上という意味で、
      **出力座標がその分ずれる**ことを言う。実測で GIPR が境界を 0.044 Å
      超えただけで**クエリが 0 点**になった。ずれは `local_frame_rmsd` /
      `frame_verdict` 列と対応表で名指しする。
    - `localized=False` は点の雲が多峰という意味。**主峰を 1 点として出す**
      （代表点はサブサイト分割が持つ）。列はそのまま出すので読み手に伝わる。

    外すのは消費側の形式が要求する条件だけ（`_unusable_reason`）。
    """
    from kagigata.exports.kagiana_query import select_points

    def row(rank: int, feature: str, **extra: object) -> dict[str, object]:
        return {
            "rank": rank,
            "pharmacophore_type": "Donor",
            "point_from_fdef": True,
            "x": float(rank),
            "y": 0.0,
            "z": 0.0,
            "protein_resseq": 100 + rank,
            "ligand_feature_id": feature,
            "frame_verdict": "GREEN",
            "localized": True,
            **extra,
        }

    rows = [
        row(1, "c0", frame_verdict="RED"),
        row(2, "c1", localized=False),
        row(3, "c2"),
    ]
    chosen = select_points(rows, top_k=4)
    assert [item["ligand_feature_id"] for item in chosen] == ["c0", "c1", "c2"], (
        "不確かさを理由に点が落ちている"
    )

    # **形式の条件を満たさない点は引き続き外す。** fdef に族の定義が無い点は
    # kagiana が同じ fdef で候補を探すので原理的に当たらない。
    report: dict[str, object] = {}
    only_bad = select_points([row(1, "c0", point_from_fdef=False)], top_k=4, report=report)
    assert only_bad == [], "形式を満たさない点が出ている"
    assert report["rejected"] == {"fdef にその族の定義が無い": 1}, report


def test_an_empty_feature_id_does_not_collapse_every_point() -> None:
    """**フィーチャ ID が空でも点を捨てすぎない。**

    空を「全部同じ基」と見なすと、出せる点を黙って捨てることになる。
    断定できないので (残基, フィーチャ) の組で見る従来の判定に落ちる。
    """
    from kagigata.exports.kagiana_query import select_points

    def row(rank: int, resseq: int) -> dict[str, object]:
        return {
            "rank": rank,
            "pharmacophore_type": "Donor",
            "point_from_fdef": True,
            "x": float(rank),
            "y": 0.0,
            "z": 0.0,
            "protein_resseq": resseq,
            "ligand_feature_id": "",
            "frame_verdict": "GREEN",
            "localized": True,
        }

    chosen = select_points([row(1, 189), row(2, 220)], top_k=4)
    assert len(chosen) == 2, "空のフィーチャ ID で点を 1 つに潰している"


@pytest.mark.parametrize(
    ("smiles", "interaction", "family", "rule_name", "present"),
    [
        # 中性メチルアミン: ProLIF は HBAcceptor に一致させるが、fdef に
        # Acceptor は **0 件**（あるのは Donor と PosIonizable）。
        ("CN", "HBAcceptor", "Acceptor", "HEAVY_ATOM", False),
        # 同じ分子でも Donor は fdef にある。
        ("CN", "HBDonor", "Donor", "HEAVY_ATOM", True),
        # エタノールの O は Acceptor も Donor も持つ。
        ("CCO", "HBAcceptor", "Acceptor", "HEAVY_ATOM", True),
    ],
)
def test_the_query_point_requires_the_family_to_exist_in_the_fdef(
    smiles: str, interaction: str, family: str, rule_name: str, present: bool
) -> None:
    """**退行テスト。族が fdef に無いのに検索用の点として出していた。**

    レビュー指摘 [P1] `analysis/grouping.py:530`: `HEAVY_ATOM` の経路は
    「座標の取り方が fdef と一致する」ことを根拠に族名を無条件に返していた。
    **座標の一致と、その族が存在するかは別の問いである。**

    実測 — 中性メチルアミン `CN` の N は ProLIF の `HBAcceptor` パターンに
    一致するが、RDKit の fdef には同じ原子に `Acceptor` が 0 件。kagiana は
    同じ fdef で候補分子を探すので、**その族が無い化学には原理的に当たらない
    点**を必須条件にしていた。

    接触は実在するので CSV の行は残す。外すのは検索用の点だけ。
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.analysis.fingerprint import Observation
    from kagigata.analysis.grouping import _fdef_features_by_atom, _point_for
    from kagigata.pharm.mapping import PointRule

    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=2) == 0
    coordinates = molecule.GetConformer().GetPositions()

    class _Template:
        molecule = None
        parent_indices = None

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())
    features = _fdef_features_by_atom(template)

    heavy = next(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() in ("N", "O"))
    observation = Observation(
        frame=0,
        interaction=interaction,
        protein_chain="A",
        protein_resseq=1,
        protein_resname="SER",
        ligand_atoms=(heavy,),
        protein_atoms=(0,),
    )
    is_hydrogen = np.array([atom.GetSymbol() == "H" for atom in molecule.GetAtoms()])
    found = _point_for(
        getattr(PointRule, rule_name), coordinates, observation, is_hydrogen, features, family
    )
    assert found is not None, "接触の点そのものは出ること（行は残す）"
    _point, used_family = found
    if present:
        assert used_family == family, (
            f"{smiles} の {family} は fdef にあるのに検索から外れている（{used_family!r}）"
        )
    else:
        assert used_family == "", f"{smiles} に {family} は無いのに検索用の点として出している"


def test_the_original_ligand_satisfies_its_own_query_families() -> None:
    """**自己照合。** 出した族が、元のリガンド配座で実際に見つかること。

    レビュー指摘 [P1] の完了条件（「元リガンドでの自己照合を回帰試験に
    できます」）。kagiana は候補分子から同じ族のフィーチャを探すので、
    **元のリガンド自身が満たせない族を出していたら、どの分子も満たせない**。
    """
    import os

    import numpy as np
    from rdkit import Chem, RDConfig
    from rdkit.Chem import AllChem, ChemicalFeatures

    from kagigata.analysis.grouping import _fdef_features_by_atom

    factory = ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )

    for smiles in ("NC(=[NH2+])c1ccccc1", "CC(=O)[O-]", "CN", "[O-]c1ccccc1", "CCO"):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(molecule, randomSeed=4) == 0

        class _Template:
            molecule = None
            parent_indices = None

        template = _Template()
        template.molecule = molecule
        template.parent_indices = np.arange(molecule.GetNumAtoms())
        found = _fdef_features_by_atom(template)

        # こちらが引ける族は、RDKit 自身が返す族の部分集合であること。
        ours = {family for by_family in found.values() for family in by_family}
        theirs = {str(feature.GetFamily()) for feature in factory.GetFeaturesForMol(molecule)}
        assert ours <= theirs, f"{smiles}: fdef に無い族を引いている（{sorted(ours - theirs)}）"


def test_points_that_never_co_occur_are_reported_not_dropped() -> None:
    """**共起 0 回を「報告する」**（オーナー判断 2026-12-01）。

    ## 2 つのレビューが衝突した箇所である

    以前のレビュー [P1] `exports/kagiana_query.py:114`: 同じポーズの 100 フレームで
    Donor が前半 50、Acceptor が後半 50 にしか存在しない（**共起 0 回**）場合でも
    両方が同じ必須クエリに出ていた。**kagiana は全点一致を要求する**ので、一度も
    同時に起きなかった点の組はどの分子も満たせない条件になる — そこで落としていた。

    今回のレビュー: 出力要件は「有効な点を順位順に最大 K 件」であり、共起は
    **書き出した点集合に対する診断**として報告できる。実測の帰結 — 落とす規約では
    「2 位だけ別フレーム」で出力が **1, 3, 4, 5** になり、**2 位が 5 位に
    置き換わっていた**。上位 4 点を出すという要件に反する。

    オーナー判断は後者。**以前のレビューの反例は捨てず、ここで報告の内容として
    固定する** — 共起 0 回なら `n_frames_all_points == 0` と出る。
    kagiana でヒットが出にくいことは、この数で消費側に伝わる。
    """
    from kagigata.exports.kagiana_query import cooccurrence_from_records, select_points

    def record(interaction: str, feature: str, frames: range) -> list[dict[str, object]]:
        # **座標とモードを入れる**（本番の記録と同じ形。共起は座標で見る）。
        return [
            {
                "run_id": "rep0",
                "frame": frame,
                "binding_mode_id": "pose_0",
                "protein_resseq": 189 if interaction == "HBDonor" else 220,
                "interaction_type": interaction,
                "ligand_feature_id": feature,
                "present": True,
                "x": 1.0 if interaction == "HBDonor" else 2.0,
                "y": 0.0,
                "z": 0.0,
            }
            for frame in frames
        ]

    records = record("HBDonor", "c0", range(50)) + record("HBAcceptor", "c1", range(50, 100))
    cooccurrence = cooccurrence_from_records(records)

    def row(rank: int, interaction: str, feature: str, resseq: int) -> dict[str, object]:
        return {
            "rank": rank,
            "pharmacophore_type": "Donor" if interaction == "HBDonor" else "Acceptor",
            "point_from_fdef": True,
            "x": 1.0 if interaction == "HBDonor" else 2.0,
            "y": 0.0,
            "z": 0.0,
            "r68": 0.5,
            "protein_resseq": resseq,
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "frame_verdict": "GREEN",
            "localized": True,
        }

    rows = [row(1, "HBDonor", "c0", 189), row(2, "HBAcceptor", "c1", 220)]

    # **両方出す。** 有効な点を順位順に出すのが出力要件。
    report: dict[str, object] = {}
    chosen = select_points(rows, top_k=4, cooccurrence=cooccurrence, report=report)
    assert [item["ligand_feature_id"] for item in chosen] == ["c0", "c1"], (
        "順位順に上位 2 点が出ていない"
    )

    # **共起 0 回を数で言う。** これが以前のレビューの反例の行き先。
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    assert support["n_frames_all_points"] == 0, support
    assert support["meets_minimum"] is False, (
        "同時に成立したフレームが無いことが伝わっていない（kagiana ではヒットしない）"
    )


def test_points_that_do_co_occur_are_kept_together() -> None:
    """**共起していれば両方出す**（絞りすぎない）。

    共起の判定は「排他的な組を落とす」ためのもので、同時に起きている点を
    落としてはいけない（クエリが 1 点に縮むと選択性が無くなる）。
    """
    from kagigata.exports.kagiana_query import cooccurrence_from_records, select_points

    records = [
        {
            "run_id": "rep0",
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_resseq": resseq,
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }
        for frame in range(100)
        for resseq, interaction, feature, x in (
            (189, "HBDonor", "c0", 1.0),
            (220, "HBAcceptor", "c1", 2.0),
        )
    ]
    cooccurrence = cooccurrence_from_records(records)

    rows = [
        {
            "rank": rank,
            "pharmacophore_type": family,
            "point_from_fdef": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "r68": 0.5,
            "protein_resseq": resseq,
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "frame_verdict": "GREEN",
            "localized": True,
        }
        for rank, (resseq, interaction, feature, family, x) in enumerate(
            (
                (189, "HBDonor", "c0", "Donor", 1.0),
                (220, "HBAcceptor", "c1", "Acceptor", 2.0),
            ),
            start=1,
        )
    ]
    chosen = select_points(rows, top_k=4, cooccurrence=cooccurrence)
    assert len(chosen) == 2, "同時に起きている点を落としている"


def test_a_point_absent_from_the_records_is_reported_as_unverified() -> None:
    """記録に無い点があれば**「確かめていない」と言う**（点は捨てない）。

    以前は共起を確かめられない点を落とし、全部落ちたら 1 点だけ出していた。
    今回のレビュー: 出力要件は「有効な点を順位順に最大 K 件」で、共起は
    書き出した点集合に対する**診断**である。確かめられないことは
    `cooccurrence_support.verified` で伝える。
    """
    from kagigata.exports.kagiana_query import select_points

    def row(rank: int, feature: str) -> dict[str, object]:
        return {
            "rank": rank,
            "pharmacophore_type": "Donor",
            "point_from_fdef": True,
            "x": float(rank),
            "y": 0.0,
            "z": 0.0,
            "protein_resseq": 180 + rank,
            "interaction_type": "HBDonor",
            "ligand_feature_id": feature,
            "frame_verdict": "GREEN",
            "localized": True,
        }

    rows = [row(1, "c0"), row(2, "c1")]
    report: dict[str, object] = {}
    from kagigata.exports.cooccurrence import Occupancy

    chosen = select_points(rows, top_k=4, cooccurrence=Occupancy(), report=report)

    # **点は出す**（有効な点を順位順に出すのが出力要件）。
    assert [item["ligand_feature_id"] for item in chosen] == ["c0", "c1"], chosen

    # **確かめていないことを言う。** これが「確かめられない組を必須にしない」の
    # 行き先。消費側は `verified` を見て判断できる。
    support = report["cooccurrence_support"]
    assert support["verified"] is False, support
    assert support["reason"] == "記録に無い接触がある", support
    assert support["n_frames_all_points"] is None, support

    # 共起の表を渡さない（記録を書く前の run）なら、確かめていないと言う。
    none_report: dict[str, object] = {}
    assert len(select_points(rows, top_k=4, report=none_report)) == 2
    assert none_report["cooccurrence_support"]["verified"] is False


def test_a_subsite_without_fdef_backing_is_not_queried() -> None:
    """**退行テスト。束のフラグが一致しないサブサイトに複写されていた。**

    レビュー指摘 [P1] `analysis/fdef_points.py:197`: `point_from_fdef` を束に
    1 つだけ持っていたので、**1 つの観測が fdef に一致すれば、一致しなかった
    観測から作られたサブサイトまで `true`** になった。

    実測 — 酢酸イオンの 2 つの酸素は両方 ProLIF の `HBAcceptor` に一致するが、
    RDKit の fdef で `Acceptor` を持つ酸素は **1 つだけ**。交互に接触させると、
    もう一方のサブサイトの中心は真の Acceptor から **2.31 Å** 離れていた。
    それでも検索に採用されていた。
    """
    import numpy as np

    from kagigata.analysis.rank import GroupedObservations, rank_groups
    from kagigata.config import Config
    from kagigata.exports import rows_for
    from kagigata.exports.kagiana_query import select_points

    group = GroupedObservations("A", 83, "ARG", "HBAcceptor", "c0")
    group.series_by_run = {"r0": np.ones(100, dtype=bool)}
    for frame in range(100):
        backed = frame % 2 == 0
        point = np.array([0.0 if backed else 2.31, 0.0, 0.0])
        group.points.append(point)
        group.point_fdef_flags.append(backed)
        group.points_by_run.setdefault("r0", []).append(point)
        group.frames_by_run.setdefault("r0", []).append(frame)
    # 束のフラグは「どれかが一致した」で真になる（これが複写されていた）。
    group.point_from_fdef = True

    ranked = rank_groups([group], Config(), frame_interval_ns=0.01, md_ns_per_run=1.0)[0]
    rows = rows_for(
        [ranked], source_mode="ppi", reference_pdb="x.pdb", n_poses=1, n_replicas=1, row_id="P1"
    )
    assert len(rows) == 2, f"2 つのサブサイトに分かれていない（{len(rows)} 行）"
    by_x = {row["x"]: row["point_from_fdef"] for row in rows}
    assert by_x[0.0] is True, "fdef 由来のサブサイトが外れている"
    assert by_x[2.31] is False, (
        "fdef に一致しないサブサイトに点が立っている（真の Acceptor から 2.31 Å）"
    )
    # 占有率は全観測から出ること（接触は実在する）。
    assert float(rows[0]["occupancy"]) == pytest.approx(1.0)
    # クエリには fdef 由来の点だけが入る。
    assert [row["x"] for row in select_points(rows, top_k=4)] == [0.0]


def test_the_query_point_comes_from_the_matched_fdef_feature() -> None:
    """**退行テスト。ProLIF が返す隣接原子を平均して点がずれていた。**

    レビュー指摘 [P1]: `HEAVY_ATOM` は参加重原子の重心を取るが、ProLIF は
    角度の計測用に**隣接原子も返す**。実測 — アセトンの `XBAcceptor` では
    (O, 隣接 C) が返るので、重心が真の Acceptor から **0.61 Å** ずれた。

    fdef が一致するなら、その**構成原子と重み**から点を出す。
    """
    import os

    import numpy as np
    from rdkit import Chem, RDConfig
    from rdkit.Chem import AllChem, ChemicalFeatures

    from kagigata.analysis.fdef_points import _fdef_features_by_atom, _point_for
    from kagigata.analysis.fingerprint import Observation
    from kagigata.pharm.mapping import PointRule

    factory = ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )
    molecule = Chem.AddHs(Chem.MolFromSmiles("CC(C)=O"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=3) == 0
    coordinates = molecule.GetConformer().GetPositions()

    class _Template:
        molecule = None
        parent_indices = None

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())
    features = _fdef_features_by_atom(template)

    oxygen = next(a.GetIdx() for a in molecule.GetAtoms() if a.GetSymbol() == "O")
    carbon = next(n.GetIdx() for n in molecule.GetAtomWithIdx(oxygen).GetNeighbors())
    # ProLIF は角度計測用に (O, 隣接 C) を返す。
    observation = Observation(
        frame=0,
        interaction="XBAcceptor",
        protein_chain="A",
        protein_resseq=1,
        protein_resname="SER",
        ligand_atoms=(oxygen, carbon),
        protein_atoms=(0,),
    )
    is_hydrogen = np.array([a.GetSymbol() == "H" for a in molecule.GetAtoms()])
    found = _point_for(
        PointRule.HEAVY_ATOM, coordinates, observation, is_hydrogen, features, "Acceptor"
    )
    assert found is not None
    point, family = found
    assert family == "Acceptor"

    truth = np.array(
        list(
            next(
                f for f in factory.GetFeaturesForMol(molecule) if f.GetFamily() == "Acceptor"
            ).GetPos()
        )
    )
    gap = float(np.linalg.norm(np.asarray(point) - truth))
    assert gap < 1e-6, f"RDKit の Acceptor 位置から {gap:.2f} Å ずれている"


def test_cooccurrence_is_judged_at_the_point_coordinate() -> None:
    """**退行テスト。別サブサイトのフレームを混ぜて共起と誤認していた。**

    レビュー指摘 [P1] `exports/kagiana_query.py:224`: 照合の鍵が
    (残基, 相互作用種, フィーチャ) だけだったので、**同じフィーチャの 2 つの
    サブサイトが同じフレーム集合を共有**していた。

    実測の反例 — Donor が前半 60 フレームは x=0、後半 40 は x=6、Acceptor が
    前半だけ x=12 のとき、**同時に存在しない x=6 と x=12 が選ばれた**
    （鍵の上では Donor は 0〜99 フレームに「ある」ので、Acceptor の 0〜59 と
    重なってしまう）。

    出力座標の許容幅の中で成立したフレームだけを数えれば、x=6 と x=12 は
    一度も共起しない。
    """
    from kagigata.exports.kagiana_query import cooccurrence_from_records, select_points

    def records(resseq: int, interaction: str, feature: str, frames: range, x: float) -> list:
        return [
            {
                "run_id": "r",
                "frame": frame,
                "binding_mode_id": "pose_0",
                "protein_resseq": resseq,
                "interaction_type": interaction,
                "ligand_feature_id": feature,
                "present": True,
                "x": x,
                "y": 0.0,
                "z": 0.0,
            }
            for frame in frames
        ]

    all_records = (
        records(189, "HBDonor", "c0", range(60), 0.0)
        + records(189, "HBDonor", "c0", range(60, 100), 6.0)
        + records(220, "HBAcceptor", "c1", range(60), 12.0)
    )
    cooccurrence = cooccurrence_from_records(all_records, "pose_0")

    def row(rank: int, resseq: int, interaction: str, feature: str, x: float) -> dict:
        return {
            "rank": rank,
            "pharmacophore_type": "Donor" if interaction == "HBDonor" else "Acceptor",
            "point_from_fdef": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "r68": 0.5,
            "protein_resseq": resseq,
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "frame_verdict": "GREEN",
            "localized": True,
        }

    # **共起は座標で見る。** 同じフィーチャの 2 つのサブサイトが同じフレーム集合を
    # 共有してはいけない（これが以前のレビューの反例）。いまは点を落とさず、
    # **報告する数**でその区別が付くことを検査する。
    far: dict[str, object] = {}
    select_points(
        [row(1, 189, "HBDonor", "c0", 6.0), row(2, 220, "HBAcceptor", "c1", 12.0)],
        top_k=4,
        cooccurrence=cooccurrence,
        report=far,
    )
    assert far["cooccurrence_support"]["n_frames_all_points"] == 0, (
        f"同時に存在しない座標の組が共起と報告されている（{far['cooccurrence_support']}）"
    )

    # 前半の Donor（x=0）なら Acceptor（x=12）と共起する。
    near: dict[str, object] = {}
    both = select_points(
        [row(1, 189, "HBDonor", "c0", 0.0), row(2, 220, "HBAcceptor", "c1", 12.0)],
        top_k=4,
        cooccurrence=cooccurrence,
        report=near,
    )
    assert [item["x"] for item in both] == [0.0, 12.0], "共起している組を落としている"
    assert near["cooccurrence_support"]["n_frames_all_points"] > 0, near


def test_cooccurrence_does_not_leak_across_poses() -> None:
    """**退行テスト。ポーズ間で照合表が流用されていた。**

    レビュー指摘 [P1]: `pose_0` で共起 0 回の 2 点は 1 点に絞られたが、
    **同じフィーチャの 2 点が共起する `pose_1` を加えると `pose_0` にも
    2 点が出た**。記録に `binding_mode_id` を持たせ、ポーズごとに表を作る。
    """
    from kagigata.exports.kagiana_query import cooccurrence_from_records, select_points

    def records(mode: str, interaction: str, feature: str, frames: range, x: float) -> list:
        return [
            {
                "run_id": "r",
                "frame": frame,
                "binding_mode_id": mode,
                "protein_resseq": 189 if interaction == "HBDonor" else 220,
                "interaction_type": interaction,
                "ligand_feature_id": feature,
                "present": True,
                "x": x,
                "y": 0.0,
                "z": 0.0,
            }
            for frame in frames
        ]

    # pose_0: 排他的（前半と後半）。pose_1: 共起する。
    everything = (
        records("pose_0", "HBDonor", "c0", range(50), 0.0)
        + records("pose_0", "HBAcceptor", "c1", range(50, 100), 3.0)
        + records("pose_1", "HBDonor", "c0", range(100), 0.0)
        + records("pose_1", "HBAcceptor", "c1", range(100), 3.0)
    )

    def row(rank: int, resseq: int, interaction: str, feature: str, x: float) -> dict:
        return {
            "rank": rank,
            "pharmacophore_type": "Donor" if interaction == "HBDonor" else "Acceptor",
            "point_from_fdef": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "r68": 0.5,
            "protein_resseq": resseq,
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "frame_verdict": "GREEN",
            "localized": True,
        }

    rows = [row(1, 189, "HBDonor", "c0", 0.0), row(2, 220, "HBAcceptor", "c1", 3.0)]

    # **点はどちらのポーズでも 2 点出す**（有効な点を順位順に出すのが出力要件）。
    # 検査するのは**報告がポーズごとに違うこと** — ここが流用されていた箇所。
    zero: dict[str, object] = {}
    select_points(rows, 4, cooccurrence_from_records(everything, "pose_0"), report=zero)
    assert zero["cooccurrence_support"]["n_frames_all_points"] == 0, (
        f"pose_1 の共起が pose_0 に流用されている（{zero['cooccurrence_support']}）"
    )
    one: dict[str, object] = {}
    select_points(rows, 4, cooccurrence_from_records(everything, "pose_1"), report=one)
    assert one["cooccurrence_support"]["n_frames_all_points"] > 0, one


def test_the_ring_point_does_not_depend_on_the_sdf_atom_order() -> None:
    """**退行テスト。原子記載順しだいで隣の環の中心が出ていた。**

    レビュー指摘 [P1]: トリフェニレンの同一配座で SDF の原子記載順だけを
    変えると、中央 6 員環への `FaceToFace` 接触で**隣接環の中心が出力され、
    観測した環の中心から 2.410 Å ずれた**。

    原因は `pharm/features.py` が `(原子, 族)` ごとに 1 候補へ絞っていたこと。
    トリフェニレンの芳香環は 4 つとも 6 原子なので「広い方を採る」が効かず、
    **原子順で先に当たった環が枠を取る**。中央環の全原子が外周環に取られると
    中央環が地図から消え、集合が部分一致する隣接環が選ばれる。

    直し方は 2 つで対になっている: 候補を全部持ち、**完全一致するものだけ**
    から座標を出す。だから原子順を変えても同じ中心が出る。
    """
    import os

    import numpy as np
    from rdkit import Chem, RDConfig
    from rdkit.Chem import AllChem, ChemicalFeatures

    from kagigata.analysis.fdef_points import _fdef_features_by_atom, _point_for
    from kagigata.analysis.fingerprint import Observation
    from kagigata.pharm.mapping import PointRule

    factory = ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )
    base = Chem.AddHs(Chem.MolFromSmiles("c1ccc2c(c1)c1ccccc1c1ccccc21"))
    assert AllChem.EmbedMolecule(base, randomSeed=11) == 0

    class _Template:
        molecule = None
        parent_indices = None

    # 原子順だけが違う同じ配座を並べる。**順 1 が修正前の反例**（2.410 Å）。
    for seed in range(8):
        order = list(range(base.GetNumAtoms()))
        np.random.default_rng(seed).shuffle(order)
        molecule = Chem.RenumberAtoms(base, order)
        coordinates = molecule.GetConformer().GetPositions()

        aromatic = [f for f in factory.GetFeaturesForMol(molecule) if f.GetFamily() == "Aromatic"]
        assert len(aromatic) == 4
        # 中央環 = 他の環と共有する原子が最も多いもの。
        rings = [set(f.GetAtomIds()) for f in aromatic]
        central = max(
            aromatic,
            key=lambda f: sum(
                len(set(f.GetAtomIds()) & ring) for ring in rings if ring != set(f.GetAtomIds())
            ),
        )

        template = _Template()
        template.molecule = molecule
        template.parent_indices = np.arange(molecule.GetNumAtoms())
        features = _fdef_features_by_atom(template)

        # ProLIF は積み重なった環の全原子を返す。
        observation = Observation(
            frame=0,
            interaction="FaceToFace",
            protein_chain="A",
            protein_resseq=56,
            protein_resname="PHE",
            ligand_atoms=tuple(int(index) for index in central.GetAtomIds()),
            protein_atoms=(0,),
        )
        is_hydrogen = np.array([a.GetSymbol() == "H" for a in molecule.GetAtoms()])
        found = _point_for(
            PointRule.RING_CENTROID, coordinates, observation, is_hydrogen, features, "Aromatic"
        )
        assert found is not None
        point, family = found
        assert family == "Aromatic"
        gap = float(np.linalg.norm(np.asarray(point) - np.array(list(central.GetPos()))))
        assert gap < 1e-6, f"原子順 {seed}: 観測した環の中心から {gap:.3f} Å ずれている"


def test_a_ring_contact_without_an_exact_fdef_match_leaves_the_query() -> None:
    """完全一致が無いときは**点を出さない**（接触記録は残る）。

    近さで選ぶと、集合がずれた環でも最良なら通ってしまう。それが上の
    2.410 Å の反例だったので、一致しないものは族名を返さず、
    `point_from_fdef=False` として検索用の必須点から外す。
    """
    import os

    import numpy as np
    from rdkit import Chem, RDConfig
    from rdkit.Chem import AllChem, ChemicalFeatures

    from kagigata.analysis.fdef_points import _fdef_features_by_atom, _fdef_point, _point_for
    from kagigata.analysis.fingerprint import Observation
    from kagigata.pharm.mapping import PointRule

    factory = ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )
    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccc2c(c1)c1ccccc1c1ccccc21"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=11) == 0
    coordinates = molecule.GetConformer().GetPositions()

    class _Template:
        molecule = None
        parent_indices = None

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())
    features = _fdef_features_by_atom(template)

    rings = [
        set(f.GetAtomIds())
        for f in factory.GetFeaturesForMol(molecule)
        if f.GetFamily() == "Aromatic"
    ]
    # 縮環系の全原子 — どの fdef フィーチャとも一致しない集合。
    fused = tuple(sorted(set().union(*rings)))
    observation = Observation(
        frame=0,
        interaction="FaceToFace",
        protein_chain="A",
        protein_resseq=56,
        protein_resname="PHE",
        ligand_atoms=fused,
        protein_atoms=(0,),
    )
    assert _fdef_point(coordinates, observation, features, "Aromatic", True) is None

    is_hydrogen = np.array([a.GetSymbol() == "H" for a in molecule.GetAtoms()])
    found = _point_for(
        PointRule.RING_CENTROID, coordinates, observation, is_hydrogen, features, "Aromatic"
    )
    assert found is not None, "接触は実在するので行は残る"
    # 族名が空 = fdef 由来ではない = クエリの必須点に入らない。
    assert found[1] == ""


def test_a_ppi_ring_is_identified_by_the_ring_the_coordinate_came_from() -> None:
    """**退行テスト。PPI で Trp の 2 つの環に同じ特徴 ID が付いていた。**

    レビュー指摘 [P1]: 座標は観測した環と完全一致するフィーチャから出すように
    したのに、PPI の識別子（残基のどの官能基か）は別に**原子数の最も多い
    フィーチャ**を採っていた。Trp は 5 員環と 6 員環が別の fdef フィーチャ
    なので、5 員環への接触にも 6 員環の原子名が付き、2 つが 1 つの特徴に
    なった。実測した害は 2 つ:

    1. 別々の Phe に同時接触すると、CSV の中心は正しい 2 点なのに
       `report --query` は**1 点しか出さない**（同じ特徴から 2 点は出さない）。
    2. 同じ Phe に交互接触すると 1 群に潰れ、**占有率が各 0.5 ではなく
       両方 1.0** になった。点も 2 つの環中心の中点、つまり**どちらの環にも
       無い位置**に出た（実測 1.062 Å）。

    識別と座標を同じ選択（`_chosen_feature`）から出す。検査は CSV・フレーム
    記録・クエリまで通して行う（識別と座標を一緒に検証できる）。
    """
    import os

    import numpy as np
    from rdkit import Chem, RDConfig
    from rdkit.Chem import AllChem, ChemicalFeatures

    from kagigata.analysis.fingerprint import FingerprintResult, Observation
    from kagigata.analysis.grouping import _group_observations
    from kagigata.analysis.rank import rank_groups
    from kagigata.config import Config
    from kagigata.exports.csv_out import rows_for
    from kagigata.exports.kagiana_query import cooccurrence_from_records, select_points
    from kagigata.io.frames import frame_rows
    from kagigata.stages.analyze import TrajectoryInput

    n_frames = 100
    molecule = Chem.AddHs(Chem.MolFromSmiles("Cc1c[nH]c2ccccc12"))  # 3-メチルインドール
    assert AllChem.EmbedMolecule(molecule, randomSeed=5) == 0
    coordinates = molecule.GetConformer().GetPositions()

    factory = ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )
    rings = [
        tuple(int(index) for index in feature.GetAtomIds())
        for feature in factory.GetFeaturesForMol(molecule)
        if feature.GetFamily() == "Aromatic"
    ]
    five = next(ring for ring in rings if len(ring) == 5)
    six = next(ring for ring in rings if len(ring) == 6)
    centres = {ring: np.asarray(coordinates[list(ring)]).mean(axis=0) for ring in (five, six)}
    assert float(np.linalg.norm(centres[five] - centres[six])) > 2.0, (
        "2 つの環の中心が近すぎて、取り違えを検出できない"
    )

    class _Atom:
        def __init__(self, index: int, symbol: str) -> None:
            self.name = f"X{index}"
            self.element = type("E", (), {"symbol": symbol})()
            self.segid = "B"
            self.resid = 23

    universe = type(
        "U",
        (),
        {"atoms": [_Atom(i, a.GetSymbol()) for i, a in enumerate(molecule.GetAtoms())]},
    )()

    class _Template:
        molecule = None
        parent_indices = None

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())

    inputs = TrajectoryInput(
        run_id="rep0",
        topology="x.pdb",
        trajectory="x.xtc",
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=True,
    )

    def observe(frame: int, ring: tuple[int, ...], resseq: int) -> Observation:
        return Observation(
            frame=frame,
            interaction="FaceToFace",
            protein_chain="A",
            protein_resseq=resseq,
            protein_resname="PHE",
            ligand_atoms=ring,
            protein_atoms=(0,),
            ligand_chain="B",
            ligand_resseq=23,
            ligand_resname="TRP",
        )

    def tail(observations: list[Observation]) -> tuple[list[dict], int, list[dict]]:
        groups = _group_observations(
            FingerprintResult(observations=observations, n_frames=n_frames),
            dict.fromkeys(range(n_frames), coordinates),
            universe,
            inputs,
            Config(),
            coordinates,
            template,
        )
        ranked = rank_groups(
            groups, Config(), frame_interval_ns=0.01, md_ns_per_run=1.0, frame_verdict="GREEN"
        )
        rows = rows_for(
            ranked,
            source_mode="ppi",
            reference_pdb="ref.pdb",
            n_poses=1,
            n_replicas=1,
            row_id="P1",
        )
        records = frame_rows([item.group for item in ranked], "pose_0")
        points = select_points(rows, 4, cooccurrence_from_records(records, "pose_0"))
        return rows, len(records), points

    def centre_of(row: dict) -> np.ndarray:
        return np.array([float(row["x"]), float(row["y"]), float(row["z"])])

    def expected_id(ring: tuple[int, ...]) -> str:
        """その環の原子名から作られるはずの特徴 ID。"""
        return "TRP23.B:" + "+".join(sorted(f"X{index}" for index in ring))

    def observed(rows: list[dict]) -> list[dict]:
        """観測した接触の行だけ。

        同じ部位が持つ別の候補（インドールの NH の `Donor` など）も行として
        出る（`analysis/candidates.py`）。あちらは**別の位置**を指すのが仕事
        なので、「観測した環の中心そのもの」を固定する検査からは外す。
        """
        return [
            row
            for row in rows
            if "candidate_not_observed" not in str(row.get("flags") or "")
            and "alternative_point_definition" not in str(row.get("flags") or "")
        ]

    # --- 別々の Phe に同時接触 → 2 つの特徴、2 点 -------------------------
    rows, n_records, points = tail(
        [observe(f, five, 19) for f in range(n_frames)]
        + [observe(f, six, 54) for f in range(n_frames)]
    )
    # **識別子はその環の原子から作られていること**（取り違えると名前で分かる）。
    assert {row["ligand_feature_id"] for row in rows} == {expected_id(five), expected_id(six)}
    assert n_records == 2 * n_frames
    assert len(points) == 2, "同時接触しているのにクエリが 1 点しか出ない"
    # それぞれの点が、観測した環の中心そのものであること。
    # CSV は座標を小数 3 桁に丸めるので、許容は 1e-3 Å（取り違えは 2 Å 以上
    # ずれるので、これで十分に区別が付く）。
    by_id = {expected_id(ring): ring for ring in (five, six)}
    for row in observed(rows):
        ring = by_id[str(row["ligand_feature_id"])]
        gap = float(np.linalg.norm(centre_of(row) - centres[ring]))
        assert gap < 1e-3, f"観測した環の中心から {gap:.3f} Å ずれている"

    # --- 同じ Phe に交互接触 → 占有率は各 0.5 ----------------------------
    rows, _, points = tail(
        [observe(f, five, 19) for f in range(50)]
        + [observe(f, six, 19) for f in range(50, n_frames)]
    )
    assert sorted(round(float(row["occupancy"]), 3) for row in observed(rows)) == [0.5, 0.5], (
        "交互に接触しているのに両方 100% になっている"
    )
    # **点は 2 つ出す**（有効な点を順位順に出すのが出力要件。
    # オーナー判断 2026-12-01）。2 つの環は同じフレームで接触しないので、
    # 全点一致を要求する kagiana ではヒットが出にくい。それは**点を捨てる
    # 理由ではなく報告する内容**で、共起の `n_frames_all_points` が 0 に
    # なることで伝わる。
    assert len(points) == 2, points


def test_the_fdef_point_never_depends_on_the_atom_order() -> None:
    """**退行テスト。候補が同数で並ぶと、原子記載順で点が決まっていた。**

    環の取り違えを「完全一致」で直したあとも、**疎水の経路に同じ漏れが
    残っていた**。16 分子の全接触部位を 12 通りの原子順で測ると 72 部位で点が
    動き、最悪はデカリン・ナフタレンの環融合炭素で **2.4 Å**。融合炭素は
    `LumpedHydrophobe` の 6 員環 2 つに等しく属し、どちらも原子数 6 なので
    「最大」が決まらず、先に当たった環の中心が出ていた。

    2 つの環はグラフ自己同型で等価なので、正規順位も「観測原子の重心に近い
    候補」という幾何の規則も縮退する（幾何で裏返すとフレームごとに跳ぶので
    もっと悪い）。だから**決まらないときは点を出さない**。

    ここでは代表として、縮環（ナフタレン・デカリン）と単環（ベンゼン・
    トルエン）、荷電基（酢酸イオン）を原子順 6 通りで測る。
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.analysis.fdef_points import _fdef_features_by_atom, _point_for
    from kagigata.analysis.fingerprint import Observation
    from kagigata.pharm.mapping import PointRule

    cases = [
        ("ナフタレン", "c1ccc2ccccc2c1", PointRule.FEATURE_CENTROID, "Hydrophobe"),
        ("デカリン", "C1CCC2CCCCC2C1", PointRule.FEATURE_CENTROID, "Hydrophobe"),
        ("ベンゼン", "c1ccccc1", PointRule.FEATURE_CENTROID, "Hydrophobe"),
        ("トルエン", "Cc1ccccc1", PointRule.FEATURE_CENTROID, "Hydrophobe"),
        ("酢酸イオン", "CC(=O)[O-]", PointRule.GROUP_CENTROID, "NegIonizable"),
    ]

    class _Template:
        molecule = None
        parent_indices = None

    for name, smiles, rule, family in cases:
        base = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(base, randomSeed=5) == 0
        heavy = [atom.GetIdx() for atom in base.GetAtoms() if atom.GetSymbol() != "H"]

        prepared = []
        for seed in range(6):
            order = list(range(base.GetNumAtoms()))
            np.random.default_rng(seed).shuffle(order)
            molecule = Chem.RenumberAtoms(base, order)
            template = _Template()
            template.molecule = molecule
            template.parent_indices = np.arange(molecule.GetNumAtoms())
            inverse = [0] * len(order)
            for new, old in enumerate(order):
                inverse[old] = new
            prepared.append(
                (
                    molecule.GetConformer().GetPositions(),
                    _fdef_features_by_atom(template),
                    np.array([a.GetSymbol() == "H" for a in molecule.GetAtoms()]),
                    inverse,
                )
            )

        for site in heavy:
            results = []
            for coordinates, features, is_hydrogen, inverse in prepared:
                observation = Observation(
                    frame=0,
                    interaction="Hydrophobic",
                    protein_chain="A",
                    protein_resseq=1,
                    protein_resname="LEU",
                    ligand_atoms=(inverse[site],),
                    protein_atoms=(0,),
                )
                found = _point_for(rule, coordinates, observation, is_hydrogen, features, family)
                results.append((None, "") if found is None else (np.asarray(found[0]), found[1]))

            # **族名も同じでなければならない**（`point_from_fdef` が変わり、
            # 検索用の必須点に入るかどうかが原子順で変わってしまう）。
            assert len({label for _, label in results}) == 1, (
                f"{name} の原子 {site}: 原子順で fdef 由来かどうかが変わる"
            )
            points = [point for point, _ in results if point is not None]
            if len(points) > 1:
                spread = max(float(np.linalg.norm(a - b)) for a in points for b in points)
                assert spread < 1e-6, f"{name} の原子 {site}: 原子順で点が {spread:.3f} Å 動く"


def test_an_ambiguous_hydrophobic_contact_keeps_the_row_but_not_the_query_point() -> None:
    """融合炭素への疎水接触は**決まらない**ので、点を出さない（行は残す）。

    ナフタレンの融合炭素は 6 員環 2 つに等しく属する。観測は「この炭素が
    接触した」しか言っておらず、どちらの環がファーマコフォアかを決めていない。
    片方を選べば、同じだけ支持される点から 2.4 Å 離れた必須条件を主張する
    ことになる。融合でない炭素は 1 つに決まるので、従来どおり環の中心が出る。
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.analysis.fdef_points import _fdef_features_by_atom, _fdef_point, _point_for
    from kagigata.analysis.fingerprint import Observation
    from kagigata.pharm.mapping import PointRule

    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccc2ccccc2c1"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=5) == 0
    coordinates = molecule.GetConformer().GetPositions()

    class _Template:
        molecule = None
        parent_indices = None

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())
    features = _fdef_features_by_atom(template)
    is_hydrogen = np.array([a.GetSymbol() == "H" for a in molecule.GetAtoms()])

    def observe(atom: int) -> Observation:
        return Observation(
            frame=0,
            interaction="Hydrophobic",
            protein_chain="A",
            protein_resseq=1,
            protein_resname="LEU",
            ligand_atoms=(atom,),
            protein_atoms=(0,),
        )

    # 融合炭素 = `LumpedHydrophobe` の候補が 2 つある原子。
    fused = [
        index
        for index, by_family in features.items()
        if len((by_family or {}).get("LumpedHydrophobe", ())) > 1
    ]
    assert len(fused) == 2, "ナフタレンの融合炭素は 2 つ"

    for atom in fused:
        assert _fdef_point(coordinates, observe(atom), features, "Hydrophobe") is None
        found = _point_for(
            PointRule.FEATURE_CENTROID,
            coordinates,
            observe(atom),
            is_hydrogen,
            features,
            "Hydrophobe",
        )
        assert found is not None, "接触は実在するので行は残る"
        assert found[1] == "", "fdef 由来でない点を検索クエリに入れてしまう"

    # 融合でない炭素は 1 つに決まる（偽の取りこぼしをしない）。
    plain = next(
        index
        for index, by_family in features.items()
        if len((by_family or {}).get("LumpedHydrophobe", ())) == 1
    )
    found = _point_for(
        PointRule.FEATURE_CENTROID,
        coordinates,
        observe(plain),
        is_hydrogen,
        features,
        "Hydrophobe",
    )
    assert found is not None and found[1] == "LumpedHydrophobe"


def test_the_query_has_a_map_back_to_the_contact(tmp_path: Path) -> None:
    """検索点から**元の接触**へ戻れること（4 列の検索 CSV は変えない）。

    レビュー指摘: 検索 CSV は `feature_type,X,Y,Z` の 4 列なので、それ単独では
    元の接触を特定できない。4 列は kagiana の既存形式なので保ち、各行が
    どの `interaction_id`・どの残基・どの構成原子に由来するかを別表に出す。
    """
    import csv

    from kagigata.exports.kagiana_query import COLUMNS, MAP_COLUMNS, map_path_for, write_query

    rows = [
        {
            "pharmacophore_type": "Donor",
            "x": 1.0,
            "y": 2.0,
            "z": 3.0,
            "rank": 1,
            "tier": "core",
            "point_from_fdef": True,
            "localized": True,
            "frame_verdict": "GREEN",
            "interaction_id": "A189-HBDonor-c0-s0",
            "interaction_type": "HBDonor",
            "interaction_subtype": "",
            "binding_mode_id": "pose_0",
            "subsite_index": 0,
            "protein_chain": "A",
            "protein_resseq": 189,
            "protein_icode": "",
            "protein_resname": "ASP",
            "protein_atoms": "OD1;OD2",
            "ligand_feature_id": "c0",
            "ligand_atom_names": "N1;N3",
            "ligand_chain": "",
            "ligand_resseq": "",
            "ligand_resname": "",
        }
    ]
    path, n_points = write_query(tmp_path / "kagiana_query.csv", rows, top_k=4)
    assert n_points == 1
    # 4 列のままであること（消費側の形式を変えない）。
    with path.open(encoding="utf-8") as handle:
        query = list(csv.reader(handle))
    assert query[0] == list(COLUMNS)
    assert query[1] == ["Donor", "1.000", "2.000", "3.000"]

    # 対応表は**クエリの名前では始めない**（消費側が取り違えないため）。
    mapping = map_path_for(path)
    assert mapping.name == "query_map.csv"
    with mapping.open(encoding="utf-8") as handle:
        table = list(csv.DictReader(handle))
    assert list(table[0]) == list(MAP_COLUMNS)
    assert table[0]["query_row"] == "1"
    assert table[0]["interaction_id"] == "A189-HBDonor-c0-s0"
    assert table[0]["protein_resname"] == "ASP"
    assert table[0]["protein_atoms"] == "OD1;OD2"
    assert table[0]["ligand_atom_names"] == "N1;N3"
    # 座標はクエリと一致していること（往復できる条件）。
    assert (table[0]["x"], table[0]["y"], table[0]["z"]) == ("1.000", "2.000", "3.000")


def test_the_cooccurrence_report_separates_rare_from_repeated(tmp_path: Path) -> None:
    """**稀な同時出現と繰り返し出た同時出現を区別できること。**

    レビュー指摘: 同時出現が 1/1,000 でも 500/1,000 でも、出力は同じ
    「2 必須点・`cooccurrence_verified=true`」に見えていた。組み合わせの
    run 別共起率と、支持する独立 run 数を併記する。
    """
    from kagigata.exports.kagiana_query import (
        cooccurrence_from_records,
        write_queries_per_mode,
    )

    def record(run_id: str, frame: int, feature: str, x: float) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "A",
            "protein_resseq": 189,
            # 記録の形式 7 以降は挿入コード列を持つ（無い旧形式は未検証扱い）。
            "protein_icode": "",
            "protein_resname": "ASP",
            "interaction_type": "HBDonor" if feature == "c0" else "HBAcceptor",
            "ligand_feature_id": feature,
            "present": True,
            "strict": False,
            "distance_a": 2.9,
            "angle_deg": 160.0,
            "protein_atoms": "OD1",
            "ligand_atoms": "N1",
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }

    def rows_for_two_points() -> list[dict[str, Any]]:
        return [
            {
                "pharmacophore_type": kind,
                "x": x,
                "y": 0.0,
                "z": 0.0,
                "rank": rank,
                "tier": "core",
                "point_from_fdef": True,
                "localized": True,
                "frame_verdict": "GREEN",
                "interaction_id": f"A189-{interaction}-{feature}-s0",
                "interaction_type": interaction,
                "protein_chain": "A",
                "protein_resseq": 189,
                "protein_resname": "ASP",
                "ligand_feature_id": feature,
            }
            for rank, (kind, interaction, feature, x) in enumerate(
                [("Donor", "HBDonor", "c0", 0.0), ("Acceptor", "HBAcceptor", "c1", 5.0)], start=1
            )
        ]

    def report(together: int, total: int) -> dict[str, Any]:
        records = [record("rep0", frame, "c0", 0.0) for frame in range(total)]
        # 2 点目は最初の `together` フレームだけ成立する。
        records += [record("rep0", frame, "c1", 5.0) for frame in range(together)]
        written = write_queries_per_mode(
            tmp_path / f"t{together}",
            {0: rows_for_two_points()},
            top_k=4,
            records=records,
        )
        assert cooccurrence_from_records(records, "pose_0")
        return written[0]

    (tmp_path / "t1").mkdir()
    (tmp_path / "t500").mkdir()
    rare = report(1, 1000)
    repeated = report(500, 1000)

    # どちらも 2 必須点・確認済みになるが、**共起の度合いが出る**。
    assert rare["n_points"] == repeated["n_points"] == 2
    assert rare["cooccurrence_verified"] and repeated["cooccurrence_verified"]
    assert rare["cooccurrence"]["n_frames_all_points"] == 1
    assert repeated["cooccurrence"]["n_frames_all_points"] == 500
    # 分母は**全解析フレーム**（1,000）。条件付きの割合とは別に出す
    # （`test_the_cooccurrence_fractions_have_the_right_denominators`）。
    assert rare["cooccurrence"]["per_run"]["rep0"]["fraction_of_analysed"] < 0.01
    assert repeated["cooccurrence"]["per_run"]["rep0"]["fraction_of_analysed"] == 0.5
    # 支持する独立 run の数も出る（どちらも 1 本）。
    assert rare["cooccurrence"]["n_runs_supporting"] == 1


def test_the_cooccurrence_fractions_have_the_right_denominators(tmp_path: Path) -> None:
    """**共起率の分母を分ける。条件付きと全解析フレームに対する割合。**

    レビュー指摘（9 巡目）: `fraction` の分母が「少なくとも 1 点が出た
    フレーム」だったので、**両点が同じ 500 フレームにだけ出る例が 1.0** に
    なり、どちらも出なかった解析済み run は**表示から抜けた**。条件付きの
    割合と「軌道全体でその配座が出た割合」は別の量である。

    対照での期待値は 500/1,000 と 0/1,000。
    """
    from kagigata.exports.kagiana_query import write_queries_per_mode

    n_frames = 1000

    def record(
        run_id: str, frame: int, feature: str, interaction: str, x: float, present: bool
    ) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "A",
            "protein_resseq": 189,
            "protein_icode": "",
            "protein_resname": "ASP",
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": present,
            "strict": False,
            "distance_a": 2.9,
            "angle_deg": 160.0,
            "protein_atoms": "OD1",
            "ligand_atoms": "N1",
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }

    def row(rank: int, kind: str, interaction: str, feature: str, x: float) -> dict[str, Any]:
        return {
            "pharmacophore_type": kind,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "rank": rank,
            "tier": "core",
            "point_from_fdef": True,
            "localized": True,
            "frame_verdict": "GREEN",
            "interaction_id": f"A189-{interaction}-{feature}-s0",
            "interaction_type": interaction,
            "protein_chain": "A",
            "protein_resseq": 189,
            "protein_icode": "",
            "protein_resname": "ASP",
            "protein_atoms": "OD1",
            "ligand_feature_id": feature,
            "ligand_atom_names": "N1",
        }

    # rep0 は両点が同じ 500 フレームだけ成立。rep1 は 1,000 フレーム解析したが
    # 両点とも一度も成立しない（**表示から抜けてはいけない**）。
    records: list[dict[str, Any]] = []
    for frame in range(n_frames):
        both = frame < 500
        records.append(record("rep0", frame, "c0", "HBDonor", 0.0, both))
        records.append(record("rep0", frame, "c1", "HBAcceptor", 5.0, both))
        records.append(record("rep1", frame, "c0", "HBDonor", 0.0, False))
        records.append(record("rep1", frame, "c1", "HBAcceptor", 5.0, False))

    rows = [row(1, "Donor", "HBDonor", "c0", 0.0), row(2, "Acceptor", "HBAcceptor", "c1", 5.0)]
    written = write_queries_per_mode(tmp_path, {0: rows}, top_k=4, records=records)[0]
    report = written["cooccurrence"]
    assert report["n_frames_all_points"] == 500
    first = report["per_run"]["rep0"]
    assert first["n_frames_analysed"] == n_frames
    assert first["fraction_of_analysed"] == pytest.approx(0.5), (
        "全体に対する割合が 1.0 になっている"
    )
    assert first["fraction_of_frames_with_any_point"] == pytest.approx(1.0)
    # 両点とも出なかった run も出ること。
    second = report["per_run"]["rep1"]
    assert second["n_frames_analysed"] == n_frames
    assert second["n_frames_all_points"] == 0
    assert second["fraction_of_analysed"] == 0.0


# --------------------------------------------------------------------------
# 点は「原子対ごと」ではなく「(run, フレーム, フィーチャ) ごとに 1 つ」
# （ファーマコフォア抽出のレビュー F2・F4）
# --------------------------------------------------------------------------
def _single_ligand_harness(smiles: str, seed: int = 5) -> tuple[Any, ...]:
    """1 残基のリガンド 1 つを束ねる経路に流すための道具立て。

    `_group_observations` → `rank_groups` → `rows_for` まで通す。座標は
    埋め込んだ 1 配座を全フレームで使う（リガンドは動かさない。測るのは
    **点の数え方**であって熱ゆらぎではない）。
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=seed) == 0
    coordinates = molecule.GetConformer().GetPositions()

    class _Atom:
        def __init__(self, index: int, symbol: str) -> None:
            self.name = f"X{index}"
            self.element = type("E", (), {"symbol": symbol})()
            self.segid = "B"
            self.resid = 1

    universe = type(
        "U",
        (),
        {"atoms": [_Atom(i, a.GetSymbol()) for i, a in enumerate(molecule.GetAtoms())]},
    )()

    class _Template:
        pass

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())
    return molecule, coordinates, universe, template


def _rows_from(observations: list[Any], n_frames: int, harness: tuple[Any, ...]) -> list[dict]:
    """観測から出力行まで通す。"""
    from kagigata.analysis.fingerprint import FingerprintResult
    from kagigata.analysis.grouping import _group_observations
    from kagigata.analysis.rank import rank_groups
    from kagigata.config import Config
    from kagigata.exports.csv_out import rows_for
    from kagigata.stages.analyze import TrajectoryInput

    _molecule, coordinates, universe, template = harness
    inputs = TrajectoryInput(
        run_id="rep0",
        topology="x.pdb",
        trajectory="x.xtc",
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=False,
    )
    groups = _group_observations(
        FingerprintResult(observations=observations, n_frames=n_frames),
        dict.fromkeys(range(n_frames), coordinates),
        universe,
        inputs,
        Config(),
        coordinates,
        template,
    )
    ranked = rank_groups(
        groups, Config(), frame_interval_ns=0.01, md_ns_per_run=1.0, frame_verdict="GREEN"
    )
    return rows_for(
        ranked,
        source_mode="smallmol",
        reference_pdb="ref.pdb",
        n_poses=1,
        n_replicas=1,
        row_id="L1",
    )


@pytest.mark.parametrize(
    ("name", "shares", "bidentate"),
    [
        # レビューの条件そのまま: 4 フレーム、=O と OH に各 2 回。
        ("交互 2 対 2", (2, 2), False),
        # **偏った配分**。畳んでいたときは 1 行・中点になっていた（下の docstring）。
        ("交互 3 対 1", (3, 1), False),
        ("交互 9 対 2", (9, 2), False),
        ("交互 50 対 50", (50, 50), False),
        # ProLIF が 1 観測で 2 つの酸素を返す（二座配位）。
        ("二座・4 フレーム", (4, 0), True),
        ("二座・100 フレーム", (100, 0), True),
    ],
)
def test_a_carboxylic_acid_reports_both_oxygens_not_their_midpoint(
    name: str, shares: tuple[int, int], bidentate: bool
) -> None:
    """**退行テスト。2 つの酸素の中点に、原子の無い点を出していた。**

    ファーマコフォア抽出のレビュー F2。原因は 3 つあった。

    1. ProLIF が二座配位を**1 観測・2 原子**で返すと `_chosen_feature` の候補が
       同点になり、`None` を返して呼び出し側が**接触原子の重心**に落ちていた。
    2. 点が 8 個に届かない群は、`stats/cluster.py` が点群ごと分割の対象外に
       していた（`n < 8`）。
    3. **中性のカルボン酸の 2 つの酸素を同じ特徴 ID に畳んでいた。**
       1 と 2 を直したあとも、**配分が偏ると 1 行・中点に戻った** — 位置の保持が
       クラスタ分割の標本数と割合に依存していた（レビューの再指摘）。

    実測（固定配座の中性酢酸 `CC(=O)O`、O–O 間 2.297 Å、同じ相手が交互に H 結合）—

        2 対 2  → 2 行（サブサイトが割れる）
        3 対 1  → **1 行**・中心はカルボニル O から 0.574 Å、OH の O から 1.723 Å
        9 対 2  → **1 行**・中心はカルボニル O から 0.418 Å、OH の O から 1.879 Å

    中性酸の 2 つの酸素は**化学的に別物**である（OH は供与も受容もできるが、
    =O は受容だけ）。畳みを外したので、接触した酸素ごとに集計される。
    共鳴で本当に等価な**脱プロトンしたカルボキシラート**は畳んだままにする。
    """
    import numpy as np

    from kagigata.analysis.fingerprint import Observation

    harness = _single_ligand_harness("CC(=O)O")
    molecule, coordinates, _universe, _template = harness
    oxygens = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "O"]
    assert len(oxygens) == 2
    gap = float(np.linalg.norm(coordinates[oxygens[0]] - coordinates[oxygens[1]]))
    assert gap > 2.0, f"2 つの酸素が近すぎて中点との区別が付かない: {gap}"

    plan = (
        [oxygens[0]] * shares[0] + [oxygens[1]] * shares[1]
        if not bidentate
        else [oxygens[0]] * shares[0]
    )
    n_frames = len(plan)

    def atoms_for(frame: int) -> tuple[int, ...]:
        return tuple(oxygens) if bidentate else (plan[frame],)

    rows = _rows_from(
        [
            Observation(
                frame=frame,
                interaction="HBAcceptor",
                protein_chain="A",
                protein_resseq=22,
                protein_resname="ARG",
                ligand_atoms=atoms_for(frame),
                protein_atoms=(0,),
                ligand_chain="B",
                ligand_resseq=1,
                ligand_resname="LIG",
                distance=2.9,
                angle=160.0,
            )
            for frame in range(n_frames)
        ],
        n_frames,
        harness,
    )

    # **観測した接触の行だけを見る。** 同じ部位が持つ別の候補（OH の `Donor`、
    # `NegIonizable` など）も行として出るので（`analysis/candidates.py`）、
    # ここで固定するのは H 結合の受容体として観測した点である。
    rows = [
        row
        for row in rows
        if row["interaction_type"] == "HBAcceptor" and float(row["occupancy"]) > 0.0
    ]
    assert len(rows) == 2, f"{name}: 2 点に分かれていない（{len(rows)} 行）"
    centres = [np.array([float(row["x"]), float(row["y"]), float(row["z"])]) for row in rows]
    for oxygen in oxygens:
        nearest = min(float(np.linalg.norm(centre - coordinates[oxygen])) for centre in centres)
        assert nearest < 0.01, f"{name}: O{oxygen} の上に点が無い（最も近い点まで {nearest:.4f} Å）"
    # **中点に点を出していない。**
    midpoint = (coordinates[oxygens[0]] + coordinates[oxygens[1]]) / 2.0
    for centre in centres:
        assert float(np.linalg.norm(centre - midpoint)) > 1.0, f"{name}: 中点に点が出ている"
    # 検索用の点として使えること（fdef のフィーチャから出した点である）。
    assert all(str(row["point_from_fdef"]).lower() == "true" for row in rows), rows

    if bidentate:
        # 1 観測が 2 原子を決めている。接触は全フレームで成立しているので
        # 占有率は 1.0 で、位置の内訳はサブサイトが伝える。
        assert {row["ligand_feature_id"] for row in rows} == {rows[0]["ligand_feature_id"]}
        assert all(float(row["occupancy"]) == pytest.approx(1.0) for row in rows)
        assert all(float(row["subsite_occupancy"]) == pytest.approx(0.5) for row in rows)
        return

    # **接触した酸素ごとに別の特徴 ID で集計される**（中性酸は畳まない）。
    assert len({row["ligand_feature_id"] for row in rows}) == 2, rows
    total = sum(shares)
    by_centre = {}
    for row, centre in zip(rows, centres, strict=True):
        index = min(range(2), key=lambda i: float(np.linalg.norm(centre - coordinates[oxygens[i]])))
        by_centre[index] = float(row["occupancy"])
    assert by_centre[0] == pytest.approx(shares[0] / total), by_centre
    assert by_centre[1] == pytest.approx(shares[1] / total), by_centre


def test_the_same_feature_in_one_frame_is_counted_once() -> None:
    """**退行テスト。同一フレームの原子対の数だけ点を積んでいた。**

    ファーマコフォア抽出のレビュー F4。ProLIF は 1 つのリガンドフィーチャに
    対して**タンパク質側の原子対ごとに**観測を返す。実測（barnase、2 ns ×
    3 レプリカ、`frames.parquet`）— Trp44 の疎水接触は 1 フレームに最大 12 件
    あり、12 件すべてが同じ `LumpedHydrophobe` の**同じ重心**を指していた。
    それを 12 回積むとそのフレームが平均で 12 倍重くなる。40,800 の
    (run, フレーム, 群) のうち 5,747 が複数件で、群の中心が最大 **0.2662 Å**
    動いた（68 群のうち 23 群で 0.001 Å 超）。

    ここでは**原子対の数が中心を動かさないこと**を固定する。前半 50 フレームは
    1 対・後半 50 フレームは 6 対にして、リガンドの座標は 2 つの位置を
    行き来させる。数え方が対ごとなら中心は後半に寄る。
    """
    import numpy as np

    from kagigata.analysis.fingerprint import FingerprintResult, Observation
    from kagigata.analysis.grouping import _group_observations
    from kagigata.config import Config
    from kagigata.stages.analyze import TrajectoryInput

    n_frames = 100
    harness = _single_ligand_harness("c1ccccc1")  # ベンゼン（LumpedHydrophobe が 1 つ）
    molecule, coordinates, universe, template = harness
    carbons = tuple(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "C")

    # フレームごとの座標。後半は +4 Å ずらす（2 つの位置を行き来する雲）。
    shifted = coordinates + np.array([4.0, 0.0, 0.0])
    restored = {frame: (coordinates if frame < 50 else shifted) for frame in range(n_frames)}

    def observations(pairs_in_second_half: int) -> list[Observation]:
        made: list[Observation] = []
        for frame in range(n_frames):
            n_pairs = 1 if frame < 50 else pairs_in_second_half
            for pair in range(n_pairs):
                made.append(
                    Observation(
                        frame=frame,
                        interaction="Hydrophobic",
                        protein_chain="A",
                        protein_resseq=82,
                        protein_resname="TRP",
                        ligand_atoms=carbons,
                        protein_atoms=(pair,),
                        ligand_chain="B",
                        ligand_resseq=1,
                        ligand_resname="LIG",
                        distance=4.0,
                        angle=float("nan"),
                    )
                )
        return made

    inputs = TrajectoryInput(
        run_id="rep0",
        topology="x.pdb",
        trajectory="x.xtc",
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=False,
    )

    def observed_groups(n_pairs: int) -> list:
        """観測した接触の束だけ（候補の束は除く。`analysis/candidates.py`）。"""
        groups = _group_observations(
            FingerprintResult(observations=observations(n_pairs), n_frames=n_frames),
            restored,
            universe,
            inputs,
            Config(),
            coordinates,
            template,
        )
        return [group for group in groups if group.candidate_of is None]

    def points_of(n_pairs: int) -> np.ndarray:
        groups = observed_groups(n_pairs)
        assert len(groups) == 1, len(groups)
        return np.asarray(groups[0].points, dtype=float)

    one_pair = points_of(1)
    six_pairs = points_of(6)
    assert len(one_pair) == n_frames, len(one_pair)
    assert len(six_pairs) == n_frames, (
        f"原子対の数だけ点を積んでいる（{len(six_pairs)} 点 / {n_frames} フレーム）"
    )
    shift = float(np.linalg.norm(one_pair.mean(axis=0) - six_pairs.mean(axis=0)))
    assert shift < 1e-9, f"原子対の数で中心が {shift:.4f} Å 動いている"
    # 生記録は原子対ごとに残る（どの対が何 Å だったかを消さない）。
    groups = observed_groups(6)
    assert len(groups[0].records) == 50 + 50 * 6, len(groups[0].records)


# --------------------------------------------------------------------------
# 部位が持つ特徴を、観測した接触と区別して記録する
# （ファーマコフォア抽出のレビュー F1・F3）
# --------------------------------------------------------------------------
def _feature_record_for(smiles: str, interaction: str, target: int) -> dict:
    """1 原子の接触を 12 フレーム観測したときの部位の記録。"""
    from kagigata.analysis.feature_record import ligand_feature_record
    from kagigata.analysis.fingerprint import FingerprintResult, Observation
    from kagigata.analysis.grouping import _group_observations
    from kagigata.config import Config
    from kagigata.stages.analyze import TrajectoryInput

    harness = _single_ligand_harness(smiles)
    _molecule, coordinates, universe, template = harness
    n_frames = 12
    groups = _group_observations(
        FingerprintResult(
            observations=[
                Observation(
                    frame=frame,
                    interaction=interaction,
                    protein_chain="A",
                    protein_resseq=129,
                    protein_resname="ASP",
                    ligand_atoms=(target,),
                    protein_atoms=(0,),
                    ligand_chain="B",
                    ligand_resseq=1,
                    ligand_resname="LIG",
                    distance=3.0,
                    angle=165.0,
                )
                for frame in range(n_frames)
            ],
            n_frames=n_frames,
        ),
        dict.fromkeys(range(n_frames), coordinates),
        universe,
        TrajectoryInput(
            run_id="rep0",
            topology="x.pdb",
            trajectory="x.xtc",
            ligand_chains=("B",),
            protein_chains=("A",),
            ligand_is_protein=False,
        ),
        Config(),
        coordinates,
        template,
    )
    record = ligand_feature_record(groups, universe, template)
    assert len(record["sites"]) == 1, record
    return record["sites"][0]


def test_a_site_records_the_features_it_has_not_only_the_ones_observed() -> None:
    """**退行テスト。観測しなかった特徴がどこにも残らなかった。**

    ファーマコフォア抽出のレビュー F1。メチルアンモニウムの N は fdef に
    `Donor` と `PosIonizable` の両方を持つ。相手が中性のアセトアミドだと
    観測されるのは H 結合だけなので、一覧は `Donor` 1 行になる —
    **行はそれで正しい**（観測していない制約を主張してはいけない）。
    しかし「その部位に陽イオンの特徴が無い」と「この run で観測されなかった」は
    別なので、区別して記録する。
    """
    site = _feature_record_for("C[NH3+]", "HBDonor", 1)
    assert site["observed_interactions"] == ["HBDonor"]
    assert site["point_families"] == ["Donor"]
    families = {entry["family"] for entry in site["fdef_available"]}
    assert families == {"Donor", "PosIonizable"}, families
    assert site["families_available_not_used_for_points"] == ["PosIonizable"]
    # 点に使ったのは Donor のほうだけ（原子集合は同じ 1 原子なので族で見る）。
    used = {
        (entry["family"], entry["type"])
        for entry in site["fdef_available"]
        if entry["used_for_points"]
    }
    assert used == {("Donor", "SingleAtomDonor")}, used


def test_a_guanidinium_records_the_single_atom_candidate_too() -> None:
    """**退行テスト。単原子の候補が記録から消えていた。**

    ファーマコフォア抽出のレビュー F3。グアニジニウムの N には単原子の
    `PosIonizable`（`PosN`）があり、基全体の中心にも `PosIonizable`
    （`Guanidine`）がある。点は**飛ばないほう**を使うので基中心を採る
    （計画 §3.2。片方の N を使うとフレームごとに 2.3 Å 跳ぶ）。
    この選択は意図したものだが、**単原子の候補が記録から消えていた**。
    kagiana は同じ fdef で候補分子を探すので、どちらの定義で照合すべきかは
    消費側が知るべき情報である。
    """
    from rdkit import Chem

    molecule = Chem.AddHs(Chem.MolFromSmiles("CNC(N)=[NH2+]"))
    charged = max(
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if atom.GetSymbol() == "N" and atom.GetFormalCharge() > 0
    )
    site = _feature_record_for("CNC(N)=[NH2+]", "Cationic", charged)
    types = {
        entry["type"]: (entry["n_atoms"], entry["used_for_points"])
        for entry in site["fdef_available"]
        if entry["family"] == "PosIonizable"
    }
    assert "PosN" in types, f"単原子の候補が消えている: {types}"
    assert "Guanidine" in types, types
    assert types["PosN"][0] == 1, types
    assert types["PosN"][1] is False, "点は基中心から出している（計画 §3.2）"
    assert types["Guanidine"][1] is True, types


# --------------------------------------------------------------------------
# 同じ部位の別の特徴を **pharmacophores.csv** から辿れること
# （ファーマコフォア抽出のレビュー F1・F3 の再指摘）
# --------------------------------------------------------------------------
def _rows_for_site(smiles: str, pairs: list[tuple[str, int]], n_frames: int) -> tuple:
    """1 原子の接触を観測したときの (出力行, 座標)。`pairs` は (相互作用種, 原子)。"""
    from kagigata.analysis.fingerprint import Observation

    harness = _single_ligand_harness(smiles)
    coordinates = harness[1]
    observations = [
        Observation(
            frame=frame,
            interaction=interaction,
            protein_chain="A",
            protein_resseq=129,
            protein_resname="ASP",
            ligand_atoms=(atom,),
            protein_atoms=(0,),
            ligand_chain="B",
            ligand_resseq=1,
            ligand_resname="LIG",
            distance=3.0,
            angle=165.0,
        )
        for interaction, atom in pairs
        for frame in range(n_frames)
    ]
    return _rows_from(observations, n_frames, harness), coordinates


def test_the_list_shows_an_unobserved_feature_type_on_the_same_atom() -> None:
    """**退行テスト。観測しなかった種が一覧から読めなかった。**

    ファーマコフォア抽出のレビュー F1（再指摘）。`C[NH3+]` と中性アセトアミドを
    固定した 10 フレームでは H 結合を 10 回観測し、CSV は `Donor` 1 行だった。
    その N には fdef の `PosIonizable / PosN` もあるのに、**CSV からその型を
    読めなかった**（`provenance.json` に候補を書いても、一覧には出ていない）。

    受け入れ条件は「同じ N の座標に `Donor` と `PosIonizable` を確認でき、
    後者の塩橋の観測数は 0 と識別できること」。
    """
    import numpy as np
    from rdkit import Chem

    molecule = Chem.AddHs(Chem.MolFromSmiles("C[NH3+]"))
    nitrogen = next(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "N")
    rows, _coordinates = _rows_for_site("C[NH3+]", [("HBDonor", nitrogen)], 10)

    by_type = {str(row["pharmacophore_type"]): row for row in rows}
    assert set(by_type) == {"Donor", "PosIonizable"}, sorted(by_type)

    donor, cation = by_type["Donor"], by_type["PosIonizable"]
    # **同じ N の座標**。
    gap = float(
        np.linalg.norm(
            np.array([float(donor[axis]) for axis in "xyz"])
            - np.array([float(cation[axis]) for axis in "xyz"])
        )
    )
    assert gap < 1e-3, f"同じ N なのに座標が {gap:.4f} Å 違う"
    # **観測数は区別できる。** H 結合は 10 回、塩橋は 0 回。
    assert float(donor["occupancy"]) == pytest.approx(1.0)
    assert float(cation["occupancy"]) == 0.0, cation["occupancy"]
    assert cation["interaction_type"] == "Cationic", cation["interaction_type"]
    assert "candidate_not_observed" in str(cation["flags"]), cation["flags"]
    # 型名が読めること（kagiana が同じ定義で候補分子を探す）。
    assert donor["point_definition"] == "SingleAtomDonor", donor["point_definition"]
    assert cation["point_definition"] == "PosN", cation["point_definition"]
    # **観測していない点を検索の必須条件にしない。**
    from kagigata.exports.kagiana_query import select_points

    chosen = select_points(rows, 4)
    assert [row["pharmacophore_type"] for row in chosen] == ["Donor"], chosen


def test_the_list_shows_both_coordinate_definitions_of_one_ionic_site() -> None:
    """**退行テスト。単原子の候補が一覧に出なかった。**

    ファーマコフォア抽出のレビュー F3（再指摘）。`[NH2+]=C(N)N` と酢酸イオンの
    12 フレームでは、同一の N が毎フレーム H 結合とイオン性接触を作る。CSV には
    N 上の `Donor` と 4 原子中心の `PosIonizable` の 2 行が出たが、
    **N 上の `PosIonizable` の点が無かった**。

    受け入れ条件は「1 個のイオン性部位の代替座標定義として、N 上の候補と基中心の
    候補を一覧で区別できること。イオン性接触の観測を二重に数える必要はない」。
    """
    import numpy as np
    from rdkit import Chem

    smiles = "[NH2+]=C(N)N"
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    charged = max(
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if atom.GetSymbol() == "N" and atom.GetFormalCharge() > 0
    )
    rows, coordinates = _rows_for_site(smiles, [("HBDonor", charged), ("Cationic", charged)], 12)

    ionic = [row for row in rows if str(row["pharmacophore_type"]) == "PosIonizable"]
    definitions = {str(row["point_definition"]): row for row in ionic}
    assert "PosN" in definitions, f"単原子の候補が一覧に無い: {sorted(definitions)}"
    assert "Guanidine" in definitions, sorted(definitions)

    single, whole = definitions["PosN"], definitions["Guanidine"]
    nitrogen = np.asarray(coordinates[charged], dtype=float)

    def centre(row: dict) -> np.ndarray:
        return np.array([float(row[axis]) for axis in "xyz"])

    # 単原子の候補は N の上、基中心はそこから 1 Å 以上離れている。
    assert float(np.linalg.norm(centre(single) - nitrogen)) < 1e-3, centre(single)
    assert float(np.linalg.norm(centre(whole) - nitrogen)) > 1.0, centre(whole)
    # **イオン性接触を二重に数えない。** 順位は同じで、片方が候補の印を持つ。
    assert int(single["rank"]) == int(whole["rank"]), (single["rank"], whole["rank"])
    marks = {str(row["flags"] or "") for row in ionic}
    assert any("alternative_point_definition" in mark for mark in marks), marks
    assert any(mark == "" for mark in marks), marks
    # クエリは代表を 1 つだけ出す（1 つの基を 2 箇所に置く条件にしない）。
    from kagigata.exports.kagiana_query import select_points

    chosen = select_points(rows, 4)
    assert sum(1 for row in chosen if row["pharmacophore_type"] == "PosIonizable") == 1, chosen


# --------------------------------------------------------------------------
# 候補の行が観測を転用しないこと（レビューの新しい指摘 1・2）
# --------------------------------------------------------------------------
def test_a_candidate_does_not_borrow_another_atoms_observation() -> None:
    """**退行テスト。別の窒素の H 結合を「観測済み」として転用していた。**

    レビュー指摘 [P1]。グアニジニウムを固定した 12 フレームで、ProLIF は
    **一方の窒素の `HBDonor` を 12 回・別の窒素の `HBDonor` を 0 回**検出した
    （後者で検出したのは `Cationic` だけ）。ところが CSV は**両方の窒素の上に
    占有率 1.0 の `SingleAtomDonor`** を出し、後者に
    `alternative_point_definition` を付けた。原子名まで前者のものになっていた。

    「同じ部位に Donor がある」ことは「その N で H 結合が起きた」ことを
    意味しない。観測を引き継げるのは、**その候補を入れ子に含む主の行だけ**。
    """
    import numpy as np
    from rdkit import Chem

    smiles = "[NH2+]=C(N)N"
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    nitrogens = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "N"]
    charged = max(
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if atom.GetSymbol() == "N" and atom.GetFormalCharge() > 0
    )
    donor = next(index for index in nitrogens if index != charged)
    rows, coordinates = _rows_for_site(smiles, [("HBDonor", donor), ("Cationic", charged)], 12)

    def centre(row: dict) -> np.ndarray:
        return np.array([float(row[axis]) for axis in "xyz"])

    def nearest(row: dict) -> int:
        return min(nitrogens, key=lambda index: np.linalg.norm(centre(row) - coordinates[index]))

    donors = [row for row in rows if str(row["pharmacophore_type"]) == "Donor"]
    by_atom = {nearest(row): row for row in donors}
    assert donor in by_atom, f"観測した N の Donor が無い: {sorted(by_atom)}"
    # **観測した N の H 結合は全フレーム。**
    assert float(by_atom[donor]["occupancy"]) == pytest.approx(1.0)
    assert "candidate_not_observed" not in str(by_atom[donor]["flags"])
    # **観測していない N の Donor は占有率 0 で、候補として残る。**
    assert charged in by_atom, f"もう一方の N の Donor 候補が消えている: {sorted(by_atom)}"
    borrowed = by_atom[charged]
    assert float(borrowed["occupancy"]) == 0.0, (
        f"別の N の観測を転用している（占有率 {borrowed['occupancy']}）"
    )
    assert "candidate_not_observed" in str(borrowed["flags"]), borrowed["flags"]
    # **識別子が重ならない。** 重なると検索対応表と再順位付けが行を取り違える。
    identifiers = [str(row["interaction_id"]) for row in rows]
    assert len(identifiers) == len(set(identifiers)), identifiers


def test_a_candidate_that_shadows_a_real_row_is_dropped() -> None:
    """**退行テスト。run を分けると実観測の行と候補が二重に出た。**

    レビュー指摘 [P2]。候補はレプリカごとに作られるので、**ある run で観測され
    なかった族が別の run では観測されている**ことがある。実測（メチルアンモニウム
    と GLU4、塩橋 4/4・H 結合 2/4 フレーム）— 1 本で解析すると `Donor 0.5` と
    `PosIonizable 1.0` の 2 行。同じ 4 フレームを 2 本に分けて H 結合の 2 フレームを
    一方にまとめると、`Donor 0.5` のほかに**同じ N 座標・同じ定義・同じ ID の
    `Donor 0.0`** まで出た。

    相手残基・相互作用・族・定義原子が同じなら、実観測の行が答えである。
    """
    import numpy as np

    from kagigata.analysis.candidates import drop_shadowed_candidates
    from kagigata.analysis.groups import GroupedObservations

    def group(interaction: str, family: str, atoms: tuple[int, ...], candidate: bool):
        made = GroupedObservations(
            protein_chain="A",
            protein_resseq=4,
            protein_resname="GLU",
            interaction=interaction,
            ligand_feature_id="c1",
        )
        made.point_feature_atoms = {(family, atoms)}
        made.series_by_run = {"rep0": np.ones(2, dtype=bool)}
        if candidate:
            made.candidate_of = ("A", 4, "", "c1", "Cationic")
            made.geometry_family = family
        return made

    real = group("HBDonor", "Donor", (1,), candidate=False)
    shadow = group("HBDonor", "Donor", (1,), candidate=True)
    other_atom = group("HBDonor", "Donor", (5,), candidate=True)
    other_type = group("Cationic", "PosIonizable", (1,), candidate=True)

    kept = drop_shadowed_candidates([real, shadow, other_atom, other_type])

    def present(group: object) -> bool:
        """**同一性で見る。** 束は numpy 配列を持つので `in` は使えない。"""
        return any(item is group for item in kept)

    assert present(real), "実観測の行を落としている"
    assert not present(shadow), "実観測と同じものを指す候補が残っている"
    # 定義原子や型が違う候補は残す。
    assert present(other_atom)
    assert present(other_type)


def test_every_nitrogen_of_the_contacted_group_gets_a_row() -> None:
    """**退行テスト。接触を返さなかった 3 個目の窒素が一覧から漏れていた。**

    レビュー指摘 [P1]。グアニジニウム `[NH2+]=C(N)N` の固定 12 フレームで、
    RDKit は 3 個の各窒素に `SingleAtomDonor` を定義し、観測された `Guanidine`
    の点も C と 3 個の N から出ている。ところが ProLIF が直接接触を返した N は
    2 個だったので、**3 個目の N には 0% の行すら無かった** — 候補を接触原子
    （`ligand_atom_indices`）からしか集めていなかった。

    点の定義に入っている原子は、その観測が「この基を指している」と言っている
    のだから、探索に含める。
    """
    import numpy as np
    from rdkit import Chem

    smiles = "[NH2+]=C(N)N"
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    nitrogens = sorted(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "N")
    assert len(nitrogens) == 3
    # 塩橋だけを 3 フレーム、相手は 1 個の N。H 結合は 1 度も観測しない。
    rows, coordinates = _rows_for_site(smiles, [("Cationic", nitrogens[0])], 3)

    def centre(row: dict) -> np.ndarray:
        return np.array([float(row[axis]) for axis in "xyz"])

    donors = [row for row in rows if str(row["pharmacophore_type"]) == "Donor"]
    on_atom = {
        min(nitrogens, key=lambda index: np.linalg.norm(centre(row) - coordinates[index]))
        for row in donors
    }
    assert on_atom == set(nitrogens), f"窒素の一部に行が無い: {sorted(on_atom)}"
    # どの行も**実在の N の上**にある（3 個の重心ではない）。
    middle = coordinates[nitrogens].mean(axis=0)
    for row in donors:
        nearest = min(
            float(np.linalg.norm(centre(row) - coordinates[index])) for index in nitrogens
        )
        assert nearest < 0.01, f"N の上に無い（最も近い N まで {nearest:.4f} Å）"
        assert float(np.linalg.norm(centre(row) - middle)) > 0.5, "3 個の N の重心に出ている"
    # H 結合は観測していないので全部 0%。
    assert all(float(row["occupancy"]) == 0.0 for row in donors), donors
    # 識別子は原子まで入って重ならない。
    identifiers = [str(row["interaction_id"]) for row in rows]
    assert len(identifiers) == len(set(identifiers)), identifiers


def test_candidates_on_different_atoms_survive_the_run_merge() -> None:
    """**退行テスト。同名別原子の候補が統合で 1 点に潰れ、順序で消えていた。**

    レビュー指摘 [P1]。run をまたぐ統合の鍵が「族 + 型」だったので、同じ
    `SingleAtomDonor` が別の原子に 3 つあると 1 つの鍵に潰れた。実測
    （グアニジニウム＋GLU4 の 12 フレーム、3 個の N すべてで塩橋を 1 フレーム
    検出）— CSV が **3 個の N の重心 (−2.3178, 15.0228, 11.0952 Å) に Donor を
    1 行だけ**出した。レプリカを分けると統合の順序で行が増えたり消えたりした。

    ここでは**鍵が原子ごとに分かれていること**を固定する（統合そのものは
    `stages/analyze.py` が行う）。
    """
    import numpy as np

    from kagigata.analysis.groups import GroupedObservations

    def candidate(atoms: tuple[int, ...]) -> GroupedObservations:
        made = GroupedObservations(
            protein_chain="A",
            protein_resseq=4,
            protein_resname="GLU",
            interaction="HBDonor",
            ligand_feature_id="c1",
        )
        made.candidate_of = ("A", 4, "", "c1", "Cationic")
        made.geometry_family = "Donor"
        made.point_definition = "SingleAtomDonor"
        made.point_feature_atoms = {("Donor", atoms)}
        made.series_by_run = {"rep0": np.zeros(2, dtype=bool)}
        return made

    keys = {candidate((index,)).key for index in (0, 2, 3)}
    assert len(keys) == 3, f"3 個の N の候補が同じ鍵に潰れている: {keys}"
    # 主の行の鍵は**空の印**のまま（候補を足す前と同じであること）。
    primary = GroupedObservations(
        protein_chain="A",
        protein_resseq=4,
        protein_resname="GLU",
        interaction="HBDonor",
        ligand_feature_id="c1",
    )
    primary.point_feature_atoms = {("Donor", (0,))}
    assert primary.key[-1] == "", primary.key


def test_replicas_that_hydrogen_bond_on_different_atoms_agree_in_both_orders() -> None:
    """**退行テスト。2 本目でだけ観測した原子が「未観測」として残っていた。**

    レビュー指摘 [P2]。run をまたぐ統合で `point_feature_atoms` を合流させて
    いなかったので、**先頭レプリカの集合のまま**になった。あとで
    `drop_shadowed_candidates` がこの集合で「実観測と同じものを指す候補か」を
    判定するので、2 本目でだけ観測した原子の候補が未観測として残った。

    実測（グアニジニウム＋GLU4。レプリカ A は N2 が 2/2、B は N3 が 2/2
    フレーム H 結合）— 統合後の実測 Donor 行には N2 と N3 の両方が載るのに、
    **A→B では N3 に、B→A では N2 に `candidate_not_observed`・占有率 0%**
    が付いた。真に未観測なのは N0 だけである。

    **両方の順序で同じ出力になること**を固定する（レビューの要求）。
    """
    import numpy as np

    from kagigata.analysis.candidates import drop_shadowed_candidates
    from kagigata.analysis.fingerprint import FingerprintResult, Observation
    from kagigata.analysis.grouping import _group_observations
    from kagigata.analysis.merge import merge_into
    from kagigata.analysis.rank import rank_groups
    from kagigata.config import Config
    from kagigata.exports.csv_out import rows_for
    from kagigata.stages.analyze import TrajectoryInput

    harness = _single_ligand_harness("[NH2+]=C(N)N")
    molecule, coordinates, universe, template = harness
    nitrogens = sorted(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "N")
    assert len(nitrogens) == 3
    quiet, first, second = nitrogens

    def replica(run_id: str, donor_atom: int) -> list:
        observations = [
            Observation(
                frame=frame,
                interaction=interaction,
                protein_chain="A",
                protein_resseq=4,
                protein_resname="GLU",
                ligand_atoms=(atom,),
                protein_atoms=(0,),
                ligand_chain="B",
                ligand_resseq=1,
                ligand_resname="LIG",
                distance=3.0,
                angle=165.0,
            )
            for interaction, atom in (("HBDonor", donor_atom), ("Cationic", quiet))
            for frame in range(2)
        ]
        return _group_observations(
            FingerprintResult(observations=observations, n_frames=2),
            dict.fromkeys(range(2), coordinates),
            universe,
            TrajectoryInput(
                run_id=run_id,
                topology="x.pdb",
                trajectory="x.xtc",
                ligand_chains=("B",),
                protein_chains=("A",),
                ligand_is_protein=False,
            ),
            Config(),
            coordinates,
            template,
        )

    def tail(order: tuple[tuple[str, int], ...]) -> list[dict]:
        """**本番と同じ統合**（`analysis/merge.py`）を通して行を作る。"""
        merged: dict = {}
        for run_id, atom in order:
            merge_into(merged, replica(run_id, atom))
        groups = drop_shadowed_candidates(list(merged.values()))
        for group in groups:
            for run_id, _atom in order:
                if run_id not in group.series_by_run:
                    group.series_by_run[run_id] = np.zeros(2, dtype=bool)
        ranked = rank_groups(
            groups, Config(), frame_interval_ns=0.01, md_ns_per_run=0.04, frame_verdict="GREEN"
        )
        return rows_for(
            ranked,
            source_mode="smallmol",
            reference_pdb="ref.pdb",
            n_poses=1,
            n_replicas=2,
            row_id="L1",
        )

    forward = tail((("rep0", first), ("rep1", second)))
    backward = tail((("rep1", second), ("rep0", first)))

    def summary(rows: list[dict]) -> set[tuple[str, str, float, int, bool]]:
        found = set()
        for row in rows:
            centre = np.array([float(row[axis]) for axis in "xyz"])
            nearest = min(
                nitrogens, key=lambda index: float(np.linalg.norm(centre - coordinates[index]))
            )
            found.add(
                (
                    str(row["interaction_type"]),
                    str(row["point_definition"]),
                    round(float(row["occupancy"]), 4),
                    int(nearest),
                    "candidate_not_observed" in str(row["flags"] or ""),
                )
            )
        return found

    assert summary(forward) == summary(backward), (
        f"レプリカの順序で出力が変わる\n前: {sorted(summary(forward))}\n後: {sorted(summary(backward))}"
    )
    donors = {
        atom: (occupancy, unobserved)
        for interaction, definition, occupancy, atom, unobserved in summary(forward)
        if interaction == "HBDonor" and definition == "SingleAtomDonor"
    }
    # **観測した 2 つの N は未観測の印を持たない。**
    for atom in (first, second):
        assert atom in donors, f"N{atom} の Donor が無い: {sorted(donors)}"
        assert not donors[atom][1], f"N{atom} に candidate_not_observed が付いている"
        assert donors[atom][0] > 0.0, f"N{atom} の占有率が 0"
    # **真に未観測なのは残りの 1 つだけ。**
    assert quiet in donors and donors[quiet] == (0.0, True), donors


def test_the_run_merge_does_not_forget_a_field() -> None:
    """**合流し忘れたフィールドは「レプリカの順序で出力が変わる」形で現れる。**

    実測で 2 回踏んだ（`point_fdef_flags` を置いて座標 200 件・フラグ 100 件に
    なった件、`point_feature_atoms` を置いて 2 本目の観測原子が未観測として
    残った件）。どちらも「新しいフィールドを足して合流を忘れた」ことが原因
    なので、**フィールドを数え上げて検査する**。

    鍵に入っているフィールド（相手の残基・種・部位・候補の印）は、束ねる相手が
    同じ値を持つので合流は要らない。それ以外は全部、2 本目の寄与が残ること。
    """
    import dataclasses

    import numpy as np

    from kagigata.analysis.groups import FrameRecord, GroupedObservations
    from kagigata.analysis.merge import merge_into

    #: 鍵そのもの（`GroupedObservations.key`）。束ねる相手と必ず同じ値になる。
    keyed = {
        "protein_chain",
        "protein_resseq",
        "protein_resname",
        "protein_icode",
        "interaction",
        "ligand_feature_id",
        "candidate_of",
        # 候補では鍵の一部（`candidate_tag`）、主の行では「最初に出せた値」。
        "point_definition",
        "point_atom_names",
    }

    def blank() -> GroupedObservations:
        return GroupedObservations(
            protein_chain="A",
            protein_resseq=1,
            protein_resname="GLU",
            interaction="HBDonor",
            ligand_feature_id="c1",
        )

    #: フィールドごとの「2 本目だけが持つ値」。型で決める。
    def contribution(name: str, current: Any) -> Any:
        if isinstance(current, dict):
            return {"rep1": np.zeros(2, dtype=bool) if name == "series_by_run" else [1]}
        if isinstance(current, set):
            if name == "strict_frames":
                return {("rep1", 0)}
            if name == "point_feature_atoms":
                return {("Donor", (7,))}
            if name == "ligand_atom_indices":
                return {7}
            return {"ONLY_IN_B"}
        if isinstance(current, list):
            if name == "records":
                return [
                    FrameRecord(
                        run_id="rep1",
                        frame=0,
                        distance_a=3.0,
                        angle_deg=160.0,
                        strict=False,
                        point=None,
                    )
                ]
            if name == "point_fdef_flags":
                return [True]
            if name in ("points", "directions"):
                return [np.array([1.0, 2.0, 3.0])]
            return [1.0]
        if isinstance(current, bool):
            return True
        if isinstance(current, str):
            return "ONLY_IN_B"
        raise AssertionError(f"新しい型のフィールド {name}: 検査の仕方を決めること")

    checked = 0
    for field in dataclasses.fields(GroupedObservations):
        if field.name in keyed:
            continue
        first, second = blank(), blank()
        value = contribution(field.name, getattr(second, field.name))
        setattr(second, field.name, value)
        merged: dict = {}
        merge_into(merged, [first])
        merge_into(merged, [second])
        after = getattr(next(iter(merged.values())), field.name)
        if isinstance(value, dict):
            assert set(value) <= set(after), f"{field.name} を合流していない"
        elif isinstance(value, set):
            assert value <= set(after), f"{field.name} を合流していない"
        elif isinstance(value, list):
            assert len(after) == len(value), f"{field.name} を合流していない"
        else:
            assert after == value, f"{field.name} を合流していない（{after!r}）"
        checked += 1
    assert checked >= 15, f"検査したフィールドが少なすぎる: {checked}"


def test_the_same_group_and_family_is_one_required_point() -> None:
    """**退行テスト。同じ基・同じ族・同じ座標の点が 2 行出ていた。**

    オーナー指摘（2026-12-02）: 「同じファーマコフォアが同じ座標は想定して
    いない。同じ座標で異なる（族）はあり得る」。

    原因は `_point_identity` が**観測原子名**を鍵に入れていたこと。ProLIF が
    返す接触原子は受容体側の残基ごとに違う部分集合になるので、**点は同じ重心
    そのものなのに別の点と判定された**。実測（7JQD の 100 ns）—

        点 1  Tyr109 ↔ Phe7  LumpedHydrophobe (15.330, -1.128, -1.227)
              観測原子 CD1;CD2;CE1;CE2;CG;CZ
        点 2  Phe110 ↔ Phe7  LumpedHydrophobe **同じ座標**・**同じ基**
              観測原子 CD1;CE1;CG

    上限 4 点のうち 1 枠が無駄になり、実質 3 点の条件になっていた。
    """
    from kagigata.exports.kagiana_query import select_points

    def row(rank: int, kind: str, atoms: str, x: float) -> dict:
        return {
            "rank": rank,
            "interaction_id": f"i{rank}",
            "pharmacophore_type": kind,
            "point_from_fdef": True,
            "localized": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "protein_chain": "A",
            "protein_resseq": 100 + rank,
            "protein_resname": "PHE",
            "protein_atoms": "CG",
            # **基は同じ**（対称を畳んだ 1 つの環）。
            "ligand_feature_id": "PHE7.B:CD1+CD2+CE1+CE2+CG+CZ",
            "ligand_atom_names": atoms,
            "interaction_type": "Hydrophobic",
            "binding_mode_id": "pose_0",
            "subsite_index": "0",
            "occupancy": "1.0",
        }

    # 同じ基・同じ族・同じ座標で、観測原子だけが違う 2 行 → **1 点**。
    chosen = select_points(
        [
            row(1, "LumpedHydrophobe", "CD1;CD2;CE1;CE2;CG;CZ", 15.330),
            row(2, "LumpedHydrophobe", "CD1;CE1;CG", 15.330),
        ],
        4,
    )
    assert [r["interaction_id"] for r in chosen] == ["i1"], chosen

    # 同じ基・同じ族で**座標が違っても** 1 点（1 つの基は 2 箇所に置けない）。
    chosen = select_points(
        [
            row(1, "LumpedHydrophobe", "CD1;CD2;CE1;CE2;CG;CZ", 15.330),
            row(2, "LumpedHydrophobe", "CD1;CE1;CG", 7.830),
        ],
        4,
    )
    assert [r["interaction_id"] for r in chosen] == ["i1"], chosen

    # **同じ座標でも族が違えば 2 点**（環重心の LumpedHydrophobe と Aromatic）。
    chosen = select_points(
        [
            row(1, "LumpedHydrophobe", "CD1;CD2;CE1;CE2;CG;CZ", 15.330),
            row(2, "Aromatic", "CD1;CD2;CE1;CE2;CG;CZ", 15.330),
        ],
        4,
    )
    assert [r["interaction_id"] for r in chosen] == ["i1", "i2"], chosen

    # 枠は**次順位の別の基**で埋まる（無駄にしない）。
    other = row(3, "LumpedHydrophobe", "CD2;CE3;CH2", 7.830)
    other["ligand_feature_id"] = "TRP35.B:CD2+CE2+CE3+CH2+CZ2+CZ3"
    chosen = select_points(
        [
            row(1, "LumpedHydrophobe", "CD1;CD2;CE1;CE2;CG;CZ", 15.330),
            row(2, "LumpedHydrophobe", "CD1;CE1;CG", 15.330),
            other,
        ],
        2,
    )
    assert [r["interaction_id"] for r in chosen] == ["i1", "i3"], chosen


# --------------------------------------------------------------------------
# 同じ点かどうかは**座標を決めた定義原子**で決まる（レビュー指摘 [P1]）
# --------------------------------------------------------------------------
def _query_for(smiles: str, pairs: list[tuple[str, int, tuple[int, ...]]], n_frames: int = 12):
    """実 ProLIF 相当の観測から、一覧とクエリまで通す。"""
    from kagigata.analysis.fingerprint import Observation
    from kagigata.exports.kagiana_query import select_points

    harness = _single_ligand_harness(smiles)
    observations = [
        Observation(
            frame=frame,
            interaction=interaction,
            protein_chain="A",
            protein_resseq=resseq,
            protein_resname="PHE",
            ligand_atoms=tuple(atoms),
            protein_atoms=(0,),
            ligand_chain="B",
            ligand_resseq=1,
            ligand_resname="LIG",
            distance=3.5,
            angle=160.0,
        )
        for interaction, resseq, atoms in pairs
        for frame in range(n_frames)
    ]
    rows = _rows_from(observations, n_frames, harness)
    return harness, rows, select_points(rows, 4)


def test_the_same_ring_centre_is_one_point_even_with_different_feature_ids() -> None:
    """**退行テスト。同じ環重心が 2 点出ていた（低分子）。**

    レビュー指摘 [P1]。低分子の `ligand_feature_id` は**接触原子の対称クラス**
    なので、座標を決めた RDKit フィーチャを識別できない。実測（トルエン、
    12 フレーム）— 環の C2 と C4 が別残基と疎水接触すると ID は `c2` / `c4` に
    分かれるが、**どちらも同じ 6 原子から同じ環重心** (−0.675, −0.024, 0.057) を
    出す。クエリに 2 行とも残っていた。
    """
    import numpy as np
    from rdkit import Chem

    molecule = Chem.AddHs(Chem.MolFromSmiles("Cc1ccccc1"))
    ring = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetIsAromatic()]
    assert len(ring) == 6
    _harness, rows, chosen = _query_for(
        "Cc1ccccc1", [("Hydrophobic", 10, (ring[0],)), ("Hydrophobic", 20, (ring[2],))]
    )

    observed = [
        row
        for row in rows
        if row["pharmacophore_type"] == "LumpedHydrophobe" and float(row["occupancy"]) > 0
    ]
    assert len(observed) == 2, "一覧には接触した残基ごとに行が出る"
    assert len({str(row["ligand_feature_id"]) for row in observed}) == 2, "ID は分かれている"
    # **同じ座標・同じ定義原子なので、クエリは 1 点。**
    centres = {tuple(round(float(row[axis]), 3) for axis in "xyz") for row in observed}
    assert len(centres) == 1, f"環重心が 1 つでない: {centres}"
    assert len({str(row["point_atoms"]) for row in observed}) == 1, "定義原子が分かれている"
    assert len(chosen) == 1, [c["interaction_id"] for c in chosen]
    assert str(chosen[0]["pharmacophore_type"]) == "LumpedHydrophobe"
    del np


@pytest.mark.parametrize("swap", [False, True], ids=["相手が固定", "相手が交替"])
def test_two_hydroxyls_that_bind_at_once_stay_two_points(swap: bool) -> None:
    """**退行テスト。同時に成立する 2 つの OH を 1 点に畳んでいた。**

    レビュー指摘 [P1] 2 巡。ヒドロキノンの 2 つの OH は **5.49 Å 離れて 12/12
    フレーム同時に**別の相手と H 結合するのに:

    1. 対称クラスが同じ（`c0`）なので `ligand_feature_id` で畳むと 1 点になった。
    2. 定義原子を**群に 1 つの集合**として持たせ、それを全サブサイトの行に
       書いていたので、**接触相手が入れ替わる**と 4 行とも `O1|O2` になり、
       やはり 1 点に潰れた。

    定義原子を**点ごと**に持てば、相手が固定でも交替でも出力は同じ 2 点になる。
    """
    import numpy as np
    from rdkit import Chem

    molecule = Chem.AddHs(Chem.MolFromSmiles("Oc1ccc(O)cc1"))
    oxygens = sorted(atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "O")
    assert len(oxygens) == 2
    pairs = [("HBAcceptor", 10, (oxygens[0],)), ("HBAcceptor", 20, (oxygens[1],))]
    if swap:
        # 同じ 2 つの O が、相手残基を入れ替えながら同時に成立する。
        pairs += [("HBAcceptor", 20, (oxygens[0],)), ("HBAcceptor", 10, (oxygens[1],))]
    harness, rows, chosen = _query_for("Oc1ccc(O)cc1", pairs)
    coordinates = harness[1]
    gap = float(np.linalg.norm(coordinates[oxygens[0]] - coordinates[oxygens[1]]))
    assert gap > 5.0, f"2 つの O が近すぎて検査にならない: {gap}"

    acceptors = [
        row
        for row in rows
        if row["pharmacophore_type"] == "Acceptor" and float(row["occupancy"]) > 0
    ]
    assert len(acceptors) == (4 if swap else 2), acceptors
    assert len({str(row["ligand_feature_id"]) for row in acceptors}) == 1, (
        "対称クラスは同じはず（この検査の前提）"
    )
    # **行ごとに 1 つの定義原子**（`O1|O2` のような混ざり方をしない）。
    labels = {str(row["point_atoms"]) for row in acceptors}
    assert len(labels) == 2, f"定義原子が分かれていない: {labels}"
    assert all("|" not in label for label in labels), f"群のラベルを書いている: {labels}"
    # **2 点とも出る。**
    assert len(chosen) == 2, [c["interaction_id"] for c in chosen]
    for oxygen in oxygens:
        nearest = min(
            float(
                np.linalg.norm(np.array([float(c[axis]) for axis in "xyz"]) - coordinates[oxygen])
            )
            for c in chosen
        )
        assert nearest < 0.01, f"O{oxygen} の上に点が無い（{nearest:.3f} Å）"


def test_a_point_that_is_not_from_the_fdef_has_no_defining_atoms() -> None:
    """**退行テスト。fdef 由来でない点に定義原子のラベルを付けていた。**

    `point_atoms` は「**その座標を決めた fdef フィーチャの**定義原子」である。
    fdef に当たらなかった点にはそれが存在しないので、接触原子をそこに書いては
    いけない — 空でなくなると `_point_identity` が従来の `(基, 族)` への退避を
    やめるので、**同じ点かの判定が変わる**。

    実測（ラベルを点ごとに持たせるとき、`point_fdef_flags` と同じ条件を落として
    無条件に積んだ）— 本番 100 ns の 7JQD で `MET28.B` の SD への疎水接触など
    5 行の `point_atoms` が空から `SD` になり、barnase では 11 行に値が入って
    **クエリの 4 点目が Acceptor から別の Hydrophobe に入れ替わった**。

    チオエーテルの S は RDKit の `BaseFeatures` に疎水フィーチャが無いので
    （メチオニンの SD と同じ形）、ここで同じ状態を作れる。
    """
    from rdkit import Chem

    molecule = Chem.AddHs(Chem.MolFromSmiles("CSC"))
    sulphur = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "S"]
    carbons = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetSymbol() == "C"]
    assert len(sulphur) == 1 and len(carbons) == 2
    _harness, rows, chosen = _query_for(
        "CSC",
        [("Hydrophobic", 10, (carbons[0],)), ("Hydrophobic", 20, (sulphur[0],))],
    )

    live = {str(row["ligand_feature_id"]): row for row in rows if float(row["occupancy"]) > 0}
    assert len(live) == 2, sorted(live)
    backed = [row for row in live.values() if str(row["point_from_fdef"]) == "True"]
    bare = [row for row in live.values() if str(row["point_from_fdef"]) != "True"]
    assert len(backed) == 1 and len(bare) == 1, [
        (r["ligand_feature_id"], r["point_from_fdef"]) for r in live.values()
    ]
    # **fdef に当たった炭素にはラベルが付く。**
    assert str(backed[0]["point_atoms"]), backed[0]
    # **当たらなかった S は空のまま。**
    assert str(bare[0]["point_atoms"]) == "", f"接触原子を書いている: {bare[0]['point_atoms']!r}"
    # 検索点になるのは fdef 由来の 1 点だけ（従来どおり）。
    assert len(chosen) == 1, [c["interaction_id"] for c in chosen]
    assert str(chosen[0]["point_from_fdef"]) == "True"


def _acceptor_row(
    rank: int,
    resseq: int,
    x: float,
    point_atoms: str,
    *,
    per_run: Any = None,
    kind: str = "Acceptor",
    interaction: str = "HBAcceptor",
    feature: str = "LIG1.B:OH",
) -> dict[str, Any]:
    """合成の出力行（同じリガンド残基・同じ族。座標と定義原子だけを変える）。"""
    row: dict[str, Any] = {
        "rank": rank,
        "interaction_id": f"i{rank}",
        "pharmacophore_type": kind,
        "point_from_fdef": True,
        "localized": True,
        "x": x,
        "y": 0.0,
        "z": 0.0,
        "r68": 0.5,
        "protein_chain": "A",
        "protein_resseq": resseq,
        "protein_icode": "",
        "protein_resname": "SER",
        "protein_atoms": "OG",
        "ligand_feature_id": feature,
        "ligand_atom_names": "O",
        "ligand_chain": "B",
        "ligand_resseq": 1,
        "ligand_icode": "",
        "ligand_resname": "LIG",
        "point_atoms": point_atoms,
        "interaction_type": interaction,
        "binding_mode_id": "pose_0",
        "subsite_index": "0",
        "occupancy": "1.0",
    }
    if per_run is not None:
        row["occupancy_per_run"] = per_run
    return row


def _complete(records: list[dict[str, Any]], n_frames: int) -> list[dict[str, Any]]:
    """合成記録を**実際の `frames.parquet` と同じ形**にする。

    `io/frames.frame_rows` は、観測のあった行のほかに**解析した全フレーム**に
    `present=False` の行を書く。それが無いフィクスチャは、記録の欠落の検査
    （run 内で解析フレームを覆っているか）から見ると「欠けている」ので、
    **製品が正しくても落ちる／壊れていても通る**どちらにも転ぶ。

    実測でそれを踏んだ: 0.90 Å 動いたピリダジンの入力を書き出し経路に通すと、
    成立しないフレームの行が無いために未検証になった（実際の成果物では
    検証済み・18/18）。フィクスチャは記録の形を真似る。
    """
    seen = {
        (str(record.get("ligand_feature_id")), str(record.get("run_id")), int(record["frame"]))
        for record in records
    }
    contacts = {
        (
            str(record.get("ligand_feature_id")),
            str(record.get("run_id")),
            int(record.get("protein_resseq")),
            str(record.get("interaction_type")),
        )
        for record in records
    }
    filled = list(records)
    for feature, run, resseq, interaction in sorted(contacts):
        for frame in range(n_frames):
            if (feature, run, frame) in seen:
                continue
            filled.append(
                _frame_record(
                    frame,
                    resseq,
                    99.0,
                    run_id=run,
                    interaction=interaction,
                    feature=feature,
                    atoms="",
                    present=False,
                )
            )
    return filled


def _frame_record(
    frame: int,
    resseq: int,
    x: float,
    *,
    run_id: str = "rep0",
    interaction: str = "HBAcceptor",
    feature: str = "LIG1.B:OH",
    atoms: str = "O",
    contact: str = "",
    present: bool = True,
) -> dict[str, Any]:
    """合成のフレーム記録（`frames.parquet` の 1 行）。

    `atoms` は**その座標を決めた fdef フィーチャの定義原子**（記録の
    `point_atoms`）。「同じ点か」はこれで決まるので（同じ原子は同時に 2 箇所に
    居られない）、フィクスチャもここを持つ。`contact` は ProLIF が返した
    接触原子で、**別の量**である（省略すると `atoms` と同じにする）。
    `present=False` の行は「解析したが成立しなかった」で、記録の欠落の検出に使う。
    """
    return {
        "run_id": run_id,
        "frame": frame,
        "binding_mode_id": "pose_0",
        "protein_chain": "A",
        "protein_resseq": resseq,
        "protein_icode": "",
        "protein_resname": "SER",
        "interaction_type": interaction,
        "ligand_feature_id": feature,
        "present": present,
        "strict": False,
        "distance_a": 3.0,
        "angle_deg": 160.0,
        "protein_atoms": "OG",
        # 接触原子（ProLIF が返したもの）と、**座標を決めた定義原子**は別の量。
        # 「同じ点か」の判定は後者に依る。
        "ligand_atoms": contact or atoms,
        "point_atoms": atoms,
        "x": x,
        "y": 0.0,
        "z": 0.0,
    }


@pytest.mark.parametrize(
    ("atoms_a", "atoms_b", "frames_a", "frames_b", "expected"),
    [
        # **別の酸素**が毎フレーム両方の座標に居た（反転）。両方を同時に満たせる。
        ("O1", "O2", range(12), range(12), 2),
        # 別の酸素で、**一度も一緒に成立していない**（リガンドが動いた）。
        # 一緒に観測できないなら原子が決める = 別の酸素なので 2 点（共起 0）。
        ("O1", "O2", range(0, 6), range(6, 12), 2),
        # **同じ酸素**が時系列で 2 箇所を行き来しただけ。1 点。
        ("O1", "O1", range(0, 6), range(6, 12), 1),
        # **同じ酸素**が同じフレームに 2 箇所で記録されている（同じフィーチャが
        # 両方の許容幅に入る場合。トルエンの同じ環への別面の接触）。1 点。
        ("O1", "O1", range(12), range(12), 1),
    ],
    ids=["別の原子で同時", "別の原子で同時でない", "同じ原子が行き来", "同じ原子で同時"],
)
def test_two_coordinates_are_two_points_only_if_another_atom_supported_them(
    atoms_a: str, atoms_b: str, frames_a: Any, frames_b: Any, expected: int
) -> None:
    """**退行テスト。別々の 2 座標をクエリで 1 点にまとめていた。**

    レビュー指摘 [P1] 2 巡。`O1|O2` は「この座標を O1 **または** O2 が担った」
    という履歴であって、座標の同一性ではない。実測（ヒドロキノンに対する 2 つの
    供与体を固定し、リガンドを 180° 反転させて O1 と O2 の位置を交替させた
    12 フレーム）— ProLIF は **5.53 Å 離れた両位置**に毎フレーム別々の酸素の
    H 結合を検出し、一覧にも占有率 100% の行が 2 本出るのに、`point_atoms` が
    どちらも `O1|O2` なので同一と判定し、上限 4 に空きがあるのにクエリが
    1 点になった。

    **履歴の定義数とフレームの重なりでは決まらない**（2 巡目の指摘）。同じ
    フレームに 2 つの接触があっても、**別の原子を使ったとは限らない**。
    記録は実原子を持っているので、それで判定する。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    far = 5.53
    # 行の `point_atoms` は**そのサブサイトが持つ定義**。記録と揃える。
    rows = [
        _acceptor_row(1, 9, 0.0, atoms_a),
        _acceptor_row(2, 10, far, atoms_b),
    ]
    records = [_frame_record(frame, 9, 0.0, atoms=atoms_a) for frame in frames_a]
    records += [_frame_record(frame, 10, far, atoms=atoms_b) for frame in frames_b]
    table = cooccurrence_from_records(records, "pose_0")
    chosen = select_points(rows, 4, table)
    assert len(chosen) == expected, [(c["interaction_id"], c["x"]) for c in chosen]
    if expected == 2:
        assert {round(float(c["x"]), 2) for c in chosen} == {0.0, far}


def test_a_later_contact_at_the_same_coordinate_is_used_before_folding() -> None:
    """**退行テスト。部分的な証拠で畳み、あとから見直していなかった。**

    レビュー指摘 [P1]。実測（12 フレームでリガンドを交互に 180° 反転。ProLIF は
    左側で A9 との H 結合をフレーム 0〜7、右側で A11 との H 結合を 8〜11、
    **再び左側で A10 との H 結合をフレーム 8 と 10** に検出。したがって 8 と 10 で
    左右の別々の酸素が同時に結合している）— A9 と A11 を比べた時点では共通
    フレームが無く、両行の `point_atoms=O1|O2` を根拠に統合し、**あとから A10 を
    読んでもその統合は見直されなかった**。一覧には 3 接触すべてが残るのに、
    上限 4 のクエリは左 1 点だけになった（正しくは左右 2 点・共起 2/12）。

    **鍵の全行から割り当てを 1 回作ってから**判定する。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    left, right = 0.0, 5.53
    label = "O1|O2"
    rows = [
        _acceptor_row(1, 9, left, label),
        _acceptor_row(2, 11, right, label),
        _acceptor_row(3, 10, left, label),
    ]
    records = [
        _frame_record(frame, 9, left, atoms="O1" if frame % 2 == 0 else "O2") for frame in range(8)
    ]
    records += [
        _frame_record(frame, 11, right, atoms="O2" if frame % 2 == 0 else "O1")
        for frame in range(8, 12)
    ]
    # **後から読む接触**。フレーム 8 と 10 で左側を支持する。
    records += [_frame_record(frame, 10, left, atoms="O1") for frame in (8, 10)]
    report: dict[str, Any] = {}
    chosen = select_points(
        rows,
        4,
        cooccurrence_from_records(_complete(records, 12), "pose_0", frames_by_run={"rep0": 12}),
        report=report,
    )
    assert [round(float(row["x"]), 3) for row in chosen] == [left, right], chosen
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    # 左右が同時に成立したのはフレーム 8 と 10。
    assert support["n_frames_all_points"] == 2, support


def test_alternating_contacts_on_nearby_atoms_do_not_cooccur() -> None:
    """**退行テスト。一度も同時に結合していない 2 点を共起 12/12 と報告した。**

    レビュー指摘 [P1]。同一性の判定だけ「近い方の座標」に直し、**共起の集計は
    半径だけで足し続けていた**。実測（1.318 Å 離れたピリダジンの N1・N2 に
    同じ残基 A9 の供与体を交互に向ける。偶数フレームは N1 だけ、奇数は N2 だけ。
    各 6 回で同時成立は 0/12。`r68=0` なので集計半径は既定 1.5 Å）—
    一覧とクエリは正しく 2 点なのに、`cooccurrence_verified=true`・
    `n_frames_all_points=12` と報告した（相手側の記録が両方の点に入った）。

    記録は**定義原子と座標で対応する点に割り当てる**。割り当ては同一性と共起で
    同じものを使う。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    gap = 1.318
    rows = [
        _acceptor_row(1, 9, 0.0, "N1"),
        _acceptor_row(2, 9, gap, "N2"),
    ]
    rows[1]["interaction_id"] = "i2"
    for row in rows:
        row["r68"] = 0.0
        row["r90"] = 0.0
    # **交互**: 偶数フレームは N1 の座標、奇数は N2 の座標。
    records = [
        _frame_record(
            frame, 9, 0.0 if frame % 2 == 0 else gap, atoms="N1" if frame % 2 == 0 else "N2"
        )
        for frame in range(12)
    ]
    report: dict[str, Any] = {}
    chosen = select_points(
        rows,
        4,
        cooccurrence_from_records(_complete(records, 12), "pose_0", frames_by_run={"rep0": 12}),
        report=report,
    )
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, gap], chosen
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    # **一度も同時に成立していない。**
    assert support["n_frames_all_points"] == 0, support

    # 対照: 別々の供与体が同時に結合するなら 12/12。
    both = [_frame_record(frame, 9, 0.0, atoms="N1", feature="LIG1.B:N1") for frame in range(12)]
    both += [_frame_record(frame, 10, gap, atoms="N2", feature="LIG1.B:N2") for frame in range(12)]
    pair = [
        _acceptor_row(1, 9, 0.0, "N1", feature="LIG1.B:N1"),
        _acceptor_row(2, 10, gap, "N2", feature="LIG1.B:N2"),
    ]
    for row in pair:
        row["r68"] = 0.0
        row["r90"] = 0.0
    paired: dict[str, Any] = {}
    select_points(
        pair,
        4,
        cooccurrence_from_records(both, "pose_0", frames_by_run={"rep0": 12}),
        report=paired,
    )
    assert paired["cooccurrence_support"]["n_frames_all_points"] == 12, paired


def test_an_old_single_atom_definition_is_recovered_from_the_contact_atom() -> None:
    """**退行テスト。解析版 33 の成果物から O2 の点が消えていた。**

    レビュー指摘 [P2]。版 33 の CSV には `point_atoms` 列が無いので
    `same_definition` が `None` を返し、2 行を同じ点に畳んでいた。実測（全 12
    フレームで A9 は O1、A10 は O2 に H 結合。旧 CSV の 2 行は
    `point_definition=SingleAtomAcceptor`、`ligand_atom_names` は O1 と O2、
    中心間 5.53 Å。元のクエリは 2 点）— `report --query` が O1 の 1 点だけに
    なった。

    **単原子の定義なら、座標を決めた原子は接触原子そのもの**なので、
    接触原子が 1 個に決まっている行では定義を復元できる。
    """
    from kagigata.exports.kagiana_query import select_points

    far = 5.53
    rows = [
        _acceptor_row(1, 9, 0.0, "", feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "", feature="LIG1.B:O2"),
    ]
    # **版 33 の形**: `point_atoms` は空、定義名と接触原子名が入っている。
    for row, atom in zip(rows, ("O1", "O2"), strict=True):
        row["point_definition"] = "SingleAtomAcceptor"
        row["ligand_atom_names"] = atom
    chosen = select_points(rows, 4)
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, far], chosen

    # 対照: 複数原子の定義（環）では復元しない（接触原子は部分集合になり得る）。
    rings = [
        _acceptor_row(1, 9, 0.0, "", kind="LumpedHydrophobe", interaction="Hydrophobic"),
        _acceptor_row(2, 10, far, "", kind="LumpedHydrophobe", interaction="Hydrophobic"),
    ]
    for row, atoms in zip(rings, ("CD1;CD2;CG", "CE1;CE2;CZ"), strict=True):
        row["point_definition"] = "RH6_6"
        row["ligand_atom_names"] = atoms
    assert len(select_points(rings, 4)) == 1, "環の定義を接触原子から復元してはいけない"


@pytest.mark.parametrize(
    ("late_centre", "late_frames", "expected"),
    [
        # 畳んだ接触の**平均**は半径内（1.30 Å）だが、O2 が成立するフレームの
        # **実座標**は半径外（1.75 Å）→ 共起 0。
        (1.30, 1.75, 0),
        # 逆: 平均は半径外（1.80 Å）だが、そのフレームの実座標は半径内（1.20 Å）
        # → 共起 2。
        (1.80, 1.20, 2),
    ],
    ids=["平均は内・実座標は外", "平均は外・実座標は内"],
)
def test_the_frames_of_a_folded_contact_are_matched_one_by_one(
    late_centre: float, late_frames: float, expected: int
) -> None:
    """**退行テスト。畳んだ接触のフレームを平均位置で丸ごと採否していた。**

    レビュー指摘 [P1]。実測（ハイドロキノン 18 フレーム。クエリは O1 と O2 の
    2 座標。O2 の H 結合はフレーム 14・15 だけ）—

    | 畳んだ接触の平均 | フレーム 14・15 の実座標 | 正しい共起 | 修正前 |
    |---|---|---|---|
    | 1.30 Å（半径内） | **1.75 Å（半径外）** | 0/18 | **2/18** |
    | 1.80 Å（半径外） | **1.20 Å（半径内）** | 2/18 | **0/18** |

    採用した中心と半径に対して、**各フレームの実座標**で個別に照合する。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    radius = 1.50
    far = 5.53
    rows = [
        # 採用される O1（前半を支持）。
        _acceptor_row(1, 9, 0.0, "O1", feature="LIG1.B:O1"),
        # O2（フレーム 14・15 だけ）。
        _acceptor_row(2, 11, far, "O2", feature="LIG1.B:O2"),
        # **畳まれる O1 の 2 本目**（後半を支持）。中心は `late_centre`。
        _acceptor_row(3, 10, late_centre, "O1", feature="LIG1.B:O1b"),
    ]
    for row in rows:
        row["r68"] = radius
    records = [_frame_record(frame, 9, 0.0, atoms="O1", feature="LIG1.B:O1") for frame in range(14)]
    # 後半の接触。フレーム 14・15 の実座標だけ `late_frames`、ほかは平均の位置。
    records += [
        _frame_record(
            frame,
            10,
            late_frames if frame in (14, 15) else late_centre,
            atoms="O1",
            feature="LIG1.B:O1b",
        )
        for frame in range(14, 18)
    ]
    records += [
        _frame_record(frame, 11, far, atoms="O2", feature="LIG1.B:O2") for frame in (14, 15)
    ]
    report: dict[str, Any] = {}
    chosen = select_points(
        rows,
        4,
        cooccurrence_from_records(_complete(records, 18), "pose_0", frames_by_run={"rep0": 18}),
        report=report,
    )
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, far], chosen
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    assert support["n_frames_all_points"] == expected, support


def test_an_old_donor_definition_is_recovered_from_the_heavy_atom() -> None:
    """**退行テスト。旧形式のドナーで 2 点のうち 1 点が消えていた。**

    レビュー指摘 [P2]。実測（解析版 33 が出した成果物。ハイドロキノンの 2 つの
    OH が別々の受容体に全 12 フレームで H 結合し、`SingleAtomDonor` は O1 と O2 に
    各 1 個、5.53 Å 離れている。CSV の `ligand_atom_names` は ProLIF の接触原子
    なので **`H8;O1` と `H11;O2`**）— 「原子が 1 個」を満たさないので定義を
    復元できず、O2 の点が消えた（元のクエリは 2 点・共起 12/12）。

    **座標を決めるのは供与重原子**なので、水素を除いてから数える。
    """
    from kagigata.exports.kagiana_query import select_points

    far = 5.53
    rows = [
        _acceptor_row(1, 9, 0.0, "", kind="Donor", interaction="HBDonor"),
        _acceptor_row(2, 10, far, "", kind="Donor", interaction="HBDonor"),
    ]
    for row, atoms in zip(rows, ("H8;O1", "H11;O2"), strict=True):
        row["point_definition"] = "SingleAtomDonor"
        row["ligand_atom_names"] = atoms
    chosen = select_points(rows, 4)
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, far], chosen

    # 対照: 水素を除いても重原子が 2 個なら復元しない（どちらが点を決めたか
    # 分からない）。
    pair = [
        _acceptor_row(1, 9, 0.0, "", kind="Donor", interaction="HBDonor"),
        _acceptor_row(2, 10, far, "", kind="Donor", interaction="HBDonor"),
    ]
    for row in pair:
        row["point_definition"] = "SingleAtomDonor"
        row["ligand_atom_names"] = "H8;N1;O1"
    assert len(select_points(pair, 4)) == 1, "重原子が 2 個なら復元してはいけない"


def test_an_old_coverage_record_keeps_each_run_with_its_own_pose() -> None:
    """**退行テスト。旧形式の成果物で分母を失っていた。**

    レビュー指摘 [P2] 2 巡。(1) 旧 `frames_coverage.json`（`runs_by_mode` を
    持たない）の全 run を**全ポーズに割り当てていた**ので、2 ポーズ各 12 フレーム
    の再出力が両ポーズとも 12/24 になった。(2) 次に記録から所属を復元して
    **確定できない run を落としたら**、後段が残った記録から分母を作り直し、
    誤った値を検証済みと報告した（1 本の run に矛盾したポーズ名が付いた成果物で
    `pose_0` が 13/13、記録を丸ごと欠損させた対照では `n_frames_analysed` が 0）。

    **行は記録が欠けても残る。** そのポーズの行が名指す run（`occupancy_per_run`）
    に全 run の宣言を当てれば、分母を失わず、別ポーズの run も入らない。
    """
    from kagigata.exports.kagiana_query import _declared_for

    flat = {"p0/rep_0": 12, "p1/rep_0": 12, "other/rep_0": 12}

    def rows_of(run: str) -> list[dict[str, Any]]:
        return [_acceptor_row(1, 9, 0.0, "O1", per_run={run: 1.0})]

    # **各ポーズに自身の run だけ。**
    assert _declared_for("pose_0", rows_of("p0/rep_0"), None, flat) == {"p0/rep_0": 12}
    assert _declared_for("pose_1", rows_of("p1/rep_0"), None, flat) == {"p1/rep_0": 12}
    # **記録が丸ごと欠けていても、行と宣言から分母は分かる。**
    assert _declared_for("pose_0", rows_of("p0/rep_0"), None, flat)["p0/rep_0"] == 12
    # 新形式の宣言があればそれが勝つ。
    assert _declared_for("pose_0", rows_of("p0/rep_0"), {"pose_0": {"p0/rep_0": 7}}, flat) == {
        "p0/rep_0": 7
    }
    # 時間ブロックの軸（`<run>:block<N>`）でも実 run に畳んで照合する。
    blocks = [_acceptor_row(1, 9, 0.0, "O1", per_run={"p0/rep_0:block0": 1.0})]
    assert _declared_for("pose_0", blocks, None, flat) == {"p0/rep_0": 12}


def test_a_record_is_matched_among_the_points_that_share_its_definition() -> None:
    """**退行テスト。定義が一致する候補が複数あると、定義の違う点に入れていた。**

    レビュー指摘 [P1]。実測（1,2,3-トリアジン。3 個の窒素すべてが別々の供与体と
    全 18 フレームで同時に H 結合。リガンドが交互に 180° 反転するので左右の点を
    担う原子は `N1|N3`、中央は常に `N2`。後半 6 フレームは 0.90 Å 平行移動し、
    各点を担う窒素は対応する中心から許容半径 1.50 Å の中）— 片端の窒素の記録に
    一致する候補は左右の 2 点なのに、**全点から最近傍**を選んだので、移動後に
    0.45 Å まで近づいた**中央の点**へ割り当てた。共起 18/18 が 12/18 になった。

    候補が複数なら**その候補の中で**距離と半径を比べる。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    # 左 0.0、中央 1.40、右 2.80。移動は +0.90（中央は左から 0.45 の位置へ）。
    left, middle, right, shift = 0.0, 1.40, 2.80, 0.90
    ends = "N1|N3"
    rows = [
        _acceptor_row(1, 9, left, ends, feature="LIG1.B:L"),
        _acceptor_row(2, 10, middle, "N2", feature="LIG1.B:M"),
        _acceptor_row(3, 11, right, ends, feature="LIG1.B:R"),
    ]
    for row in rows:
        row["r68"] = 1.50
    records: list[dict[str, Any]] = []
    for frame in range(18):
        move = shift if frame >= 12 else 0.0
        # 反転するので、左右を担う窒素は N1 と N3 が入れ替わる。
        here = "N1" if frame % 2 == 0 else "N3"
        there = "N3" if frame % 2 == 0 else "N1"
        records += [
            _frame_record(frame, 9, left + move, atoms=here, feature="LIG1.B:L"),
            _frame_record(frame, 10, middle + move, atoms="N2", feature="LIG1.B:M"),
            _frame_record(frame, 11, right + move, atoms=there, feature="LIG1.B:R"),
        ]
    report: dict[str, Any] = {}
    chosen = select_points(
        rows,
        4,
        cooccurrence_from_records(_complete(records, 18), "pose_0", frames_by_run={"rep0": 18}),
        report=report,
    )
    assert [round(float(row["x"]), 2) for row in chosen] == [left, middle, right], chosen
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    # **3 点が 18 フレームすべてで同時成立。**
    assert support["n_frames_all_points"] == 18, support


def test_a_conflict_and_a_real_gap_on_one_run_are_both_reported() -> None:
    """**退行テスト。診断文が実際の欠損を否定していた。**

    レビュー指摘 [P3] 2 巡目。実測（形式 8 の各 12 フレームの成果物で、
    `L1/pose_1/rep_0` のフレーム 0 の A9 の行を `pose_0` にも複製し、**同じ run の
    フレーム 11 の全行を削除**した。宣言は 12 のまま。Parquet を両ポーズ合わせて
    読んでも、この run にある番号は 0〜10 だけ）— ポーズ名の矛盾に続けて
    「**フレームが欠けているのではない**」と表示した。

    `runs_with_gaps` が矛盾した run の網羅性検査を飛ばしていたので、欠損の
    有無を断定できないのに断定していた。**全ポーズを合わせた記録**と宣言を
    照合すれば区別できる。
    """
    import tempfile
    from pathlib import Path

    from kagigata.exports.kagiana_query import write_queries_per_mode

    far = 5.53
    run = "L1/pose_1/rep_0"
    rows = [
        _acceptor_row(1, 9, 0.0, "O1", per_run={run: 1.0}, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", per_run={run: 1.0}, feature="LIG1.B:O2"),
    ]
    records: list[dict[str, Any]] = []
    for resseq, place, atoms, feature in (
        (9, 0.0, "O1", "LIG1.B:O1"),
        (10, far, "O2", "LIG1.B:O2"),
    ):
        records += [
            _frame_record(frame, resseq, place, run_id=run, atoms=atoms, feature=feature)
            # **フレーム 11 を削除する。**
            for frame in range(11)
        ]
    for record in records:
        record["binding_mode_id"] = "pose_1"
    # **A9 のフレーム 0 を、同じ run 名で `pose_0` にも複製する。**
    duplicate = dict(records[0])
    duplicate["binding_mode_id"] = "pose_0"
    records.append(duplicate)

    with tempfile.TemporaryDirectory() as directory:
        written = write_queries_per_mode(
            Path(directory), {1: rows}, top_k=4, records=records, frames_by_run={run: 12}
        )
    entry = written[0]
    note = str(entry["cooccurrence_note"])
    assert entry["cooccurrence_verified"] is False, entry
    # **断定しない。**
    assert "欠けているのではない" not in note, note
    # 矛盾は run 名と両ポーズ名で、欠損は接触名で言う。
    assert run in note and "pose_0" in note and "pose_1" in note, note
    assert "フレーム記録に無い" in note, note
    assert sorted(entry["cooccurrence"].get("missing_points") or []) == [
        f"i1@{run}",
        f"i2@{run}",
    ], entry["cooccurrence"]
    assert entry["cooccurrence"]["n_frames_all_points"] is None, entry["cooccurrence"]
    # 解析数の宣言は保つ。
    assert entry["cooccurrence"]["per_run"][run]["n_frames_analysed"] == 12, entry["cooccurrence"]


def test_a_contradictory_pose_name_is_explained_as_such() -> None:
    """**退行テスト。所属の矛盾を「フレーム記録に無い」と説明していた。**

    レビュー指摘 [P3]。実測（形式 8 の 2 ポーズ各 12 フレームの成果物で、
    `pose_1` の A9・A10 の記録をすべて残したまま、A9 のフレーム 0 の 1 行だけを
    同じ run 名で `pose_0` にも複製した）— 共起を未検証・`null` にするのは正しい
    が、`cooccurrence_note` は A9 と A10 の「**2 件がフレーム記録に無い**」と
    説明した。両接触とも 12 フレームそろっていて、原因は同じ run に 2 種類の
    `binding_mode_id` が付いていることである。

    矛盾した run 名と**両方のポーズ名**を伝え、実際の欠落と区別する。
    """
    import tempfile
    from pathlib import Path

    from kagigata.exports.kagiana_query import write_queries_per_mode

    far = 5.53
    per_run = {"p1/rep_0": 1.0}
    rows = [
        _acceptor_row(1, 9, 0.0, "O1", per_run=per_run, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", per_run=per_run, feature="LIG1.B:O2"),
    ]
    records: list[dict[str, Any]] = []
    for resseq, place, atoms, feature in (
        (9, 0.0, "O1", "LIG1.B:O1"),
        (10, far, "O2", "LIG1.B:O2"),
    ):
        records += [
            _frame_record(frame, resseq, place, run_id="p1/rep_0", atoms=atoms, feature=feature)
            for frame in range(12)
        ]
    for record in records:
        record["binding_mode_id"] = "pose_1"
    # **A9 のフレーム 0 を、同じ run 名で `pose_0` にも複製する。**
    duplicate = dict(records[0])
    duplicate["binding_mode_id"] = "pose_0"
    records.append(duplicate)

    with tempfile.TemporaryDirectory() as directory:
        written = write_queries_per_mode(
            Path(directory),
            {1: rows},
            top_k=4,
            records=records,
            frames_by_run={"p1/rep_0": 12},
        )
    entry = written[0]
    assert entry["cooccurrence_verified"] is False, entry
    note = str(entry["cooccurrence_note"])
    # **「フレーム記録に無い」とは言わない。**
    assert "フレーム記録に無い" not in note, note
    # run 名と両方のポーズ名を言う。
    assert "p1/rep_0" in note and "pose_0" in note and "pose_1" in note, note
    assert entry["cooccurrence"]["n_frames_all_points"] is None, entry["cooccurrence"]


def test_a_moved_ligand_keeps_each_record_with_its_own_atom() -> None:
    """**退行テスト。動いたリガンドの記録が別の原子の点に入っていた。**

    レビュー指摘 [P1]。再割り当てを**距離だけ**で決めていた。実測（18 フレーム
    すべてで N1 と N2 がそれぞれ別の供与体と同時に結合。フレーム 0〜11 の供与体は
    A9・A10、12〜17 は A11・A12。後半 6 フレームはリガンドを N1 から N2 の向きに
    0.90 Å 移した。後半も各原子は自分のクエリ中心から 0.90 Å で、許容半径
    1.50 Å の中）— 統合後の再割り当てで後半の N1 が **N2 側の中心から 0.418 Å**
    になり、距離だけを見たので N1 の接触が N2 に入った。共起は 18/18 のはずが
    12/18 になった。

    **定義原子が一意なら、それで対応を決める。** 距離はそのあと、その座標自身の
    半径との検査に使う。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    gap = 1.318
    shift = 0.90
    rows = [
        _acceptor_row(1, 9, 0.0, "N1", feature="LIG1.B:N1"),
        _acceptor_row(2, 10, gap, "N2", feature="LIG1.B:N2"),
        # 後半の接触（別の供与体）。同じ定義原子を担う 2 本目。
        _acceptor_row(3, 11, shift, "N1", feature="LIG1.B:N1b"),
        _acceptor_row(4, 12, gap + shift, "N2", feature="LIG1.B:N2b"),
    ]
    for row in rows:
        row["r68"] = 1.50
    records = [_frame_record(frame, 9, 0.0, atoms="N1", feature="LIG1.B:N1") for frame in range(12)]
    records += [
        _frame_record(frame, 10, gap, atoms="N2", feature="LIG1.B:N2") for frame in range(12)
    ]
    # 後半はリガンドが 0.90 Å 動いた位置で成立する。
    records += [
        _frame_record(frame, 11, shift, atoms="N1", feature="LIG1.B:N1b") for frame in range(12, 18)
    ]
    records += [
        _frame_record(frame, 12, gap + shift, atoms="N2", feature="LIG1.B:N2b")
        for frame in range(12, 18)
    ]
    report: dict[str, Any] = {}
    chosen = select_points(
        rows,
        4,
        cooccurrence_from_records(_complete(records, 18), "pose_0", frames_by_run={"rep0": 18}),
        report=report,
    )
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, gap], chosen
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    # **18 フレームすべてで両点が同時成立。**
    assert support["n_frames_all_points"] == 18, support


def test_a_replica_without_contacts_stays_in_the_denominator() -> None:
    """**退行テスト。接触が 0 回だったレプリカを分母から落としていた。**

    レビュー指摘 [P1]。ポーズへの所属判定に「**この接触を観測した run**」
    （占有率が正）を使っていたので、正常なレプリカが除かれた。実測（同一ポーズの
    2 レプリカ各 12 フレーム。`rep0` で 2 点が 12 回同時結合、相手を離した
    `rep1` では 0 回。CSV は `occupancy_per_run={'rep0':1.0,'rep1':0.0}`、
    形式 8 の coverage は両方に 12 を宣言、Parquet にも `rep1` の両接触の
    フレーム 0〜11 が `present=false` で残っている）— `per_run` から `rep1` が
    落ちて「検証済み・12/12」になった。正しくは各 12/12 と 0/12、
    ポーズ全体で 12/24。

    「このポーズの run はどれか」と「この接触を観測した run はどれか」は
    **別の問い**である。
    """
    import tempfile
    from pathlib import Path

    from kagigata.exports.kagiana_query import _declared_for, write_queries_per_mode

    far = 5.53
    per_run = {"rep0": 1.0, "rep1": 0.0}
    rows = [
        _acceptor_row(1, 9, 0.0, "O1", per_run=per_run, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", per_run=per_run, feature="LIG1.B:O2"),
    ]
    declared = _declared_for("pose_0", rows, None, {"rep0": 12, "rep1": 12})
    assert declared == {"rep0": 12, "rep1": 12}, declared

    # **書き出し経路の数字まで見る。** レビューが測るのはこちらである。
    records: list[dict[str, Any]] = []
    for resseq, place, atoms, feature in (
        (9, 0.0, "O1", "LIG1.B:O1"),
        (10, far, "O2", "LIG1.B:O2"),
    ):
        records += [
            _frame_record(frame, resseq, place, run_id="rep0", atoms=atoms, feature=feature)
            for frame in range(12)
        ]
        # `rep1` は相手を離したので全フレーム不成立（記録は残る）。
        records += [
            _frame_record(
                frame, resseq, place, run_id="rep1", atoms=atoms, feature=feature, present=False
            )
            for frame in range(12)
        ]
    with tempfile.TemporaryDirectory() as directory:
        written = write_queries_per_mode(
            Path(directory),
            {0: rows},
            top_k=4,
            records=records,
            # 形式 8 の平らな宣言（ポーズの対応を持たない）。
            frames_by_run={"rep0": 12, "rep1": 12},
        )
    published = written[0]["cooccurrence"]
    assert written[0]["cooccurrence_verified"] is True, written[0]
    # **各 run が 12/12 と 0/12、ポーズ全体が 12/24。**
    assert published["n_frames_analysed"] == 24, published
    assert published["n_frames_all_points"] == 12, published
    assert published["per_run"]["rep0"]["n_frames_all_points"] == 12, published
    assert published["per_run"]["rep1"]["n_frames_analysed"] == 12, published
    assert published["per_run"]["rep1"]["n_frames_all_points"] == 0, published


def test_an_old_record_recovers_the_donor_atom_frame_by_frame() -> None:
    """**退行テスト。旧記録のフレームごとの原子名を読んでいなかった。**

    レビュー指摘 [P2]。実測（ハイドロキノンを交互に 180° 反転させる 12 フレーム。
    左右は 5.53 Å 離れ、全フレームで両側がそれぞれ A9・A10 に H 結合。版 33 の
    旧 CSV では両行の接触原子履歴が **`H11;H8;O1;O2`** だが、旧 Parquet には
    フレーム 0 が左 `H8;O1`・右 `H11;O2`、フレーム 1 が左 `H11;O2`・右 `H8;O1` と
    保存されている）— CSV の履歴だけでは重原子が 2 個あって定義が決まらず、
    クエリが 1 点になった。

    **フレームごとの記録から単原子ドナーの重原子が一意に決まる**なら、それで
    判定できる。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    far = 5.53
    rows = [
        _acceptor_row(1, 9, 0.0, "", kind="Donor", interaction="HBDonor"),
        _acceptor_row(2, 10, far, "", kind="Donor", interaction="HBDonor"),
    ]
    for row in rows:
        row["point_definition"] = "SingleAtomDonor"
        # **CSV の履歴では決まらない**（両方の酸素が入っている）。
        row["ligand_atom_names"] = "H11;H8;O1;O2"
        row["r68"] = 1.5
    records = []
    for frame in range(12):
        here = "H8;O1" if frame % 2 == 0 else "H11;O2"
        there = "H11;O2" if frame % 2 == 0 else "H8;O1"
        records += [
            _frame_record(frame, 9, 0.0, atoms="", contact=here, interaction="HBDonor"),
            _frame_record(frame, 10, far, atoms="", contact=there, interaction="HBDonor"),
        ]
    for record in records:
        del record["point_atoms"]  # 旧形式（列が無い）
    report: dict[str, Any] = {}
    chosen = select_points(
        rows,
        4,
        cooccurrence_from_records(_complete(records, 12), "pose_0", frames_by_run={"rep0": 12}),
        report=report,
    )
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, far], chosen
    assert report["cooccurrence_support"]["n_frames_all_points"] == 12, report


def test_a_deuterated_ligand_recovers_its_donor_heavy_atom() -> None:
    """**退行テスト。重水素表記で供与重原子が決まらなかった。**

    レビュー指摘 [P2]。`H` 始まりの名前だけを水素としていたので、重水素化した
    リガンド（原子名 `D8` / `D11`）では `D8` が重原子候補に残った。実測（版 33 の
    CSV の `SingleAtomDonor` 2 行は `D8;O1` と `D11;O2`、元のクエリは 2 点・
    共起 12/12）— 再出力が O1 の 1 点になった。
    """
    from kagigata.exports.kagiana_query import select_points
    from kagigata.exports.support import is_hydrogen_name

    assert is_hydrogen_name("D8", "LIG") and is_hydrogen_name("T1", "LIG")
    # 単独の金属イオンは残基名と同じ綴りなので水素にしない。
    assert not is_hydrogen_name("DY", "DY")
    far = 5.53
    rows = [
        _acceptor_row(1, 9, 0.0, "", kind="Donor", interaction="HBDonor"),
        _acceptor_row(2, 10, far, "", kind="Donor", interaction="HBDonor"),
    ]
    for row, atoms in zip(rows, ("D8;O1", "D11;O2"), strict=True):
        row["point_definition"] = "SingleAtomDonor"
        row["ligand_atom_names"] = atoms
    chosen = select_points(rows, 4)
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, far], chosen


def test_a_run_with_a_contradictory_pose_is_unverified_but_keeps_the_denominator() -> None:
    """**退行テスト。所属が矛盾する run に依存する共起を検証済みと報告していた。**

    レビュー指摘 [P2]。「宣言がそのポーズの run を定める」だけでは足りない —
    記録が**両方のポーズに現れる**（重複した）run では、どちらのポーズのものとも
    言えないのに、各ポーズの記録が完全に見えるので検証済みになる。

    **分母は保ったまま未検証に落とす**（宣言から落とすと、分母が検証対象から
    作り直されてもっと悪い。それが元の欠陥だった）。正常な run は影響しない。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    far = 5.53

    def records_for(run: str, mode: str) -> list[dict[str, Any]]:
        made = [
            _frame_record(frame, resseq, place, run_id=run, atoms=atoms, feature=feature)
            for resseq, place, atoms, feature in (
                (9, 0.0, "O1", "LIG1.B:O1"),
                (10, far, "O2", "LIG1.B:O2"),
            )
            for frame in range(12)
        ]
        for record in made:
            record["binding_mode_id"] = mode
        return made

    rows = [
        _acceptor_row(1, 9, 0.0, "O1", per_run={"dup/rep_0": 1.0}, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", per_run={"dup/rep_0": 1.0}, feature="LIG1.B:O2"),
    ]
    # **同じ run の記録が 2 つのポーズに現れる。**
    records = records_for("dup/rep_0", "pose_0") + records_for("dup/rep_0", "pose_1")
    report: dict[str, Any] = {}
    table = cooccurrence_from_records(records, "pose_0", frames_by_run={"dup/rep_0": 12})
    select_points(rows, 4, table, report=report)
    support = report["cooccurrence_support"]
    assert support["verified"] is False, support
    assert support["missing_runs"] == ["dup/rep_0"], support
    # **分母は残っている**（宣言から落としていない）。
    assert table.analysed == {"dup/rep_0": 12}, table.analysed

    # 対照: 所属が一貫していれば検証済み・12/12。
    clean: dict[str, Any] = {}
    one_mode = records_for("p0/rep_0", "pose_0")
    rows_clean = [
        _acceptor_row(1, 9, 0.0, "O1", per_run={"p0/rep_0": 1.0}, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", per_run={"p0/rep_0": 1.0}, feature="LIG1.B:O2"),
    ]
    select_points(
        rows_clean,
        4,
        cooccurrence_from_records(one_mode, "pose_0", frames_by_run={"p0/rep_0": 12}),
        report=clean,
    )
    assert clean["cooccurrence_support"]["n_frames_all_points"] == 12, clean


def test_a_declared_run_defines_which_records_belong_to_the_pose() -> None:
    """**退行テスト。宣言外の run の記録がポーズに混ざっていた。**

    レビュー指摘 [P2]。実測（2 ポーズ各 12 フレームの成果物で、`pose_1` の
    フレーム 11 にある 2 接触の `binding_mode_id` だけを `pose_0` に変えた）—
    `pose_0` が**検証済み 13/13**、`pose_1` が 11/11 になった。
    **宣言がそのポーズの run を定める**ので、宣言外の run の記録は見ない。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    far = 5.53
    rows = [
        _acceptor_row(1, 9, 0.0, "O1", per_run={"p0/rep_0": 1.0}, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", per_run={"p0/rep_0": 1.0}, feature="LIG1.B:O2"),
    ]
    records = [
        _frame_record(frame, resseq, place, run_id="p0/rep_0", atoms=atoms, feature=feature)
        for resseq, place, atoms, feature in (
            (9, 0.0, "O1", "LIG1.B:O1"),
            (10, far, "O2", "LIG1.B:O2"),
        )
        for frame in range(12)
    ]
    # **別の run（`pose_1` から紛れ込んだ記録）。** 宣言に無い。
    records += [
        _frame_record(11, resseq, place, run_id="p1/rep_0", atoms=atoms, feature=feature)
        for resseq, place, atoms, feature in (
            (9, 0.0, "O1", "LIG1.B:O1"),
            (10, far, "O2", "LIG1.B:O2"),
        )
    ]
    report: dict[str, Any] = {}
    table = cooccurrence_from_records(records, "pose_0", frames_by_run={"p0/rep_0": 12})
    select_points(rows, 4, table, report=report)
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    # **12/12。** 宣言外の run のフレームは数えない（13 にならない）。
    assert support["n_frames_all_points"] == 12, support
    assert all(run == "p0/rep_0" for frames in support["frames_per_point"] for run, _f in frames)


def test_two_nearby_but_separate_features_stay_two_points() -> None:
    """**退行テスト。近接した別々のフィーチャを「同じ座標」として畳んでいた。**

    レビュー指摘 [P1]。支持フレームの許容幅（`r68` が空なら既定 1.5 Å）を
    **点の同一性にそのまま使っていた**。実測（ピリダジンの N1 / N2 は 1.318 Å
    離れた別々の単原子 RDKit フィーチャ。全 12 フレームで A9→N1、A10→N2 の
    H 結合を ProLIF が検出し、一覧には各占有率 100% の 2 行が残る。どちらも
    固定座標なので `r68=r90=0`）— 定義原子を比べる前に統合され、初回も
    `report --query` も **1 点**になった（修正前は 2 点・共起 12/12）。

    距離は「どの記録がこの座標を支持したか」にだけ使う。同一フレームで**別の
    定義原子がそれぞれの実座標を支持**しているなら、両方の点を残す。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    gap = 1.318
    rows = [
        _acceptor_row(1, 9, 0.0, "N1", feature="LIG1.B:N1"),
        _acceptor_row(2, 10, gap, "N2", feature="LIG1.B:N2"),
    ]
    for row in rows:
        # 固定座標なので広がりは 0（`_tolerance_of` は既定 1.5 Å に落ちる）。
        row["r68"] = 0.0
        row["r90"] = 0.0
    records = [_frame_record(frame, 9, 0.0, atoms="N1", feature="LIG1.B:N1") for frame in range(12)]
    records += [
        _frame_record(frame, 10, gap, atoms="N2", feature="LIG1.B:N2") for frame in range(12)
    ]
    report: dict[str, Any] = {}
    chosen = select_points(
        rows,
        4,
        cooccurrence_from_records(_complete(records, 12), "pose_0", frames_by_run={"rep0": 12}),
        report=report,
    )
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, gap], chosen
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    assert support["n_frames_all_points"] == 12, support


def test_fused_rings_are_two_points_without_frame_records() -> None:
    """**退行テスト。記録が無い経路で、原子を共有する別々の環を 1 点にしていた。**

    レビュー指摘 [P2]。`point_atoms` の `+`（1 つの定義の構成原子）と `|`
    （定義の選択肢）を潰して 1 つの原子集合にしていたので、**融合環が畳まれた**。
    実測（インドール骨格の 5 員環と 6 員環は 2 原子を共有し、CSV の各行は
    それぞれ 1 つに確定した別の環定義、中心間 2.12 Å）— フレーム記録があれば
    2 点なのに、同じ CSV だけなら 1 点になった（修正前はどちらも 2 点）。

    **両行に同一のフィーチャ定義が無ければ、融合部の原子を共有していても
    別の環である。** 共起は未検証のまま両座標を出せる。
    """
    from kagigata.exports.kagiana_query import select_points

    five = "CD1+CD2+CE2+CG+NE1"
    six = "CD2+CE2+CE3+CH2+CZ2+CZ3"  # CD2 と CE2 を共有する
    rows = [
        _acceptor_row(1, 9, 0.0, five, kind="Aromatic", interaction="PiStacking"),
        _acceptor_row(2, 10, 2.12, six, kind="Aromatic", interaction="PiStacking"),
    ]
    chosen = select_points(rows, 4)
    assert len(chosen) == 2, [(row["interaction_id"], row["point_atoms"]) for row in chosen]


def test_a_csv_definition_survives_an_old_parquet_without_point_atoms() -> None:
    """**退行テスト。旧 Parquet があると CSV だけのときより点が減っていた。**

    レビュー指摘 [P1]。前版（解析版 36・記録形式 7）が保存した成果物には
    フレーム別の `point_atoms` 列が無い。実測（ヒドロキノン。CSV には単一の
    定義 `O1` と `O2`、5.53 Å 離れた各座標が明記され、元のクエリは両点・
    共起 24/24）— 最新版に渡すと「同じ原子」として **1 点・検証済み**になり、
    旧 Parquet だけを外した対照では 2 点だった。

    記録があっても定義原子が取れないなら、**CSV で既に確定している定義**で
    点を選び、共起の検証状態は別に判断する。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    far = 5.53
    rows = [
        _acceptor_row(1, 9, 0.0, "O1", feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", feature="LIG1.B:O2"),
    ]
    # **旧形式**: 座標はあるが `point_atoms` 列が無い。
    records = [
        _frame_record(frame, resseq, place, feature=feature)
        for resseq, place, feature in ((9, 0.0, "LIG1.B:O1"), (10, far, "LIG1.B:O2"))
        for frame in range(12)
    ]
    for record in records:
        del record["point_atoms"]
    chosen = select_points(rows, 4, cooccurrence_from_records(records, "pose_0"))
    assert [round(float(row["x"]), 3) for row in chosen] == [0.0, far], chosen


def test_only_the_runs_of_that_pose_are_in_the_denominator() -> None:
    """**退行テスト。別ポーズのレプリカが共起の分母に入っていた。**

    レビュー指摘 [P2]。共起の照合は結合モードごとに行うのに、解析フレーム数の
    宣言はポーズを持っていなかった。実測（`pose_0` と `pose_1` に各 1 レプリカ・
    12 フレーム。両 Acceptor が各ポーズの全 12 フレームで成立し、欠測は無い）—
    各ポーズのレポートに**別ポーズの run が 0/12 として載り**、各 12/24 を
    検証済みと報告した（修正前は各 12/12 で、`per_run` にはそのポーズの run だけ）。
    """
    import tempfile
    from pathlib import Path

    from kagigata.exports.kagiana_query import write_queries_per_mode

    far = 5.53
    by_mode = {"pose_0": {"p0/rep_0": 12}, "pose_1": {"p1/rep_0": 12}}
    records = [
        _frame_record(frame, resseq, place, run_id=run, atoms=atoms, feature=feature)
        for run in ("p0/rep_0", "p1/rep_0")
        for resseq, place, atoms, feature in (
            (9, 0.0, "O1", "LIG1.B:O1"),
            (10, far, "O2", "LIG1.B:O2"),
        )
        for frame in range(12)
    ]
    for record in records:
        record["binding_mode_id"] = "pose_0" if record["run_id"].startswith("p0") else "pose_1"
    rows_by_pose: dict[int, list[dict[str, Any]]] = {}
    for index, mode in enumerate(("pose_0", "pose_1")):
        rows = [
            _acceptor_row(1, 9, 0.0, "O1", per_run={next(iter(by_mode[mode])): 1.0}),
            _acceptor_row(2, 10, far, "O2", per_run={next(iter(by_mode[mode])): 1.0}),
        ]
        for row in rows:
            row["binding_mode_id"] = mode
            row["reference_pdb"] = ""
        rows[0]["ligand_feature_id"] = "LIG1.B:O1"
        rows[1]["ligand_feature_id"] = "LIG1.B:O2"
        rows_by_pose[index] = rows

    with tempfile.TemporaryDirectory() as directory:
        written = write_queries_per_mode(
            Path(directory),
            rows_by_pose,
            top_k=4,
            records=records,
            # **ポーズごとの宣言**（修正前は全 run を平らに渡していた）。
            frames_by_mode=by_mode,
        )
    assert len(written) == 2, written
    for entry, mode in zip(written, ("pose_0", "pose_1"), strict=True):
        published = entry["cooccurrence"]
        assert entry["cooccurrence_verified"] is True, (mode, entry)
        # **そのポーズの run だけが載る。**
        assert list(published["per_run"]) == list(by_mode[mode]), (mode, published)
        assert published["n_frames_analysed"] == 12, (mode, published)
        assert published["n_frames_all_points"] == 12, (mode, published)


def test_a_frame_number_outside_the_declaration_is_not_a_substitute() -> None:
    """**退行テスト。範囲外のフレーム番号が欠けた番号の代わりになっていた。**

    レビュー指摘 [P2]。欠測の検査がフレームの**個数**だけを比べていた。実測
    （宣言 12 フレーム（0〜11）の `rep1` で、A10 のフレーム 5 の記録を番号 12 に
    変え、他の接触は変更しない）— A10 は 12 種類の番号を持つので検査を通り、
    初回も再出力も全体 23/24 を検証済みとした（`rep1` では解析 12 フレームに
    対して `n_frames_any_point=13` になった）。

    宣言に対して **0〜N−1 の各番号が揃うこと**を照合し、範囲外の番号は
    観測数にも入れない。
    """
    # **ここでは `_complete` を使わない。** 記録を意図的に欠かせた／番号を
    # 書き換えた入力なので、埋めると欠落そのものが消える。
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    far = 5.53
    both = {"rep0": 1.0, "rep1": 1.0}
    rows = [
        _acceptor_row(1, 9, 0.0, "O1", per_run=both, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", per_run=both, feature="LIG1.B:O2"),
    ]
    records = [
        _frame_record(frame, 9, 0.0, run_id=run, atoms="O1", feature="LIG1.B:O1")
        for run in ("rep0", "rep1")
        for frame in range(12)
    ]
    records += [
        _frame_record(frame, 10, far, run_id=run, atoms="O2", feature="LIG1.B:O2")
        for run in ("rep0", "rep1")
        for frame in range(12)
    ]
    # **A10 の `rep1`・フレーム 5 を範囲外の番号 12 にすり替える。**
    for record in records:
        if record["protein_resseq"] == 10 and record["run_id"] == "rep1" and record["frame"] == 5:
            record["frame"] = 12
    report: dict[str, Any] = {}
    table = cooccurrence_from_records(records, "pose_0", frames_by_run={"rep0": 12, "rep1": 12})
    select_points(rows, 4, table, report=report)
    support = report["cooccurrence_support"]
    assert support["verified"] is False, support
    assert support["missing"] == ["i2@rep1"], support
    # 範囲外の番号は観測にも入らない。
    assert all(frame < 12 for frames in support["frames_per_point"] for _run, frame in frames)


def test_one_observation_without_coordinates_does_not_hide_behind_another() -> None:
    """**退行テスト。同じ接触・同じフレームの別の観測が代わりに照合済みにしていた。**

    レビュー指摘 [P2]。酢酸の二座観測では**同じ接触キー・同じフレーム**に O1 と
    O2 の別々の座標行がある。実測（完全な記録の共起は 12/12）— フレーム 11 の
    O2 行だけを `present=True` のまま座標 `null` にすると、**O1 の座標が読める
    のでキー全体が照合済み**になり「検証済み・11/12」と報告した。
    `x` を NaN にした対照も変換が成功して「検証済み」になった。

    座標の不明な観測は**定義原子の単位**で保持し、**有限な座標だけ**を照合可能と
    する。O1 の点は影響を受けない（別の定義なので）。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    # 同じ接触キー（同じ残基・同じフィーチャ）に O1 と O2 の 2 座標。
    rows = [
        _acceptor_row(1, 9, 0.0, "X2", per_run={"rep0": 1.0}),
        _acceptor_row(2, 9, 2.30, "X3", per_run={"rep0": 1.0}),
    ]
    rows[1]["interaction_id"] = "i2"

    def records_for(blank: str | None) -> list[dict[str, Any]]:
        made = [_frame_record(frame, 9, 0.0, atoms="X2") for frame in range(12)]
        made += [_frame_record(frame, 9, 2.30, atoms="X3") for frame in range(12)]
        if blank is not None:
            for record in made:
                if record["point_atoms"] == "X3" and record["frame"] == 11:
                    if blank == "null":
                        record["x"] = record["y"] = record["z"] = None
                    else:
                        record["x"] = float("nan")
        return made

    for blank in ("null", "nan"):
        report: dict[str, Any] = {}
        table = cooccurrence_from_records(
            _complete(records_for(blank), 12), "pose_0", frames_by_run={"rep0": 12}
        )
        select_points(rows, 4, table, report=report)
        support = report["cooccurrence_support"]
        assert support["verified"] is False, (blank, support)
        # **影響するのは X3 の点だけ。**
        assert support["missing"] == ["i2@rep0"], (blank, support)

    # 対照: 完全な記録なら 12/12。
    clean: dict[str, Any] = {}
    table = cooccurrence_from_records(
        _complete(records_for(None), 12), "pose_0", frames_by_run={"rep0": 12}
    )
    select_points(rows, 4, table, report=clean)
    assert clean["cooccurrence_support"]["n_frames_all_points"] == 12, clean


def test_each_excluded_row_is_counted_once() -> None:
    """**退行テスト。2 段の統合で除外行を二重に数えていた。**

    レビュー指摘 [P3]。実測（全 6 行の対照。実測 3 行・未観測候補 3 行。同じ O1 を
    A9 が左で前半 8 フレーム、A10 と A11 が右で後半 4 フレーム支持し、クエリが
    1 点になるのは正しい）— `points_note` は「未観測 3、別座標の統合 2、同一座標の
    統合 1」で**除外 6 行**と報告し、出力 1 を足すと元の 6 行を超えた。

    除外理由は**各入力行につき 1 回だけ**数える。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    left, right = 0.0, 5.53
    rows = [
        _acceptor_row(1, 9, left, "O1"),
        _acceptor_row(2, 10, right, "O1"),
        _acceptor_row(3, 11, right, "O1"),
    ]
    for rank in (4, 5, 6):
        row = _acceptor_row(rank, 20 + rank, 9.0 + rank, "O1")
        row["flags"] = "candidate_not_observed"
        rows.append(row)
    records = [_frame_record(frame, 9, left, atoms="O1") for frame in range(8)]
    records += [
        _frame_record(frame, resseq, right, atoms="O1")
        for resseq in (10, 11)
        for frame in range(8, 12)
    ]
    report: dict[str, Any] = {}
    chosen = select_points(
        rows,
        4,
        cooccurrence_from_records(_complete(records, 12), "pose_0", frames_by_run={"rep0": 12}),
        report=report,
    )
    assert len(chosen) == 1, chosen
    # **出力 + 除外 = 入力行数。**
    assert report["n_written"] + sum(report["rejected"].values()) == report["n_rows"], report


def test_a_partial_contact_history_does_not_split_the_same_coordinate() -> None:
    """**退行テスト。履歴ラベルが部分集合に分かれると同じ座標が別点になった。**

    レビュー指摘 [P1] 3 巡目。`point_atoms` は**接触相手ごとの履歴**で、その接触が
    覆ったフレームによって変わる。実測（反転ヒドロキノン。A10 が左、A11 が右を
    全 12 フレーム支持し、A9 は**偶数フレームの左側だけ**接触。A9 が接触する
    6 フレームでは A9 と A10 は毎回同じ O1）— 履歴が `O1` と `O1|O2` に分かれる
    ので同じ座標が別の鍵になり、クエリは左を 2 回・右を 1 回で**3 点**、
    共起も 12/12 が 6/12 になった。実在する座標は 2 個である。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    left, right = 0.0, 5.53
    rows = [
        # A10 は左を全フレーム支持（偶数は O1、奇数は O2）。
        _acceptor_row(1, 10, left, "O1|O2"),
        # A11 は右を全フレーム支持。
        _acceptor_row(2, 11, right, "O1|O2"),
        # A9 は偶数フレームの左だけ。履歴は `O1` しか持たない。
        _acceptor_row(3, 9, left, "O1"),
    ]
    records = []
    for frame in range(12):
        here = "O1" if frame % 2 == 0 else "O2"
        there = "O2" if frame % 2 == 0 else "O1"
        records += [
            _frame_record(frame, 10, left, atoms=here),
            _frame_record(frame, 11, right, atoms=there),
        ]
        if frame % 2 == 0:
            records.append(_frame_record(frame, 9, left, atoms=here))
    report: dict[str, Any] = {}
    chosen = select_points(rows, 4, cooccurrence_from_records(records, "pose_0"), report=report)
    assert [round(float(row["x"]), 3) for row in chosen] == [left, right], chosen
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    assert support["n_frames_all_points"] == 12, support
    # **同じ座標に統合した行は内訳に出す**（レビュー指摘 [P3]）。
    assert (
        report["rejected"].get("同じフィーチャ（定義原子が一致）の 2 行目（支持接触として数える）")
        == 1
    ), report


def test_the_same_feature_at_two_places_is_one_point_but_fused_rings_are_two() -> None:
    """**退行テスト。「同じ点か」を接触原子で見て両方向に誤っていた。**

    レビュー指摘 [P1]。問いは「**同じフィーチャが両方の座標を担ったか**」であり、
    判定は**その座標を決めた定義原子**（記録の `point_atoms`）の一致で行う。

    | 入力 | 定義原子 | 正しい点数 |
    |---|---|---|
    | 同じ環に 2 面から接触（トルエン。中心 1.067 Å 差、許容 0.867） | 同じ 6 原子 | **1 点** |
    | 二座の 2 酸素（中性酢酸。2.30 Å 離れて毎フレーム両方） | `X2` と `X3` | **2 点** |

    接触原子で見ると**どちらも誤る** — 前者は C2 と C4 で互いに素なので 2 点に、
    後者は観測全体の `X2;X3` が両方の記録に書かれるので 1 点になった。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    ring = "CD1;CD2;CE1;CE2;CG;CZ"
    # 同じ環。2 行の中心は 1.067 Å 離れ、許容半径は 0.867（＝別の塊になる）。
    faces = [
        _acceptor_row(
            1, 9, 0.0, ring.replace(";", "+"), kind="LumpedHydrophobe", interaction="Hydrophobic"
        ),
        _acceptor_row(
            2, 10, 1.067, ring.replace(";", "+"), kind="LumpedHydrophobe", interaction="Hydrophobic"
        ),
    ]
    for row in faces:
        row["r68"] = 0.867
    # フレーム 8 の環中心は 1 つで、両方の許容幅に入る。接触原子は C2 と C4。
    ring_records = [
        _frame_record(8, 9, 0.5, atoms=ring, contact="C2", interaction="Hydrophobic"),
        _frame_record(8, 10, 0.5, atoms=ring, contact="C4", interaction="Hydrophobic"),
    ]
    one = select_points(faces, 4, cooccurrence_from_records(ring_records, "pose_0"))
    assert len(one) == 1, [(row["interaction_id"], row["x"]) for row in one]

    # 二座の 2 酸素。接触原子はどちらの記録も観測全体の `X2;X3`。
    bidentate = [
        _acceptor_row(1, 9, 0.0, "X2"),
        _acceptor_row(2, 10, 2.30, "X3"),
    ]
    acid_records = [
        _frame_record(frame, 9, 0.0, atoms="X2", contact="X2;X3") for frame in range(12)
    ]
    acid_records += [
        _frame_record(frame, 10, 2.30, atoms="X3", contact="X2;X3") for frame in range(12)
    ]
    two = select_points(bidentate, 4, cooccurrence_from_records(acid_records, "pose_0"))
    assert len(two) == 2, [(row["interaction_id"], row["x"]) for row in two]


def test_the_analysed_frames_come_from_a_record_independent_of_the_one_checked() -> None:
    """**退行テスト。照合の基準を照合対象そのものから作っていた。**

    レビュー指摘 [P2]。実測（2 レプリカ各 12 フレームで両方の Acceptor が常に
    成立する出力から、`rep1` のフレーム 5 を**全接触の行から**抜いた）—
    `frames_coverage.json` は各 12、CSV の実測行も `n_frames_analysed=24` の
    ままなのに、`analysed` を残った行から作るので分母も 23 に縮み、
    **「検証済み・23/23」**になった。

    解析時は解析側の宣言、再出力時は同梱の `frames_coverage.json` を渡す。
    """
    # **ここでは `_complete` を使わない。** 記録を意図的に欠かせた／番号を
    # 書き換えた入力なので、埋めると欠落そのものが消える。
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    left, right = 0.0, 5.53
    both = {"rep0": 1.0, "rep1": 1.0}
    rows = [
        _acceptor_row(1, 9, left, "O1", per_run=both, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, right, "O2", per_run=both, feature="LIG1.B:O2"),
    ]
    records = [
        _frame_record(frame, resseq, place, run_id=run, atoms=atoms, feature=feature)
        for run in ("rep0", "rep1")
        for resseq, place, atoms, feature in (
            (9, left, "O1", "LIG1.B:O1"),
            (10, right, "O2", "LIG1.B:O2"),
        )
        for frame in range(12)
        # **`rep1` の最後のフレームを全接触から抜く。** 記録から数えると
        # 「11 フレームを解析した」ことになり、0〜10 が揃うので欠落が見えない
        # （途中のフレームなら番号の照合で見えるが、末尾は見えない）。
        if not (run == "rep1" and frame == 11)
    ]

    # 宣言が無いと、分母も縮むので末尾の欠落が見えない（従来の弱い検出）。
    blind: dict[str, Any] = {}
    select_points(rows, 4, cooccurrence_from_records(records, "pose_0"), report=blind)
    assert blind["cooccurrence_support"]["verified"] is True, blind

    # **独立した宣言を渡すと欠落が見える。**
    report: dict[str, Any] = {}
    table = cooccurrence_from_records(records, "pose_0", frames_by_run={"rep0": 12, "rep1": 12})
    select_points(rows, 4, table, report=report)
    support = report["cooccurrence_support"]
    assert support["verified"] is False, support
    assert support["missing_runs"] == ["rep1"], support
    assert sorted(support["missing"]) == ["i1@rep1", "i2@rep1"], support


def test_an_observation_without_coordinates_leaves_that_replica_unverified() -> None:
    """**退行テスト。成立したが座標が無い行を「照合済み」に数えていた。**

    レビュー指摘 [P2]。実測（2 レプリカ各 12 フレームの完全な記録から、A10 の
    `rep1`・フレーム 11 の `x/y/z` **だけ**を空にした。成立フラグ・酸素名・
    全 24 フレームの行は残っている）— 先に「記録がある」に数えてから座標を
    読めない観測を捨てていたので、**全体 23/24・`rep1` 11/12 を「検証済み」**と
    報告した。出力形式は、接触を観測しても座標を出せない行を許している。

    **「成立しなかった」（`present=False`）は照合済みの不成立**として扱い、
    **「成立したが座標が無い」はそのフレームが分からない**として扱う。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    left, right = 0.0, 5.53
    both = {"rep0": 1.0, "rep1": 1.0}
    rows = [
        _acceptor_row(1, 9, left, "O1", per_run=both, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, right, "O2", per_run=both, feature="LIG1.B:O2"),
    ]
    records = [
        _frame_record(frame, 9, left, run_id=run, atoms="O1", feature="LIG1.B:O1")
        for run in ("rep0", "rep1")
        for frame in range(12)
    ]
    records += [
        _frame_record(frame, 10, right, run_id=run, atoms="O2", feature="LIG1.B:O2")
        for run in ("rep0", "rep1")
        for frame in range(12)
    ]
    # **座標だけを空にする**（成立フラグと原子名は残す）。
    for record in records:
        if record["protein_resseq"] == 10 and record["run_id"] == "rep1" and record["frame"] == 11:
            record["x"] = record["y"] = record["z"] = None
    report: dict[str, Any] = {}
    table = cooccurrence_from_records(
        _complete(records, 12), "pose_0", frames_by_run={"rep0": 12, "rep1": 12}
    )
    select_points(rows, 4, table, report=report)
    support = report["cooccurrence_support"]
    assert support["verified"] is False, support
    assert support["missing"] == ["i2@rep1"], support

    # **対照: 本当に成立しなかったフレームは照合済み。**
    for record in records:
        if record["protein_resseq"] == 10 and record["run_id"] == "rep1" and record["frame"] == 11:
            record["present"] = False
    clean: dict[str, Any] = {}
    table = cooccurrence_from_records(
        _complete(records, 12), "pose_0", frames_by_run={"rep0": 12, "rep1": 12}
    )
    select_points(rows, 4, table, report=clean)
    assert clean["cooccurrence_support"]["verified"] is True, clean


def test_two_contacts_on_the_same_oxygen_are_one_query_point() -> None:
    """**退行テスト。同じ座標を 2 回クエリに出していた。**

    レビュー指摘 [P1]。同じフレームに 2 つの接触があっても、**別の原子を使った
    とは限らない**。実測（ヒドロキノンを 180° 反転させ、片側の酸素には A9 と A10
    から同時に H 結合、反対側の酸素には A11 から H 結合。12 フレームすべてで
    ProLIF は A9 と A10 が同一酸素（偶数は O1、奇数は O2）、A11 がもう一方を
    使ったと記録）— 一覧には正しく 3 接触あるのに、クエリは
    `Acceptor,2.691,0.511,-0.460` を 2 回と反対側を 1 回で**3 点**になった。
    実在する座標は 2 個である。

    クエリは**座標の集合**なので、同一性の単位は行ではなく座標である。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    near, far = 0.0, 5.53
    label = "O1|O2"
    rows = [
        # 片側の座標に 2 つの接触（A9 と A10）。
        _acceptor_row(1, 9, near, label, feature="LIG1.B:OH"),
        _acceptor_row(2, 10, near, label, feature="LIG1.B:OH"),
        # 反対側の座標に 1 つ（A11）。
        _acceptor_row(3, 11, far, label, feature="LIG1.B:OH"),
    ]
    records = []
    for frame in range(12):
        # 偶数フレームは O1 が片側、奇数は O2 が片側（反転）。反対側は常に他方。
        this_side = "O1" if frame % 2 == 0 else "O2"
        other_side = "O2" if frame % 2 == 0 else "O1"
        records += [
            _frame_record(frame, 9, near, atoms=this_side),
            _frame_record(frame, 10, near, atoms=this_side),
            _frame_record(frame, 11, far, atoms=other_side),
        ]
    report: dict[str, Any] = {}
    chosen = select_points(rows, 4, cooccurrence_from_records(records, "pose_0"), report=report)
    places = [round(float(row["x"]), 3) for row in chosen]
    assert places == [near, far], places
    # 一覧の 3 接触は残る（落とすのは検索点の重複だけ）。
    assert report["n_usable"] == 3, report
    # 片側の 2 つ目は**支持接触**として数える（捨てない）。
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    assert support["n_frames_all_points"] == 12, support


def test_identity_uses_every_eligible_contact_that_supports_the_coordinate() -> None:
    """**退行テスト。代表 1 行の記録だけで同一性を判定していた。**

    レビュー指摘 [P1]。実測（反転するヒドロキノン。左側の座標を A9 が前半
    8 フレーム、**同じ座標を A10 が後半 4 フレーム**支持し、右側を A11 が後半
    4 フレームだけ支持。後半の 4 フレームでは A10 と A11 が別々の酸素に H 結合し、
    両座標は 5.53 Å 離れている）— 一覧の 3 接触は正しいのに、`_frames(point)` が
    代表 A9 の 8 フレームだけを返したので A10 の 4 フレームを使わず、A11 まで
    重複扱いして**クエリが左側 1 点**になった。

    代表座標を支持する**適格な全接触**のフレームと実原子を集めてから判定する。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    left, right = 0.0, 5.53
    label = "O1|O2"
    rows = [
        _acceptor_row(1, 9, left, label, feature="LIG1.B:OH"),
        _acceptor_row(2, 10, left, label, feature="LIG1.B:OH"),
        _acceptor_row(3, 11, right, label, feature="LIG1.B:OH"),
    ]
    records = [_frame_record(frame, 9, left, atoms="O1") for frame in range(8)]
    records += [_frame_record(frame, 10, left, atoms="O1") for frame in range(8, 12)]
    records += [_frame_record(frame, 11, right, atoms="O2") for frame in range(8, 12)]
    # 解析したのは 12 フレーム（成立しなかったフレームも記録にある）。
    records += [
        _frame_record(frame, resseq, 99.0, atoms="", present=False)
        for resseq in (9, 10, 11)
        for frame in range(12)
    ]
    report: dict[str, Any] = {}
    chosen = select_points(rows, 4, cooccurrence_from_records(records, "pose_0"), report=report)
    places = [round(float(row["x"]), 3) for row in chosen]
    assert places == [left, right], places
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    # 両座標が同時に成立したのは後半の 4 フレーム。
    assert support["n_frames_all_points"] == 4, support


def test_a_contact_at_another_place_does_not_support_the_written_coordinate() -> None:
    """**退行テスト。同じ原子の別位置での接触を、書いた座標の支持に数えていた。**

    レビュー指摘 [P2]。実測（ヒドロキノンを後半 4 フレームだけ 7.5 Å 移動）—
    採用された O1 の座標（z=−0.460）への接触は前半 8 フレームだけ、採用された
    O2 の座標（z=7.724）への接触は後半 4 フレームだけで、**両座標が同時に
    成立したフレームは 0/12**。にもかかわらず完全な記録で「検証済み・4/12」に
    なった（後半の O1 は z=7.040 にあり、そこでの接触を O1 の点の支持として
    数えていた）。

    記録は**統合元の接触の鍵**で引き、距離は**採用した代表点の中心と許容半径**に
    対して判定する。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    # O1 の採用座標は −0.460（前半 8 フレーム）。後半は 7.5 Å 動いて 7.040 に
    # 行くので、**同じ接触の 2 つ目のサブサイト**としてもう 1 行出る。
    # O2 の採用座標は 7.724（後半 4 フレームだけ）。
    o1_here, o1_moved, o2_there = -0.460, 7.040, 7.724
    one, two = "LIG1.B:O1", "LIG1.B:O2"
    rows = [
        _acceptor_row(1, 9, o1_here, "O1", feature=one),
        _acceptor_row(2, 10, o2_there, "O2", feature=two),
        # 畳まれる行（同じ接触・同じ原子の別位置）。これが支持集合に入る。
        _acceptor_row(3, 9, o1_moved, "O1", feature=one),
    ]
    records = [_frame_record(frame, 9, o1_here, atoms="O1", feature=one) for frame in range(8)]
    # 後半は 7.5 Å 動いた位置で成立する（採用した座標の許容幅の外）。
    records += [
        _frame_record(frame, 9, o1_moved, atoms="O1", feature=one) for frame in range(8, 12)
    ]
    records += [
        _frame_record(frame, 10, o2_there, atoms="O2", feature=two) for frame in range(8, 12)
    ]
    records += [
        _frame_record(frame, resseq, 99.0, atoms="", present=False, feature=feature)
        for resseq, feature in ((9, one), (10, two))
        for frame in range(12)
    ]
    report: dict[str, Any] = {}
    select_points(rows, 4, cooccurrence_from_records(records, "pose_0"), report=report)
    support = report["cooccurrence_support"]
    assert support["verified"] is True, support
    # **書いた 2 座標が同時に成立したフレームは無い。**
    assert support["n_frames_all_points"] == 0, support


def test_a_partial_gap_inside_one_replica_is_detected() -> None:
    """**退行テスト。run 内の 1 フレームの欠落を検出できなかった。**

    レビュー指摘 [P2] 2 巡目。1 巡目で run の単位にしたが、**run 内に 1 件でも
    記録が残っていれば通る**ままだった。実測（2 レプリカ × 12 フレームで O1・O2 の
    H 結合を全フレーム検出。CSV の A10 行は `occupancy_per_run` が両方 1.0 で、
    完全な記録の共起は 24/24）— `frames.parquet` から A10 の `rep1`・フレーム 11 の
    **1 行だけ**を除くと、A9 の記録から解析フレーム数は 24 のままなのに
    `cooccurrence_verified=true`・全体 23/24・`rep1` 11/12 と出た。

    記録には成立しなかったフレームの `present=False` 行もあるので、**成立した行に
    絞る前に** run 内の記録が解析対象フレームを覆うかを見る。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    near, far = 0.0, 5.53
    both = {"rep0": 1.0, "rep1": 1.0}
    rows = [
        _acceptor_row(1, 9, near, "O1", per_run=both, feature="LIG1.B:O1"),
        _acceptor_row(2, 10, far, "O2", per_run=both, feature="LIG1.B:O2"),
    ]
    records = [
        _frame_record(frame, 9, near, run_id=run, atoms="O1", feature="LIG1.B:O1")
        for run in ("rep0", "rep1")
        for frame in range(12)
    ]
    records += [
        _frame_record(frame, 10, far, run_id=run, atoms="O2", feature="LIG1.B:O2")
        for run in ("rep0", "rep1")
        # **rep1 のフレーム 11 の 1 行だけ**を抜く。
        for frame in range(12)
        if not (run == "rep1" and frame == 11)
    ]
    report: dict[str, Any] = {}
    select_points(rows, 4, cooccurrence_from_records(records, "pose_0"), report=report)
    support = report["cooccurrence_support"]
    assert support["verified"] is False, support
    assert support["missing"] == ["i2@rep1"], support
    assert support["missing_runs"] == ["rep1"], support


def test_support_is_still_collected_after_the_top_k_cut() -> None:
    """**退行テスト。上限に達した時点で支持接触の収集も打ち切っていた。**

    レビュー指摘 [P2]。同じ点を支持する行の**順位**で共起数が変わった。実測 —
    Phe7 の同じ環をフレーム 0 では Tyr109、フレーム 1 では Phe110 との接触で
    検出し、ほかの 3 点はすべてフレーム 1 に置いた入力で、Phe110 の行が 2 位なら
    共起は 1/2、**同じ行を 5 位にするだけで「検証済み・0/2」**になった
    （4 点のクエリ CSV はバイト単位で同一）。`break` が点の追加と支持接触の収集を
    同時に打ち切っていた。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    ring = "CD1+CD2+CE1+CE2+CG+CZ"

    def ring_row(rank: int, resseq: int) -> dict[str, Any]:
        return _acceptor_row(
            rank,
            resseq,
            0.0,
            ring,
            kind="LumpedHydrophobe",
            interaction="Hydrophobic",
            feature="PHE7.B:ring",
        )

    def other(rank: int, x: float) -> dict[str, Any]:
        return _acceptor_row(rank, 50 + rank, x, f"O{rank}", feature=f"LIG{rank}.B:OH")

    records = [
        # 環はフレーム 0 で Tyr109、フレーム 1 で Phe110 が支持する。
        _frame_record(0, 109, 0.0, interaction="Hydrophobic", feature="PHE7.B:ring"),
        _frame_record(1, 110, 0.0, interaction="Hydrophobic", feature="PHE7.B:ring"),
    ]
    # ほかの 3 点はフレーム 1 だけ。
    records += [
        _frame_record(1, 50 + rank, float(rank), feature=f"LIG{rank}.B:OH") for rank in (2, 3, 4)
    ]
    table = cooccurrence_from_records(records, "pose_0")

    def published(duplicate_rank: int) -> dict[str, Any]:
        """環の 2 行目を 2 位に置いた場合と 5 位に置いた場合。"""
        others = [other(rank, float(rank)) for rank in (2, 3, 4)]
        if duplicate_rank == 2:
            rows = [ring_row(1, 109), ring_row(2, 110), *others]
            for shift, row in enumerate(rows[2:], start=3):
                row["rank"] = shift
        else:
            rows = [ring_row(1, 109), *others, ring_row(5, 110)]
        report: dict[str, Any] = {}
        chosen = select_points(rows, 4, table, report=report)
        support = report["cooccurrence_support"]
        return {
            "points": [round(float(row["x"]), 3) for row in chosen],
            "verified": support["verified"],
            "n_frames_all_points": support.get("n_frames_all_points"),
        }

    early, late = published(2), published(5)
    assert early["points"] == late["points"], (early, late)
    # **同じクエリなら同じ共起数。** 修正前は 5 位のとき 0 になっていた。
    assert early == late, (early, late)
    assert late["verified"] is True and late["n_frames_all_points"] == 1, late


def test_a_replica_without_frame_records_is_named_and_left_unverified() -> None:
    """**退行テスト。記録の有無を run の単位で見ていなかった。**

    レビュー指摘 [P2]。鍵に記録が 1 件でもあれば「在る」としていた。実測 —
    2 レプリカ各 12 フレームでヒドロキノンの O1・O2 が両方とも全フレームで
    H 結合し、CSV の両行に `occupancy_per_run` が `rep0=1.0, rep1=1.0` と出る
    入力で、**A10 側の接触の `rep1` の記録だけ**を `frames.parquet` から抜くと、
    `rep0` に同じ接触の記録があるので検査を通り、`cooccurrence_verified=true`・
    全体 12/24・`rep1` 0/12 と報告した。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    far = 5.53
    both = {"rep0": 1.0, "rep1": 1.0}
    rows = [
        _acceptor_row(1, 9, 0.0, "O1", per_run=both, feature="LIG1.B:O1"),
        # CSV の値は文字で来る経路もある（`report --query`）。
        _acceptor_row(2, 10, far, "O2", per_run=str(both), feature="LIG1.B:O2"),
    ]
    records = [
        _frame_record(frame, 9, 0.0, run_id=run, atoms="O1", feature="LIG1.B:O1")
        for run in ("rep0", "rep1")
        for frame in range(12)
    ]
    # **A10 側は rep0 だけ。** rep1 の記録を抜く。
    records += [
        _frame_record(frame, 10, far, run_id="rep0", atoms="O2", feature="LIG1.B:O2")
        for frame in range(12)
    ]
    report: dict[str, Any] = {}
    chosen = select_points(rows, 4, cooccurrence_from_records(records, "pose_0"), report=report)
    assert len(chosen) == 2, chosen
    support = report["cooccurrence_support"]
    assert support["verified"] is False, support
    assert support["n_frames_all_points"] is None, support
    assert support["missing"] == ["i2@rep1"], support
    assert support["missing_runs"] == ["rep1"], support


def test_a_frame_count_that_is_only_a_lower_bound_is_blanked() -> None:
    """**退行テスト。欠落を検出した後も下限の数を確定値として出していた。**

    レビュー指摘 [P3]。支持接触の記録が欠けると、その接触が支持したフレームを
    数えられないので `per_run.n_frames_any_point` は**下限**にしかならない。実測 —
    フレーム 0 で Tyr109 が環を支持し別の Donor も成立、フレーム 1 で Phe110 だけ
    が同じ環を支持する入力で Phe110 の記録を抜くと、共起数は正しく `null` なのに
    `n_frames_any_point` が 1 と出た（完全な記録では 2）。

    **影響していない run の値は残す**（測れた分を捨てない）。解析フレーム数は
    記録全体から数える分母なので影響しない。
    """
    from kagigata.exports.kagiana_query import _report_with_missing

    def entry(any_point: int) -> dict[str, Any]:
        return {
            "n_frames_analysed": 2,
            "n_frames_any_point": any_point,
            "n_frames_all_points": 1,
            "fraction_of_analysed": 0.5,
            "fraction_of_frames_with_any_point": 0.5,
        }

    report = {
        "n_points": 2,
        "n_runs_supporting": 1,
        "n_frames_all_points": 1,
        "n_frames_analysed": 4,
        "per_run": {"rep0": entry(1), "rep1": entry(2)},
    }
    blanked = _report_with_missing(dict(report), ["i2@rep0"], ["rep0"])
    assert blanked["verified"] is False
    assert blanked["n_frames_all_points"] is None
    assert blanked["n_runs_supporting"] is None
    # **分母は影響しない。**
    assert blanked["n_frames_analysed"] == 4
    assert blanked["per_run"]["rep0"]["n_frames_any_point"] is None, blanked["per_run"]
    assert blanked["per_run"]["rep0"]["n_frames_analysed"] == 2
    # **記録が完全な run の値は残す。**
    assert blanked["per_run"]["rep1"]["n_frames_any_point"] == 2, blanked["per_run"]
    # どの run か分からないときは全 run を空にする。
    unknown = _report_with_missing(dict(report), ["i2"], [""])
    assert unknown["per_run"]["rep1"]["n_frames_any_point"] is None, unknown["per_run"]


def test_a_folded_points_cooccurrence_counts_every_supporting_contact() -> None:
    """**退行テスト。代表の選び方で共起数が変わった。**

    レビュー指摘 [P2]。1 点にまとめた接触のうち**代表の行の記録だけ**を見ていた。
    実測 — 同じ Phe7 の環重心をフレーム 0 では Tyr109、フレーム 1 では Phe110 と
    の接触で検出し、別の Donor もフレーム 1 で検出した入力で、**Tyr109 を代表に
    すると `n_frames_all_points=0`、Phe110 を代表にすると 1**（2 つのクエリ CSV は
    バイト単位で同一）。畳んだ行の記録を和集合にしてから、別の点との共通フレーム
    を数える。
    """

    from kagigata.exports.cooccurrence import cooccurrence_from_records
    from kagigata.exports.kagiana_query import select_points

    def row(rank: int, resseq: int, kind: str, x: float, point_atoms: str) -> dict[str, Any]:
        return {
            "rank": rank,
            "interaction_id": f"i{rank}",
            "pharmacophore_type": kind,
            "point_from_fdef": True,
            "localized": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "r68": 0.5,
            "protein_chain": "A",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "PHE",
            "protein_atoms": "CG",
            "ligand_feature_id": "PHE7.B:ring" if kind != "Donor" else "ARG8.B:NE+NH1+NH2",
            "ligand_atom_names": "CG",
            "point_atoms": point_atoms,
            "interaction_type": "Hydrophobic" if kind != "Donor" else "HBDonor",
            "binding_mode_id": "pose_0",
            "subsite_index": "0",
            "occupancy": "1.0",
        }

    def record(frame: int, resseq: int, interaction: str, feature: str, x: float) -> dict[str, Any]:
        return {
            "run_id": "rep0",
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "A",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "PHE",
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "strict": False,
            "distance_a": 3.5,
            "angle_deg": 160.0,
            "protein_atoms": "CG",
            "ligand_atoms": "CG",
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }

    ring = "CD1+CD2+CE1+CE2+CG+CZ"
    records = [
        record(0, 109, "Hydrophobic", "PHE7.B:ring", 0.0),
        record(1, 110, "Hydrophobic", "PHE7.B:ring", 0.0),
        record(1, 60, "HBDonor", "ARG8.B:NE+NH1+NH2", 5.0),
    ]
    table = cooccurrence_from_records(records, "pose_0")

    # どちらの行が代表でも同じ数になること。
    for first, second in ((109, 110), (110, 109)):
        rows = [
            row(1, first, "LumpedHydrophobe", 0.0, ring),
            row(2, second, "LumpedHydrophobe", 0.0, ring),
            row(3, 60, "Donor", 5.0, "N"),
        ]
        report: dict[str, Any] = {}
        chosen = select_points(rows, 4, table, report=report)
        assert len(chosen) == 2, chosen
        assert int(chosen[0]["protein_resseq"]) == first
        support = report["cooccurrence_support"]
        assert support["verified"] is True, support
        assert support["n_frames_all_points"] == 1, (
            f"代表を res{first} にすると共起が {support['n_frames_all_points']} になる"
        )


def test_the_folding_reason_names_what_was_compared() -> None:
    """**退行テスト。棄却理由が実際の判定と食い違っていた。**

    レビュー指摘 [P3]。判定は `(族, 定義原子)` なのに「族・構成原子・座標が
    同じ」と出していたので、**座標が 7.5 Å 離れた 2 行を畳んだときに説明が嘘**
    になった。
    """

    from kagigata.exports.kagiana_query import select_points

    def row(rank: int, x: float, atoms: str) -> dict[str, Any]:
        return {
            "rank": rank,
            "interaction_id": f"i{rank}",
            "pharmacophore_type": "LumpedHydrophobe",
            "point_from_fdef": True,
            "localized": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            "protein_chain": "A",
            "protein_resseq": 100 + rank,
            "protein_resname": "PHE",
            "protein_atoms": "CG",
            "ligand_feature_id": "PHE7.B:ring",
            "ligand_atom_names": atoms,
            "point_atoms": "CD1+CD2+CE1+CE2+CG+CZ",
            "interaction_type": "Hydrophobic",
            "binding_mode_id": "pose_0",
            "subsite_index": "0",
            "occupancy": "1.0",
        }

    report: dict[str, Any] = {}
    chosen = select_points(
        [row(1, 0.0, "CD1;CD2;CE1;CE2;CG;CZ"), row(2, 7.5, "CD1;CE1;CG")], 4, report=report
    )
    assert len(chosen) == 1, chosen
    reasons = list(report["rejected"])
    assert len(reasons) == 1, reasons
    assert "定義原子" in reasons[0], reasons
    # **座標が同じとは書かない**（7.5 Å 離れている）。
    assert "座標が同じ" not in reasons[0], reasons


def test_two_rings_on_different_residues_stay_two_points() -> None:
    """**退行テスト。別残基の同名原子が同じ鍵になり、片方が消えていた。**

    レビュー指摘 [P1]。ペプチド／タンパク質のリガンドでは**別の残基の同名原子**
    が同じ定義原子ラベルになる。実測（7JQD の鎖 B）— Phe7 と Phe24 はどちらも
    環原子名が `CD1+CD2+CE1+CE2+CG+CZ` で、環中心は **9.13 Å 離れている**のに
    同じ鍵になり、上限 4 に空きがあるのに Phe24（2 位）が消えた。

    リガンド側の鎖・残基番号・挿入コードを鍵に入れる。
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.analysis.fingerprint import FingerprintResult, Observation
    from kagigata.analysis.grouping import _group_observations
    from kagigata.analysis.rank import rank_groups
    from kagigata.config import Config
    from kagigata.exports.csv_out import rows_for
    from kagigata.exports.kagiana_query import select_points
    from kagigata.stages.analyze import TrajectoryInput

    # 1 本の鎖で「残基 7 と残基 24 のフェニル」を模す（原子名は同じ）。
    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1CCCCCCCCc1ccccc1"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=7) == 0
    coordinates = molecule.GetConformer().GetPositions()
    rings = molecule.GetRingInfo().AtomRings()
    assert len(rings) == 2
    names: dict[int, str] = {}
    for ring in rings:
        for position, atom in enumerate(sorted(ring)):
            names[atom] = ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")[position]
    centres = [coordinates[list(ring)].mean(axis=0) for ring in rings]
    assert float(np.linalg.norm(centres[0] - centres[1])) > 5.0

    class _Atom:
        def __init__(self, index: int, symbol: str) -> None:
            self.name = names.get(index, f"{symbol}{index}")
            self.element = type("E", (), {"symbol": symbol})()
            self.segid = "B"
            self.resid = 7 if index in rings[0] else 24

    universe = type(
        "U",
        (),
        {"atoms": [_Atom(i, a.GetSymbol()) for i, a in enumerate(molecule.GetAtoms())]},
    )()

    class _Template:
        pass

    template = _Template()
    template.molecule = molecule
    template.parent_indices = np.arange(molecule.GetNumAtoms())

    def observe(frame: int, resseq: int, atom: int, ligand_resseq: int) -> Observation:
        return Observation(
            frame=frame,
            interaction="Hydrophobic",
            protein_chain="A",
            protein_resseq=resseq,
            protein_resname="PHE",
            ligand_atoms=(atom,),
            protein_atoms=(0,),
            ligand_chain="B",
            ligand_resseq=ligand_resseq,
            ligand_resname="PHE",
            distance=3.8,
            angle=float("nan"),
        )

    observations = [observe(f, 109, sorted(rings[0])[0], 7) for f in range(2)]
    observations += [observe(f, 110, sorted(rings[1])[0], 24) for f in range(2)]
    groups = _group_observations(
        FingerprintResult(observations=observations, n_frames=2),
        dict.fromkeys(range(2), coordinates),
        universe,
        TrajectoryInput(
            run_id="rep0",
            topology="x.pdb",
            trajectory="x.xtc",
            ligand_chains=("B",),
            protein_chains=("A",),
            ligand_is_protein=True,
        ),
        Config(),
        coordinates,
        template,
    )
    ranked = rank_groups(
        groups, Config(), frame_interval_ns=0.01, md_ns_per_run=0.02, frame_verdict="GREEN"
    )
    rows = rows_for(
        ranked, source_mode="ppi", reference_pdb="ref.pdb", n_poses=1, n_replicas=1, row_id="L1"
    )
    observed = [
        row
        for row in rows
        if row["pharmacophore_type"] == "LumpedHydrophobe" and float(row["occupancy"]) > 0
    ]
    assert len(observed) == 2, observed
    # **原子名のラベルは同じ**（この検査の前提）。
    assert len({str(row["point_atoms"]) for row in observed}) == 1, observed
    # **残基が違うので 2 点出る。**
    chosen = select_points(rows, 4)
    assert len(chosen) == 2, chosen
    assert {str(c["ligand_resseq"]) for c in chosen} == {"7", "24"}, chosen


def test_the_published_cooccurrence_matches_the_selection() -> None:
    """**退行テスト。公開レポートが選点の判断と食い違っていた。**

    レビュー指摘 [P2] 2 件。どちらも「共起を 2 箇所で別の入力から計算していた」
    ことが原因で、計算する場所を 1 つにした。

    1. **選点が除外した行で点が支持された。** Phe110 の行を
       `identity_unresolved` にすると、選点は正しく除外して共起 0 回なのに、
       公開レポートは全行から再集計して「確認済み・共起 1 回」と報告した。
    2. **1 行でも記録が見つかれば確認済みにしていた。** Phe110 のフレーム記録
       だけを抜くと、`n_frames_all_points=0` と `cooccurrence_verified=true` を
       同時に返した。
    """
    import tempfile
    from pathlib import Path

    from kagigata.exports.kagiana_query import write_queries_per_mode
    from kagigata.io.schema import COLUMN_NAMES

    ring = "CD1+CD2+CE1+CE2+CG+CZ"

    def row(rank: int, kind: str, resseq: int, x: float, atoms: str, flags: str = "") -> dict:
        made = dict.fromkeys(COLUMN_NAMES, "")
        made.update(
            {
                "ID": "L1",
                "rank": rank,
                "tier": "core",
                "score": "0.9",
                "interaction_id": f"i{rank}",
                "pharmacophore_type": kind,
                "point_from_fdef": "True",
                "localized": "True",
                "x": x,
                "y": 0.0,
                "z": 0.0,
                "r68": 0.5,
                "protein_chain": "A",
                "protein_resseq": resseq,
                "protein_resname": "PHE",
                "protein_atoms": "CG",
                "ligand_feature_id": "PHE7.B:ring" if kind != "Donor" else "ARG8.B:NE+NH1+NH2",
                "ligand_chain": "B",
                "ligand_resseq": 7 if kind != "Donor" else 8,
                "ligand_resname": "PHE" if kind != "Donor" else "ARG",
                "ligand_atom_names": "CG",
                "point_atoms": atoms,
                "interaction_type": "Hydrophobic" if kind != "Donor" else "HBDonor",
                "binding_mode_id": "pose_0",
                "subsite_index": "0",
                "occupancy": "0.5",
                "flags": flags,
                "reference_pdb": "ref.pdb",
                "frame_verdict": "GREEN",
            }
        )
        return made

    def record(frame: int, resseq: int, interaction: str, feature: str, x: float) -> dict[str, Any]:
        return {
            "run_id": "rep0",
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "A",
            "protein_resseq": resseq,
            "protein_icode": "",
            "protein_resname": "PHE",
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "strict": False,
            "distance_a": 3.5,
            "angle_deg": 160.0,
            "protein_atoms": "CG",
            "ligand_atoms": "CG",
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }

    def publish(rows: list[dict], records: list[dict]) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            return write_queries_per_mode(Path(tmp), {0: rows}, top_k=4, records=records)[0]

    full_records = [
        record(0, 109, "Hydrophobic", "PHE7.B:ring", 0.0),
        record(1, 110, "Hydrophobic", "PHE7.B:ring", 0.0),
        record(1, 60, "HBDonor", "ARG8.B:NE+NH1+NH2", 5.0),
    ]
    rows = [
        row(1, "LumpedHydrophobe", 109, 0.0, ring),
        row(2, "LumpedHydrophobe", 110, 0.0, ring),
        row(3, "Donor", 60, 5.0, "NH2"),
    ]

    # 対照: 記録が揃っていれば共起 1 回・確認済み。
    written = publish(rows, full_records)
    assert written["cooccurrence_verified"] is True, written
    assert written["cooccurrence"]["n_frames_all_points"] == 1, written["cooccurrence"]

    # 1. 選点が除外した行（`identity_unresolved`）で支持してはいけない。
    unresolved = [
        rows[0],
        row(2, "LumpedHydrophobe", 110, 0.0, ring, flags="identity_unresolved"),
        rows[2],
    ]
    written = publish(unresolved, full_records)
    assert "原子の帰属が決まらない" in written["points_note"], written["points_note"]
    assert written["cooccurrence"]["n_frames_all_points"] == 0, (
        f"選点が外した行で共起を数えている: {written['cooccurrence']}"
    )

    # 2. 支持する接触の記録が 1 件でも欠けたら未検証。数も空にする。
    missing_records = [
        r for r in full_records if not (r["frame"] == 1 and r["protein_resseq"] == 110)
    ]
    written = publish(rows, missing_records)
    assert written["cooccurrence_verified"] is False, written
    report = written["cooccurrence"]
    assert report["missing_points"] == ["i2"], report
    assert report["n_frames_all_points"] is None, f"確かめていないのに数を出している: {report}"
    assert "接触" in written["cooccurrence_note"], written["cooccurrence_note"]
