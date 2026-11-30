"""リガンド側フィーチャの同一性。**出力の成否を決めるグルーピングキー。**

ここを誤ると2つの形で壊れる。

**1. 対称等価原子を畳まないと、1 つのファーマコフォアが占有率半分の 2 行に割れる。**
カルボキシラートの 2 つの酸素、フェニル環の等価炭素、回転するメチルの水素は、
フレームごとにどちらが相互作用に参加するか変わる。畳まないと両方が
「占有率 0.5 の別フィーチャ」になり、**どちらも報告ティアを下回って消える**。

**2. 残基＋相互作用種だけでグルーピングすると、別の基が同じ残基を叩いたときに
平均される。** 1 つの Asp を 2 つの異なるドナーが叩いていると、平均位置は
その間の何も無い点になる。だからキーにリガンド側フィーチャの同一性を入れる。

畳み方は RDKit の canonical ranking（`breakTies=False`）。対称等価な原子に同じ
順位が付くので、順位の集合をキーにすれば自動的に畳まれる。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import symmetry as _symmetry


@dataclass(frozen=True)
class LigandFeature:
    """リガンド側のフィーチャ 1 つ。グルーピングキーの一部になる。"""

    #: 安定した識別子。同じフィーチャなら同じ文字列になる。
    feature_id: str
    #: RDKit の feature family 名（`Donor` など）。無ければ空。
    family: str
    #: このフィーチャに属する原子番号（元の分子の番号）。
    atom_indices: tuple[int, ...]
    #: 対称等価で畳まれた原子番号の集合（`atom_indices` を含む）。
    equivalent_atoms: tuple[int, ...]
    #: 化学環境（SMILES 断片）。出力列 `ligand_feature_env_smiles`。
    env_smiles: str = ""


#: 畳み込みは `symmetry.py` が持つ。グラフ対称だけでは足りず（カルボキシラートは
#: `=O` と `[O-]` でグラフ上は非等価）、共鳴等価の表と併せる必要があるため。
fold_symmetry = _symmetry.fold
feature_key = _symmetry.key_for


def environment_smiles(mol: Any, atom_indices: list[int] | tuple[int, ...], radius: int = 1) -> str:
    """フィーチャの化学環境を SMILES 断片で表す。

    人が出力を見て「どの基か」を分かるようにするためのもので、グルーピングには
    使わない（環境が同じでも別のフィーチャであり得る）。
    """
    from rdkit import Chem

    try:
        atoms = set()
        for index in atom_indices:
            atoms.add(int(index))
            environment = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, int(index))
            for bond_id in environment:
                bond = mol.GetBondWithIdx(bond_id)
                atoms.add(bond.GetBeginAtomIdx())
                atoms.add(bond.GetEndAtomIdx())
        if not atoms:
            return ""
        return str(Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(atoms), canonical=True))
    except Exception:
        return ""


def build_feature(
    mol: Any,
    atom_indices: list[int] | tuple[int, ...],
    family: str = "",
) -> LigandFeature:
    """参加原子から `LigandFeature` を作る。対称を畳んだキーを持つ。"""
    folded = fold_symmetry(mol, atom_indices)
    return LigandFeature(
        feature_id=feature_key(mol, atom_indices),
        family=family,
        atom_indices=tuple(sorted(int(index) for index in atom_indices)),
        equivalent_atoms=folded,
        env_smiles=environment_smiles(mol, atom_indices),
    )


def rdkit_features(mol: Any) -> dict[int, dict[str, tuple[int, ...]]]:
    """原子番号 → {feature family: そのフィーチャの全原子}。

    疎水接触で「接触した1原子」ではなく「その疎水基全体」の重心を使うために要る。
    1原子だけを使うと、同じ基の別の原子が接触したフレームで点が飛ぶ。

    **族ごとに持つ。** 1 原子は複数のフィーチャに属する — 芳香環の炭素は
    `Aromatic` と `Hydrophobe` の両方である。以前は `setdefault` で最初に
    当たった族だけを残していたので、**ベンゼンの炭素からは `Hydrophobe` が
    引けなかった**（`Aromatic` が先に当たる）。疎水接触の点をフィーチャ全体に
    広げる経路がそこで黙って無効になっていた（レビュー指摘 [P1]）。
    docstring は「相互作用の種に合うものは呼び出し側が選ぶ」と書いていたが、
    **選べるデータが入っていなかった**。

    fdef は RDKit に同梱の `BaseFeatures.fdef`。**kagiana も同じ fdef を使う**ので、
    語彙が自動的に揃う。
    """
    import os

    from rdkit import Chem, RDConfig
    from rdkit.Chem import ChemicalFeatures

    path = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(path)
    assigned: dict[int, dict[str, tuple[int, ...]]] = {}
    for feature in factory.GetFeaturesForMol(mol):
        family = str(feature.GetFamily())
        atoms = tuple(int(index) for index in feature.GetAtomIds())
        for index in atoms:
            # 同じ族のフィーチャが 2 つ当たることもある（縮環など）。
            # そのときは**広い方**を採る（点が飛ばないほうが目的に合う）。
            current = assigned.setdefault(index, {})
            if len(atoms) > len(current.get(family, ())):
                current[family] = atoms
    _ = Chem  # import の意図を明示（fdef の読み込みに RDConfig と併せて要る）
    return assigned


def feature_atoms_for(mol: Any, atom_index: int, wanted_family: str) -> tuple[int, ...]:
    """その原子が属する、指定 family のフィーチャの全原子。

    見つからなければその原子だけを返す（推測で広げない）。
    """
    import os

    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    path = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(path)
    for feature in factory.GetFeaturesForMol(mol):
        if str(feature.GetFamily()) != wanted_family:
            continue
        atoms = tuple(int(index) for index in feature.GetAtomIds())
        if int(atom_index) in atoms:
            return atoms
    return (int(atom_index),)


__all__ = [
    "LigandFeature",
    "build_feature",
    "environment_smiles",
    "feature_atoms_for",
    "feature_key",
    "fold_symmetry",
    "rdkit_features",
]
