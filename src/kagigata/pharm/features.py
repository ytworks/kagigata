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


def fdef_feature_weights(
    mol: Any,
) -> dict[int, dict[str, tuple[tuple[int, ...], tuple[float, ...]]]]:
    """原子番号 → {feature family: (そのフィーチャの原子, **正規化した重み**)}。

    **重みが要るのは kagiana と座標を一致させるため。** fdef のフィーチャは
    原子ごとに重みを持ち、RDKit の `GetPos()` は重み付き重心を返す。kagiana は
    同じ fdef を使うので、こちらが素の重心を出すと**同じ分子の同じ配座で点が
    ずれる**（レビュー指摘 [P1]）。

    実測した差: 酢酸イオンの `ZnBinder5` は 4 原子のうちカルボキシラートの
    酸素 2 つだけに重み 0.5 を持ち、素の重心とは **0.70 Å** ずれる。
    他の族（`Donor` / `Acceptor` / `Aromatic` / `PosIonizable` /
    `NegIonizable` / `Hydrophobe` / `LumpedHydrophobe`）は一様だった。
    一様でない族が 1 つでもある以上、重みを無視してはいけない。

    **重みは Python に出ていない**（`MolChemicalFeature` に `GetWeights` が無い）。
    そこで探りを入れて復元する: 対象の原子だけを (1,0,0) に、他を原点に置いた
    配座で `GetPos()` を呼ぶと、x 成分がその原子の正規化重みになる。
    復元した重みでの重心は RDKit の `GetPos()` と**完全に一致**した（差 0.0）。

    同じ族のフィーチャが複数当たるときは**原子数の多い方**を採る。
    ベンザミジンのアミジンは `PosIonizable` として `PosN (3,)` と
    `Guanidine (0,1,3,2)` の両方に当たるが、欲しいのは荷電基全体の点である
    （片方の窒素を使うとフレームごとに点が飛ぶ。計画 §3.2）。
    """
    import os

    from rdkit import Chem, RDConfig
    from rdkit.Chem import ChemicalFeatures

    path = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(path)
    features = list(factory.GetFeaturesForMol(mol))
    if not features:
        return {}

    # 探り用の配座を 1 つ足す（既存の配座には触らない）。
    probe_id = mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    probe = mol.GetConformer(probe_id)
    origin = (0.0, 0.0, 0.0)
    try:
        best: dict[tuple[int, str], Any] = {}
        for feature in features:
            family = str(feature.GetFamily())
            atoms = tuple(int(index) for index in feature.GetAtomIds())
            for index in atoms:
                key = (index, family)
                if key not in best or len(atoms) > len(best[key][0]):
                    best[key] = (atoms, feature)

        weights_of: dict[int, tuple[float, ...]] = {}
        for atoms, feature in best.values():
            if id(feature) in weights_of:
                continue
            recovered: list[float] = []
            for target in atoms:
                for index in range(mol.GetNumAtoms()):
                    probe.SetAtomPosition(index, origin)
                probe.SetAtomPosition(target, (1.0, 0.0, 0.0))
                # **キャッシュを消す。** 消さないと最初の配座の点が返る。
                feature.ClearCache()
                recovered.append(float(feature.GetPos(probe_id).x))
            total = sum(recovered)
            weights_of[id(feature)] = (
                tuple(value / total for value in recovered)
                if total > 1e-9
                else tuple(1.0 / len(atoms) for _ in atoms)
            )
            feature.ClearCache()
    finally:
        mol.RemoveConformer(probe_id)

    assigned: dict[int, dict[str, tuple[tuple[int, ...], tuple[float, ...]]]] = {}
    for (index, family), (atoms, feature) in best.items():
        assigned.setdefault(index, {})[family] = (atoms, weights_of[id(feature)])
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
    "fdef_feature_weights",
    "feature_atoms_for",
    "feature_key",
    "fold_symmetry",
    "rdkit_features",
]
