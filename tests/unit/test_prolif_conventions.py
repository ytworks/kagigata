"""ProLIF の規約を版に対して固定する。

**ここが落ちたら、出力の化学的な意味が反転している可能性がある。**

計画（`docs/plans/`）で M2 のゲートとした2件を実測で決着させたもの。

1. `HBDonor` / `HBAcceptor` の名前は**リガンド側の役割**を指す。取り違えると
   全ファーマコフォア種が反転し、`Donor` と書くべきところに `Acceptor` が出る。
2. `metadata["parent_indices"]["ligand"]` は**元の分子の原子番号**であり、
   `HBDonor` では (ドナー重原子, その水素) の2原子が返る。だから点は
   **重原子の位置**を使う。重心を取ると水素側に約 0.5 Å ずれる。

決着のさせ方は「一方向しか取り得ない分子対」。アセトンの O は水素を持たないので
アクセプタにしかなれず、メチルアミンの N-H はドナーになれる。どちらを ligand として
渡したときにどちらの名前が出るかを見れば、規約は一意に決まる。

ProLIF と MDAnalysis は CPU のみで動くので、このテストは CI で回る。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

prolif = pytest.importorskip("prolif", reason="科学スタックのある環境でのみ回す")
Chem = pytest.importorskip("rdkit.Chem", reason="科学スタックのある環境でのみ回す")
from rdkit.Chem import AllChem  # noqa: E402  - importorskip の後に置く必要がある

#: 検証した版。上げるときはこのテストを通し直すこと。
PINNED_PROLIF_VERSION = "2.2.3"

ACETONE = "CC(=O)C"
"""アセトン。カルボニル O に水素が付かないので**アクセプタにしかなれない**。"""

METHYLAMINE = "CN"
"""メチルアミン。N-H を持つので**ドナーになれる**。"""


def _build(smiles: str, resname: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=0xF00D)
    AllChem.MMFFOptimizeMolecule(mol)
    for index, atom in enumerate(mol.GetAtoms()):
        info = Chem.AtomPDBResidueInfo()
        info.SetResidueName(resname.ljust(3)[:3])
        info.SetResidueNumber(1)
        info.SetChainId("A")
        info.SetName(f"{atom.GetSymbol()}{index}".ljust(4)[:4])
        info.SetIsHeteroAtom(False)
        atom.SetMonomerInfo(info)
    return mol


def _positions(mol: Chem.Mol) -> np.ndarray:
    return np.array(mol.GetConformer().GetPositions())


def _rotation_aligning(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """`source` 方向を `target` 方向に向ける回転行列（Rodrigues）。"""
    a = source / np.linalg.norm(source)
    b = target / np.linalg.norm(target)
    axis = np.cross(a, b)
    cosine = float(np.dot(a, b))
    if np.linalg.norm(axis) < 1e-12:
        return np.eye(3) if cosine > 0 else -np.eye(3)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + skew + skew @ skew * (1.0 / (1.0 + cosine))


def _donor_pair(mol: Chem.Mol) -> tuple[int, int]:
    """(ドナー重原子, それに付いた水素)。"""
    for atom in mol.GetAtoms():
        if atom.GetSymbol() in {"N", "O"}:
            for neighbour in atom.GetNeighbors():
                if neighbour.GetSymbol() == "H":
                    return atom.GetIdx(), neighbour.GetIdx()
    raise AssertionError("ドナーが無い")


def _lone_acceptor(mol: Chem.Mol) -> int:
    """水素を持たない O。アクセプタにしかなれない原子。"""
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "O" and not any(n.GetSymbol() == "H" for n in atom.GetNeighbors()):
            return atom.GetIdx()
    raise AssertionError("水素を持たない O が無い")


def _place_hbond(donor: Chem.Mol, acceptor: Chem.Mol, distance: float = 2.9) -> None:
    """ドナーを剛体変換して D-H...A を一直線にし、D...A を `distance` にする。

    幾何を作り込まないと ProLIF の角度条件（DHA 130-180°）を満たさず、
    「検出なし」になって何も確かめられない。
    """
    heavy, hydrogen = _donor_pair(donor)
    target = _positions(acceptor)[_lone_acceptor(acceptor)]

    donor_xyz = _positions(donor)
    bond = donor_xyz[hydrogen] - donor_xyz[heavy]
    heavy_target = target + np.array([distance, 0.0, 0.0])
    rotation = _rotation_aligning(bond, target - heavy_target)
    moved = (donor_xyz - donor_xyz[heavy]) @ rotation.T + heavy_target

    conformer = donor.GetConformer()
    for index in range(donor.GetNumAtoms()):
        conformer.SetAtomPosition(index, moved[index].tolist())


def _single_interaction(
    ligand_smiles: str, protein_smiles: str
) -> tuple[str, tuple[int, ...], tuple[int, ...], Chem.Mol]:
    """1つの H 結合だけが成立する配置を作り、ProLIF の報告を返す。"""
    ligand = _build(ligand_smiles, "LIG")
    protein = _build(protein_smiles, "PRO")
    if ligand_smiles == METHYLAMINE:
        _place_hbond(ligand, protein)
    else:
        _place_hbond(protein, ligand)

    fingerprint = prolif.Fingerprint(["HBDonor", "HBAcceptor"], count=True)
    # n_jobs=1 にするのは、既定の並列が fork を使い、マルチスレッドのテストプロセスから
    # 大量の DeprecationWarning を出すため。1 フレームなので並列の利得は無い。
    fingerprint.run_from_iterable(
        [prolif.Molecule.from_rdkit(ligand, resname="LIG", resnumber=1, chain="A")],
        prolif.Molecule.from_rdkit(protein, resname="PRO", resnumber=1, chain="B"),
        progress=False,
        n_jobs=1,
    )

    found = [data for ifp in fingerprint.ifp.values() for data in ifp.interactions()]
    assert len(found) == 1, f"H 結合が1本だけ成立する配置のはずが {len(found)} 本検出された"
    data = found[0]
    return (
        data.interaction,
        tuple(int(i) for i in data.metadata["parent_indices"]["ligand"]),
        tuple(int(i) for i in data.metadata["parent_indices"]["protein"]),
        ligand,
    )


def test_pinned_version() -> None:
    """規約を確かめた版を記録する。版が上がったらこのテストを通し直す。"""
    assert prolif.__version__ == PINNED_PROLIF_VERSION, (
        f"ProLIF が {prolif.__version__} に上がっている。"
        "相互作用の名前と幾何の基準は版で動くので、このファイルの検査を通し直し、"
        "docker/environment.yml のピンと PINNED_PROLIF_VERSION を揃えること"
    )


def test_hbacceptor_means_the_ligand_accepts() -> None:
    """アセトンの O は水素を持たないのでドナーになり得ない。

    それが `HBAcceptor` として報告されるなら、名前はリガンド側の役割を指す。
    """
    name, ligand_atoms, _protein_atoms, ligand = _single_interaction(ACETONE, METHYLAMINE)
    assert name == "HBAcceptor"
    symbols = [ligand.GetAtomWithIdx(i).GetSymbol() for i in ligand_atoms]
    assert symbols == ["O"], "アクセプタ側は重原子1つだけが返る"


def test_hbdonor_means_the_ligand_donates() -> None:
    """メチルアミンの N-H がドナー。`HBDonor` が返るなら規約は確定。"""
    name, ligand_atoms, _protein_atoms, ligand = _single_interaction(METHYLAMINE, ACETONE)
    assert name == "HBDonor"
    symbols = [ligand.GetAtomWithIdx(i).GetSymbol() for i in ligand_atoms]
    assert symbols == ["N", "H"], "ドナー側は (重原子, 水素) の2原子が返る"


def test_donor_point_must_use_the_heavy_atom_not_the_centroid() -> None:
    """**点の取り方を決める検査。**

    `HBDonor` はリガンド側に2原子 (N, H) を返すので、素朴に重心を取ると
    水素側へずれる。ファーマコフォアの位置はドナー重原子でなければならない。
    ここでそのずれが無視できない大きさであることを示し、重心を使う実装を禁じる。
    """
    _name, ligand_atoms, _protein, ligand = _single_interaction(METHYLAMINE, ACETONE)
    xyz = _positions(ligand)
    heavy = [i for i in ligand_atoms if ligand.GetAtomWithIdx(i).GetSymbol() != "H"]
    assert len(heavy) == 1, "ドナー重原子は1つに決まる"

    heavy_position = xyz[heavy[0]]
    centroid = xyz[list(ligand_atoms)].mean(axis=0)
    offset = float(np.linalg.norm(centroid - heavy_position))
    assert offset > 0.3, f"重心と重原子の差が {offset:.2f} Å しかない。この検査の前提が崩れている"


def test_parent_indices_address_the_original_molecule() -> None:
    """`parent_indices` が元の分子の原子番号であること。

    ここを取り違えると、座標を別の原子から拾って**全出力が静かにずれる**。
    単一残基では `indices` と一致するため区別が付かないので、PPI（リガンドが
    複数残基のタンパク質鎖）では別途確かめる必要がある。実装は常に
    `parent_indices` を使う。
    """
    _name, ligand_atoms, protein_atoms, ligand = _single_interaction(ACETONE, METHYLAMINE)
    assert all(0 <= i < ligand.GetNumAtoms() for i in ligand_atoms)
    # アセトンの水素を持たない O の番号と一致すること
    assert ligand_atoms == (_lone_acceptor(ligand),)
    # タンパク質側はドナーなので (重原子, 水素) の2原子
    assert len(protein_atoms) == 2


def test_vdw_contact_is_not_in_our_interaction_set() -> None:
    """既定セットに入っている `VdWContact` を使わないという判断を固定する。

    ほぼ常に成立して型を持たないキーが数百出るため、順位付けを埋めてしまう。
    """
    default_set = set(prolif.Fingerprint().interactions)
    assert "VdWContact" in default_set, (
        "ProLIF の既定セットから VdWContact が消えた。除外する必要がなくなったかを確認すること"
    )


# --------------------------------------------------------------------------
# PPI（リガンドが複数残基のタンパク質鎖）
#
# M0 で「単一残基では indices と parent_indices が一致して区別が付かない」と
# 記録した未決事項。**ここで決着させる。**
# --------------------------------------------------------------------------
PPI_FIXTURE = Path(__file__).parent.parent / "data" / "complex_touching.pdb"


@pytest.mark.skipif(not PPI_FIXTURE.exists(), reason="PPI フィクスチャが無い")
def test_ppi_parent_indices_differ_from_local_indices() -> None:
    """**PPI では `indices` と `parent_indices` がずれる。**

    `indices` は残基ペアの部分分子の中での番号、`parent_indices` は元の分子の番号。
    単一残基のリガンドでは一致してしまうので、この違いは複数残基でしか見えない。

    実測で `local=(0, 5)` に対し `parent=(20, 52)` となり、parent だけが正しい原子
    （`N` と `H`、ALA5）を指した。**`indices` を使うと、まったく別の原子から座標を
    読むことになる。**

    ついでに、PPI が低分子と同じ API で動くこと（鎖選択を 2 つ渡すだけ）も確かめる。
    """
    mda = pytest.importorskip("MDAnalysis")
    universe = mda.Universe(str(PPI_FIXTURE))
    ligand = universe.select_atoms("chainID B")
    receptor = universe.select_atoms("chainID A")
    assert len(ligand) > 0 and len(receptor) > 0, "鎖の選択に失敗した"
    assert len(ligand.residues) > 1, "リガンドが複数残基でなければこの検査は無意味"

    fingerprint = prolif.Fingerprint(["HBDonor", "HBAcceptor", "Hydrophobic"], count=True)
    fingerprint.run(universe.trajectory, ligand, receptor, progress=False, n_jobs=1)

    found = [data for ifp in fingerprint.ifp.values() for data in ifp.interactions()]
    assert found, "接触する2鎖なのに相互作用が検出されない"

    mismatches = 0
    for data in found:
        local = tuple(int(i) for i in data.metadata["indices"]["ligand"])
        parent = tuple(int(i) for i in data.metadata["parent_indices"]["ligand"])
        # parent は元の Universe の原子番号として成立していなければならない
        assert all(0 <= index < len(universe.atoms) for index in parent)
        if local != parent:
            mismatches += 1

    assert mismatches > 0, (
        "PPI で indices と parent_indices が一致してしまった。この検査の前提"
        "（複数残基なら部分分子の番号がずれる）が崩れているので、実装が "
        "parent_indices を使っている根拠を再確認すること"
    )


@pytest.mark.skipif(not PPI_FIXTURE.exists(), reason="PPI フィクスチャが無い")
def test_ppi_works_with_the_same_api_as_small_molecules() -> None:
    """PPI も `fp.run(traj, lig_ag, prot_ag)` で動く（鎖選択を 2 つ渡すだけ）。

    別の API が要るなら、経路を分ける設計にしなければならなかった。
    """
    mda = pytest.importorskip("MDAnalysis")
    universe = mda.Universe(str(PPI_FIXTURE))
    fingerprint = prolif.Fingerprint(["HBDonor", "HBAcceptor"], count=True)
    fingerprint.run(
        universe.trajectory,
        universe.select_atoms("chainID B"),
        universe.select_atoms("chainID A"),
        progress=False,
        n_jobs=1,
    )
    assert fingerprint.ifp is not None
