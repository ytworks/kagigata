"""スナップショットの入力の読み取りと検証。

**ここで検査するのは「拒否が効くこと」である。** このモードで最も起きやすい誤りは
**別の座標系の SDF を渡すこと**で、通してしまうと MD を流さない分だけ速く、
意味のない成果物が出る。

座標系の不一致は 2 通りに現れるので、両方を見る必要がある:

- 遠くに落ちる → 接触が 0 件（`NO_INTERFACE`）
- タンパク質の内部に入る → 最短距離が化学的にあり得ない（`INVALID_LIGAND_SDF`）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kagigata.errors import ErrorCode
from kagigata.inputs.contacts import count_contacts_near, min_distance_to
from kagigata.inputs.ligand_file import LigandFileError, read_posed_ligand
from kagigata.inputs.structure import read_structure

RECEPTOR = Path(__file__).resolve().parents[1] / "data" / "receptor.pdb"


def _write_sdf(path: Path, smiles: str, *, with_hydrogens: bool, three_d: bool = True) -> Path:
    """SMILES から SDF を 1 つ書く。**種を固定する**（配座を決定的にする）。"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.MolFromSmiles(smiles)
    assert molecule is not None, smiles
    molecule = Chem.AddHs(molecule)
    if three_d:
        assert AllChem.EmbedMolecule(molecule, randomSeed=20261207) == 0, smiles
    else:
        AllChem.Compute2DCoords(molecule)
    if not with_hydrogens:
        molecule = Chem.RemoveHs(molecule)
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


# --------------------------------------------------------------------------
# SDF を読む
# --------------------------------------------------------------------------
def test_a_posed_ligand_carries_its_chemistry(tmp_path: Path) -> None:
    """**結合次数と形式電荷が SDF から来ること。**

    ベンザミジンの `[NH2+]` が中性に戻ると、Asp との塩橋が H 結合として報告される
    （`docs/protocol.md`）。SDF を使う理由そのものなので、電荷が生き残ることを見る。
    """
    sdf = _write_sdf(tmp_path / "lig.sdf", "NC(=[NH2+])c1ccccc1", with_hydrogens=True)

    posed = read_posed_ligand(sdf)

    assert posed.record["net_charge"] == 1
    assert posed.record["hydrogens_added"] is False
    assert posed.record["n_heavy_atoms"] == 9
    assert posed.heavy_coordinates.shape == (9, 3)
    assert np.all(np.isfinite(posed.heavy_coordinates))
    # 芳香環が生きていること（PDB 経由だと失われる情報）。
    assert any(atom.GetIsAromatic() for atom in posed.molecule.GetAtoms())
    assert posed.record["sha256"]


def test_missing_hydrogens_are_added_and_recorded(tmp_path: Path) -> None:
    """**水素は足すが、足したことを記録する。**

    足した位置は結合の幾何から理想化したもので、測ったものではない。
    黙って足すと、利用者は入力に水素があったと思う。
    """
    sdf = _write_sdf(tmp_path / "lig.sdf", "c1ccccc1O", with_hydrogens=False)

    posed = read_posed_ligand(sdf)

    assert posed.record["hydrogens_added"] is True
    assert any(atom.GetAtomicNum() == 1 for atom in posed.molecule.GetAtoms())
    # 重原子の数は変わらない。
    assert posed.record["n_heavy_atoms"] == 7


def test_hydrogens_can_be_left_alone(tmp_path: Path) -> None:
    sdf = _write_sdf(tmp_path / "lig.sdf", "c1ccccc1O", with_hydrogens=False)

    posed = read_posed_ligand(sdf, add_hydrogens=False)

    assert posed.record["hydrogens_added"] is False
    assert not any(atom.GetAtomicNum() == 1 for atom in posed.molecule.GetAtoms())


# --------------------------------------------------------------------------
# 拒否
# --------------------------------------------------------------------------
def test_a_missing_file_is_named(tmp_path: Path) -> None:
    with pytest.raises(LigandFileError) as caught:
        read_posed_ligand(tmp_path / "nope.sdf")

    assert caught.value.code == ErrorCode.INVALID_LIGAND_SDF
    assert "nope.sdf" in caught.value.message
    assert caught.value.hint


def test_two_molecules_are_refused_not_silently_truncated(tmp_path: Path) -> None:
    """**先頭を黙って採らない。**

    複数のポーズを 1 ファイルに入れると、どのポーズを解析したのかが成果物から
    分からなくなる。黙って解決せず拒否する（家の規則）。
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    path = tmp_path / "two.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        for smiles in ("c1ccccc1O", "CCO"):
            molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
            assert AllChem.EmbedMolecule(molecule, randomSeed=20261207) == 0
            writer.write(molecule)
    finally:
        writer.close()

    with pytest.raises(LigandFileError) as caught:
        read_posed_ligand(path)

    assert "2 個" in caught.value.message
    assert caught.value.code == ErrorCode.INVALID_LIGAND_SDF


def test_an_empty_sdf_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "empty.sdf"
    path.write_text("", encoding="utf-8")

    with pytest.raises(LigandFileError):
        read_posed_ligand(path)


def test_a_2d_conformer_is_refused(tmp_path: Path) -> None:
    """**2D の座標はポケットの中の位置を表さない。**

    この経路は配座を発生させないので、2D を受けると z = 0 の平面に貼り付いた
    「配位子」を解析することになる。
    """
    sdf = _write_sdf(tmp_path / "flat.sdf", "c1ccccc1O", with_hydrogens=True, three_d=False)

    with pytest.raises(LigandFileError) as caught:
        read_posed_ligand(sdf)

    assert "2D" in caught.value.message


def test_a_molecule_rdkit_cannot_sanitize_is_refused(tmp_path: Path) -> None:
    """sanitize に失敗する価数は読めない。**黙って None を飛ばさない。**"""
    path = tmp_path / "bad.sdf"
    path.write_text(
        "bad\n"
        "  manual\n"
        "\n"
        "  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0 15  0  0  0  0  0  0\n"
        "M  END\n"
        "$$$$\n",
        encoding="utf-8",
    )

    with pytest.raises(LigandFileError):
        read_posed_ligand(path)


# --------------------------------------------------------------------------
# 座標系の不一致 — 2 通りの現れ方を両方捕まえる
# --------------------------------------------------------------------------
def test_a_ligand_far_from_the_receptor_has_no_contacts(tmp_path: Path) -> None:
    """**別の座標系の配位子は遠くに落ちる。** 接触が 0 件になる。"""
    sdf = _write_sdf(tmp_path / "lig.sdf", "c1ccccc1O", with_hydrogens=True)
    posed = read_posed_ligand(sdf)
    info = read_structure(RECEPTOR)
    far = posed.heavy_coordinates + np.array([500.0, 0.0, 0.0])

    assert count_contacts_near(info, None, far) == 0
    assert min_distance_to(info, None, far) > 100.0


def test_a_ligand_placed_on_the_receptor_has_contacts(tmp_path: Path) -> None:
    """**肯定の向きも見る。** 遠いときに 0 になるだけでは、常に 0 でも通る。

    受容体の重原子の 1 つに配位子の重心を重ねる（衝突はするが、ここで見るのは
    「近ければ接触が数えられること」だけ）。
    """
    sdf = _write_sdf(tmp_path / "lig.sdf", "c1ccccc1O", with_hydrogens=True)
    posed = read_posed_ligand(sdf)
    info = read_structure(RECEPTOR)
    target = info.heavy_atoms(None)[0]
    placed = posed.heavy_coordinates - posed.heavy_coordinates.mean(axis=0) + target

    assert count_contacts_near(info, None, placed) > 0
    assert min_distance_to(info, None, placed) < 2.0


def test_the_chain_selection_means_the_same_as_heavy_atoms(tmp_path: Path) -> None:
    """**`None` は全鎖、`()` は空集合。** 取り違えると界面の検査が常に失敗する。

    `RECEPTOR_CHAINS` が空の行で受容体を `()` として渡すと、接触が必ず 0 件になり
    「界面が無い」と拒否する。実在の入力を全部弾く形の誤りなので、意味を固定する。
    """
    info = read_structure(RECEPTOR)
    points = info.heavy_atoms(None)[:5]

    assert count_contacts_near(info, None, points) > 0
    assert count_contacts_near(info, (), points) == 0


def test_an_empty_selection_is_infinitely_far_not_zero(tmp_path: Path) -> None:
    """**空集合との距離は 0.0 ではなく `inf`。**

    「原子が無い」と「原子が重なっている」は逆の意味なので、0.0 を返すと
    呼び手が後者と読み、めり込みの検査が常に成立してしまう。
    """
    info = read_structure(RECEPTOR)

    assert min_distance_to(info, ("ZZ",), np.zeros((1, 3))) == float("inf")
    assert count_contacts_near(info, ("ZZ",), np.zeros((1, 3))) == 0
