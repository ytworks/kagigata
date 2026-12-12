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


def _write_partially_hydrogenated_sdf(path: Path) -> Path:
    """環の水素だけを明示し、アミジンの N–H を暗黙のままにした SDF。

    描画ソフトから出てくる現実の形である。**窒素の水素だけが原子として
    存在しない**ので、供与体を見る相互作用がそこだけ落ちる。
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    full = Chem.AddHs(Chem.MolFromSmiles("NC(=[NH2+])c1ccccc1"))
    assert AllChem.EmbedMolecule(full, randomSeed=20261207) == 0
    partial = Chem.RWMol(full)
    drop = [
        atom.GetIdx()
        for atom in full.GetAtoms()
        if atom.GetAtomicNum() == 1 and atom.GetNeighbors()[0].GetAtomicNum() == 7
    ]
    assert drop, "窒素に付いた水素が無い"
    for index in sorted(drop, reverse=True):
        partial.RemoveAtom(index)
    # **窒素の valence を固定しない。** `RemoveAtom` だけだと `AddHs` が立てた
    # `NoImplicit` が残り、SDWriter が valence 欄を書いて「水素は 0 本」と
    # 言い切る分子になる。本物の SDF にその概念は無いので、描画ソフトが出すのは
    # こちらの形である（実測: 固定すると暗黙 2、外すと暗黙 4）。
    for atom in partial.GetAtoms():
        if atom.GetAtomicNum() == 7:
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(0)
    molecule = partial.GetMol()
    Chem.SanitizeMol(molecule)

    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def test_partially_explicit_hydrogens_are_completed(tmp_path: Path) -> None:
    """**水素が 1 つでもあれば足さない、では駄目。**

    環の水素だけが明示で供与体の N–H が暗黙の SDF では、窒素の水素が原子として
    存在しないまま下流に行く。ProLIF は原子としての水素を見るので、**その
    H 結合は原理的に検出されない**（実測で Pro36 との 2.80 Å が消えた）。

    判定は「暗黙の水素が残っているか」でなければならない。
    """
    from rdkit import Chem

    sdf = _write_partially_hydrogenated_sdf(tmp_path / "partial.sdf")
    before = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=True)[0]
    assert before is not None
    n_before = before.GetNumAtoms()
    kept = np.array(before.GetConformer().GetPositions(), dtype=float)
    assert any(atom.GetAtomicNum() == 1 for atom in before.GetAtoms()), (
        "このフィクスチャは水素を部分的に持っていなければ意味が無い"
    )

    posed = read_posed_ligand(sdf)

    donors = [
        atom
        for atom in posed.molecule.GetAtoms()
        if atom.GetAtomicNum() == 7 and any(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
    ]
    assert len(donors) == 2, "アミジンの両方の窒素に水素が付いていること"
    assert posed.record["hydrogens_were_partial"] is True
    assert posed.record["n_hydrogens_added"] == 4
    assert posed.record["n_hydrogens_in_file"] == 5
    # 形式電荷は SDF のものが生きていること（足した水素が電荷を変えない）。
    assert posed.record["net_charge"] == 1

    # **SDF にあった座標はそのまま。** 足したのは足りない分だけである。
    after = np.array(posed.molecule.GetConformer().GetPositions(), dtype=float)
    assert np.allclose(after[:n_before], kept, atol=0.0)


def test_fully_explicit_hydrogens_are_not_reported_as_partial(tmp_path: Path) -> None:
    """全部明示されていれば「部分的だった」とは言わない（上の裏返し）。"""
    sdf = _write_sdf(tmp_path / "lig.sdf", "NC(=[NH2+])c1ccccc1", with_hydrogens=True)

    posed = read_posed_ligand(sdf)

    assert posed.record["hydrogens_were_partial"] is False
    assert posed.record["n_hydrogens_added"] == 0
    assert posed.record["n_hydrogens_in_file"] == 9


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

    assert "2 件" in caught.value.message
    assert caught.value.code == ErrorCode.INVALID_LIGAND_SDF


def test_a_second_record_that_fails_to_parse_is_refused(tmp_path: Path) -> None:
    """**読めた数ではなくレコードの数を見る。**

    末尾のレコードが sanitize で落ちると、読めた分子は 1 個になる。「1 個より
    多いか」だけを見ていると**先頭を黙って採る**ことになり、2 つ目のポーズが
    在ったことが成果物のどこにも残らない。

    実測で、5 価の炭素を足した SDF は `len(supplier)=2` / 読めたのは 1 件になる。
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    good = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(good, randomSeed=20261207) == 0
    bad = (
        "bad\n     manual\n\n"
        "  6  5  0  0  0  0  0  0  0  0999 V2000\n"
        + "".join(
            f"    0.0000    0.0000    {index:.4f} {symbol}   0  0\n"
            for index, symbol in enumerate(["C", "H", "H", "H", "H", "H"])
        )
        + "".join(f"  1  {index}  1  0\n" for index in range(2, 7))
        + "M  END\n"
    )
    path = tmp_path / "good_then_bad.sdf"
    path.write_text(Chem.MolToMolBlock(good) + "$$$$\n" + bad + "$$$$\n", encoding="utf-8")

    with pytest.raises(LigandFileError) as caught:
        read_posed_ligand(path)

    assert caught.value.code == ErrorCode.INVALID_LIGAND_SDF
    # **両方の数を名乗ること。** 「2 件あって 1 件だけ読めた」が診断の中身である。
    assert "2 件" in caught.value.message
    assert "1 件" in caught.value.message


def test_a_short_broken_record_is_refused(tmp_path: Path) -> None:
    """**数えるのを列挙より先にする**（レビュー指摘 [P2] 2 巡目）。

    `len(SDMolSupplier)` は列挙で値が変わる。実測で、正常な 1 件の後ろに
    `junk` と `$$$$` の 2 行を足した SDF は**列挙前が 2、列挙後が 1** になる
    （読めない短いレコードに当たった時点で RDKit が数え直す）。列挙してから
    数えていたので 1 件と読めて検査を素通りし、**先頭を黙って採っていた。**
    """
    good = (Path(__file__).resolve().parents[1] / "data" / "ligand_posed.sdf").read_text(
        encoding="utf-8"
    )
    path = tmp_path / "trailing_junk.sdf"
    path.write_text(good + "junk\n$$$$\n", encoding="utf-8")

    with pytest.raises(LigandFileError) as caught:
        read_posed_ligand(path)

    assert caught.value.code == ErrorCode.INVALID_LIGAND_SDF
    assert "2 件" in caught.value.message


def test_a_second_record_behind_blank_lines_is_refused(tmp_path: Path) -> None:
    """**RDKit が数えないレコードもテキストで捕まえる**（レビュー指摘 3 巡目 [P2]）。

    正常な SDF を 2 つ連結し、最初の `$$$$` と 2 つ目のブロックのあいだに空行を
    3 行挟むと、**分子ブロックと `$$$$` が各 2 個あるのに `len(supplier)` は
    列挙前も後も 1** になる（実測）。数えるだけでは捕まらないので、第 1 レコードの
    終端より後ろに空白以外の内容があるかをテキストで見る。
    """
    good = (Path(__file__).resolve().parents[1] / "data" / "ligand_posed.sdf").read_text(
        encoding="utf-8"
    )
    head, _, _rest = good.partition("$$$$\n")
    path = tmp_path / "blank_separated.sdf"
    path.write_text(head + "$$$$\n\n\n\n" + good, encoding="utf-8")

    # 前提: RDKit の数え方では 1 件に見える（これが捕まらない理由）。
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    assert len(Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)) == 1

    with pytest.raises(LigandFileError) as caught:
        read_posed_ligand(path)

    assert caught.value.code == ErrorCode.INVALID_LIGAND_SDF
    assert "$$$$" in caught.value.message


def test_trailing_blank_lines_are_allowed(tmp_path: Path) -> None:
    """**末尾の空行は許す**（対照）。書き手によって付くし、情報を運ばない。

    ここで拒否すると、正常な SDF が書き手の癖で落ちる。
    """
    good = (Path(__file__).resolve().parents[1] / "data" / "ligand_posed.sdf").read_text(
        encoding="utf-8"
    )
    path = tmp_path / "trailing_blanks.sdf"
    path.write_text(good.rstrip("\n") + "\n\n\n\n", encoding="utf-8")

    assert read_posed_ligand(path).record["n_heavy_atoms"] > 0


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


def test_the_old_import_path_still_works() -> None:
    """**移した関数は元の入口からも引けること**（レビュー指摘 [P2]）。

    `count_interface_contacts` は長く `inputs/structure` の入口だった。
    `inputs/contacts` に移したことを外から `ImportError` で知らされるのは
    筋が悪い（計画が他の 2 件の移動で「再公開して既存の入口を壊さない」と
    決めている規約でもある）。
    """
    from kagigata.inputs import contacts, structure

    for name in (
        "count_interface_contacts",
        "count_contacts_near",
        "min_distance_to",
        "MIN_INTERFACE_CONTACTS",
        "DEFAULT_CONTACT_CUTOFF_A",
    ):
        assert getattr(structure, name) is getattr(contacts, name), name
        assert name in structure.__all__, f"{name} が __all__ に無い"
