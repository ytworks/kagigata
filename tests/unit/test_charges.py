"""イオン化する側鎖の形式電荷。**塩橋が検出できるかを決める。**

解析は軌道のトポロジ（PDB）から RDKit に分子を作らせるが、**PDB は形式電荷を
持たない**ので、RDKit は価を満たすために暗黙の水素を足す。実測:

    ASP189 OD2  電荷 0、明示 H 0、**暗黙 H 1**   ← RDKit が足した

つまり pH 7.4 でカルボキシラート（−1）であるべき側鎖が中性のカルボン酸として
復元される。ProLIF の `Anionic` / `Cationic` は形式電荷を見るので、**塩橋が
原理的に検出されない**。実測でトリプシン–ベンザミジンの Asp189 が `HBDonor`
としてしか出なかった（本来は S1 の塩橋）。

直したあと、同じ系で `Cationic` が ASP189 と 2.76 / 3.10 / 2.89 Å で 3 件検出された。
"""

from __future__ import annotations

import pytest

from kagigata.analysis.charges import charge_summary, fix_formal_charges

pytest.importorskip("rdkit")


def _residue(pdb_text: str):
    """PDB の文字列から RDKit 分子を作る（本番と同じ読み方）。"""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromPDBBlock(pdb_text, removeHs=False, sanitize=True, proximityBonding=True)
    assert molecule is not None, "テストの PDB を RDKit が読めない"
    return molecule


#: pH 7.4 の Asp 側鎖（カルボキシラート、水素なし）。PDBFixer が出す形。
ASPARTATE = """\
ATOM      1  N   ASP A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ASP A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  CB  ASP A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  CG  ASP A   1       3.530   1.450   0.000  1.00  0.00           C
ATOM      5  OD1 ASP A   1       4.140   0.370   0.000  1.00  0.00           O
ATOM      6  OD2 ASP A   1       4.100   2.560   0.000  1.00  0.00           O
ATOM      7  C   ASP A   1       1.990  -0.760   1.200  1.00  0.00           C
ATOM      8  O   ASP A   1       1.300  -1.000   2.190  1.00  0.00           O
END
"""


def test_a_carboxylate_without_hydrogen_gets_a_negative_charge() -> None:
    """**退行テスト。** 水素の無いカルボキシラートに −1 を付けること。

    これが無いと ProLIF の `Cationic`（リガンド陽イオン ↔ タンパク質陰イオン）が
    成立せず、**塩橋が検出されない**。
    """
    molecule = _residue(ASPARTATE)
    # 修正前の状態を確かめる（RDKit が暗黙の H を足している）。
    before = [
        atom
        for atom in molecule.GetAtoms()
        if atom.GetPDBResidueInfo() and atom.GetPDBResidueInfo().GetName().strip() in ("OD1", "OD2")
    ]
    assert all(atom.GetFormalCharge() == 0 for atom in before), (
        "RDKit が最初から電荷を付けている（この検査の前提が崩れている）"
    )

    assigned = fix_formal_charges(molecule)
    assert assigned["carboxylate"] == 1, assigned

    charges = {
        atom.GetPDBResidueInfo().GetName().strip(): atom.GetFormalCharge()
        for atom in molecule.GetAtoms()
        if atom.GetPDBResidueInfo() and atom.GetPDBResidueInfo().GetName().strip() in ("OD1", "OD2")
    }
    # **どちらか一方だけ**に −1 を置く（両方だと −2 になる）。
    assert sorted(charges.values()) == [-1, 0], charges


def test_the_charge_goes_on_the_single_bonded_oxygen() -> None:
    """二重結合側に −1 を置くと価が合わない。単結合側に置くこと。"""
    molecule = _residue(ASPARTATE)
    fix_formal_charges(molecule)
    for atom in molecule.GetAtoms():
        if atom.GetFormalCharge() == -1:
            bonds = [str(bond.GetBondType()) for bond in atom.GetBonds()]
            assert bonds == ["SINGLE"], f"二重結合の酸素に電荷を置いた: {bonds}"
            assert atom.GetNumImplicitHs() == 0, "暗黙の水素が残っている"


def test_a_protonated_carboxylic_acid_is_left_neutral() -> None:
    """**明示的な水素があれば中性のまま。**

    構造は `prep.ph` でプロトン化されているので、「H がある」も観測である。
    低い pH の指定や特殊な環境でプロトン化されている側鎖に −1 を付けてはいけない。
    """
    with_hydrogen = ASPARTATE.replace(
        "END",
        "ATOM      9 HD2  ASP A   1       5.060   2.560   0.000  1.00  0.00           H\nEND",
    )
    molecule = _residue(with_hydrogen)
    assigned = fix_formal_charges(molecule)
    assert assigned["carboxylate"] == 0, "プロトン化された酸に電荷を付けた"
    assert all(atom.GetFormalCharge() == 0 for atom in molecule.GetAtoms())


def test_lysine_is_already_positive_from_its_valence() -> None:
    """RDKit は水素 3 本のアンモニウムに +1 を価から推論する。

    実測で LYS NZ は +1 になっていた。こちらで足す必要が無いことを固定しておく
    （足すと二重になる）。
    """
    lysine = """\
ATOM      1  N   LYS A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  LYS A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  CB  LYS A   1       2.000   1.420   0.000  1.00  0.00           C
ATOM      4  CG  LYS A   1       3.520   1.450   0.000  1.00  0.00           C
ATOM      5  CD  LYS A   1       4.060   2.870   0.000  1.00  0.00           C
ATOM      6  CE  LYS A   1       5.580   2.900   0.000  1.00  0.00           C
ATOM      7  NZ  LYS A   1       6.100   4.270   0.000  1.00  0.00           N
ATOM      8 HZ1  LYS A   1       7.110   4.290   0.000  1.00  0.00           H
ATOM      9 HZ2  LYS A   1       5.760   4.760   0.820  1.00  0.00           H
ATOM     10 HZ3  LYS A   1       5.760   4.760  -0.820  1.00  0.00           H
END
"""
    molecule = _residue(lysine)
    nz = next(
        atom
        for atom in molecule.GetAtoms()
        if atom.GetPDBResidueInfo() and atom.GetPDBResidueInfo().GetName().strip() == "NZ"
    )
    assert nz.GetFormalCharge() == 1, (
        f"NZ の電荷が {nz.GetFormalCharge():+d}。RDKit の価からの推論が変わったなら、"
        "`charges.py` で明示的に付ける必要がある"
    )


def test_summary_reports_the_net_charge() -> None:
    """集計を provenance に残せること。"""
    molecule = _residue(ASPARTATE)
    fix_formal_charges(molecule)
    summary = charge_summary(molecule)
    assert summary["net_formal_charge"] == -1
    assert summary["n_negative_atoms"] == 1
    assert summary["note"]
