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
    assert assigned["anionic"] == 1, assigned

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
    assert assigned["anionic"] == 0, "プロトン化された酸に電荷を付けた"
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


#: ヒドロキシル（Ser OG）。PDBFixer は H を明示的に付けるので中性のまま。
SERINE = """\
ATOM      1  N   SER A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  SER A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  CB  SER A   1       2.000   1.420   0.000  1.00  0.00           C
ATOM      4  OG  SER A   1       3.420   1.450   0.000  1.00  0.00           O
ATOM      5  HG  SER A   1       3.740   2.350   0.000  1.00  0.00           H
ATOM      6  C   SER A   1       1.990  -0.760   1.200  1.00  0.00           C
ATOM      7  O   SER A   1       1.300  -1.000   2.190  1.00  0.00           O
END
"""

#: チオラート。残基名を `CYS` にしてある（SG に水素を付けない形）。
#:
#: RDKit は `CYS` にテンプレートを持つので主鎖 C=O が入り、次数が知覚される。
#: 実測: `CYS` は ['DOUBLE', 'SINGLE']、`CYM` は ['SINGLE'] のみ。
CYSTEINATE = """\
ATOM      1  N   CYS A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  CYS A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  CB  CYS A   1       2.000   1.420   0.000  1.00  0.00           C
ATOM      4  SG  CYS A   1       3.810   1.450   0.000  1.00  0.00           S
ATOM      5  HB2 CYS A   1       1.650   1.950   0.880  1.00  0.00           H
ATOM      6  HB3 CYS A   1       1.650   1.950  -0.880  1.00  0.00           H
ATOM      7  C   CYS A   1       1.990  -0.760   1.200  1.00  0.00           C
ATOM      8  O   CYS A   1       1.300  -1.000   2.190  1.00  0.00           O
END
"""


def test_a_hydroxyl_is_left_neutral() -> None:
    """**側鎖ヒドロキシルに電荷を付けてはいけない。**

    規則を「暗黙の H を足された O/S」に広げたので、Ser/Thr/Tyr の OH を巻き込まない
    ことを固定する。巻き込むと中性の残基が `Anionic` として出て、**存在しない塩橋**が
    報告される。明示的な H があるので触らないのが正しい。
    """
    molecule = _residue(SERINE)
    assigned = fix_formal_charges(molecule)
    assert assigned["anionic"] == 0, f"ヒドロキシルに電荷を付けた: {assigned}"
    assert all(atom.GetFormalCharge() == 0 for atom in molecule.GetAtoms())


def test_a_thiolate_gets_a_negative_charge() -> None:
    """**退行テスト。** チオラートの硫黄に −1 を付けること。

    残基名の表（ASP/GLU/OXT だけ）だった頃は 0 のままだった（実測）。亜鉛配位の
    システインは普通にチオラートで、そこが中性だと金属・イオン性の接触が出ない。
    """
    molecule = _residue(CYSTEINATE)
    assigned = fix_formal_charges(molecule)
    assert assigned["anionic"] == 1, f"チオラートに電荷が付いていない: {assigned}"
    sulfur = next(atom for atom in molecule.GetAtoms() if atom.GetSymbol() == "S")
    assert sulfur.GetFormalCharge() == -1, f"SG の電荷が {sulfur.GetFormalCharge():+d}"
    assert sulfur.GetNumImplicitHs() == 0, "暗黙の水素が残っている"


def test_cym_is_refused_because_rdkit_has_no_template_for_it() -> None:
    """**境界例を固定する。`CYM` は力場にはあるが RDKit にテンプレートが無い。**

    実測:

        CYS  ['DOUBLE', 'SINGLE']   テンプレートあり
        CYM  ['SINGLE']             **テンプレートが無い**

    つまり系の構築（`createSystem`）は通るのに、解析では次数が入らない。素朴に
    規則を当てると**主鎖カルボニルの O まで −1 になる**（実測で 2 原子が帯電した）。
    推測せず拒み、名前で記録するのが正しい。
    """
    molecule = _residue(CYSTEINATE.replace("CYS", "CYM"))
    assigned = fix_formal_charges(molecule)
    assert assigned["anionic"] == 0, f"次数の分からない残基に電荷を付けた: {assigned}"
    assert assigned["unperceived_residues"] == ["CYM1.A"], assigned


def test_a_phosphodiester_gets_one_negative_charge() -> None:
    """**退行テスト。核酸骨格。**

    1BNA（DNA 二重らせん）を製品と同じ経路で通したときの実測:

        鎖 A  379 原子、リン 11 個、全体電荷 **+0**（正解 −11）
              RDKit が足した暗黙 H: 11 原子、すべて `OP2`

    ASP189 OD2 と同じパターンが 11 残基すべてで起きていた。核酸は既定力場に
    テンプレートがあるので**系の構築は通り、解析まで到達する** — つまり
    黙って間違った答えが出る経路だった。

    ここでは 1 ヌクレオチドぶんのホスホジエステルを切り出して検査する
    （RDKit の核酸テンプレートが結合次数を入れるので OP1 が二重、OP2 が単結合になる）。
    """
    nucleotide = """\
ATOM      1  P    DA A   2       0.000   0.000   0.000  1.00  0.00           P
ATOM      2  OP1  DA A   2       0.300  -1.430   0.200  1.00  0.00           O
ATOM      3  OP2  DA A   2       0.400   0.700  -1.280  1.00  0.00           O
ATOM      4  O5'  DA A   2       0.700   0.700   1.280  1.00  0.00           O
ATOM      5  C5'  DA A   2       0.500   0.100   2.560  1.00  0.00           C
ATOM      6  O3'  DA A   2      -1.570   0.100  -0.100  1.00  0.00           O
ATOM      7  C3'  DA A   2      -2.700   0.950  -0.150  1.00  0.00           C
END
"""
    molecule = _residue(nucleotide)
    assigned = fix_formal_charges(molecule)
    from rdkit import Chem

    net = Chem.GetFormalCharge(molecule)
    assert net == -1, (
        f"ホスホジエステルの電荷が {net:+d}（−1 が正解）。付けた記録: {assigned}。"
        "核酸骨格のリン酸が中性のままなら、タンパク質–核酸界面の"
        "イオン性接触が原理的に検出されない"
    )


def test_a_residue_with_unperceived_bond_orders_is_refused_not_guessed() -> None:
    """**結合次数が入っていない残基には電荷を付けず、名前で記録する。**

    RDKit に残基テンプレートが無いと `proximityBonding` が**全部を単結合にする**。
    実測で POPC 脂質（残基名 `POP`）は 1 残基 133 本すべてが単結合で、エステルの
    カルボニル酸素 `O22`・`O32` が各 −1 に帯電していた（正解 0。本来は C=O）。
    遊離リン酸 `PO4` も 4 本すべて単結合になり、素朴に当てると −4（正解 −2）になる。

    **推測せず拒む。** 黙って間違えるより、間違えないで見えるようにする。
    """
    phosphate = """\
HETATM    1  P   PO4 A   1       0.000   0.000   0.000  1.00  0.00           P
HETATM    2  O1  PO4 A   1       1.520   0.000   0.000  1.00  0.00           O
HETATM    3  O2  PO4 A   1      -0.510   1.430   0.000  1.00  0.00           O
HETATM    4  O3  PO4 A   1      -0.510  -0.720   1.240  1.00  0.00           O
HETATM    5  O4  PO4 A   1      -0.510  -0.720  -1.240  1.00  0.00           O
END
"""
    molecule = _residue(phosphate)
    assigned = fix_formal_charges(molecule)
    from rdkit import Chem

    assert assigned["anionic"] == 0, f"次数の分からない基に電荷を付けた: {assigned}"
    assert Chem.GetFormalCharge(molecule) == 0
    assert assigned["unperceived_residues"] == ["PO41.A"], (
        f"疑った残基が記録されていない: {assigned}"
    )


def test_a_standard_residue_is_not_mistaken_for_unperceived() -> None:
    """**標準残基を「次数未知」と誤判定しないこと。**

    判定を残基単位にしたので、普通のアミノ酸を巻き込むと**全部の電荷が止まる**
    （元の症状に戻る）。主鎖カルボニル C=O があるので掛からないのが正しい。
    実在の run 5 系・全鎖で疑われた残基が無いことを実測で確認している。
    """
    for label, text in (("ASP", ASPARTATE), ("SER", SERINE), ("CYS", CYSTEINATE)):
        assigned = fix_formal_charges(_residue(text))
        assert assigned["unperceived_residues"] == [], f"{label} を次数未知と誤判定した"


def test_summary_reports_the_net_charge() -> None:
    """集計を provenance に残せること。"""
    molecule = _residue(ASPARTATE)
    fix_formal_charges(molecule)
    summary = charge_summary(molecule)
    assert summary["net_formal_charge"] == -1
    assert summary["n_negative_atoms"] == 1
    assert summary["note"]


# --------------------------------------------------------------------------
# 鎖をまたぐ共有結合（レビュー指摘 [P1]）
# --------------------------------------------------------------------------
def test_an_inter_chain_disulfide_is_not_read_as_a_thiolate() -> None:
    """**鎖で切り分けた結合を、電荷として読まないこと。**

    解析は鎖ごとに分子を切り出す。鎖をまたぐ共有結合はそこで失われるので、
    残った側の SG は結合相手を 1 つ失った形になり、上の規則が「プロトンが
    無い酸」として −1 を付けていた。−1 の SG は `Anionic` を名乗るので、
    **在りもしない塩橋が出る。**

    実測（`tests/data/complex_touching.pdb` = インスリン A+B）— 鎖間ジスルフィド
    2 本の **SG 4 本すべてが −1**。鎖内の A:CYS6–A:CYS11 は結合が切られないので
    正しく無電荷だった。つまり**鎖をまたぐかどうかだけで結果が変わっていた。**
    """
    from pathlib import Path

    from kagigata.analysis.molecules import load_templates

    templates = load_templates(
        Path(__file__).resolve().parents[1] / "data" / "complex_touching.pdb"
    )

    severed = {
        entry["atom"]: entry["partner"]
        for record in templates.charges.values()
        for entry in record["severed_bonds"]
    }
    assert severed == {
        "CYS7.A:SG": "CYS7.B:SG",
        "CYS20.A:SG": "CYS19.B:SG",
        "CYS7.B:SG": "CYS7.A:SG",
        "CYS19.B:SG": "CYS20.A:SG",
    }

    charged = [
        atom for record in templates.charges.values() for atom in record["atoms"] if ":SG" in atom
    ]
    assert charged == [], f"ジスルフィドの硫黄に電荷が付いた: {charged}"

    # **水素も足さない。** 足せば在りもしない供与体ができる。
    for chain, template in templates.by_chain.items():
        for atom in template.molecule.GetAtoms():
            info = atom.GetPDBResidueInfo()
            if info is None or info.GetName().strip() != "SG":
                continue
            label = f"{info.GetResidueName().strip()}{info.GetResidueNumber()}.{chain}:SG"
            if label not in severed:
                continue
            assert atom.GetFormalCharge() == 0, label
            assert atom.GetTotalNumHs(includeNeighbors=True) == 0, label


def test_an_intra_chain_disulfide_needs_no_special_case() -> None:
    """鎖内のジスルフィドは結合が残るので、前からも今も無電荷（対照）。

    これが落ちるなら、上の仕掛けが「ジスルフィドだから」で動いていることになる。
    正しい理由は「鎖をまたぐ結合が切られたから」である。
    """
    from pathlib import Path

    from kagigata.analysis.molecules import load_templates

    templates = load_templates(
        Path(__file__).resolve().parents[1] / "data" / "complex_touching.pdb"
    )

    labels = {
        entry["atom"] for record in templates.charges.values() for entry in record["severed_bonds"]
    }
    # A:CYS6 — A:CYS11 は同じ鎖の中なので、切られた結合には出てこない。
    assert "CYS6.A:SG" not in labels
    assert "CYS11.A:SG" not in labels


def test_a_severed_atom_grows_no_chemical_feature() -> None:
    """**切られた原子に化学フィーチャを生やさない**（レビュー指摘 2 巡目 [P2]）。

    電荷は直したが、**切られた原子の配位数はそのまま残っていた**。配位数に
    依存する fdef の定義はそれで偽に成立する。

    実測（`complex_touching.pdb` = インスリン A+B）— 分割前の分子で硫黄に当たる
    フィーチャは **0 件**なのに、鎖ごとに切ると切られた 4 本の硫黄に
    `ZnBinder1`（`[S;D1]-[#6]`）が当たる（degree 1 ＋ 不対電子 1 個）。鎖内の
    ジスルフィド（degree 2）は正しく 1 件も当たらない。つまり**鎖をまたぐか
    どうかだけでフィーチャが生えていた。**

    「分割前に 0 件」が、落として失うものが無いことの根拠である。
    """
    import os
    from pathlib import Path

    from rdkit import Chem, RDConfig, RDLogger
    from rdkit.Chem import ChemicalFeatures

    from kagigata.analysis.candidates import fdef_definitions
    from kagigata.analysis.molecules import load_templates

    RDLogger.DisableLog("rdApp.*")
    pdb = Path(__file__).resolve().parents[1] / "data" / "complex_touching.pdb"

    # 分割前の分子では硫黄にフィーチャが 1 件も当たらない（この検査の根拠）。
    factory = ChemicalFeatures.BuildFeatureFactory(
        os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    )
    whole = Chem.MolFromPDBFile(str(pdb), removeHs=False, sanitize=True, proximityBonding=True)
    on_sulfur = [
        feature
        for feature in factory.GetFeaturesForMol(whole)
        if any(whole.GetAtomWithIdx(index).GetSymbol() == "S" for index in feature.GetAtomIds())
    ]
    assert on_sulfur == [], "分割前に硫黄のフィーチャがあるなら、落とす根拠が崩れる"

    templates = load_templates(pdb)
    for chain, template in sorted(templates.by_chain.items()):
        assert template.severed_atoms, f"鎖 {chain} に切られた原子が無い（前提が崩れた）"
        definitions = fdef_definitions(template)
        leaked = {
            atoms: name
            for (_family, atoms), name in definitions.items()
            if template.severed_atoms.intersection(atoms)
        }
        assert leaked == {}, f"鎖 {chain} で切られた原子にフィーチャが生えている: {leaked}"


def test_the_provenance_inventory_hides_the_severed_feature() -> None:
    """**来歴の特徴一覧にも出さない**（レビュー指摘 3 巡目 [P2]）。

    候補の表からは消えたのに、来歴には残っていた — `ligand_features.sites[]` の
    `fdef_available` に `ZnBinder1`（SG,CB）、
    `families_available_not_used_for_points` に `ZnBinder` が出る。実測で
    インスリン A+B の CYS7.B と CYS19.B の 2 部位に出ていた。

    `used_for_points: false` は「採点に使っていない」としか言わないので、
    **利用可能な特徴の一覧を読んだ人には 2 部位とも金属結合候補に見える。**
    分割前の分子では硫黄にフィーチャが 1 件も当たらないので、これは分割の
    産物であって化学ではない。
    """
    from pathlib import Path

    from kagigata.analysis.feature_record import _fdef_inventory
    from kagigata.analysis.molecules import load_templates

    pdb = Path(__file__).resolve().parents[1] / "data" / "complex_touching.pdb"
    templates = load_templates(pdb)

    for chain, template in sorted(templates.by_chain.items()):
        assert template.severed_atoms, f"鎖 {chain} に切られた原子が無い（前提が崩れた）"
        inventory = _fdef_inventory(template)
        leaked = {
            atom: entries
            for atom, entries in inventory.items()
            for _family, _type, atoms in entries
            if template.severed_atoms.intersection(atoms)
        }
        assert leaked == {}, f"鎖 {chain} の特徴一覧に切られた原子が出ている: {leaked}"
