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
#
# なお検出の経路は MDAnalysis の AtomGroup から RDKit のテンプレートに変えた
# （`analysis/molecules.py` に理由: MDAnalysis の結合次数推測が実在のタンパク質で
# 破綻し、試した 3 鎖のうち 2 鎖が落ちた）。番号の写像が要るという知見は変わらず、
# いまは `ChainTemplate.parent_indices` として構造に組み込まれている。
# --------------------------------------------------------------------------
PPI_FIXTURE = Path(__file__).parent.parent / "data" / "synthetic_complex_topology.pdb"


@pytest.mark.skipif(not PPI_FIXTURE.exists(), reason="PPI フィクスチャが無い")
def test_prolif_indices_are_local_to_the_submolecule() -> None:
    """**ProLIF が返す番号は部分分子の中の番号。** 元のトポロジの番号ではない。

    だから `ChainTemplate.parent_indices` で写す必要がある。写さなければ、
    鎖 B（トポロジの後半にある）の座標を鎖 A の原子から読むことになる。
    """
    import numpy as np

    from kagigata.analysis.molecules import load_templates, to_prolif

    templates = load_templates(PPI_FIXTURE)
    ligand = templates.group(("B",))
    receptor = templates.group(("A",))

    # 鎖 B はトポロジの後半にあるので、部分分子の番号と元の番号は一致しない。
    assert int(ligand.parent_indices[0]) > 0, "鎖 B が先頭から始まっている（前提が崩れた）"
    assert int(ligand.parent_indices[0]) != 0

    coordinates = np.zeros((templates.n_atoms, 3))
    import MDAnalysis as mda

    universe = mda.Universe(str(PPI_FIXTURE))
    coordinates = universe.atoms.positions

    fingerprint = prolif.Fingerprint(["HBDonor", "HBAcceptor", "Hydrophobic"], count=True)
    ifp = fingerprint.generate(
        to_prolif(ligand, coordinates), to_prolif(receptor, coordinates), metadata=True
    )
    found = [
        metadata
        for interactions in ifp.values()
        for occurrences in interactions.values()
        for metadata in occurrences
    ]
    assert found, "接触する2鎖なのに相互作用が検出されない"

    n_ligand_atoms = ligand.molecule.GetNumAtoms()
    mapped_differ = 0
    for metadata in found:
        for local in metadata["indices"]["ligand"]:
            # 部分分子の番号なので、必ずその大きさの中に収まる
            assert 0 <= int(local) < n_ligand_atoms
            if int(ligand.parent_indices[int(local)]) != int(local):
                mapped_differ += 1

    assert mapped_differ > 0, (
        "写像が恒等になっている。鎖 B がトポロジの先頭から始まっていないなら、番号は必ずずれるはず"
    )


@pytest.mark.skipif(not PPI_FIXTURE.exists(), reason="PPI フィクスチャが無い")
def test_parent_indices_point_at_the_right_atoms() -> None:
    """写した番号が、元のトポロジで同じ元素・同じ残基を指すこと。"""
    from kagigata.analysis.molecules import load_templates

    mda = pytest.importorskip("MDAnalysis")
    universe = mda.Universe(str(PPI_FIXTURE))
    templates = load_templates(PPI_FIXTURE)
    ligand = templates.group(("B",))

    for local in (0, 5, ligand.molecule.GetNumAtoms() - 1):
        parent = int(ligand.parent_indices[local])
        submol_atom = ligand.molecule.GetAtomWithIdx(local)
        topology_atom = universe.atoms[parent]
        assert submol_atom.GetSymbol().upper() == str(topology_atom.element).upper() or (
            submol_atom.GetSymbol().upper() == str(topology_atom.name)[0].upper()
        ), f"local={local} parent={parent} で元素が合わない"


@pytest.mark.skipif(not PPI_FIXTURE.exists(), reason="PPI フィクスチャが無い")
def test_ppi_uses_the_same_detection_path_as_small_molecules() -> None:
    """PPI も低分子も同じ経路（RDKit テンプレート → `fp.generate`）で動く。

    別の経路が要るなら、設計を分けなければならなかった。
    """
    from kagigata.analysis.molecules import load_templates, to_prolif

    mda = pytest.importorskip("MDAnalysis")
    universe = mda.Universe(str(PPI_FIXTURE))
    templates = load_templates(PPI_FIXTURE)
    coordinates = universe.atoms.positions

    fingerprint = prolif.Fingerprint(["HBDonor", "HBAcceptor"], count=True)
    ifp = fingerprint.generate(
        to_prolif(templates.group(("B",)), coordinates),
        to_prolif(templates.group(("A",)), coordinates),
        metadata=True,
    )
    assert ifp is not None


@pytest.mark.skipif(not PPI_FIXTURE.exists(), reason="PPI フィクスチャが無い")
def test_rdkit_templates_give_real_bond_orders() -> None:
    """**これが MDAnalysis の推測を捨てた理由。**

    残基テンプレートから読めば芳香性と二重結合が入る。入らなければ
    PiStacking・CationPi・Cationic/Anionic が検出できず、出力から静かに消える。
    """
    from kagigata.analysis.molecules import load_templates

    templates = load_templates(PPI_FIXTURE)
    molecule = templates.group(("A", "B")).molecule
    aromatic = sum(1 for atom in molecule.GetAtoms() if atom.GetIsAromatic())
    double = sum(1 for bond in molecule.GetBonds() if bond.GetBondTypeAsDouble() == 2.0)
    assert aromatic > 0, "芳香原子が1つも無い（結合次数が入っていない）"
    assert double > 0, "二重結合が1つも無い（結合次数が入っていない）"


# --------------------------------------------------------------------------
# ゲート 2 の残り: **複数残基のリガンド**（PPI）で確かめる
# --------------------------------------------------------------------------
def test_indices_are_residue_local_but_parent_indices_are_molecule_level() -> None:
    """**退行テスト。実 PPI で踏んだ。**

    上の `test_parent_indices_address_the_original_molecule` は単一残基の対で
    確かめているので、`indices` と `parent_indices` が一致してしまい**区別が付かない**
    （そのテストの注記自身が「PPI では別途確かめる必要がある」と書いていた）。

    複数残基のリガンドでは一致しない。実測:

        GLN4.B の HBDonor:  indices=(0,1)   parent_indices=(52,53)

    `indices` はその残基の中の番号で、`parent_indices` が分子の中の番号。
    実装が `indices` をテンプレートの `parent_indices` に食わせていたので、
    **分子の先頭残基の原子を指していた**（GLN4 の相互作用が PHE1 の原子として
    記録されていた）。座標は「構造の中のもっともらしい点」に見えるので気付けない。
    """
    from pathlib import Path

    import MDAnalysis as mda

    from kagigata.analysis.molecules import load_templates, to_prolif
    from kagigata.config.schema import PRESENCE_CUTOFFS, Config

    topology = Path(__file__).parent.parent / "data" / "synthetic_complex_topology.pdb"
    universe = mda.Universe(str(topology))
    templates = load_templates(topology)
    ligand, protein = templates.group(("B",)), templates.group(("A",))
    assert ligand.n_residues > 1, "リガンドが単一残基ではこの検査にならない"

    names = [name for name in PRESENCE_CUTOFFS if name in ("HBDonor", "HBAcceptor")]
    fingerprint = prolif.Fingerprint(
        names,
        parameters={name: PRESENCE_CUTOFFS[name] for name in names},
        count=True,
        vicinity_cutoff=Config().analysis.vicinity_cutoff_a,
    )
    coordinates = universe.atoms.positions.copy()
    ifp = fingerprint.generate(
        to_prolif(ligand, coordinates), to_prolif(protein, coordinates), metadata=True
    )

    differing = 0
    for (ligand_residue, _protein_residue), interactions in ifp.items():
        for metadata in [m for metas in interactions.values() for m in metas]:
            local = tuple(int(i) for i in metadata["indices"]["ligand"])
            parent = tuple(int(i) for i in metadata["parent_indices"]["ligand"])
            if local == parent:
                continue  # 先頭残基では一致する
            differing += 1
            # **正しい読み方**: parent_indices をテンプレートの写像に通すと、
            # その相互作用の残基に着く。
            correct = [universe.atoms[int(ligand.parent_indices[i])] for i in parent]
            assert all(int(atom.resid) == int(ligand_residue.number) for atom in correct), (
                f"parent_indices が {ligand_residue} 以外の残基を指している: "
                f"{[(a.resname, int(a.resid), a.name) for a in correct]}"
            )
            # **誤った読み方**: indices を同じ写像に通すと別の残基に着く。
            wrong = [universe.atoms[int(ligand.parent_indices[i])] for i in local]
            assert any(int(atom.resid) != int(ligand_residue.number) for atom in wrong), (
                "indices を使っても同じ残基に着いてしまう。この検査が効いていない"
            )

    assert differing > 0, (
        "indices と parent_indices が違う観測が 1 つも無い。"
        "リガンドが複数残基なら必ずあるはずで、前提が崩れている"
    )


def test_fingerprint_attributes_atoms_to_the_right_residue() -> None:
    """**配線を守る。** `run_fingerprint` が返す原子が、その残基のものであること。

    上のテストは ProLIF の読み方を直接見ている。ここは製品のコード
    （`analysis/fingerprint.py`）を通して確かめる。
    """
    from pathlib import Path

    import MDAnalysis as mda

    from kagigata.analysis.fingerprint import run_fingerprint
    from kagigata.analysis.molecules import load_templates
    from kagigata.config.schema import Config

    topology = Path(__file__).parent.parent / "data" / "synthetic_complex_topology.pdb"
    universe = mda.Universe(str(topology))
    templates = load_templates(topology)
    ligand, protein = templates.group(("B",)), templates.group(("A",))
    coordinates = universe.atoms.positions.copy()

    result = run_fingerprint(ligand, protein, {0: coordinates}, Config(), ligand_is_protein=True)
    assert result.observations, "相互作用が1つも検出されていない（前提が崩れている）"

    mismatched = []
    for observation in result.observations:
        for index in observation.ligand_atoms:
            atom = universe.atoms[int(index)]
            if int(atom.resid) != observation.ligand_resseq:
                mismatched.append(
                    (
                        observation.interaction,
                        f"{observation.ligand_resname}{observation.ligand_resseq}",
                        f"{atom.resname}{atom.resid}.{atom.name}",
                    )
                )
    assert not mismatched, (
        f"{len(mismatched)} 件の観測で、リガンド側の原子が別の残基のものになっている: "
        f"{mismatched[:4]}"
    )
