"""配位子を受容体のトポロジに 1 残基として足す。鎖 ID・残基名・原子名の規約。

**なぜ `prep/` に在るか。** これを使う頭部が 2 つある（低分子の
`stages/prep_smallmol.py` と、MD を流さない `stages/snapshot.py`）。
`stages/*` は互いを import しない規約なので（`scripts/check_layering.py` の
`NO_SIBLING_IMPORTS`。隣の cuFEP で `workflow.py` が 4,700 行に達した最初の一歩が
「ステージ同士が呼び合う」だった）、共有する部品は 1 つ下の層に置く。

## ここが決めている契約は 3 つあり、どれも下流が依存している

1. **鎖 ID と残基名**（`LIGAND_CHAIN_ID` / `LIGAND_RESNAME`）。解析は鎖で分子を
   切り出すので（`analysis/molecules.py`）、受容体のどれかと衝突すると配位子が
   受容体に混ざる。
2. **原子名は `<元素記号><番号+1>`。** `exports/ligand_atoms.atom_indices_by_name`
   が名前を**解析せずに作る側に寄せて**この規約で引き直す。実測
   （`runs/gaff2-check`）: SDF が `N C N C C C C C C H×9` で、部分集合トポロジが
   `N1 C2 N3 C4 … H18`。
3. **原子の順序は `molecule.GetAtoms()` の順。** だから `save_ligand_sdf` が
   書く SDF の原子番号が、そのままトポロジの配位子原子の番号になる。
   **同じ分子オブジェクトから両方を書くこと** — 別の分子から書くと番号が
   ずれ、`analyze._with_known_chemistry` が原子数の不一致で落ちる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import ErrorCode, KagigataError

# **鎖 ID と残基名は `specs.py` が持つ。** 入力検証（`inputs/`）も衝突を見るので、
# `inputs` から `prep` を import できない層の順序の下で 3 者が共有できる置き場は
# あそこだけである。ここからは再公開する（この規約の実装がここに在るので）。
from ..specs import LIGAND_CHAIN_ID, LIGAND_RESNAME

#: ポーズの座標（入力 PDB の座標系）。剛直コアの選択に要る。
ANCHOR_NPY = "anchor_positions.npy"

#: 配位子の化学を残すファイル名。解析がこれを読む。
LIGAND_SDF = "ligand.sdf"


def check_ligand_ids(topology: Any, row_id: str, error: type[KagigataError]) -> None:
    """受容体の調製後に、配位子の鎖 ID と残基名がどちらも空いていることを確認する。"""
    if any(
        str(residue.chain.id).strip() == LIGAND_CHAIN_ID
        or str(residue.name).strip().upper() == LIGAND_RESNAME
        for residue in topology.residues()
    ):
        raise error(
            ErrorCode.INVALID_CHAINS,
            f"{row_id}: 配位子の鎖・残基名が衝突する",
            "受容体の鎖 X または残基 LIG の名前を変更すること",
        )


def add_ligand(topology: Any, positions: Any, molecule: Any) -> tuple[Any, Any]:
    """受容体のトポロジに配位子を 1 残基として足す。

    `molecule` は **水素まで戻した配置済みの分子**。低分子経路では
    `engines/poses.pose_to_rdkit` が PDBQT から戻したもの、スナップショット経路では
    入力 SDF を読んだものである。PDBQT の座標をそのまま使うと水素が欠け、力場の
    割り当てが通らない（実測で「ポーズの原子数 12 が配位子の重原子数 9 と
    合わない」で落ちた）。

    **鎖 ID と残基名を固定する**（`LIGAND_CHAIN_ID` / `LIGAND_RESNAME`）。解析は
    鎖で分子を切り出すので、ここが受容体の鎖と衝突すると配位子が受容体に混ざる。
    """
    from openmm import Vec3, app, unit

    conformer = molecule.GetConformer()
    modeller = app.Modeller(topology, positions)
    ligand_topology = app.Topology()
    chain = ligand_topology.addChain(LIGAND_CHAIN_ID)
    residue = ligand_topology.addResidue(LIGAND_RESNAME, chain)
    for index, atom in enumerate(molecule.GetAtoms()):
        element = app.Element.getByAtomicNumber(atom.GetAtomicNum())
        ligand_topology.addAtom(f"{atom.GetSymbol()}{index + 1}", element, residue)
    ligand_atoms = list(ligand_topology.atoms())
    for bond in molecule.GetBonds():
        ligand_topology.addBond(
            ligand_atoms[bond.GetBeginAtomIdx()], ligand_atoms[bond.GetEndAtomIdx()]
        )

    # RDKit は Å、OpenMM は nm。
    ligand_positions = [
        Vec3(
            conformer.GetAtomPosition(index).x / 10.0,
            conformer.GetAtomPosition(index).y / 10.0,
            conformer.GetAtomPosition(index).z / 10.0,
        )
        for index in range(molecule.GetNumAtoms())
    ]
    modeller.add(ligand_topology, ligand_positions * unit.nanometer)
    return modeller.topology, modeller.positions


def save_ligand_sdf(molecule: Any, system_dir: str | Path) -> Path:
    """配置済みの分子を SDF で置く。**水素と電荷と結合次数を保つ。**

    解析は部分集合トポロジ（PDB）から分子を復元するが、**PDB は形式電荷も結合次数も
    持たない**。`LIG` は残基テンプレートに無いので距離だけの単結合で組まれ、実測で
    ベンザミジンが `NC(N)C1CCCCC1`（電荷なし・芳香性なし・二重結合なし）になった。
    その状態では `Cationic` / `Aromatic` / `PosIonizable` が**原理的に検出されない**。
    """
    from rdkit import Chem

    path = Path(system_dir) / LIGAND_SDF
    temporary = path.with_suffix(".sdf.tmp")
    writer = Chem.SDWriter(str(temporary))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    temporary.replace(path)
    return path


__all__ = [
    "ANCHOR_NPY",
    "LIGAND_CHAIN_ID",
    "LIGAND_RESNAME",
    "LIGAND_SDF",
    "add_ligand",
    "check_ligand_ids",
    "save_ligand_sdf",
]
