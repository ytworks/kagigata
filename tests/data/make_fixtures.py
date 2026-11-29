#!/usr/bin/env python3
"""テスト用の小さな PDB を生成する。出力はコミットする。**CI では走らせない。**

    python tests/data/make_fixtures.py

**ペプチドは RDKit に作らせる。** 当初は PDB の ATOM 行を手で組み立てていたが、
**座標を手で作ったせいで幾何が化学的に妥当でなく**、MDAnalysis の結合認識が
破綻した（酸素に 5 本の結合が付き `AtomValenceException`）。距離から結合を推測する
経路を通るものは、幾何が正しくないと使えない。

`Chem.MolFromSequence` で連結を正しく作り、ETKDG で埋め込んで MMFF で緩めると、
結合長が 0.98〜1.55 Å の妥当な構造になる。ProLIF は MDAnalysis 経由で結合次数を
見るので、ここが正しくないと何も検出できない。

作るもの:

- `receptor.pdb`         単一鎖 A のペプチド。低分子モードの受容体。
- `complex_touching.pdb` 鎖 A と B が接触。PPI モードの正常系。
- `complex_apart.pdb`    鎖 A と B が 40 Å 離れている。「界面が無い」の検査用。
- `with_metal.pdb`       鎖 A に亜鉛。金属の警告の検査用。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

#: 鎖の配列。ポリアラニンにするのは、主鎖の N-H と C=O で鎖間 H 結合が作れて、
#: かつ小さいまま保てるから。
SEQUENCE = "AAAAAA"

#: 接触させるときの鎖間距離（Å）。主鎖同士が H 結合圏に入る距離。
CONTACT_GAP_A = 4.2

#: 離すときの距離（Å）。接触が 0 件になる距離。
APART_GAP_A = 40.0


def build_chain(sequence: str, chain: str, seed: int) -> object:
    """配列から水素付きの 3D ペプチドを作る。"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.MolFromSequence(sequence)
    if molecule is None:
        raise RuntimeError(f"配列を解釈できない: {sequence}")
    molecule = Chem.AddHs(molecule, addCoords=True)
    if AllChem.EmbedMolecule(molecule, randomSeed=seed) != 0:
        raise RuntimeError("3D 埋め込みに失敗した")
    AllChem.MMFFOptimizeMolecule(molecule, maxIters=500)

    # **水素に残基情報を継がせる。** `AddHs` は PDB 情報を付けないので、そのまま
    # 書くと水素が UNL（不明残基）になり、ProLIF が「残基が断片化している」と
    # 言って止まる。重原子の隣から継ぐ。
    for atom in molecule.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is not None:
            info.SetChainId(chain)
            continue
        if atom.GetSymbol() != "H":
            continue
        for neighbour in atom.GetNeighbors():
            parent = neighbour.GetPDBResidueInfo()
            if parent is None:
                continue
            copied = Chem.AtomPDBResidueInfo()
            copied.SetResidueName(parent.GetResidueName())
            copied.SetResidueNumber(parent.GetResidueNumber())
            copied.SetChainId(chain)
            copied.SetName(f" H{atom.GetIdx() % 100:<2d}")
            copied.SetIsHeteroAtom(False)
            atom.SetMonomerInfo(copied)
            break
    return molecule


def coordinates(molecule: object) -> np.ndarray:
    return np.array(molecule.GetConformer().GetPositions())  # type: ignore[attr-defined]


def translate(molecule: object, shift: np.ndarray) -> None:
    conformer = molecule.GetConformer()  # type: ignore[attr-defined]
    for index in range(molecule.GetNumAtoms()):  # type: ignore[attr-defined]
        position = np.array(conformer.GetAtomPosition(index))
        conformer.SetAtomPosition(index, (position + shift).tolist())


def write_pdb(path: Path, molecules: list[object], extra_lines: list[str] | None = None) -> None:
    """分子を 1 つの PDB に書く。

    **CONECT を必ず書く。** 書かないと MDAnalysis が距離から結合を推測するしかなく、
    ProLIF が「残基が断片化している」と言って止まる（ProLIF のエラーメッセージ自身が
    「明示的な結合を入れよ」と勧めている）。当初 `flavor=2`（CONECT を書かない）に
    していて、そこで詰まった。

    複数鎖は `CombineMols` で 1 つにしてから書く。自分で原子番号を振り直すと
    CONECT の参照が壊れるため。
    """
    from rdkit import Chem

    combined = molecules[0]
    for molecule in molecules[1:]:
        combined = Chem.CombineMols(combined, molecule)  # type: ignore[arg-type]

    block = Chem.MolToPDBBlock(combined, flavor=32)  # type: ignore[arg-type]
    lines = [line for line in block.splitlines() if not line.startswith("END")]
    if extra_lines:
        lines.extend(extra_lines)
    path.write_text("\n".join([*lines, "END", ""]), encoding="utf-8")
    n_atoms = sum(1 for line in lines if line.startswith(("ATOM", "HETATM")))
    print(f"書いた: {path.name}（{n_atoms} 原子, CONECT あり）")


def main() -> None:
    here = Path(__file__).parent

    # 単一鎖の受容体
    chain_a = build_chain(SEQUENCE, "A", seed=0xC0FFEE)
    write_pdb(here / "receptor.pdb", [chain_a])

    # 接触する2鎖。主鎖同士が H 結合圏に入るように、x 方向へずらす。
    left = build_chain(SEQUENCE, "A", seed=0xC0FFEE)
    right = build_chain(SEQUENCE, "B", seed=0xC0FFEE)
    span = coordinates(left)[:, 0].max() - coordinates(left)[:, 0].min()
    translate(right, np.array([span * 0.0 + CONTACT_GAP_A, 0.0, 0.0]))
    write_pdb(here / "complex_touching.pdb", [left, right])

    # 離れた2鎖
    left = build_chain(SEQUENCE, "A", seed=0xC0FFEE)
    right = build_chain(SEQUENCE, "B", seed=0xC0FFEE)
    translate(right, np.array([APART_GAP_A, 0.0, 0.0]))
    write_pdb(here / "complex_apart.pdb", [left, right])

    # 金属入り。亜鉛を鎖 A の重心近くに置く。
    chain_a = build_chain(SEQUENCE, "A", seed=0xC0FFEE)
    centre = coordinates(chain_a).mean(axis=0)
    zinc = (
        f"HETATM    1 ZN    ZN A 100    "
        f"{centre[0]:>8.3f}{centre[1]:>8.3f}{centre[2] + 4.0:>8.3f}"
        f"  1.00  0.00          ZN  "
    )
    write_pdb(here / "with_metal.pdb", [chain_a], extra_lines=[zinc])


if __name__ == "__main__":
    main()
