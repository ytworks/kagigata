"""SDF の読み取りで 2 つの振る舞いを実測する（レビュー指摘 2 件の前に）。

1. **部分的に明示された水素。** 環の水素だけが明示で供与体の N–H が暗黙の SDF を
   読むと、今のコードは「水素が 1 つでもあるなら足さない」ので供与体の水素が
   materialise されず、H 結合が検出されない。`AddHs` が**既存の水素の座標を
   保ったまま足りない分だけ足す**なら、条件を「暗黙の水素が残っているか」に
   変えるだけで直る。

2. **壊れたレコードの数え方。** 末尾に壊れたレコードがある SDF で
   `len(SDMolSupplier)` が何を返すか。返さないなら、レコード数の検査では
   捕まえられない。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

OUT = Path(__file__).resolve().parent / "out"


def _implicit(molecule: Chem.Mol) -> int:
    return sum(a.GetTotalNumHs(includeNeighbors=False) for a in molecule.GetAtoms())


def partial_hydrogens() -> None:
    """ベンザミジン様: 芳香環の水素だけ明示、アミジンの N–H は暗黙。"""
    full = Chem.AddHs(Chem.MolFromSmiles("NC(=[NH2+])c1ccccc1"))
    AllChem.EmbedMolecule(full, randomSeed=7)

    # 窒素に付いた水素だけを消して「部分的に明示」を作る
    keep = [
        a.GetIdx()
        for a in full.GetAtoms()
        if a.GetAtomicNum() != 1 or a.GetNeighbors()[0].GetAtomicNum() == 6
    ]
    partial = Chem.RWMol(full)
    for index in sorted(set(range(full.GetNumAtoms())) - set(keep), reverse=True):
        partial.RemoveAtom(index)
    partial = partial.GetMol()
    Chem.SanitizeMol(partial)

    n_h = sum(1 for a in partial.GetAtoms() if a.GetAtomicNum() == 1)
    print(f"部分的に明示: 原子 {partial.GetNumAtoms()} / 水素 {n_h} / 暗黙 {_implicit(partial)}")
    print(f"  今のコードの条件（水素が 1 つでもある）→ 足さない: {n_h > 0}")

    before = np.array(partial.GetConformer().GetPositions(), dtype=float)
    added = Chem.AddHs(partial, addCoords=True)
    after = np.array(added.GetConformer().GetPositions(), dtype=float)

    n_h_after = sum(1 for a in added.GetAtoms() if a.GetAtomicNum() == 1)
    moved = float(np.abs(after[: before.shape[0]] - before).max())
    print(f"  AddHs 後: 原子 {added.GetNumAtoms()} / 水素 {n_h_after} / 暗黙 {_implicit(added)}")
    print(f"  **既存の原子の最大移動 {moved:.6g} Å**（0 なら座標を保っている）")

    donors = [
        a.GetIdx()
        for a in added.GetAtoms()
        if a.GetAtomicNum() == 7 and any(n.GetAtomicNum() == 1 for n in a.GetNeighbors())
    ]
    print(f"  水素を持つ窒素: AddHs 前 0 件 → 後 {len(donors)} 件")


def _bad_valence() -> str:
    """5 価の炭素を持つ molblock。構造としては読めるが sanitize で落ちる。"""
    return (
        "bad\n     RDKit          3D\n\n"
        "  6  5  0  0  0  0  0  0  0  0999 V2000\n"
        + "".join(
            f"    0.0000    0.0000    {i:.4f} {sym}   0  0\n"
            for i, sym in enumerate(["C", "H", "H", "H", "H", "H"])
        )
        + "".join(f"  1  {i}  1  0\n" for i in range(2, 7))
        + "M  END\n"
    )


def broken_record() -> None:
    """末尾に壊れたレコードがある SDF で `len(supplier)` が何を返すか。"""
    OUT.mkdir(parents=True, exist_ok=True)
    good = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(good, randomSeed=7)
    block = Chem.MolToMolBlock(good)

    cases = {
        "良い 1 件のみ": block + "$$$$\n",
        "良い 1 件 ＋ 壊れた 1 件（区切りあり）": block + "$$$$\nTRASH\nNOT A MOLBLOCK\n$$$$\n",
        "良い 1 件 ＋ 壊れた 1 件（区切り無し）": block + "$$$$\nTRASH\nNOT A MOLBLOCK\n",
        "良い 2 件": block + "$$$$\n" + block + "$$$$\n",
        # **形は整っているが sanitize に失敗するレコード。** これが現実的な
        # 「壊れたレコード」で、区切りも counts 行もあるので数えられるはずである。
        "良い 1 件 ＋ 5 価の炭素": block + "$$$$\n" + _bad_valence() + "$$$$\n",
    }
    for name, text in cases.items():
        path = OUT / "case.sdf"
        path.write_text(text)
        supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
        parsed = [m for m in supplier if m is not None]
        print(f"{name}: len(supplier)={len(supplier)} / 読めた {len(parsed)} 件")


if __name__ == "__main__":
    partial_hydrogens()
    print()
    broken_record()
