#!/usr/bin/env python3
"""検証の期待値を **MD の前に** 入力の構造から導く。

    python scripts/interface_contacts.py examples/7jqd/complex.pdb A B
    python scripts/interface_contacts.py examples/glp1r_tirzepatide/complex.pdb R P

**なぜスクリプトなのか。** 期待値を目分量で決めると、結果を見てから基準が動く。
`scripts/compare_validation.py` の基準はここの出力から取っているので、**その数字が
どこから来たのかを追えるようにしておく**（再現できない数字は検証の土台にならない）。

出すもの:

- 残基対ごとの重原子接触の数（< 4.0 Å）— 「どの残基対が界面を作っているか」
- リガンド側の残基の埋没度（接触原子対の数）— 「どの残基が最も埋まっているか」
- 極性対（N/O–N/O が < 3.5 Å）を**両側の原子名つき**で — H 結合・塩橋の候補。
  片側だけの基準は別の残基でも当たってしまう（`compare_validation.py` の経緯）

**判断は含まない。** どれを必須にしてどれを注目にするかは人が決めることで、
ここは数えるだけである。
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

POLAR = {"N", "O"}
CONTACT_A = 4.0
POLAR_A = 3.5

#: 既定で見る系（引数を省いたとき）。
CASES = (
    ("7jqd", "examples/7jqd/complex.pdb", "A", "B"),
    ("glp1r_tirzepatide", "examples/glp1r_tirzepatide/complex.pdb", "R", "P"),
    ("gipr_tirzepatide", "examples/gipr_tirzepatide/complex.pdb", "R", "P"),
)


def atoms_of(path: Path, chain: str) -> list[tuple[int, str, str, np.ndarray]]:
    found = []
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")) or line[21] != chain:
            continue
        name = line[12:16].strip()
        element = (line[76:78].strip() or name[:1]).upper()
        if element == "H":
            continue
        found.append(
            (
                int(line[22:26]),
                line[17:20].strip(),
                name,
                np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
            )
        )
    return found


def main() -> int:
    cases = CASES
    if len(sys.argv) > 1:
        if len(sys.argv) != 4:
            print(
                "使い方: interface_contacts.py <PDB> <受容体の鎖> <リガンドの鎖>", file=sys.stderr
            )
            return 2
        cases = ((Path(sys.argv[1]).stem, sys.argv[1], sys.argv[2], sys.argv[3]),)
    for name, path, receptor_chain, ligand_chain in cases:
        receptor = atoms_of(Path(path), receptor_chain)
        ligand = atoms_of(Path(path), ligand_chain)
        if not receptor or not ligand:
            print(f"{name}: 鎖が読めない")
            continue
        r_xyz = np.array([a[3] for a in receptor])
        l_xyz = np.array([a[3] for a in ligand])
        distance = np.sqrt(((r_xyz[:, None, :] - l_xyz[None, :, :]) ** 2).sum(-1))

        pairs: Counter[tuple[str, str]] = Counter()
        polar: Counter[tuple[str, str, str, str]] = Counter()
        ligand_burial: Counter[str] = Counter()
        close = np.argwhere(distance < CONTACT_A)
        for i, j in close:
            left, right = receptor[int(i)], ligand[int(j)]
            pairs[(f"{left[1]}{left[0]}", f"{right[1]}{right[0]}")] += 1
            ligand_burial[f"{right[1]}{right[0]}"] += 1
            if (
                distance[int(i), int(j)] < POLAR_A
                and left[2][:1] in POLAR
                and right[2][:1] in POLAR
            ):
                polar[(f"{left[1]}{left[0]}", left[2], f"{right[1]}{right[0]}", right[2])] += 1

        print(f"=== {name} ({receptor_chain} 受容体 / {ligand_chain} リガンド) ===")
        print(f"  界面の重原子対 < {CONTACT_A} Å: {int((distance < CONTACT_A).sum())}")
        print("  接触の多い残基対 (受容体 / リガンド / 原子対の数):")
        for (receptor_residue, ligand_residue), count in pairs.most_common(10):
            print(f"    {receptor_residue:>10s}  {ligand_residue:>10s}  {count}")
        print("  リガンド残基の埋没（接触原子対の数）:")
        for ligand_residue, count in ligand_burial.most_common(8):
            print(f"    {ligand_residue:>10s}  {count}")
        print(f"  極性対 < {POLAR_A} Å（H 結合の候補、両側の原子名つき）:")
        for (receptor_residue, r_atom, ligand_residue, l_atom), _count in polar.most_common(10):
            print(f"    {receptor_residue:>10s} {r_atom:<4s} -- {ligand_residue:>10s} {l_atom}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
