#!/usr/bin/env python3
"""テスト用の小さな PDB を生成する。

出力はコミットする。**CI では走らせない**（生成物が入力で、生成器は再現のための記録）。
手で書くと PDB の桁揃えを間違えやすいので、ここで決定的に作る。

    python tests/data/make_fixtures.py

作るもの:

- `receptor.pdb`        単一鎖 A。低分子モードの受容体。ボックス検査に足る原子数。
- `complex_touching.pdb` 鎖 A と B が接触している。PPI モードの正常系。
- `complex_apart.pdb`    鎖 A と B が 40 Å 離れている。「界面が無い」の検査用。
- `with_metal.pdb`       鎖 A に亜鉛。金属の警告の検査用。

いずれもポリアラニン。gemmi が `is_amino_acid()` を真と返し、2 残基以上で
`is_polymer` が立つようにしている。
"""

from __future__ import annotations

from pathlib import Path

#: ALA 1 残基ぶんの主鎖＋側鎖。残基の原点からのずれ（Å）。
#: 実際の結合長に近い値にしてあるが、幾何の正しさは問わない（構造の検査に使うだけ）。
ALA_ATOMS: tuple[tuple[str, str, float, float, float], ...] = (
    ("N", "N", 0.000, 0.000, 0.000),
    ("CA", "C", 1.458, 0.000, 0.000),
    ("C", "C", 2.009, 1.420, 0.000),
    ("O", "O", 1.251, 2.390, 0.000),
    ("CB", "C", 1.990, -0.773, -1.199),
)

#: 残基を並べる間隔（Å）。
RESIDUE_SPACING = 3.3


def _atom_line(
    serial: int,
    name: str,
    element: str,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
) -> str:
    """PDB の ATOM 行。桁は PDB の仕様どおりに揃える。"""
    # 原子名は 13-16 桁。1 文字の元素記号は 14 桁目から始めるのが慣例。
    padded = f" {name:<3}" if len(name) < 4 else name
    return (
        f"ATOM  {serial:>5} {padded}{'':1}{resname:>3} {chain:1}{resseq:>4}{'':4}"
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{1.00:>6.2f}{0.00:>6.2f}{'':10}{element:>2}  "
    )


def _chain(
    chain: str, n_residues: int, origin: tuple[float, float, float], serial_start: int
) -> tuple[list[str], int]:
    """ポリアラニンの鎖を1本作る。"""
    lines: list[str] = []
    serial = serial_start
    for index in range(n_residues):
        base_x = origin[0]
        base_y = origin[1] + index * RESIDUE_SPACING
        base_z = origin[2]
        for name, element, dx, dy, dz in ALA_ATOMS:
            lines.append(
                _atom_line(
                    serial,
                    name,
                    element,
                    "ALA",
                    chain,
                    index + 1,
                    base_x + dx,
                    base_y + dy,
                    base_z + dz,
                )
            )
            serial += 1
    lines.append(f"TER   {serial:>5}      ALA {chain}{n_residues:>4}")
    return lines, serial + 1


def _hetatm(
    serial: int,
    name: str,
    element: str,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
) -> str:
    padded = f" {name:<3}" if len(name) < 4 else name
    return (
        f"HETATM{serial:>5} {padded}{'':1}{resname:>3} {chain:1}{resseq:>4}{'':4}"
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{1.00:>6.2f}{0.00:>6.2f}{'':10}{element:>2}  "
    )


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join([*lines, "END", ""]), encoding="utf-8")
    print(f"書いた: {path} ({len(lines)} 行)")


def main() -> None:
    here = Path(__file__).parent

    # 単一鎖の受容体。6 残基 × 5 原子 = 30 原子で、ボックス検査の下限 20 を超える。
    lines, _ = _chain("A", 6, (0.0, 0.0, 0.0), 1)
    _write(here / "receptor.pdb", lines)

    # 接触している2鎖。鎖 B を 4.5 Å 横に置き、重原子接触が十分出るようにする。
    left, serial = _chain("A", 6, (0.0, 0.0, 0.0), 1)
    right, _ = _chain("B", 6, (4.5, 0.0, 0.0), serial)
    _write(here / "complex_touching.pdb", [*left, *right])

    # 離れている2鎖。40 Å 離せば接触は 0 件。
    left, serial = _chain("A", 6, (0.0, 0.0, 0.0), 1)
    right, _ = _chain("B", 6, (40.0, 0.0, 0.0), serial)
    _write(here / "complex_apart.pdb", [*left, *right])

    # 金属入り。亜鉛を鎖 A の近くに置く。
    lines, serial = _chain("A", 6, (0.0, 0.0, 0.0), 1)
    lines.append(_hetatm(serial, "ZN", "ZN", " ZN", "A", 100, 3.0, 5.0, 2.0))
    _write(here / "with_metal.pdb", lines)


if __name__ == "__main__":
    main()
