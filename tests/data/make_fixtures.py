#!/usr/bin/env python3
"""テスト用の PDB を実在の構造から作る。出力はコミットする。**CI では走らせない。**

    python tests/data/make_fixtures.py

**実在の構造を使う。** 当初は PDB を手で組み立て、次に RDKit の
`MolFromSequence` で作ったが、どちらも MD の経路で詰まった:

1. 手書き → 幾何が化学的に妥当でなく、MDAnalysis の結合認識が破綻
   （酸素に 5 本の結合が付き `AtomValenceException`）
2. RDKit 由来 → **PDBFixer が全重原子を「欠けている」と報告**して最小化が NaN。
   原子名は正しい（N CA C O CB）のに、残基テンプレートに合わせられなかった

実在の PDB なら PDBFixer が欠け原子 0・欠け末端 0 で通る（実測）。原子名・末端・
連結が本物だからで、そこを合成で再現しようとするのは筋が悪い。

## 出典

- `1CRN` クランビン（46 残基、単一鎖）。小さく高分解能。
- `4INS` インスリン（鎖 A 21 残基 + 鎖 B 30 残基）。**小さく本物の2鎖界面**を持つ。
- `1AFO` グリコフォリン A の膜貫通二量体（鎖 A/B 各 40 残基）。**本物の膜貫通
  ヘリックス**で、膜の配向の検査に要る。NMR 構造なので最初のモデルだけを取る。

いずれも RCSB PDB から取得。元ファイルはコミットせず**派生物だけをコミットする**ので、
テストはネットワークを要らない。
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://files.rcsb.org/download"

#: 離すときの距離（Å）。接触が 0 件になる距離。
APART_GAP_A = 40.0


def fetch(pdb_id: str, cache: Path) -> Path:
    """PDB を取得する（キャッシュする）。生成時だけネットワークを使う。"""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{pdb_id.lower()}.pdb"
    if not path.exists():
        url = f"{BASE_URL}/{pdb_id.upper()}.pdb"
        print(f"取得: {url}")
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    return path


def first_model(source: Path) -> list[str]:
    """NMR 構造の最初のモデルだけの行を返す（`ENDMDL` まで）。

    **`select` の前に呼ぶ。** `select` は ATOM 行だけを残すので `ENDMDL` が
    落ちてしまい、全モデルが連結される（実測で 1AFO が 26,440 原子・2.1 MB に
    なった。本来は 1,290 原子）。
    `ENDMDL` が無ければ全部返す（X 線構造）。
    """
    kept: list[str] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("ENDMDL"):
            kept.append(line)
            break
        kept.append(line)
    return kept


def select(source: Path | list[str], chains: tuple[str, ...]) -> list[str]:
    """指定した鎖の ATOM 行を取り出す。水と補因子は落とす。

    落とすのは、フィクスチャを小さく保ち、検査の意図を絞るため。
    `source` は PDB のパスでも、既に読んだ行のリストでもよい。
    """
    lines = source.read_text(encoding="utf-8").splitlines() if isinstance(source, Path) else source
    kept: list[str] = []
    for line in lines:
        if (line.startswith("ATOM") and line[21] in chains) or (
            line.startswith("TER") and len(line) > 21 and line[21] in chains
        ):
            kept.append(line)
    return kept


def coordinates_of(lines: list[str]) -> np.ndarray:
    return np.array(
        [
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            for line in lines
            if line.startswith(("ATOM", "HETATM"))
        ]
    )


def translated(lines: list[str], shift: np.ndarray) -> list[str]:
    """ATOM 行の座標をずらす。桁を崩さないよう固定幅で書き戻す。"""
    moved: list[str] = []
    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            moved.append(line)
            continue
        position = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]) + shift
        moved.append(
            f"{line[:30]}{position[0]:>8.3f}{position[1]:>8.3f}{position[2]:>8.3f}{line[54:]}"
        )
    return moved


def heavy_atoms(lines: list[str]) -> np.ndarray:
    """重原子の座標。元素は 77-78 桁、無ければ原子名の先頭で判断する。"""
    points: list[list[float]] = []
    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        element = line[76:78].strip() or line[12:16].strip()[:1]
        if element.upper().startswith("H"):
            continue
        points.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(points)


def interface_pairs(left: list[str], right: list[str], cutoff: float = 4.5) -> tuple[int, float]:
    """(接触する重原子ペア数, 最接近距離)。"""
    a, b = heavy_atoms(left), heavy_atoms(right)
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return int(np.count_nonzero(distances <= cutoff)), float(distances.min())


def write_pdb(path: Path, lines: list[str], header: list[str] | None = None) -> None:
    body = [*(header or []), *lines, "END", ""]
    path.write_text("\n".join(body), encoding="utf-8")
    n_atoms = sum(1 for line in lines if line.startswith(("ATOM", "HETATM")))
    print(f"書いた: {path.name}（{n_atoms} 原子）")


#: 結晶パッキング風と見なす界面の大きさ（重原子ペア数）。
#: 生物学的な界面はもっと大きい（インスリン A+B は 275 ペア）。
PACKING_PAIRS = (8, 40)

#: 最接近がこれより近いと、ぶつかっている（接触ではなく衝突）。
PACKING_MIN_CLOSEST_A = 3.0


def _small_interface(
    left: list[str], right: list[str]
) -> tuple[int, float, list[str], int, float] | None:
    """`right` をずらして、**小さいが実在する**界面を作る配置を探す。"""
    coordinates = heavy_atoms(left)
    extent = coordinates.max(axis=0) - coordinates.min(axis=0)
    best: tuple[int, float, list[str], int, float] | None = None
    for axis in range(3):
        for gap in np.arange(extent[axis] - 2.0, extent[axis] + 8.0, 0.25):
            shift = np.zeros(3)
            shift[axis] = gap
            moved = translated(right, shift)
            pairs, closest = interface_pairs(left, moved)
            if not (PACKING_PAIRS[0] <= pairs <= PACKING_PAIRS[1]):
                continue
            if closest < PACKING_MIN_CLOSEST_A:
                continue
            if best is None or pairs < best[0]:
                best = (pairs, closest, moved, axis, float(gap))
    return best


def main() -> None:
    here = Path(__file__).parent
    cache = here / "_raw"

    crambin = fetch("1CRN", cache)
    insulin = fetch("4INS", cache)
    glycophorin = fetch("1AFO", cache)

    receptor = select(crambin, ("A",))
    write_pdb(
        here / "receptor.pdb",
        receptor,
        header=["REMARK   kagigata fixture: 1CRN chain A (crambin)"],
    )

    chain_a = select(insulin, ("A",))
    chain_b = select(insulin, ("B",))
    pairs, closest = interface_pairs(chain_a, chain_b)
    print(f"  界面: 重原子ペア {pairs} 件, 最接近 {closest:.2f} Å")
    if pairs < 10:
        raise RuntimeError(f"界面が小さすぎる（{pairs} ペア）")
    write_pdb(
        here / "complex_touching.pdb",
        [*chain_a, *chain_b],
        header=["REMARK   kagigata fixture: 4INS chains A+B (insulin)"],
    )

    apart = translated(chain_b, np.array([APART_GAP_A, 0.0, 0.0]))
    pairs_apart, _closest = interface_pairs(chain_a, apart)
    print(f"  離隔: 重原子ペア {pairs_apart} 件")
    if pairs_apart != 0:
        raise RuntimeError("離したのに接触が残っている")
    write_pdb(
        here / "complex_apart.pdb",
        [*chain_a, *apart],
        header=["REMARK   kagigata fixture: 4INS chains A+B, B translated 40 A"],
    )

    # 膜貫通ヘリックス二量体。**NMR なので最初のモデルだけ**を取る
    # （全モデルを混ぜると同じ原子が何度も現れて SASA の計算が壊れる）。
    membrane_lines = select(first_model(glycophorin), ("A", "B"))
    write_pdb(
        here / "membrane_dimer.pdb",
        membrane_lines,
        header=["REMARK   kagigata fixture: 1AFO chains A+B, model 1 (glycophorin A TM dimer)"],
    )

    # **陰性対照: 結晶パッキング風の接触。** クランビンの 2 コピーを、界面が
    # 小さくなるように触れさせる。実在の二量体ではないので、MD で持続しないはず。
    # `complex_apart.pdb`（40 Å 離した）では「接触 0 件」が自明すぎるので、
    # **触れているが生物学的でない**接触が要る。
    duplicate = [
        line[:21] + "B" + line[22:] if line.startswith(("ATOM", "TER")) else line
        for line in receptor
    ]
    packing = _small_interface(receptor, duplicate)
    if packing is None:
        raise RuntimeError("結晶パッキング風の配置が見つからない")
    pairs, closest, moved, axis, gap = packing
    print(f"  結晶パッキング風: 軸 {axis} に {gap:.2f} Å、ペア {pairs} 件、最接近 {closest:.2f} Å")
    write_pdb(
        here / "crystal_contact.pdb",
        [*receptor, *moved],
        header=[
            "REMARK   kagigata fixture: 1CRN chain A duplicated as a crystal-packing-like contact",
            "REMARK   NOT a biological dimer. Negative control: no core tier expected.",
        ],
    )

    centre = coordinates_of(receptor).mean(axis=0)
    zinc = (
        f"HETATM 9999 ZN    ZN A 900    "
        f"{centre[0]:>8.3f}{centre[1]:>8.3f}{centre[2] + 6.0:>8.3f}"
        f"  1.00  0.00          ZN  "
    )
    write_pdb(
        here / "with_metal.pdb",
        [*receptor, zinc],
        header=["REMARK   kagigata fixture: 1CRN chain A + one Zn"],
    )

    (here / "FIXTURES.md").write_text(
        json.dumps(
            {
                "generated_by": "tests/data/make_fixtures.py",
                "sources": {
                    "receptor.pdb": "RCSB 1CRN chain A (crambin, 46 residues)",
                    "complex_touching.pdb": "RCSB 4INS chains A+B (insulin)",
                    "complex_apart.pdb": "RCSB 4INS chains A+B, chain B translated 40 A",
                    "with_metal.pdb": "RCSB 1CRN chain A + one synthetic Zn",
                    "crystal_contact.pdb": (
                        "RCSB 1CRN chain A duplicated into a small, "
                        "crystal-packing-like contact (negative control)"
                    ),
                    "membrane_dimer.pdb": (
                        "RCSB 1AFO chains A+B, model 1 (glycophorin A TM dimer)"
                    ),
                },
                "why_real_structures": (
                    "手書きの PDB は MDAnalysis の結合認識を破綻させ、RDKit の "
                    "MolFromSequence 由来は PDBFixer が全重原子を欠けていると報告して "
                    "最小化が NaN になった。実在の構造なら原子名・末端・連結が本物で、"
                    "PDBFixer が欠け原子 0 で通る"
                ),
                "note": "元の PDB はコミットしない（tests/data/_raw は追跡しない）",
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print("書いた: FIXTURES.md")


if __name__ == "__main__":
    main()
