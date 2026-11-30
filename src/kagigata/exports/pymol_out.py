"""PyMOL スクリプト。**行数あたりの QC 価値が最も高い出力。**

座標系の取り違えは数 Å ずれる形で失敗し、数値だけ見ても気付けない。入力 PDB に
ファーマコフォアを重ねて 10 秒眺めれば、ポケットの中にあるか外に飛んでいるかは
一目で分かる。往復テストが数値で縛る一方、これは人間の目で縛る。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..files import atomic_write

#: ファーマコフォア種ごとの色。PyMOL の色名。
#: 慣例に寄せる（ドナー = 青、アクセプタ = 赤、疎水 = 黄、芳香 = 緑）。
COLOURS = {
    "Donor": "blue",
    "Acceptor": "red",
    "Aromatic": "green",
    "Hydrophobe": "yellow",
    "PosIonizable": "marine",
    "NegIonizable": "salmon",
    "ZnBinder": "purple",
}

#: ティアごとの透明度。core をはっきり見せる。
TRANSPARENCY = {"core": 0.0, "supporting": 0.4, "marginal": 0.7}


def write_pymol(path: str | Path, rows: list[dict[str, Any]], reference_pdb: str) -> Path:
    """ファーマコフォアを入力 PDB に重ねるスクリプトを書く。"""
    target = Path(path)
    lines: list[str] = [
        "# kagigata が出したファーマコフォア。入力 PDB に重ねて目視で確かめる。",
        "#",
        "#   pymol " + target.name,
        "#",
        "# 球の半径は r68（点群の 68 パーセンタイル）。透明度はティア",
        "# （core がはっきり、marginal が薄い）。色はファーマコフォアの種。",
        "#",
        "# **座標がポケットの中にあるか**を見ること。外に飛んでいれば参照座標系の",
        "# 復元が壊れている（出力の local_frame_rmsd と frame_verdict も見る）。",
        "",
        f"load {reference_pdb}, receptor",
        "hide everything",
        "show cartoon, receptor",
        "show sticks, receptor and not polymer",
        "color grey80, receptor",
        "set sphere_transparency, 0.3",
        "",
    ]

    selections: dict[str, list[str]] = {}
    for row in rows:
        if row.get("x") in ("", None):
            continue
        name = _object_name(row)
        colour = COLOURS.get(str(row.get("pharmacophore_type", "")), "white")
        radius = float(row.get("r68") or 0.5) or 0.5
        transparency = TRANSPARENCY.get(str(row.get("tier", "marginal")), 0.7)

        lines.extend(
            [
                f"pseudoatom {name}, pos=[{row['x']}, {row['y']}, {row['z']}], "
                f'label="{_label(row)}"',
                f"show spheres, {name}",
                f"set sphere_scale, {radius:.3f}, {name}",
                f"color {colour}, {name}",
                f"set sphere_transparency, {transparency}, {name}",
            ]
        )
        # 方向がある種は矢印の代わりに2つ目の疑似原子で向きを示す。
        direction = _direction(row)
        if direction is not None:
            tip = f"{name}_dir"
            lines.extend(
                [
                    f"pseudoatom {tip}, pos=[{direction[0]:.3f}, "
                    f"{direction[1]:.3f}, {direction[2]:.3f}]",
                    f"distance {name}_axis, {name}, {tip}",
                    f"color {colour}, {name}_axis",
                    f"hide labels, {name}_axis",
                ]
            )
        selections.setdefault(str(row.get("tier", "marginal")), []).append(name)

        # 相手の残基を選択しておく。どの残基と話しているかが分かる。
        resseq = row.get("protein_resseq")
        chain = row.get("protein_chain")
        # **挿入コードを付ける。** `resi 113` は 113 と 113A の両方を選ぶので、
        # 目視確認が別の残基を指す（レビュー指摘 [P1]）。PyMOL は `resi 113A`
        # の形で挿入コードを受ける。
        icode = str(row.get("protein_icode") or "").strip()
        if resseq not in ("", None):
            chain_part = f" and chain {chain}" if chain else ""
            lines.append(f"select {name}_partner, receptor and resi {resseq}{icode}{chain_part}")
            lines.append(f"show sticks, {name}_partner")

    for tier, names in selections.items():
        if names:
            lines.append(f"group tier_{tier}, {' '.join(names)}")

    lines.extend(
        [
            "",
            "set label_size, 14",
            "set label_color, black",
            "orient receptor",
            "zoom receptor, 3",
        ]
    )

    with atomic_write(target) as handle:
        handle.write("\n".join(lines) + "\n")
    return target


def _object_name(row: dict[str, Any]) -> str:
    """PyMOL のオブジェクト名。記号を含められないので削る。"""
    # 挿入コードも入れる（`LEU113` と `LEU113A` で名前が衝突しないように）。
    base = (
        f"ph_{row.get('rank', 0)}_"
        f"{row.get('pharmacophore_type', 'X')}_"
        f"{row.get('protein_resname', '')}{row.get('protein_resseq', '')}"
        f"{str(row.get('protein_icode') or '').strip()}"
    )
    return "".join(
        character if character.isalnum() or character == "_" else "" for character in base
    )


def _label(row: dict[str, Any]) -> str:
    occupancy = row.get("occupancy")
    occupancy_text = f" occ={float(occupancy):.2f}" if occupancy not in ("", None) else ""
    return (
        f"#{row.get('rank')} {row.get('pharmacophore_type')} "
        f"{row.get('protein_resname')}{row.get('protein_resseq')}"
        f"{str(row.get('protein_icode') or '').strip()}{occupancy_text}"
    )


def _direction(row: dict[str, Any], length: float = 2.0) -> tuple[float, float, float] | None:
    """方向ベクトルの先端の座標。方向が無ければ None。"""
    components = [row.get(f"direction_{axis}") for axis in ("x", "y", "z")]
    if any(value in ("", None) for value in components):
        return None
    origin = [float(row[axis]) for axis in ("x", "y", "z")]
    vector = [float(value) for value in components]  # type: ignore[arg-type]
    return (
        origin[0] + vector[0] * length,
        origin[1] + vector[1] * length,
        origin[2] + vector[2] * length,
    )


__all__ = ["COLOURS", "TRANSPARENCY", "write_pymol"]
