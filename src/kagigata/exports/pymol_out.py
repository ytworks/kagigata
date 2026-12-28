"""PyMOL スクリプト。**行数あたりの QC 価値が最も高い出力。**

座標系の取り違えは数 Å ずれる形で失敗し、数値だけ見ても気付けない。入力 PDB に
ファーマコフォアを重ねて 10 秒眺めれば、ポケットの中にあるか外に飛んでいるかは
一目で分かる。往復テストが数値で縛る一方、これは人間の目で縛る。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..files import atomic_write
from .attribution import centre_of
from .colours import COLOURS as COLOUR_TABLE
from .colours import TRANSPARENCY as TRANSPARENCY_TABLE
from .colours import colour_of, transparency_of
from .cooccurrence import DEFAULT_COORD_TOLERANCE_A
from .ligand_atoms import float_of, text_of

#: ファーマコフォア種ごとの PyMOL の色名。**表そのものは `colours.py` が持つ**
#: （ノートブックの py3Dmol が別の色で同じ点を描くと、どちらが正しいか読み手に
#: 分からない）。ここはその射影で、色を足すのはあちら。
COLOURS = {name: entry.pymol for name, entry in COLOUR_TABLE.items()}

#: ティアごとの透明度。core をはっきり見せる。**表は `colours.py`。**
TRANSPARENCY = dict(TRANSPARENCY_TABLE)

#: 点群が無い成果物で球を描く半径（Å）。**検索クエリが使う宣言値と同じ。**
#: 0.5 Å の予備値だと「許容半径はこれ」という読みと食い違う。
DECLARED_RADIUS_A = DEFAULT_COORD_TOLERANCE_A

#: ティアを出していない成果物の透明度。**`marginal` と同じにしない。**
_UNRANKED_TRANSPARENCY = 0.35


def _radius_of(row: dict[str, Any], default: float) -> float:
    """球の半径。`r68` が空なら宣言値。"""
    measured = float_of(row.get("r68")) or 0.0
    return measured if measured > 0.0 else default


def write_pymol(
    path: str | Path,
    rows: list[dict[str, Any]],
    reference_pdb: str,
    *,
    single_frame: bool = False,
    coord_tolerance_a: float | None = None,
) -> Path:
    """ファーマコフォアを入力 PDB に重ねるスクリプトを書く。

    `single_frame=True`（投入構造 1 つ）では、**見出しが嘘をつかないようにする**。
    `r68` もティアも空なので、「半径は r68」「透明度はティア」と書いたままでは
    どちらも成り立たない。
    """
    target = Path(path)
    # **設定の許容半径を使う**（レビュー指摘 [P2]: `snapshot.coord_tolerance_a` を
    # 3.0 にしても球は 1.5 のままだった）。見出しも同じ値を名乗る。
    declared = DECLARED_RADIUS_A if coord_tolerance_a is None else float(coord_tolerance_a)
    default_radius = declared if single_frame else 0.5
    source = str(reference_pdb)
    if not re.fullmatch(r"[\w./-]+", source):
        source = json.dumps(source, ensure_ascii=False)
    lines: list[str] = [
        "# kagigata が出したファーマコフォア。入力 PDB に重ねて目視で確かめる。",
        "#",
        "#   pymol " + target.name,
        "#",
        *(
            [
                "# **半径は測定ではない。** 投入構造 1 つなので点群が無く r68 は空で、",
                f"# 全ての球を宣言値 {declared} Å（検索クエリが使う許容半径）で",
                "# 描いてある。検出済みの点は同じ濃さで描き、未観測の候補は隠している。",
            ]
            if single_frame
            else [
                "# 球の半径は r68（点群の 68 パーセンタイル）。透明度はティア",
                "# （core がはっきり、marginal が薄い）。色はファーマコフォアの種。",
            ]
        ),
        "#",
        "# **座標がポケットの中にあるか**を見ること。外に飛んでいれば参照座標系の",
        *(
            ["# 復元が壊れている（ただし投入構造 1 つでは重ね合わせをしていない）。"]
            if single_frame
            else ["# 復元が壊れている（出力の local_frame_rmsd と frame_verdict も見る）。"]
        ),
        "",
        f"load {source}, receptor",
        "hide everything",
        "show cartoon, receptor",
        "show sticks, receptor and not polymer",
        "show spheres, receptor and metals",
        "color grey80, receptor",
        "set sphere_transparency, 0.3",
        "",
    ]

    selections: dict[str, list[str]] = {}
    hidden: set[str] = set()
    first_label: str | None = None
    poses = {text_of(row.get("binding_mode_id")) or "pose_0" for row in rows}
    for index, row in enumerate(rows):
        if centre_of(row) is None:
            continue
        name = _object_name(row, index)
        # **知らない種は白にしない。** 実測で `LumpedHydrophobe` が表に無く、
        # 疎水接触の主役が背景に溶ける白い球で描かれていた（`colours.py`）。
        colour = colour_of(str(row.get("pharmacophore_type", ""))).pymol
        radius = _radius_of(row, default_radius)
        # **ティアが空なら「薄い」で描かない。** `transparency_of` の既定は
        # `marginal` 相当（0.7）なので、順位を出さない成果物では全点が
        # 「いちばん弱い」の符号化で描かれ、**絵が「ここには core が無い」と
        # 言う**ことになる。測っていないものは中間の濃さにする。
        tier = str(row.get("tier") or "").strip()
        transparency = transparency_of(tier) if tier else _UNRANKED_TRANSPARENCY
        unobserved = (
            "candidate_not_observed" in text_of(row.get("flags"))
            or text_of(row.get("snapshot_detected")).lower() == "false"
            or float_of(row.get("occupancy")) == 0
        )
        label = f"tier_{tier}" if tier else "pharmacophores"
        if unobserved:
            label, transparency = "unobserved", 0.8
        elif text_of(row.get("localized")).lower() == "false":
            label, radius, transparency = "unlocalized", 0.2, 0.75
        if len(poses) > 1:
            pose = text_of(row.get("binding_mode_id")) or "pose_0"
            label = f"{pose}_{label}"
        label = re.sub(r"[^a-zA-Z0-9_]", "_", label)
        objects = selections.setdefault(label, [])
        objects.append(name)
        if unobserved:
            hidden.add(label)
        elif first_label is None and not row.get("candidate_of"):
            first_label = name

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
        signs = (1, -1) if row.get("dir_kind") == "axial" else (1,)
        for sign in signs:
            direction = _direction(row, length=2.0 * sign)
            if direction is None:
                continue
            suffix = "_reverse" if sign < 0 else ""
            tip = f"{name}_dir{suffix}"
            axis = f"{name}_axis{suffix}"
            objects.extend((tip, axis))
            lines.extend(
                [
                    f"pseudoatom {tip}, pos=[{direction[0]:.3f}, "
                    f"{direction[1]:.3f}, {direction[2]:.3f}]",
                    f"distance {axis}, {name}, {tip}",
                    f"color {colour}, {axis}",
                    f"hide labels, {axis}",
                ]
            )

        # 相手の残基を選択しておく。どの残基と話しているかが分かる。
        resseq = row.get("protein_resseq")
        chain = row.get("protein_chain")
        # **挿入コードを付ける。** `resi 113` は 113 と 113A の両方を選ぶので、
        # 目視確認が別の残基を指す（レビュー指摘 [P1]）。PyMOL は `resi 113A`
        # の形で挿入コードを受ける。
        icode = str(row.get("protein_icode") or "").strip()
        if re.fullmatch(r"-?\d+", str(resseq)):
            resseq = str(resseq).replace("-", r"\-")
            chain_part = f" and chain {chain}" if chain else ""
            lines.append(f"select {name}_partner, receptor and resi {resseq}{icode}{chain_part}")
            if not unobserved:
                lines.append(f"show sticks, {name}_partner")

    for label, names in selections.items():
        lines.append(f"group {label}, {' '.join(names)}")
        if label in hidden:
            lines.append(f"disable {label}")

    # 全行のラベルを同時に描くとポケット全体が文字で隠れる。
    # 文字列は各点に残すので、PyMOL から個別に再表示できる。
    if selections:
        lines.extend(
            [
                "",
                "# 観測した主の点の先頭だけにラベルを表示。追加は show labels, オブジェクト名",
                "hide labels, ph*",
                "set label_size, 14",
                "set label_color, front",
                "set label_outline_color, back",
                "set float_labels, on",
            ]
        )
        if first_label:
            lines.extend(
                [
                    f"set label_position, [0, 9, 5], {first_label}",
                    f"set label_connector, on, {first_label}",
                    f"show labels, {first_label}",
                ]
            )
    lines.extend(["orient receptor", "zoom receptor, 3"])

    with atomic_write(target) as handle:
        handle.write("\n".join(lines) + "\n")
    return target


def _object_name(row: dict[str, Any], index: int) -> str:
    """PyMOL のオブジェクト名。記号を含められないので削る。

    **行の通し番号を入れる。** 順位は空になり得る（順位を出さない成果物では
    全行が空）ので、順位だけだと名前が衝突して**PyMOL が後の点で前の点を
    上書きする**。実測（投入構造 1 つのベンザミジン 48 行）— `ph__Hydrophobe_ARG17`
    が 24 回出て、24 点が 1 つに潰れていた。絵から点が消える形の欠陥である。
    """
    # 挿入コードも入れる（`LEU113` と `LEU113A` で名前が衝突しないように）。
    base = (
        f"ph{index}_{row.get('rank') or row.get('snapshot_rank') or 'unranked'}_"
        f"{row.get('pharmacophore_type', 'X')}_"
        f"{row.get('protein_resname', '')}{row.get('protein_resseq', '')}"
        f"{str(row.get('protein_icode') or '').strip()}"
    )
    return "".join(
        character if character.isalnum() or character == "_" else "" for character in base
    )


def _label(row: dict[str, Any]) -> str:
    occupancy = float_of(row.get("occupancy"))
    occupancy_text = f" occ={occupancy:.2f}" if occupancy is not None else ""
    rank = row.get("rank") or row.get("snapshot_rank")
    prefix = f"#{rank} " if rank else ""
    return (
        f"{prefix}{row.get('pharmacophore_type')} "
        f"{row.get('protein_resname')}{row.get('protein_resseq')}"
        f"{str(row.get('protein_icode') or '').strip()}{occupancy_text}"
    )


def _direction(row: dict[str, Any], length: float = 2.0) -> tuple[float, float, float] | None:
    """方向ベクトルの先端の座標。方向が無ければ None。"""
    components = [float_of(row.get(f"direction_{axis}")) for axis in ("x", "y", "z")]
    if any(value is None for value in components):
        return None
    origin = [float(row[axis]) for axis in ("x", "y", "z")]
    vector = [float(value) for value in components]  # type: ignore[arg-type]
    return (
        origin[0] + vector[0] * length,
        origin[1] + vector[1] * length,
        origin[2] + vector[2] * length,
    )


__all__ = ["COLOURS", "TRANSPARENCY", "write_pymol"]
