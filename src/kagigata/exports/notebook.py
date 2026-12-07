"""3D ノートブック（py3Dmol）。**標的・リガンド・全ファーマコフォアを重ねる。**

PyMOL スクリプトと同じ役目（座標系の取り違えを目で捕まえる）だが、2 つ違う:

1. **低分子のリガンドが映る。** `.pml` は入力 PDB だけを読むので、入力 PDB に
   存在しない低分子は現在の視覚出力に一切映らない。ここでは
   `pose_<n>/system/ligand.sdf`（ドッキングポーズ、入力座標系）を別モデルとして
   重ねる。
2. **絞り込みを変えて見直せる。** ティア・占有率・候補の表示をノートブックの
   変数で切り替えられる。

## ノートブックは数値を複製しない

実行時に隣の `pharmacophores.csv` と `viewer/viewer.json` を読む。だから
**セルのソースは run に依らず同じ**で、`notebook_cells.py` の定数で足りる。
利用者が色や絞り込みを書き換えても、成果物の数値はずれない。

## 構造を `viewer/` に複製する理由

CSV の `reference_pdb` は**相対パス**（実測: `examples/barnase/complex.pdb`）で、
起動時の作業ディレクトリに依存する。複製すれば **`exports/` ディレクトリだけを
渡して開ける**。sha256 を `viewer.json` に残すので来歴は切れない
（`gc` は exports を触らないので消えない）。

## 接触残基は原子の通し番号で選ぶ

3Dmol の選択で残基番号を使うと**挿入コードを区別できない**（`resi 113` が
`113A` も掴む。PyMOL スクリプトでは `resi 113A` と書いて直した [P1] 欠陥）。
そこで参照 PDB をここで読んで `(鎖, 残基番号, 挿入コード)` を原子の通し番号に
解き、ノートブックは `serial` で選ぶ。`serial` は 3Dmol の文書にある選択項目で、
PDB の 7-11 桁をそのまま読む（実測で 3Dmol 3.0.0 のパーサを確認）。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ..files import atomic_write, atomic_write_json, sha256_of
from ..io.schema import ANALYSIS_VERSION, CLAIMS, COORD_FRAME, RANKING_VERSION
from . import notebook_cells as cells
from .colours import COLOURS, FALLBACK, opacity_of
from .lignetwork import residue_label

#: ノートブックと複製した構造の置き場所。
NOTEBOOK_NAME = "pharmacophores.ipynb"
VIEWER_DIRNAME = "viewer"
VIEWER_JSON = "viewer.json"
REFERENCE_NAME = "reference.pdb"

#: `frame_verdict` ごとの注意書き。**RED は座標を信用しない。**
_VERDICT_NOTES = {
    "GREEN": "`frame_verdict` は GREEN（ポケット局所フィットの RMSD < 1.0 Å）。",
    "AMBER": (
        "**`frame_verdict` は AMBER**（1.0〜2.0 Å）。300 K の主鎖の熱運動が"
        "この範囲に入るので、剛直な界面でも AMBER になる（実測で陽性対照の "
        "barnase が 1.1391 Å）。座標はおおむね使えるが、1〜2 Å の食い違いを"
        "前提に読むこと。"
    ),
    "RED": (
        "**`frame_verdict` は RED**（2.0 Å 超）。**この行の座標は信用しない。**"
        "点がポケットの外に見えるなら、それは参照座標系の復元がずれている"
        "ということで、点の位置そのものの情報ではない。"
    ),
}


def _atom_serials_by_residue(pdb_path: Path) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """参照 PDB の `(鎖, 残基番号, 挿入コード)` → 原子の通し番号。

    **桁の切り方を 3Dmol に合わせる**（実測で 3Dmol 3.0.0 の PDB パーサを確認）:
    通し番号は 7-11 桁、鎖は 22 桁、残基番号は 23-26 桁、挿入コードは 27 桁。
    ここがずれると、存在しない番号を選んで棒が出ない。

    **最初のモデルだけを読む。** NMR の構造は `MODEL` が複数あり、通し番号が
    モデルごとに振り直される。3Dmol が最初に見せるのも先頭モデルである。
    """
    serials: dict[str, list[int]] = {}
    skipped = 0
    with pdb_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("ENDMDL"):
                break
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                serial = int(line[6:11])
            except ValueError:
                # hybrid-36 など桁あふれの綴り。番号で選べないので数えて報告する。
                skipped += 1
                continue
            label = residue_label(
                line[17:20].strip(), line[22:26].strip(), line[26:27], line[21:22]
            )
            serials.setdefault(label, []).append(serial)
    return serials, {"n_atoms_without_a_readable_serial": skipped}


def _copy_into(source: Path, destination: Path) -> dict[str, Any]:
    """構造を `viewer/` に複製し、来歴を返す。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return {
        "path": f"{VIEWER_DIRNAME}/{destination.name}",
        "source": str(source),
        "sha256": sha256_of(destination),
        "bytes": destination.stat().st_size,
    }


def _worst_verdict(rows: list[dict[str, Any]]) -> str:
    """その行たちの最悪の `frame_verdict`。**最悪を出す**（良い方を出すと嘘になる）。"""
    order = {"GREEN": 0, "AMBER": 1, "RED": 2}
    found = [str(row.get("frame_verdict") or "") for row in rows]
    return max(
        (verdict for verdict in found if verdict in order),
        key=lambda verdict: order[verdict],
        default="GREEN",
    )


def _chains_of(rows: list[dict[str, Any]], column: str) -> list[str]:
    return sorted({str(row.get(column) or "").strip() for row in rows} - {""})


def _code(source: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        # **`execution_count` と `outputs` を入れる。** nbformat 4 の code セルは
        # どちらも必須で、欠けると Jupyter が「壊れています」と言って開かない。
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _markdown(source: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def build_viewer_record(
    exports_dir: Path,
    rows: list[dict[str, Any]],
    *,
    reference_pdb: str | Path,
    ligand_sdfs: dict[str, Path],
    source_mode: str,
    row_id: str,
    lignetwork_min_occupancy: float,
) -> dict[str, Any]:
    """`viewer/viewer.json`。**ノートブックが読む唯一のデータ。**

    構造を複製し、接触残基を原子の通し番号に解き、色の表と但し書きを入れる。
    """
    viewer_dir = exports_dir / VIEWER_DIRNAME
    reference = Path(reference_pdb)
    notes: list[dict[str, Any]] = []

    if reference.is_file():
        copied = _copy_into(reference, viewer_dir / REFERENCE_NAME)
        serials, parse_note = _atom_serials_by_residue(viewer_dir / REFERENCE_NAME)
    else:
        # **無い参照は推測しない。** パスは相対で、`report` を別の作業
        # ディレクトリから叩くと外れる。ノートブックは点だけを描く。
        copied = {"path": "", "source": str(reference), "sha256": "", "bytes": 0}
        serials, parse_note = {}, {}
        notes.append(
            {
                "reason": f"参照 PDB {reference} が見つからない（CSV の相対パスは作業"
                "ディレクトリに依る）。構造を複製していないので、ノートブックは"
                "点だけを描く",
                "what": str(reference),
            }
        )
    if parse_note.get("n_atoms_without_a_readable_serial"):
        notes.append(
            {
                "reason": "通し番号が読めない原子があった（桁あふれの綴り）。"
                "その原子は接触残基の棒に出ない",
                "what": parse_note,
            }
        )

    ligands: dict[str, dict[str, Any]] = {}
    for mode, sdf in sorted(ligand_sdfs.items()):
        if not Path(sdf).is_file():
            notes.append({"reason": f"{mode} の ligand.sdf が無い", "what": str(sdf)})
            continue
        ligands[mode] = _copy_into(Path(sdf), viewer_dir / f"ligand.{mode}.sdf")

    # 行 → 残基ラベル、ラベル → 原子の通し番号。
    row_residue: dict[str, str] = {}
    residues: dict[str, dict[str, Any]] = {}
    for row in rows:
        label = residue_label(
            row.get("protein_resname"),
            row.get("protein_resseq"),
            row.get("protein_icode"),
            row.get("protein_chain"),
        )
        key = str(row.get("interaction_id") or "").strip()
        if key:
            row_residue[key] = label
        if label in residues:
            continue
        found = serials.get(label, [])
        residues[label] = {
            "resname": str(row.get("protein_resname") or ""),
            "resseq": str(row.get("protein_resseq") or ""),
            "icode": str(row.get("protein_icode") or "").strip(),
            "chain": str(row.get("protein_chain") or ""),
            "serials": sorted(found),
            "n_atoms": len(found),
        }
    missing = sorted(label for label, entry in residues.items() if not entry["serials"])
    if missing and copied["path"]:
        notes.append(
            {
                "reason": "参照 PDB に無い残基（膜は系の組み立て時に足すので、"
                "脂質の接触は入力 PDB に相手が居ない）。点は描けるが棒は出ない",
                "what": missing,
            }
        )

    return {
        "row_id": row_id,
        "source_mode": source_mode,
        "coord_frame": COORD_FRAME,
        "analysis_version": ANALYSIS_VERSION,
        "ranking_version": RANKING_VERSION,
        "frame_verdict": _worst_verdict(rows),
        "reference": copied,
        "ligands": ligands,
        "receptor_chains": _chains_of(rows, "protein_chain"),
        "ligand_chains": _chains_of(rows, "ligand_chain"),
        "residues": residues,
        "residues_not_in_reference": missing,
        "row_residue": row_residue,
        "colours": {name: entry.css for name, entry in COLOURS.items()},
        "fallback_colour": FALLBACK.css,
        "opacity": {tier: opacity_of(tier) for tier in ("core", "supporting", "marginal")},
        "lignetwork_min_occupancy": lignetwork_min_occupancy,
        "lignetwork": {},
        "notes": notes,
        "claims": CLAIMS,
    }


def _notebook_cells(record: dict[str, Any]) -> list[dict[str, Any]]:
    """セルの並び。低分子だけ 2D 図の 2 セルが付く。"""
    html_name = ""
    for entry in record.get("lignetwork", {}).values():
        html_name = Path(str(entry.get("path") or "")).name or html_name

    built = [
        _markdown(
            cells.INTRO.format(
                title=f"kagigata — {record['row_id']}",
                row_id=record["row_id"],
                source_mode=record["source_mode"],
                coord_frame=record["coord_frame"],
                reference_source=record["reference"]["source"] or "（見つからない）",
                analysis_version=record["analysis_version"],
                ranking_version=record["ranking_version"],
                frame_verdict=record["frame_verdict"],
                verdict_note=_VERDICT_NOTES.get(record["frame_verdict"], ""),
                claims=record["claims"],
            )
        ),
        _code(cells.IMPORTS),
        _code(cells.RESIDUE_LABEL),
        _code(cells.FILTERS),
        _code(cells.VIEW),
        _code(cells.LEGEND),
    ]
    if record["ligands"]:
        built.append(_markdown(cells.LIGNETWORK_INTRO.format(html_name=html_name or "（無し）")))
        built.append(_code(cells.LIGNETWORK))
        built.append(_code(cells.SAVE_PNG))
    built.append(_markdown(cells.LIMITS))
    return built


def write_notebook(
    exports_dir: str | Path,
    rows: list[dict[str, Any]],
    *,
    reference_pdb: str | Path,
    ligand_sdfs: dict[str, Path] | None = None,
    source_mode: str = "",
    row_id: str = "",
    lignetwork_min_occupancy: float = 0.1,
    lignetwork: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """ノートブックと `viewer/` を書く。返すのは `(ノートブックのパス, 記録)`。"""
    directory = Path(exports_dir)
    record = build_viewer_record(
        directory,
        rows,
        reference_pdb=reference_pdb,
        ligand_sdfs=ligand_sdfs or {},
        source_mode=source_mode,
        row_id=row_id,
        lignetwork_min_occupancy=lignetwork_min_occupancy,
    )
    record["lignetwork"] = lignetwork or {}
    atomic_write_json(directory / VIEWER_DIRNAME / VIEWER_JSON, record)

    document = {
        "cells": _notebook_cells(record),
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "kagigata": {
                "row_id": record["row_id"],
                "analysis_version": record["analysis_version"],
                "coord_frame": record["coord_frame"],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = directory / NOTEBOOK_NAME
    with atomic_write(target) as handle:
        # **`nbformat` を使わない。** 公式イメージに入っていないし、入れる必要も
        # ない（ノートブックは JSON である）。並びを固定して差分が読めるようにする。
        handle.write(json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    record["path"] = str(target)
    return target, record


__all__ = [
    "NOTEBOOK_NAME",
    "REFERENCE_NAME",
    "VIEWER_DIRNAME",
    "VIEWER_JSON",
    "build_viewer_record",
    "write_notebook",
]
