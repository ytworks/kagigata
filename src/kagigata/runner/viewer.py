"""視覚出力（3D ビューアと 2D 相互作用図）を書く。**`run` と `report` が共有する。**

`exports/viewer_html.py` と `exports/lignetwork.py` が「どう書くか」を持ち、ここは
「run ディレクトリのどこから材料を集めて、どの順で呼ぶか」を持つ。
2 つの入口（`run` の `analyse_and_export` と `report`）が同じものを書くために
1 か所に置いてある — どの入口から来ても同じディレクトリ状態になることは
テスト方針 2 が要求している。

**2D 図を先に書く。** その HTML を 3D のページの中に埋め込む（`iframe srcdoc`）
ので、ビューアより前に走らせる必要がある。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import jsonio
from ..exports.lignetwork import write_lignetwork
from ..exports.viewer_html import write_viewer_html

#: 2D 図のファイル名（結合モードごと）。
LIGNETWORK_NAME = "lignetwork.{mode}.html"


def recorded_reference_sha(row_dir: str | Path) -> str:
    """解析時に記録した参照 PDB の SHA-256（`md/pose_*/pose.json`）。無ければ空。

    レビュー指摘 [P1]: これを照合していなかったので、`report --viewer` で解析後に
    同じパスの PDB を差し替えると**古い点を新しい構造に重ねた**。実測の壊れ方 —
    参照原子の X を 11 Å から 71 Å へ動かしても、点は 11 Å のままで**ページは
    警告なしの GREEN** だった。

    **ポーズ間で食い違ったら空を返す**（どれが正しいか決められないので、
    照合しないほうがまし。ポーズは同じ入力 PDB から作るので、本番では一致する）。
    """
    from ..files import read_json

    found: set[str] = set()
    for spec in sorted((Path(row_dir) / "md").glob("pose_*/pose.json")):
        try:
            provenance = read_json(spec).get("provenance") or {}
        except (OSError, ValueError):
            continue
        recorded = str(provenance.get("input_pdb_sha256") or "")
        if recorded:
            found.add(recorded)
    return found.pop() if len(found) == 1 else ""


def discover_ligand_sdfs(row_dir: str | Path) -> dict[str, Path]:
    """`md/pose_*/system/ligand.sdf` を結合モードごとに集める。

    **ポーズの仕様（`pose.json`）を読まない。** `report` は CSV だけで動ける
    ようにしてあるので、系の記録が無くても拾えるこの形にする。PPI の run には
    SDF が無いので空になる（リガンドはタンパク質鎖で、入力 PDB に入っている）。
    """
    from ..prep.store import SYSTEM_DIRNAME
    from ..stages.prep_smallmol import LIGAND_SDF

    root = Path(row_dir)
    found: dict[str, Path] = {}
    for candidate in sorted((root / "md").glob(f"pose_*/{SYSTEM_DIRNAME}/{LIGAND_SDF}")):
        # `md/pose_3/system/ligand.sdf` → `pose_3`
        found[candidate.parent.parent.name] = candidate
    return found


def write_viewer_outputs(
    exports_dir: str | Path,
    rows: list[dict[str, Any]],
    rows_by_mode: dict[str, list[dict[str, Any]]],
    *,
    reference_pdb: str,
    ligand_sdfs: dict[str, Path],
    source_mode: str,
    row_id: str,
    viewer: bool = True,
    lignetwork: bool = True,
    min_occupancy: float = 0.1,
    analysis_version: str = "",
    ranking_version: str = "",
    expected_sha256: str = "",
) -> dict[str, Any]:
    """3D ビューアと 2D 図を書く。返すのは `outputs` に入れる記録。

    `rows_by_mode` の鍵は `binding_mode_id`（`pose_<n>`）。2D 図は**結合モード
    ごとに出す** — 順位はモードの中でだけ意味があり、別のポーズの接触を 1 枚に
    重ねると別の仮説が混ざる（kagiana のクエリと同じ理由）。
    """
    exports = Path(exports_dir)
    written: dict[str, Any] = {}

    if lignetwork and ligand_sdfs:
        for mode, sdf in sorted(ligand_sdfs.items()):
            mode_rows = rows_by_mode.get(mode) or []
            if not mode_rows:
                written[mode] = {
                    "path": "",
                    "note": f"{mode} の行が出力 CSV に無いので 2D 図を書いていない",
                }
                continue
            try:
                path, record = write_lignetwork(
                    exports / LIGNETWORK_NAME.format(mode=mode),
                    mode_rows,
                    sdf,
                    min_occupancy=min_occupancy,
                )
            except (OSError, ValueError) as error:
                # **落ちても成果物を道連れにしない。** 2D 図は副産物で、
                # CSV と座標がすでに書かれている。理由を記録して進む。
                written[mode] = {"path": "", "note": f"2D 図を書けなかった: {error}"}
                jsonio.progress("lignetwork_failed", mode=mode, error=str(error))
                continue
            record["path"] = str(path) if path is not None else ""
            written[mode] = record

    payload: dict[str, Any] = {"lignetwork": written}
    if lignetwork and not ligand_sdfs:
        payload["lignetwork_note"] = (
            "2D 図は低分子だけ。PPI ではリガンドの分子（`ligand.sdf`）が無く、"
            "LigNetwork はそれを要求する"
        )

    if viewer:
        _path, record = write_viewer_html(
            exports,
            rows,
            reference_pdb=reference_pdb,
            ligand_sdfs=ligand_sdfs,
            source_mode=source_mode,
            row_id=row_id,
            lignetwork=written,
            analysis_version=analysis_version,
            ranking_version=ranking_version,
            expected_sha256=expected_sha256,
        )
        payload["viewer"] = record
    else:
        payload["viewer"] = {"path": ""}
    return payload


def rows_by_mode_of(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """出力 CSV の行を `binding_mode_id` ごとに分ける。**綴りをそのまま鍵にする。**

    `runner/postrun._rows_by_mode` は番号に直す（kagiana のクエリがポーズの
    番号で名前を付けるため）。こちらは `pose_<n>` の綴りのまま使う —
    `ligand.sdf` を見つけるディレクトリ名と同じ鍵でなければ突き合わせられない。
    """
    found: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        found.setdefault(str(row.get("binding_mode_id") or "pose_0"), []).append(row)
    return found


__all__ = [
    "LIGNETWORK_NAME",
    "discover_ligand_sdfs",
    "rows_by_mode_of",
    "write_viewer_outputs",
]
