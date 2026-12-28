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

import re
from pathlib import Path
from typing import Any

from .. import jsonio
from ..exports.edge_occupancy import untagged_records_are_usable
from ..exports.lignetwork import remove_stale, write_lignetwork
from ..exports.viewer_html import write_viewer_html
from ..io.vocabulary import SNAPSHOT_MODE

#: 2D 図のファイル名（結合モードごと）。
LIGNETWORK_NAME = "lignetwork.{mode}.html"

#: **こちらが生成した 2D 図の名前**。片付けの対象をこれに厳密に限る。
#:
#: レビュー指摘 [P2]: `lignetwork.*.html` のグロブで片付けていたので、利用者が
#: 比較用に置いた `lignetwork.review-copy.html` が消えた。**自分が書いたと
#: 言える名前以外に触ってはいけない。**
_GENERATED_DIAGRAM = re.compile(r"^lignetwork\.(?P<mode>pose_\d+)\.html$")


def recorded_reference_shas(row_dir: str | Path) -> frozenset[str]:
    """解析時に記録した参照 PDB の SHA-256（`md/pose_*/pose.json`）。**全部返す。**

    レビュー指摘 [P1]: これを照合していなかったので、`report --viewer` で解析後に
    同じパスの PDB を差し替えると**古い点を新しい構造に重ねた**。実測の壊れ方 —
    参照原子の X を 11 Å から 71 Å へ動かしても、点は 11 Å のままで**ページは
    警告なしの GREEN** だった。

    **矛盾を畳まない**（レビュー指摘 [P2] 2 巡目）。1 巡目はポーズ間で食い違ったら
    空を返していたが、空は「記録が無い」と同じ意味なので照合が外れ、**どちらにも
    一致しない 3 つ目の PDB が GREEN で埋め込まれた**。矛盾は呼び出し側が
    「照合できない」として扱えるよう、集合のまま渡す。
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
    return frozenset(found)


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


def _records_for_mode(
    records: list[dict[str, Any]] | None,
    mode: str,
    accept_untagged: bool,
    declared_runs: set[str] | None = None,
) -> list[dict[str, Any]]:
    """そのモードに使えるフレーム記録。**帰属を特定できた記録だけ。**

    絞り方は 2 段:

    1. **run の所属**（`declared_runs`、`frames_coverage.json` 由来）。実測の
       run ID はポーズを含む（`ben1/pose_0/rep_0`）ので、これが最も確かな帰属で
       ある。宣言があるときは**ここで落ちた記録は渡さない**。
    2. タグ（`binding_mode_id`）。タグなしを混ぜてよいのは候補のモードが 1 つで
       曖昧さが無いときだけ（`accept_untagged`）。
    """
    allowed_tags = {mode, ""} if accept_untagged else {mode}
    found: list[dict[str, Any]] = []
    for item in records or []:
        if declared_runs is not None and str(item.get("run_id") or "") not in declared_runs:
            continue
        if str(item.get("binding_mode_id") or "") not in allowed_tags:
            continue
        found.append(item)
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
    snapshot_score_version: str = "",
    expected_sha256: frozenset[str] = frozenset(),
    frame_records: list[dict[str, Any]] | None = None,
    expected_frames: dict[str, dict[str, int]] | None = None,
    #: 点群が無い成果物で球を描く宣言半径（`snapshot.coord_tolerance_a`）。
    coord_tolerance_a: float | None = None,
) -> dict[str, Any]:
    """3D ビューアと 2D 図を書く。返すのは `outputs` に入れる記録。

    `rows_by_mode` の鍵は `binding_mode_id`（`pose_<n>`）。2D 図は**結合モード
    ごとに出す** — 順位はモードの中でだけ意味があり、別のポーズの接触を 1 枚に
    重ねると別の仮説が混ざる（kagiana のクエリと同じ理由）。
    """
    exports = Path(exports_dir)
    written: dict[str, Any] = {}

    # **run の所属は宣言（`frames_coverage.json`）が決める**（レビュー指摘 [P2] 3 巡）。
    #
    # 1 巡目: 空タグを全モードで採用し、`pose_0` 25%・`pose_1` 75% が両方 50%。
    # 2 巡目: タグ付きと混在する成果物で `pose_0` の 25% が 50%（実測扱い）。
    # 3 巡目: **候補を `rows_by_mode` と `ligand_sdfs` だけから絞っていた**ので、
    #   `pose_0` の行と SDF を消すと候補が `pose_1` 1 つになり、
    #   **`pose_0` に属するタグなしの記録を全部 `pose_1` が取り込んだ**
    #   （75% が 50% になった）。
    #
    # 宣言は全ポーズの run の所属を持っているので、**候補はそこから数え、
    # 記録は run の所属で濾す**。
    declared_modes = set(expected_frames or {})
    modes = set(rows_by_mode) | set(ligand_sdfs) | declared_modes
    accept_untagged = untagged_records_are_usable(modes)

    if lignetwork and ligand_sdfs:
        for mode, sdf in sorted(ligand_sdfs.items()):
            target = exports / LIGNETWORK_NAME.format(mode=mode)
            mode_rows = rows_by_mode.get(mode) or []
            if not mode_rows:
                # **古い図を残さない**（レビュー指摘 [P2]）。初回は `pose_0` に
                # 接触があり、再出力時に CSV が `pose_1` だけになっても
                # `lignetwork.pose_0.html` がそのまま開けた。
                record = {
                    "path": "",
                    "note": f"{mode} の行が出力 CSV に無いので 2D 図を書いていない",
                }
                remove_stale(target, record, "この成果物にその行が無い")
                written[mode] = record
                continue
            try:
                path, record = write_lignetwork(
                    target,
                    mode_rows,
                    sdf,
                    min_occupancy=min_occupancy,
                    # **投入構造 1 つでは閾値を当てず、太さを占有率と呼ばない。**
                    single_frame=source_mode == SNAPSHOT_MODE,
                    # **辺ごとの占有率を記録から数えるために渡す**（レビュー指摘 [P1]）。
                    # モードが復元できない記録は渡さない（上の `allowed`）。
                    frame_records=_records_for_mode(
                        frame_records,
                        mode,
                        accept_untagged,
                        set((expected_frames or {}).get(mode) or {}) or None,
                    ),
                    expected_frames=(expected_frames or {}).get(mode),
                )
            except (OSError, ValueError) as error:
                # **落ちても成果物を道連れにしない。** 2D 図は副産物で、
                # CSV と座標がすでに書かれている。理由を記録して進む。
                written[mode] = {"path": "", "note": f"2D 図を書けなかった: {error}"}
                jsonio.progress("lignetwork_failed", mode=mode, error=str(error))
                continue
            record["path"] = str(path) if path is not None else ""
            written[mode] = record

    if lignetwork:
        # **出力できないモードの古い図も片付ける**（レビュー指摘 [P2]）。
        # `pose_0` の SDF ごと無くなるとループに入らず、前回の
        # `lignetwork.pose_0.html` が残って開けた。明示的な再出力では、
        # 以前の図と今回出せるモードを照合する。
        # **自分が出す名前に厳密に一致するものだけ消す**（レビュー指摘 [P2]）。
        # `lignetwork.*.html` のグロブは**利用者が保存した控えまで拾う** —
        # 実測で、比較用に置いた `lignetwork.review-copy.html` が消えた。
        # 消すのは `lignetwork.pose_<整数>.html` だけにする。
        for stale in sorted(exports.glob("lignetwork.pose_*.html")):
            match = _GENERATED_DIAGRAM.fullmatch(stale.name)
            if match is None:
                continue
            mode = match.group("mode")
            if mode in written:
                continue
            record = {
                "path": "",
                "note": f"{mode} は今回出力できない（行も配位子の SDF も無い）",
            }
            remove_stale(stale, record, "いまは出力できないモード")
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
            snapshot_score_version=snapshot_score_version,
            expected_sha256=expected_sha256,
            coord_tolerance_a=coord_tolerance_a,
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
