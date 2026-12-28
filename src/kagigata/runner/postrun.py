"""終わった run に対する後処理。**MD を一切やり直さない。**

`run` が書いた `pharmacophores.csv` を真実として読み直し、そこから再順位付け・
再出力・掃除・内省を行う。`cli.py` の `rank` / `report` / `gc` / `inspect` が
ここを呼ぶ（`cli.py` は 600 行の上限が近いので薄く保つ）。

"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..analysis.snapshot import is_snapshot_row
from ..exports import write_pymol
from ..exports.kagiana_query import write_queries_per_mode
from ..io.vocabulary import SNAPSHOT_MODE
from ..prep.reference import check_reference_unchanged
from ..prep.snapshot_reuse import PREP_STAGE

# **行の場所と CSV の読み方は `rows.py`、再順位付けは `rerank.py` が持つ**
# （1 モジュール 600 行の上限）。ここから再公開して、呼び出し側がどちらを
# import しても同じものを指すようにする。
from .recorded import (
    declared_frames_of,
    declared_runs_of,
    frame_records_of,
    recorded_config_of,
    recorded_coord_tolerance,
    recorded_reference_pdb,
    row_coord_tolerance,
)
from .rerank import rerank
from .reset import require_no_pending_reset

# **掃除は `retention.py` が持つ。** ここから再公開して、呼び出し側が
# どちらを import しても同じものを指すようにする（`PostRunError` は
# 両方が投げるので、型が分かれると `except` が片方を取り落とす）。
from .retention import (
    GC_LEVELS,
    PostRunError,
    collect_garbage_for_rows,
)
from .retention import (
    collect_garbage as _collect_garbage,
)
from .rows import (
    CSV_NAME,
    PYMOL_NAME,
    RowOutputs,
    find_rows,
    read_analysis_version,
    read_rows,
    read_versions,
)
from .rundir import exclusive_postrun

collect_garbage = exclusive_postrun(_collect_garbage)


def _write_report(
    run_dir: str | Path,
    *,
    pymol: bool = False,
    query: bool = False,
    top_k: int = 4,
    viewer: bool = False,
    lignetwork: bool = False,
    min_occupancy: float = 0.1,
    outputs: list[RowOutputs] | None = None,
) -> dict[str, Any]:
    """出力 CSV から副産物を書き直す。**解析も MD もやり直さない。**

    `--top-k` を変えて kagiana のクエリを作り直すのが主な用途。あちらは
    **全点一致を要求する**ので、点が多いと何もヒットしなくなる。

    `viewer` / `lignetwork` は視覚出力を後から足す口である。**既存の run に
    後付けできる**ことが要点で、そのために映す構造を「入力座標系に既にある
    ファイル」（入力 PDB と `ligand.sdf`）に限ってある。MD の代表フレームを
    使う設計にすると、ここでは軌道を読み直すことになっていた。
    """
    written: list[dict[str, Any]] = []
    # **記録された設定から宣言半径を読む。** 読まないと `report` が書き直した
    # 絵だけ設定と違う半径になる（レビュー指摘 [P2]）。設定が無い（この仕組みより
    # 前の）run では `None` にして、受け手側の既定に委ねる — ここで現在の既定を
    # 埋めると、別の設定で作られた成果物に今の値を書き込むことになる。
    run_coord_tolerance_a = recorded_coord_tolerance(Path(run_dir))

    targets = outputs if outputs is not None else find_rows(run_dir)
    for output in targets:
        require_no_pending_reset(output.exports_dir.parent)
    for row_output in targets:
        rows = read_rows(row_output.csv_path)
        # **行が 0 件でもモードを復元する**（レビュー指摘 2 巡目 [P2]）。
        # ヘッダは成果物の自己記述なので、行が無くても残っている。
        header = read_versions(row_output.csv_path)
        single_frame = is_snapshot_row(rows[0]) if rows else header.get("mode", "") == SNAPSHOT_MODE
        # **宣言半径は投入構造 1 つの行にだけ使う**（レビュー指摘 3 巡目 [P2]）。
        # MD の行に渡すと、`r68` と `r90` がどちらも 0 の点がこの値を採り、
        # 共有の設定ファイルに書いた snapshot の項目が MD の共起判定に入る。
        #
        # **行の来歴を優先する。** `resolved_config.yaml` は run の最後の設定なので、
        # 1 行だけ作り直した run では残りの行に他人の値を当てることになる。
        coord_tolerance_a = (
            (row_coord_tolerance(row_output.exports_dir) or run_coord_tolerance_a)
            if single_frame
            else None
        )
        entry: dict[str, Any] = {"row_id": row_output.row_id, "n_interactions": len(rows)}
        # **フレーム記録は要るときに 1 回だけ読む**（レビュー指摘 [P2]）。
        # Parquet 全体を観測ごとの辞書に展開するので、`--viewer` だけや PPI の
        # ように使わない経路で読むとメモリを無駄にする。`--query` と共有する。
        loaded_records: list[dict[str, Any]] | None = None

        if query:
            loaded_records = frame_records_of(row_output.exports_dir) or []
            # **`run` と同じ選択処理を通す。** レビュー指摘 [P1]: `run` は
            # 結合モードごとに出すのに、`report --query` は全ポーズの行を
            # 1 つの `write_query` に渡していた。順位はポーズごとに 1 から
            # 振り直されるので、**別々のポーズの 1 位が同じ必須クエリに入る** —
            # kagiana は全点一致を要求するので、実際には共存しなかった 2 点が
            # 同一分子への必須条件になる。
            #
            # ポーズは CSV の `binding_mode_id`（`pose_<n>`）から復元する。
            # **`run` と同じ共起の判定を通す。** フレーム記録があれば使い、
            # 無ければ共起を確かめられないので点を出さない（レビュー指摘 [P1]:
            # 共起 0 回の Donor と Acceptor が同じ必須クエリに入っていた）。
            written_queries = write_queries_per_mode(
                row_output.exports_dir,
                _rows_by_mode(rows),
                top_k=top_k,
                records=loaded_records,
                # **成果物の解析版を渡す。** 帰属を直した版より古い成果物から
                # 「検証済みの必須点」を作ってはいけない（レビュー指摘 [P1]）。
                analysis_version=read_analysis_version(row_output.csv_path),
                # **照合の基準は同梱の網羅性の記録から取る**（レビュー指摘 [P2]）。
                # 記録から数え直すと、記録が欠けたときに分母も縮んで欠落が
                # 見えない（`rep1` の 1 フレームを抜くと 23/23 になった）。
                frames_by_mode=declared_frames_of(row_output.exports_dir),
                # **旧形式の宣言も渡す。** ポーズの対応が無くても、各ポーズの
                # 行が名指す run に当てれば分母を失わない（レビュー指摘 [P2]）。
                frames_by_run=declared_runs_of(row_output.exports_dir),
                coord_tolerance_a=coord_tolerance_a,
            )
            entry["query"] = {
                "path": written_queries[0]["path"] if written_queries else "",
                "n_points": sum(int(item["n_points"]) for item in written_queries),
                "top_k": top_k,
                "per_mode": written_queries,
            }
        # 接触が 1 件も無い行（`LIGAND_RESID_RANGE` で範囲を絞ったときなど）は
        # 正常に完了するが行が無い。参照 PDB も行から取れないので空になり、
        # `report --pymol` が `load , receptor` という**参照の無いスクリプト**を
        # 書いていた（レビュー指摘 2 巡目 [P2]）。来歴は行が無くても残っている。
        reference = str(rows[0].get("reference_pdb", "")) if rows else ""
        if not reference:
            reference = recorded_reference_pdb(row_output.exports_dir)
        if pymol:
            # **行が名乗るモードから `single_frame` を決める。** 渡し忘れると
            # `report --pymol` で絵が静かに MD の約束に戻る（レビュー指摘 [P2]:
            # 球の半径が宣言値 1.500 Å から予備値 0.500 Å に変わり、見出しが
            # 「半径は r68」「透明度はティア」と言い直した。どちらも空の列である）。
            # ビューアが同じ行から `source_mode` を取っているのと同じ決め方。
            path = write_pymol(
                row_output.exports_dir / PYMOL_NAME,
                rows,
                reference,
                single_frame=single_frame,
                coord_tolerance_a=coord_tolerance_a,
            )
            entry["pymol"] = {"path": str(path), "reference_pdb": reference}
        # **行が 0 でもビューアは作る**（レビュー指摘 [P2]）。ヘッダだけの CSV と
        # 2 ポーズの SDF を置くと `n_interactions=0` だけで HTML が出なかった。
        # リガンド構造が残っている run ならポーズは見せられるし、復元できない
        # 項目（参照・判定・版）は「不明」と出せばよい。
        if viewer or lignetwork:
            from .viewer import (
                discover_ligand_sdfs,
                recorded_reference_shas,
                rows_by_mode_of,
                write_viewer_outputs,
            )

            # **版は成果物のヘッダから引き継ぐ。** 現在の定数を書くと、古い CSV
            # から作ったページが新しい版を自称する（レビュー指摘 [P2]）。
            versions = read_versions(row_output.csv_path)
            row_dir = row_output.exports_dir.parent
            ligand_sdfs = discover_ligand_sdfs(row_dir)
            # 2D 図を出す対象が無ければ記録は要らない（PPI はここで止まる）。
            if lignetwork and ligand_sdfs and loaded_records is None:
                loaded_records = frame_records_of(row_output.exports_dir) or []
            entry.update(
                write_viewer_outputs(
                    row_output.exports_dir,
                    rows,
                    rows_by_mode_of(rows),
                    reference_pdb=reference,
                    # **ポーズの仕様を読まない。** CSV だけで動ける経路にして
                    # あるので、系の記録が掃除されていても SDF を拾える。
                    ligand_sdfs=ligand_sdfs,
                    source_mode=(
                        str(rows[0].get("source_mode", "")) if rows else header.get("mode", "")
                    ),
                    row_id=row_output.row_id,
                    viewer=viewer,
                    lignetwork=lignetwork,
                    min_occupancy=min_occupancy,
                    analysis_version=versions.get("analysis_version", ""),
                    ranking_version=versions.get("ranking_version", ""),
                    snapshot_score_version=versions.get("snapshot_score_version", ""),
                    # **解析時の参照 PDB と同じ中身かを照合する**（レビュー指摘 [P1]）。
                    expected_sha256=recorded_reference_shas(row_dir),
                    # **辺ごとの占有率はフレーム記録から数える**（レビュー指摘 [P1]）。
                    # **2D 図を出すときだけ読む** — 3D だけ・PPI では使わない。
                    frame_records=loaded_records,
                    # **分母を宣言と照合する**（レビュー指摘 [P2]: 記録から
                    # 不成立の末尾フレームが欠けると 3/12 が 3/6 になった）。
                    expected_frames=declared_frames_of(row_output.exports_dir),
                    # **設定の宣言半径を渡す。** 渡さないと `report --viewer` で
                    # 書き直した絵だけが既定の 1.5 Å に戻る（実測）。
                    coord_tolerance_a=coord_tolerance_a,
                )
            )
        written.append(entry)
    return {
        "rows": written,
        "csv_only": not (pymol or query or viewer or lignetwork),
    }


report = exclusive_postrun(_write_report)


@dataclass(frozen=True)
class _FrameSha:
    """`check_reference_unchanged` に渡すための最小の持ち物。

    再解析は `InputFrame` を読まずに `pose.json` の provenance から照合する
    （系のディレクトリが掃除されていても効くようにするため）。
    """

    input_pdb_sha256: str


def _rows_by_mode(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """出力 CSV の行を**結合モードごと**に分ける。

    鍵は `binding_mode_id`（`pose_<n>`）。無い行は 0 に寄せる（PPI は
    ポーズが 1 つなので常に `pose_0`）。読めない綴りも 0 に寄せるが、
    **別のポーズと混ぜない**ことが目的なので、数字が取れないものを
    まとめて 0 にするのは危ない — そこで、取れないものは綴りごとに
    別の鍵にする（負の連番）。
    """
    by_mode: dict[int, list[dict[str, Any]]] = {}
    unknown: dict[str, int] = {}
    for row in rows:
        raw = str(row.get("binding_mode_id") or "pose_0")
        try:
            index = int(raw.split("_")[-1])
        except ValueError:
            if raw not in unknown:
                unknown[raw] = -(len(unknown) + 1)
            index = unknown[raw]
        by_mode.setdefault(index, []).append(row)
    return by_mode


@exclusive_postrun
def reanalyze(run_dir: str | Path, *, row_id: str | None = None) -> dict[str, Any]:
    """**MD をやり直さず**、ディスクの軌道から解析と出力をやり直す。

    解析の数値が変わる変更（`ANALYSIS_VERSION` を上げるような）を既存の run に
    当て直すための口。ドッキングも系の組み立ても平衡化もやり直さない。

    ## 何から復元するか

    | 要るもの | どこから |
    |---|---|
    | 設定 | `resolved_config.yaml` |
    | モードと入力 CSV | `manifest.json` |
    | 行 | その CSV を検証して得る |
    | 結合モード（ポーズ） | `rows/<ID>/md/pose_*/pose.json` |
    | 軌道と部分集合トポロジ | `rows/<ID>/md/pose_*/rep_*/` |

    **`pose.json` が無い run はやり直せない。** あれを残す前に作った run には
    無いので、推測で埋めずに名指しで落ちる（どの鎖がリガンドか、SDF がどれか、
    ドッキングのスコアが何だったかは推測では復元できない）。
    """
    from ..config.load import load_recorded_config, recorded_config_from
    from ..inputs import validate_file
    from .manifest import Manifest
    from .pipeline import (
        POSE_SPEC_NAME,
        analyse_and_export,
        load_pose_specs,
        md_jobs_of,
        trajectory_inputs,
    )
    from .rundir import RunDir

    root = Path(run_dir)
    manifest = Manifest.load(root)
    if manifest is None:
        raise PostRunError(
            "no_manifest",
            f"{root} に manifest.json が無い",
            "この仕組みより前に作られた run なので、`kagigata run` で作り直すこと",
        )

    # **記録された設定を読む。** 廃止した鍵は読み飛ばして「読み飛ばした」と言う
    # （旧い軌道に新しい解析を当てるのがこのコマンドの役目。`load_recorded_config`）。
    config = load_recorded_config(str(root / "resolved_config.yaml"), {})

    # **入力 CSV が変わっていたら再解析しない。**
    #
    # レビュー指摘 [P1]: 実行後に CSV の参照先を別の PDB（12 Å 平行移動）へ
    # 変えると、manifest の入力 SHA と違うのに**旧軌道と新しい参照先が
    # 出力処理へ渡った**。`check_reference_unchanged` は pose の provenance に
    # 記録した**古いパス**を見るので、CSV が別のファイルを指すように変わった
    # 場合は捕まえられない。manifest の SHA はまさにそのために記録してある。
    if not Path(manifest.input_path).is_file():
        raise PostRunError(
            "input_changed",
            f"記録された入力 {manifest.input_path} が無い",
            "元の CSV を記録された場所に復元すること",
        )
    if manifest.input_sha256:
        from ..files import sha256_of

        try:
            actual = sha256_of(manifest.input_path)
        except OSError:
            actual = ""
        if actual != manifest.input_sha256:
            raise PostRunError(
                "input_changed",
                f"入力 {manifest.input_path} の中身が変わっている"
                f"（記録 {manifest.input_sha256[:12]}… / 現在 {actual[:12]}…）。"
                "軌道は記録時の入力から作られているので、"
                "**新しい入力の結果として説明することになる**",
                # **`--force-rerun` を案内しない**（レビュー指摘 12 巡目 [P3]）。
                # 入力の同一性の検査は `--force-rerun` より前に走るので、どの
                # ステージを指定しても直らない（実測で snapshot では `prep` が
                # 無く終了コード 2、在る `prep_snapshot` でも同じ拒否になる）。
                "直し方は 2 つある: (1) 変更後の入力を**新しい出力先**で走らせる（`--output` に別のディレクトリを渡す）。(2) 入力を**元に戻して**この出力先を再解析する。**`--force-rerun` では直らない** — あれはステージの選択で、入力の同一性の検査はその前に走る",
            )

    configs = {}
    for exports in (root / "rows").glob("*/exports"):
        if row_id is not None and exports.parent.name != row_id:
            continue
        recorded = recorded_config_of(exports)
        if recorded is not None:
            configs[exports.parent.name] = recorded_config_from(
                recorded, source=str(exports / "provenance.json")
            )
    validation = validate_file(manifest.input_path, manifest.mode, config, config_for_row=configs)
    errors = [
        issue
        for issue in validation.errors
        if issue.row_id is None
        or issue.row_id == row_id
        or (row_id is None and (root / "rows" / issue.row_id).is_dir())
    ]
    if errors:
        raise PostRunError(
            "input_changed",
            errors[0].message,
            errors[0].hint,
            details={"issues": [issue.to_payload() for issue in errors]},
        )
    rows = [row for row in validation.rows if row_id is None or row.row_id == row_id]
    if not rows:
        raise PostRunError(
            "no_such_row",
            f"行 {row_id} が入力 {manifest.input_path} に無い",
            "`kagigata inspect --output DIR` で行の一覧を見ること",
        )

    directory = RunDir(path=root)
    if manifest.mode != SNAPSHOT_MODE:
        # 強制再計算中に完了済みの軌道だけで coverage を上書きすると、
        # 退避待ちの旧試行が記録から消え、次の通常再開ができなくなる。
        for row in rows:
            require_no_pending_reset(directory.row_dir(row.row_id))

    # MD の強制実行は保存系を作り直せない。
    rebuild_stage = PREP_STAGE if manifest.mode == SNAPSHOT_MODE else None
    ready = []
    skipped = []
    for row in rows:
        md_dir = directory.row_dir(row.row_id) / "md"
        if row_id is None and not directory.row_dir(row.row_id).exists():
            skipped.append({"row_id": row.row_id, "reason": "not_started"})
            continue
        poses = load_pose_specs(md_dir)
        if not poses:
            raise PostRunError(
                "no_pose_spec",
                f"行 {row.row_id} に {POSE_SPEC_NAME} が無い",
                "ポーズの仕様を残す前に作られた run なので、`kagigata run` で作り直すこと",
            )
        # **参照構造が変わっていたら再解析しない。**
        #
        # レビュー指摘 [P1]: `--reanalyze` は保存済み入力との照合をしていな
        # かった。軌道は古い構造から作られているのに、出力は
        # `coord_frame=input_pdb` と言って新しい PDB の座標系で説明される
        # （数 Å ずれる形の壊れ方。計画 §15）。
        for pose in poses:
            recorded = _FrameSha(str((pose.provenance or {}).get("input_pdb_sha256") or ""))
            # (a) 記録したパスの**中身**が変わっていないか。
            check_reference_unchanged(
                recorded,
                (pose.provenance or {}).get("input_pdb") or row.pdb_path,
                row_id=row.row_id,
                what="保存した軌道と原子対応",
                rebuild_stage=rebuild_stage,
            )
            # (b) **いまの CSV が指す PDB**が、記録した構造と同じか。
            #
            # レビュー指摘 [P1]: CSV の参照先を別の PDB に変えると (a) は
            # 素通りする（古いパスは変わっていないので）。軌道は古い構造から
            # 作られているのに、出力は新しい参照先の座標系で説明される。
            check_reference_unchanged(
                recorded,
                row.pdb_path,
                row_id=row.row_id,
                what="保存した軌道と原子対応（CSV の参照先が指す構造）",
                rebuild_stage=rebuild_stage,
            )

        # **採点にはその行が記録した設定を使う**（レビュー指摘 3 巡目 [P1]）。
        #
        # `resolved_config.yaml` は run に 1 つしか無く、最後に走らせた設定を
        # 持つ。`run --rows ben1` で 1 行だけ別の重みや半径で作り直すと、
        # そのあとの `analyze --reanalyze --row ben2` が**他の行の設定で ben2 を
        # 採点していた**（実測で 48 行中 28 行のスコアと 48 行すべての順位が
        # 変わり、シードでも再現した）。
        #
        # `reanalyze` は `--config` を取らないので、**行の来歴が唯一の正しい
        # 出所**である。引けないときは run の設定に後退し、下の門で保存構造との
        # 食い違いを検める。
        row_exports = directory.row_dir(row.row_id) / "exports"
        row_config = configs.get(row.row_id, config)

        if manifest.mode == SNAPSHOT_MODE:
            # **軌道が無いのは正常である。** `trajectory_inputs` は完了した MD
            # ジョブを探すので、スナップショットでは必ず空になり
            # 「軌道が捨てられている」という嘘の診断が出る（実測）。
            from .snapshot_records import check_recorded_formula, check_snapshot_reanalyzable
            from .snapshot_run import SNAPSHOT_MD_SUMMARY, snapshot_inputs

            # **常に残っている記録と照合する**（レビュー指摘 5 巡目 [P2]）。
            # 「復元できたか」で飛ばすと、`provenance.config.snapshot` だけが
            # 欠けた記録で**欠けた項目が既定値で埋まって「復元済み」になり**、
            # 既定の採点で上書きしていた。記録が完全なら自明に一致する。
            check_recorded_formula(row_exports, row_config, row_id=row.row_id)
            check_snapshot_reanalyzable(poses, row_config, row_id=row.row_id, row=row)
            inputs = snapshot_inputs(poses, row)
            summary: dict[str, Any] = {
                **SNAPSHOT_MD_SUMMARY,
                "reanalyzed": True,
                "note": "投入構造 1 つをもう一度解析しただけ（MD は元から無い）",
            }
        else:
            # **ジョブの状態は読むだけ。** `md_jobs_for` は書く側なので呼ばない
            # （再解析がジョブ記録を触るのは筋が違う）。
            # **軌道の列挙にも行ごとの設定を使う**（レビュー指摘 4 巡目 [P1]）。
            #
            # `REPLICAS` を CSV で上書きしていない行では、`md_jobs_of` が
            # `config.md.replicas` で**保存軌道の探索本数**を決める。採点と来歴を
            # 行ごとの設定にしたのに列挙だけ run の設定のままだったので、別の行の
            # 実行で共有設定が 1 本になっていると、**2 本とも完了済みの行を
            # 再解析しても 2 本目を黙って除外していた**（実測: 軌道ファイルは
            # 同一で、取り込んだ本数 2 → 1、特徴表 153 → 114 行。来歴は
            # `config.md.replicas=2` なのに `qc.n_runs_analyzed=1`）。
            #
            # **これは私が 3 巡目に入れた食い違いである。** 採点だけを行ごとに
            # 変えて、同じ設定から導く列挙を揃えなかった。
            jobs = md_jobs_of(poses, row, row_config, directory)
            if row.cofactor_resnames:
                from ..prep.cofactors import check_cofactors_reusable
                from ..prep.store import SYSTEM_DIRNAME

                for job in jobs:
                    if job.read_state().get("state") == "done":
                        check_cofactors_reusable(
                            row, job.job_dir.parent / SYSTEM_DIRNAME, job_dir=job.job_dir
                        )
            inputs = trajectory_inputs(poses, jobs, row_config)
            summary = {"reanalyzed": True, "note": "既にある軌道から解析だけをやり直した"}
        if not inputs:
            raise PostRunError(
                "no_trajectories",
                f"行 {row.row_id} に解析できる軌道が無い（完了した MD が無いか、"
                "軌道が捨てられている）",
                "`kagigata status --output DIR` でジョブの状態を見る。"
                "`gc --level results` で軌道を捨てていないか確かめること",
            )
        ready.append((row, poses, inputs, row_config, summary))
    if not ready:
        raise PostRunError("no_pose_spec", "再解析できる行が無い", "先に run を実行すること")
    # 途中の行で照合に失敗するときも、それまでの行の出力を変えない。
    analysed: list[dict[str, Any]] = []
    for row, poses, inputs, row_config, summary in ready:
        result = analyse_and_export(row, poses, inputs, row_config, directory, summary)
        analysed.append({"row_id": row.row_id, "n_poses": len(poses), **result})

    return {"reanalyzed": analysed, "n_rows": len(analysed), "skipped_rows": skipped}


def _histogram(rows: list[dict[str, Any]], column: str) -> dict[str, int]:
    """列の値の内訳。**空の値は数えない。**

    空文字を鍵にすると、投入構造 1 つの成果物で `{"": 48}` が出る（実測）。
    あれは読んだ側にはデータの壊れに見えるし、情報を 1 つも運ばない
    （「全行でこの列が空である」は `empty_columns` が既に言っている）。
    内訳が空になったことは `notes` で言う。
    """
    found: dict[str, int] = {}
    for row in rows:
        key = str(row.get(column) or "").strip()
        if not key:
            continue
        found[key] = found.get(key, 0) + 1
    return found


def collect(run_dir: str | Path, *, row_id: str | None = None) -> dict[str, Any]:
    """run の中身を読み取って返す。**何も書かない。**

    `status` が「いま何が動いているか」を返すのに対し、こちらは
    「何が出たか」を返す（ティアの内訳、空の列、棄却された run）。
    """
    out: list[dict[str, Any]] = []
    for row_output in find_rows(run_dir):
        if row_id is not None and row_output.row_id != row_id:
            continue
        rows = read_rows(row_output.csv_path)
        tiers = _histogram(rows, "tier")
        types = _histogram(rows, "interaction_type")
        verdicts = _histogram(rows, "frame_verdict")
        notes = [
            f"{name} は空（この成果物では出していない）"
            for name, found in (
                ("tier", tiers),
                ("interaction_type", types),
                ("frame_verdict", verdicts),
            )
            if not found and rows
        ]
        # **空の列を数えて出す。** 「列はあるが中身が無い」を見えるようにする。
        empty = sorted(
            name
            for name in (rows[0] if rows else {})
            if all(str(row.get(name, "")).strip() == "" for row in rows)
        )
        out.append(
            {
                "row_id": row_output.row_id,
                "n_interactions": len(rows),
                "tiers": tiers,
                "interaction_types": types,
                "frame_verdicts": verdicts,
                "empty_columns": empty,
                "notes": notes,
                "csv": str(row_output.csv_path),
            }
        )
    if row_id is not None and not out:
        raise PostRunError(
            "no_such_row",
            f"行 {row_id} が無い",
            "`kagigata inspect --output DIR` で行の一覧を見ること",
        )
    return {"rows": out}


__all__ = [
    "CSV_NAME",
    "GC_LEVELS",
    "PostRunError",
    "RowOutputs",
    "collect",
    "collect_garbage",
    "collect_garbage_for_rows",
    "find_rows",
    "read_rows",
    "reanalyze",
    "report",
    "rerank",
]
