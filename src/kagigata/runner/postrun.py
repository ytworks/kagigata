"""終わった run に対する後処理。**MD を一切やり直さない。**

`run` が書いた `pharmacophores.csv` を真実として読み直し、そこから再順位付け・
再出力・掃除・内省を行う。`cli.py` の `rank` / `report` / `gc` / `inspect` が
ここを呼ぶ（`cli.py` は 600 行の上限が近いので薄く保つ）。

## なぜ CSV から読み直せるのか

**`score_of` と `tier_of` が要求する入力はすべて出力の列にある**（実測で確認）:

    score_of : occupancy, reproducibility, md_ns_per_run, mean_lifetime_ns,
               geom_quality, rmsf
    tier_of  : occupancy_ci95_lo, n_runs_observed, frame_verdict, occupancy

これは偶然ではなく、計画 §4.4 の「全ての入力指標を列として出す」という判断の
帰結である。**複合値だけを出していたら、重みを変える操作は MD のやり直しに
なっていた。** 列を全部出す設計がここで配当を払う。

## 何をしないか

`analyze --reanalyze` のように軌道から作り直す操作はここに入れない。あれは
`stages/analyze` の仕事で、必要な `TrajectoryInput` を run ディレクトリから
組み直す別の問題である（`runner/pipeline.py` が持っている知識）。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..analysis.rank import TIER_ORDER, score_of, tier_of
from ..config.schema import Config
from ..exports import write_csv, write_pymol
from ..exports.kagiana_query import write_queries_per_mode
from ..io.schema import RANKING_VERSION
from ..prep.reference import check_reference_unchanged

#: 出力が置かれる場所（run ディレクトリから見た相対）。
ROWS_DIRNAME = "rows"
EXPORTS_DIRNAME = "exports"
CSV_NAME = "pharmacophores.csv"
PYMOL_NAME = "pharmacophores.pml"
QUERY_NAME = "kagiana_query.csv"


# **掃除は `retention.py` が持つ。** ここから再公開して、呼び出し側が
# どちらを import しても同じものを指すようにする（`PostRunError` は
# 両方が投げるので、型が分かれると `except` が片方を取り落とす）。
from .retention import (  # noqa: E402
    GC_LEVELS,
    PostRunError,
    collect_garbage,
    collect_garbage_for_rows,
)


@dataclass(frozen=True)
class RowOutputs:
    """1 行ぶんの出力の場所。"""

    row_id: str
    exports_dir: Path
    csv_path: Path


def find_rows(run_dir: str | Path) -> list[RowOutputs]:
    """run ディレクトリの中の行を見つける。**何も書かない。**

    成果物は行ごとに `rows/<ID>/exports/` に出る。`run` を通さずにここだけを
    叩く利用者が居るので、無いときは名指しで落ちる。
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise PostRunError(
            "no_run_dir",
            f"{root} が無い",
            "`kagigata run --output` で作ったディレクトリを渡すこと",
        )
    found: list[RowOutputs] = []
    for row_dir in sorted((root / ROWS_DIRNAME).glob("*")):
        if not row_dir.is_dir():
            continue
        csv_path = row_dir / EXPORTS_DIRNAME / CSV_NAME
        if csv_path.exists():
            found.append(
                RowOutputs(row_id=row_dir.name, exports_dir=csv_path.parent, csv_path=csv_path)
            )
    if not found:
        raise PostRunError(
            "no_results",
            f"{root} に {CSV_NAME} が無い",
            f"`{root}/{ROWS_DIRNAME}/<ID>/{EXPORTS_DIRNAME}/` に出力があるか確かめること",
        )
    return found


def read_rows(csv_path: str | Path) -> list[dict[str, Any]]:
    """出力 CSV を行の辞書として読む。先頭のコメント行（`#`）は飛ばす。"""
    path = Path(csv_path)
    with path.open(encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def read_analysis_version(csv_path: str | Path) -> str:
    """出力 CSV が**どの解析版で作られたか**（ヘッダコメントから）。無ければ空。

    レビュー指摘 [P1]: 過去版の成果物を `report --query` に渡すと、その版の
    誤った帰属のまま「検証済みの必須点」を再出力した。実測 — 解析版 18 の
    PPI 成果物から 4 点が `cooccurrence_verified=true` で出て、第 3 点の対応表は
    `L:LEU505`（入力の 505 は HIS、LEU は 505A）、第 1 点には LEU に存在しない
    `CB;CE2` が入った。版を見て、帰属を直した版より古ければ未検証に倒す。
    """
    path = Path(csv_path)
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.startswith("#"):
                    break
                for field in line.lstrip("#").split():
                    name, _, value = field.partition("=")
                    if name == "analysis_version" and value:
                        return value
    except OSError:
        return ""
    return ""


def _number(row: dict[str, Any], key: str) -> float | None:
    """列を数値にする。空欄は `None`（**0 にしてはいけない**）。

    `occupancy_ci95_lo` の空欄は「`n_eff` が足りず CI を出していない」の意味で、
    0 と混ぜるとティア判定が変わる。
    """
    value = row.get(key, "")
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _metrics_from_row(row: dict[str, Any]) -> dict[str, Any]:
    """CSV の行から `score_of` / `tier_of` が読む辞書を作る。"""
    metrics: dict[str, Any] = {
        "interaction_type": row.get("interaction_type", ""),
        "frame_verdict": row.get("frame_verdict", "GREEN"),
        "n_runs_observed": int(_number(row, "n_runs_observed") or 0),
        "occupancy_ci95_lo": _number(row, "occupancy_ci95_lo"),
    }
    for key in (
        "occupancy",
        "reproducibility",
        "md_ns_per_run",
        "mean_lifetime_ns",
        "geom_quality",
        "rmsf",
    ):
        metrics[key] = _number(row, key) or 0.0
    return metrics


def rerank(run_dir: str | Path, config: Config) -> dict[str, Any]:
    """**MD を再計算せずに**重みを変えて順位を付け直す。

    出力 CSV を書き換え、変わった行数を返す。`score_profile` と
    `ranking_version` も現在の設定のものに更新する（どの重みで出した表かが
    成果物の中で自己文書化される）。
    """
    changed_rows = 0
    touched: list[str] = []
    for row_output in find_rows(run_dir):
        rows = read_rows(row_output.csv_path)
        if not rows:
            continue
        scored: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
        for row in rows:
            metrics = _metrics_from_row(row)
            score, components = score_of(metrics, config)
            scored.append((row, components, score, tier_of(metrics, config)))

        # **結合モードごとに採番する。**
        #
        # 初回（`rank.py`）はモードごとに 1 から振るので、全行を一括で並べると
        # **別ポーズが同じ順位表を競い**、重みを変えずに呼んでも順位が変わる
        # （レビュー指摘 [P2]）。モードで分けてから並べる。
        by_mode: dict[str, list[tuple[dict[str, Any], dict[str, Any], float, str]]] = {}
        for entry in scored:
            by_mode.setdefault(str(entry[0].get("binding_mode_id") or ""), []).append(entry)

        for entries in by_mode.values():
            # **ティア順 → スコア順。同点は `occupancy_ci95_lo` で解く**
            # （`rank.py` と同じ）。
            entries.sort(
                key=lambda item: (
                    TIER_ORDER.get(item[3], 9),
                    -item[2],
                    -(_number(item[0], "occupancy_ci95_lo") or -1.0),
                    int(_number(item[0], "protein_resseq") or 0),
                    item[0].get("interaction_type", ""),
                )
            )
            # **採番の単位は「相互作用」で、行ではない。**
            #
            # レビュー指摘 [P2]: 初回（`rank.py`）は相互作用に順位を振り、
            # `exports/csv_out.py` がサブサイトごとに行を出すので、**同じ
            # 相互作用のサブサイト 2 行は同じ順位を持つ**（`[1,1,2]`）。
            # こちらが行を数えていたので `[1,2,3]` になり、**重みを変えずに
            # 呼んでも順位が変わった**。
            #
            # 相互作用の同定は `interaction_id` の `-s<サブサイト>` を落とした
            # もの（`_interaction_id` が作る安定な識別子）。
            by_type: dict[str, int] = {}
            ranks: dict[str, int] = {}
            within_type: dict[str, int] = {}
            for row, components, score, tier in entries:
                key = _interaction_key(row)
                if key not in ranks:
                    ranks[key] = len(ranks) + 1
                    interaction = row.get("interaction_type", "")
                    by_type[interaction] = by_type.get(interaction, 0) + 1
                    within_type[key] = by_type[interaction]
                before = (row.get("tier"), row.get("score"), row.get("rank"))
                row["tier"] = tier
                # **最初の解析と同じ書き方にする。** あちらは `round(value, 6)` の
                # 浮動小数をそのまま CSV に書く（`analysis/rank.py` → `csv_out.py`）
                # ので `1.0` になる。ここで `f"{value:.6f}"` にしていたため、
                # 値は同じなのに `1.000000` と出て、**成果物を文字列で突き合わせると
                # 全行が差分として見えた**（実測。再ランクしただけで S_occ /
                # S_rep / S_pers / S_geom が全行「変わった」ように見える）。
                row["score"] = str(round(score, 6))
                row["rank"] = str(ranks[key])
                row["rank_within_type"] = str(within_type[key])
                row["score_profile"] = config.ranking.profile
                row["ranking_version"] = RANKING_VERSION
                for name, value in components.items():
                    if name in row:
                        row[name] = str(round(value, 6))
                if before != (row["tier"], row["score"], row["rank"]):
                    changed_rows += 1

        scored = [entry for entries in by_mode.values() for entry in entries]

        write_csv(row_output.csv_path, [row for row, _c, _s, _t in scored])
        touched.append(row_output.row_id)

    weights = {
        "occupancy": config.ranking.w_occupancy,
        "reproducibility": config.ranking.w_reproducibility,
        "persistence": config.ranking.w_persistence,
        "geometry": config.ranking.w_geometry,
        "precision": config.ranking.w_precision,
    }
    return {
        "reranked_rows": touched,
        "n_rows_changed": changed_rows,
        "score_profile": config.ranking.profile,
        "ranking_version": RANKING_VERSION,
        "weights": weights,
        # **重みの和を出す。** スコアは正規化していない重み付き和なので、
        # 和が 1 でなければ 0-1 の外に出る。読む人が尺度を誤解しないため。
        "weight_sum": round(sum(weights.values()), 6),
    }


def _interaction_key(row: dict[str, Any]) -> str:
    """同じ相互作用の行（サブサイトが違うだけ）を同じ鍵にする。

    `interaction_id` は `…-s<サブサイト>` で終わるので、そこを落とす
    （`exports/csv_out._interaction_id` が作っている形）。`interaction_id` が
    無い古い CSV のために、列からの組み立てにも落ちる。
    """
    identifier = str(row.get("interaction_id") or "")
    if identifier:
        head, separator, tail = identifier.rpartition("-s")
        if separator and tail.isdigit():
            return head
        return identifier
    return "|".join(
        str(row.get(name, ""))
        for name in ("protein_chain", "protein_resseq", "interaction_type", "ligand_feature_id")
    )


def report(
    run_dir: str | Path,
    *,
    pymol: bool = False,
    query: bool = False,
    top_k: int = 4,
) -> dict[str, Any]:
    """出力 CSV から副産物を書き直す。**解析も MD もやり直さない。**

    `--top-k` を変えて kagiana のクエリを作り直すのが主な用途。あちらは
    **全点一致を要求する**ので、点が多いと何もヒットしなくなる。
    """
    written: list[dict[str, Any]] = []
    for row_output in find_rows(run_dir):
        rows = read_rows(row_output.csv_path)
        entry: dict[str, Any] = {"row_id": row_output.row_id, "n_interactions": len(rows)}
        if query:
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
                records=_frame_records_of(row_output.exports_dir),
                # **成果物の解析版を渡す。** 帰属を直した版より古い成果物から
                # 「検証済みの必須点」を作ってはいけない（レビュー指摘 [P1]）。
                analysis_version=read_analysis_version(row_output.csv_path),
            )
            entry["query"] = {
                "path": written_queries[0]["path"] if written_queries else "",
                "n_points": sum(int(item["n_points"]) for item in written_queries),
                "top_k": top_k,
                "per_mode": written_queries,
            }
        if pymol:
            reference = rows[0].get("reference_pdb", "") if rows else ""
            path = write_pymol(row_output.exports_dir / PYMOL_NAME, rows, reference)
            entry["pymol"] = {"path": str(path), "reference_pdb": reference}
        written.append(entry)
    return {"rows": written, "csv_only": not (pymol or query)}


@dataclass(frozen=True)
class _FrameSha:
    """`check_reference_unchanged` に渡すための最小の持ち物。

    再解析は `InputFrame` を読まずに `pose.json` の provenance から照合する
    （系のディレクトリが掃除されていても効くようにするため）。
    """

    input_pdb_sha256: str


def _frame_records_of(exports_dir: Path) -> list[dict[str, Any]] | None:
    """その行のフレーム記録。無ければ `None`（共起は未検証になる）。

    `None` のときは `select_points` が共起を確かめずに選ぶ（記録を書く前に
    作られた run のため）。記録があるのに読めないときも `None` に倒すが、
    その場合は `gc` が軌道を消さないので再解析で作り直せる。

    **ポーズごとの絞り込みは `write_queries_per_mode` が行う**（記録の
    `binding_mode_id` を見る）。ここで表に畳むとポーズ間で流用される。
    """
    from ..io.frames import FRAMES_NAME, read_frames

    path = exports_dir / FRAMES_NAME
    if not path.exists():
        path = path.with_suffix(".csv")
    if not path.exists():
        return None
    try:
        return read_frames(path)
    except Exception:  # pragma: no cover - 読めない記録は使わない
        return None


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
    from ..config.load import load_recorded_config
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
    if manifest.input_sha256:
        from ..files import sha256_of

        try:
            actual = sha256_of(manifest.input_path)
        except OSError:
            actual = ""
        if actual and actual != manifest.input_sha256:
            raise PostRunError(
                "input_changed",
                f"入力 {manifest.input_path} の中身が変わっている"
                f"（記録 {manifest.input_sha256[:12]}… / 現在 {actual[:12]}…）。"
                "軌道は記録時の入力から作られているので、"
                "**新しい入力の結果として説明することになる**",
                "別の出力先を指定するか、入力を元に戻すこと。"
                "意図して作り直すなら `kagigata run --force-rerun prep` を使うこと",
            )

    report = validate_file(manifest.input_path, manifest.mode)
    rows = [row for row in report.rows if row_id is None or row.row_id == row_id]
    if not rows:
        raise PostRunError(
            "no_such_row",
            f"行 {row_id} が入力 {manifest.input_path} に無い",
            "`kagigata inspect --output DIR` で行の一覧を見ること",
        )

    directory = RunDir(path=root)
    analysed: list[dict[str, Any]] = []
    for row in rows:
        md_dir = directory.row_dir(row.row_id) / "md"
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
            )

        # **ジョブの状態は読むだけ。** `md_jobs_for` は書く側なので呼ばない
        # （再解析がジョブ記録を触るのは筋が違う）。
        jobs = md_jobs_of(poses, row, config, directory)
        inputs = trajectory_inputs(poses, jobs, config)
        if not inputs:
            raise PostRunError(
                "no_trajectories",
                f"行 {row.row_id} に解析できる軌道が無い（完了した MD が無いか、"
                "軌道が捨てられている）",
                "`kagigata status --output DIR` でジョブの状態を見る。"
                "`gc --level results` で軌道を捨てていないか確かめること",
            )
        result = analyse_and_export(
            row,
            poses,
            inputs,
            config,
            directory,
            # **MD はやり直していない**ことを記録に残す。
            {"reanalyzed": True, "note": "既にある軌道から解析だけをやり直した"},
        )
        analysed.append({"row_id": row.row_id, "n_poses": len(poses), **result})

    return {"reanalyzed": analysed, "n_rows": len(analysed)}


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
        tiers: dict[str, int] = {}
        types: dict[str, int] = {}
        verdicts: dict[str, int] = {}
        for row in rows:
            tiers[row.get("tier", "")] = tiers.get(row.get("tier", ""), 0) + 1
            key = row.get("interaction_type", "")
            types[key] = types.get(key, 0) + 1
            verdict = row.get("frame_verdict", "")
            verdicts[verdict] = verdicts.get(verdict, 0) + 1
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
