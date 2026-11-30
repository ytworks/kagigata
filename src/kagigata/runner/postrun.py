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
from ..errors import ExitCode, KagigataError
from ..exports import write_csv, write_pymol, write_query
from ..io.frames import FRAMES_NAME
from ..io.schema import RANKING_VERSION

#: 出力が置かれる場所（run ディレクトリから見た相対）。
ROWS_DIRNAME = "rows"
EXPORTS_DIRNAME = "exports"
CSV_NAME = "pharmacophores.csv"
PYMOL_NAME = "pharmacophores.pml"
QUERY_NAME = "kagiana_query.csv"

#: `gc --level` が消すもの。**軽い方へ向かって消す。**
#:
#: `all` は何も消さない（「全部残す」の意味。`output.keep` と同じ語彙）。
#: `analysis` は再開用の全系状態を捨てる（解析には要らない）。
#: `results` はさらに軌道を捨てる（統計は parquet から再計算できる）。
GC_LEVELS = ("all", "analysis", "results")

#: `analysis` で消すファイル名のパターン。再開はできなくなるが解析は通る。
CHECKPOINT_GLOBS = ("state.xml.gz", "checkpoint.chk")

#: `results` でさらに消すパターン。
TRAJECTORY_GLOBS = ("traj.*.xtc", ".traj.*.xtc_offsets.npz", ".traj.*.xtc_offsets.lock")


class PostRunError(KagigataError):
    """後処理ができない。"""

    exit_code = ExitCode.RESOURCE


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
            by_type: dict[str, int] = {}
            for position, (row, components, score, tier) in enumerate(entries, start=1):
                interaction = row.get("interaction_type", "")
                by_type[interaction] = by_type.get(interaction, 0) + 1
                before = (row.get("tier"), row.get("score"), row.get("rank"))
                row["tier"] = tier
                row["score"] = f"{score:.6f}"
                row["rank"] = str(position)
                row["rank_within_type"] = str(by_type[interaction])
                row["score_profile"] = config.ranking.profile
                row["ranking_version"] = RANKING_VERSION
                for name, value in components.items():
                    if name in row:
                        row[name] = f"{value:.6f}"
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
            path, n_points = write_query(row_output.exports_dir / QUERY_NAME, rows, top_k=top_k)
            entry["query"] = {"path": str(path), "n_points": n_points, "top_k": top_k}
        if pymol:
            reference = rows[0].get("reference_pdb", "") if rows else ""
            path = write_pymol(row_output.exports_dir / PYMOL_NAME, rows, reference)
            entry["pymol"] = {"path": str(path), "reference_pdb": reference}
        written.append(entry)
    return {"rows": written, "csv_only": not (pymol or query)}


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
    from ..config.load import load_config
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

    config = load_config(str(root / "resolved_config.yaml"), {})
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


def collect_garbage_for_rows(
    run_dir: str | Path, level: str, *, row_ids: list[str], dry_run: bool = False
) -> dict[str, Any]:
    """**指定した行だけ**を掃除する。`--keep` が使う。

    run ディレクトリ全体に掛けると、MD が完了して解析だけ失敗した行の軌道まで
    消える（レビュー指摘 [P1]）。**中断・失敗した行は触らない** — 修正して
    再解析するのに軌道が要る。

    行を 1 つも渡されなければ何もしない（全部失敗した run で全部消すのが
    最悪の挙動なので、空は「何もしない」に倒す）。
    """
    root = Path(run_dir)
    if not row_ids:
        return {
            "level": level,
            "dry_run": dry_run,
            "n_files": 0,
            "freed_bytes": 0,
            "freed_gb": 0.0,
            "files": [],
            "n_files_listed": 0,
            "skipped_rows": "成果物が確定した行が無いので何も消していない",
            "note": "中断・失敗した行の軌道とチェックポイントは残す",
        }
    summaries = [
        collect_garbage(
            root / ROWS_DIRNAME / row_id,
            level,
            dry_run=dry_run,
            _root=root,
            _only_row=row_id,
        )
        for row_id in row_ids
        if (root / ROWS_DIRNAME / row_id).is_dir()
    ]
    return {
        "level": level,
        "dry_run": dry_run,
        "rows": row_ids,
        "n_files": sum(int(entry["n_files"]) for entry in summaries),
        "freed_bytes": sum(int(entry["freed_bytes"]) for entry in summaries),
        "freed_gb": round(sum(float(entry["freed_gb"]) for entry in summaries), 4),
        "note": (
            "成果物が確定した行だけを掃除した。中断・失敗した行の軌道と"
            "チェックポイントは残してある（修正後の再解析に要る）"
        ),
    }


def _rows_without_frame_records(root: Path, only: str | None = None) -> list[str]:
    """フレーム単位の記録が無い行の ID。`gc --level results` の番として使う。

    parquet が無い環境では CSV に落としているので、どちらかがあればよい。
    """
    missing: list[str] = []
    for row_dir in sorted((root / ROWS_DIRNAME).glob("*")):
        if not row_dir.is_dir():
            continue
        # 行を指定されたときはその行だけを見る（`--keep` は行単位で掃除する）。
        if only is not None and row_dir.name != only:
            continue
        exports = row_dir / EXPORTS_DIRNAME
        if (
            not (exports / FRAMES_NAME).exists()
            and not (exports / FRAMES_NAME).with_suffix(".csv").exists()
        ):
            missing.append(row_dir.name)
    return missing


def _matching(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for pattern in patterns:
        found.extend(path for path in root.rglob(pattern) if path.is_file())
    return found


def collect_garbage(
    run_dir: str | Path,
    level: str,
    *,
    dry_run: bool = False,
    _root: Path | None = None,
    _only_row: str | None = None,
) -> dict[str, Any]:
    """保持レベルに応じて消す。**`--dry-run` なら数えるだけ。**

    消すのは中間生成物だけで、**出力 CSV と副産物には触らない**。
    レベルの語彙は `output.keep` と同じ（`all` / `analysis` / `results`）。
    """
    if level not in GC_LEVELS:
        raise PostRunError(
            "bad_gc_level",
            f"保持レベル {level!r} は無い",
            f"{' / '.join(GC_LEVELS)} のいずれかを渡すこと",
        )
    root = Path(run_dir)
    if not root.is_dir():
        raise PostRunError(
            "no_run_dir",
            f"{root} が無い",
            "`kagigata run --output` で作ったディレクトリを渡すこと",
        )

    targets: list[Path] = []
    if level in ("analysis", "results"):
        targets.extend(_matching(root, CHECKPOINT_GLOBS))
    if level == "results":
        # **フレーム単位の記録が無い run の軌道は消さない。**
        #
        # `results` の前提は「統計は `frames.parquet` から再計算できるので
        # 軌道は捨ててよい」である（計画 §7）。その parquet が無いまま消すと、
        # **共起・寿命・別のブロック長での信頼区間が復元不能になる**
        # （レビュー指摘 [P1]: 書き出す経路自体が無かった）。前提が成り立って
        # いないときに前提つきの操作をしてはいけない。
        missing = _rows_without_frame_records(_root or root, only=_only_row)
        if missing:
            raise PostRunError(
                "frame_records_missing",
                f"{len(missing)} 行に {FRAMES_NAME} が無いので軌道を消さない"
                f"（例: {', '.join(missing[:3])}）。"
                "消すと共起・寿命・別のブロック長での信頼区間が復元できなくなる",
                f"`kagigata analyze --output {root} --reanalyze` で生記録を作ってから"
                "もう一度実行するか、`--level analysis` で止めること",
            )
        targets.extend(_matching(root, TRAJECTORY_GLOBS))

    freed = sum(path.stat().st_size for path in targets)
    removed: list[str] = []
    if not dry_run:
        for path in targets:
            path.unlink(missing_ok=True)
            removed.append(str(path.relative_to(root)))
    else:
        removed = [str(path.relative_to(root)) for path in targets]

    return {
        "level": level,
        "dry_run": dry_run,
        "n_files": len(targets),
        # **バイトも出す。** GB を 4 桁で丸めると 0.5 MB 未満が 0.0 になり、
        # `--dry-run` が「消しても何も空かない」と嘘をつく。
        "freed_bytes": freed,
        "freed_gb": round(freed / 1024**3, 4),
        "files": removed[:50],
        "n_files_listed": min(len(removed), 50),
        "note": (
            "出力 CSV と副産物には触らない。`results` は軌道も消すので、"
            "別の相互作用検出スキームで再解析はできなくなる"
        ),
    }


__all__ = [
    "CSV_NAME",
    "GC_LEVELS",
    "PostRunError",
    "RowOutputs",
    "collect",
    "collect_garbage",
    "find_rows",
    "read_rows",
    "report",
    "rerank",
]
