"""保持レベルに応じた掃除（`gc` と `run --keep`）。

**取り返せない操作なので、前提が成り立つことを確かめてから消す。** 確かめるのは
3 つで、どれも実際に踏んだ壊れ方に対応している。

1. **フレーム単位の記録があり、読めて、消す軌道の run を覆っているか**
   （`results` の前提は「統計は `frames.parquet` から再計算できる」）。
2. **そのジョブの成果物は確定しているか**（中断したレプリカの `state.xml.gz` を
   消すと `completed_ns` から続けられず、100 ns なら数時間がやり直しになる）。
3. **行が成功したか**（MD が完了して解析だけ失敗した行の軌道は、直して
   再解析するのに要る）。

1 と 2 はジョブ単位、3 は行単位の判断である。**行だけで見ていたのが
レビューで指摘された欠陥**で、同じ行に完了と中断が混在すると取り違えた。

`runner/postrun.py` から切り出してある（1 モジュール 600 行の上限）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import ExitCode, KagigataError
from ..files import read_json
from ..io.frames import (
    COVERAGE_NAME,
    FRAMES_FORMAT,
    FRAMES_NAME,
    REQUIRED_FRAME_COLUMNS,
    read_coverage,
    read_frames,
    segment_identity,
)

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

#: 出力が置かれる場所（run ディレクトリから見た相対）。
ROWS_DIRNAME = "rows"
EXPORTS_DIRNAME = "exports"


class PostRunError(KagigataError):
    """後処理ができない。"""

    exit_code = ExitCode.RESOURCE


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


def _trajectories_to_delete(row_dir: Path) -> list[tuple[str, Path]]:
    """**これから消す**軌道を `(run_id, パス)` で返す。

    成果物が確定していないジョブのものは含めない（そもそも消さない）。
    """
    protected = _unfinished_job_dirs(row_dir)
    found: list[tuple[str, Path]] = []
    for path in sorted(row_dir.rglob("traj.*.xtc")):
        if any(path.is_relative_to(job_dir) for job_dir in protected):
            continue
        parts = path.relative_to(row_dir).parts
        if len(parts) >= 4 and parts[0] == "md":
            found.append((f"{row_dir.name}/{parts[1]}/{parts[2]}", path))
    return found


def _match_index(identity: dict[str, Any], known: list[dict[str, Any]], used: set[int]) -> int:
    """解析済みの記録のうち、**このファイルに対応する 1 件**の添字。無ければ -1。

    **一対一で対応させる。** レビュー指摘 [P1]: ハッシュが 1 件一致すれば
    複数の削除対象が通っていた。実測 — 解析記録にある 40 フレームの
    `traj.000.xtc` を**別名の `traj.001.xtc` としてコピー**すると（内容が
    同じなのでハッシュも同じ）、記録 1 件で 2 本とも消えた。軌道を読む側は
    延べ 80 フレームなのに、解析したのは 40 フレームである。

    照合は (相対パス, SHA-256) の両方で見て、**消費した記録は再利用しない**:

    1. パスと内容がともに一致（本来の対応）
    2. 内容だけ一致（名前が変わったが同じファイル。まだ使われていない記録）

    記録にハッシュが無い（この項目より前の run）ときは照合できないので
    一致とみなさない — **消す側に倒さない**。
    """
    digest = str(identity.get("sha256") or "")
    if not digest:
        return -1  # 現物が読めない。消さない。
    path = str(identity.get("path") or identity.get("name") or "")
    for index, item in enumerate(known):
        if index in used:
            continue
        if (
            str(item.get("sha256") or "") == digest
            and str(item.get("path") or item.get("name") or "") == path
        ):
            return index
    for index, item in enumerate(known):
        if index in used:
            continue
        if str(item.get("sha256") or "") == digest:
            return index
    return -1


def _unanalysed_segments(row_dir: Path, coverage: dict[str, Any]) -> list[str]:
    """**解析していないセグメント**の一覧（消してはいけないもの）。

    レビュー指摘 [P1]: 40 フレームを解析して記録も 40 フレームある run に、
    あとから `traj.001.xtc` を足すと、記録同士は 40/40 で合うのに**実軌道は
    80 フレーム**になる。それでも `gc --level results` が両方消していた。

    セグメントは追記しない設計なので、(名前, バイト数) で同一性を見る。
    """
    declared = coverage.get("segments") or {}
    problems: list[str] = []
    # **記録は一度しか使えない。** run ごとに「使った記録の添字」を持ち、
    # 同じ記録で 2 本目を通さない（レビュー指摘 [P1]: 同内容の別名コピーで
    # 延べ 80 フレームの軌道が 40 フレームの記録 1 件で消えた）。
    used_by_run: dict[str, set[int]] = {}
    for run_id, path in _trajectories_to_delete(row_dir):
        known = declared.get(run_id)
        if not known:
            problems.append(f"{run_id}/{path.name}: このセグメントは解析していない")
            continue
        identity = segment_identity(path, row_dir)
        used = used_by_run.setdefault(run_id, set())
        index = _match_index(identity, known, used)
        if index < 0:
            problems.append(
                f"{run_id}/{identity.get('path', path.name)}: 解析した"
                "セグメントと一対一で対応しない"
                "（内容が同じでも、記録 1 件で 2 本を消すことはできない）"
            )
            continue
        used.add(index)
    return problems


def _runs_with_trajectories(row_dir: Path) -> set[str]:
    """**これから消す**軌道の run ID（`<row>/pose_<p>/rep_<r>`）。

    記録がそれを覆っているかを照合するために使う。

    **成果物が確定していないジョブは数えない。** そのジョブの軌道はそもそも
    消さない（`_unfinished_job_dirs`）ので、記録に無くても構わない。
    数えてしまうと、中断中のレプリカが 1 本あるだけで**完了した
    レプリカの掃除まで拒否される**。
    """
    protected = _unfinished_job_dirs(row_dir)
    found: set[str] = set()
    for path in row_dir.rglob("traj.*.xtc"):
        if any(path.is_relative_to(job_dir) for job_dir in protected):
            continue
        # <row_dir>/md/pose_<p>/rep_<r>/traj.NNN.xtc
        parts = path.relative_to(row_dir).parts
        if len(parts) >= 4 and parts[0] == "md":
            found.add(f"{row_dir.name}/{parts[1]}/{parts[2]}")
    return found


def _frame_record_problems(root: Path, only: str | None = None) -> list[str]:
    """フレーム単位の記録が**使えない**行と、その理由。

    `gc --level results` の前提は「統計は `frames.parquet` から再計算できるので
    軌道は捨ててよい」（計画 §7）。**前提が成り立たないときに前提つきの操作を
    してはいけない**ので、ここで 3 つを確かめる。

    1. **ファイルがあるか。** 無ければ再計算の源が無い。
    2. **読めるか。** 書き込み中に落ちた parquet は存在するが読めない
       （途中まで書かれたファイルを「完成品」と誤認するのが計画 §7 が挙げる
       最悪の失敗モード）。
    3. **消す軌道の run を覆っているか。** レビュー指摘 [P1]: 以前は
       ファイルの存在だけを見ていたので、**3 本中 1 本の run しか解析して
       いない記録でも 3 本すべての軌道を消せた**。残りの 2 本は二度と
       解析できない。
    """
    problems: list[str] = []
    for row_dir in sorted((root / ROWS_DIRNAME).glob("*")):
        if not row_dir.is_dir():
            continue
        # 行を指定されたときはその行だけを見る（`--keep` は行単位で掃除する）。
        if only is not None and row_dir.name != only:
            continue
        exports = row_dir / EXPORTS_DIRNAME
        path = exports / FRAMES_NAME
        if not path.exists():
            path = path.with_suffix(".csv")
        if not path.exists():
            problems.append(f"{row_dir.name}: {FRAMES_NAME} が無い")
            continue
        try:
            records = read_frames(path)
        except Exception as error:  # 壊れた parquet / 途中まで書かれた CSV
            problems.append(f"{row_dir.name}: {FRAMES_NAME} が読めない（{type(error).__name__}）")
            continue
        wanted = _runs_with_trajectories(row_dir)

        # **記録の形式を確かめる。** 古い形式は原子対・幾何の列が無いので、
        # 別のカットオフでの再解析ができない（レビュー指摘 [P1]）。
        if records:
            missing_columns = sorted(set(REQUIRED_FRAME_COLUMNS) - set(records[0]))
            if missing_columns:
                problems.append(
                    f"{row_dir.name}: 記録に列が足りない（{', '.join(missing_columns[:4])}）。"
                    "幾何を再現できないので軌道を残す"
                )
                continue

        # **何フレーム解析したかを宣言と突き合わせる。**
        #
        # レビュー指摘 [P1]: run ID があるかだけを見ていたので、**40 フレームの
        # 軌道に対してフレーム 0 だけを記録しても `gc` が軌道を消せた**。
        # 記録だけでは書き漏らしと「接触が無かった」の区別が付かないので、
        # 解析した側が `frames_coverage.json` に宣言する。
        coverage = read_coverage(exports / COVERAGE_NAME)
        declared = {str(name): int(count) for name, count in (coverage.get("runs") or {}).items()}
        if not declared:
            problems.append(
                f"{row_dir.name}: {COVERAGE_NAME} が無い（何フレーム解析したか分からない）。"
                f"`analyze --reanalyze` で作り直すこと"
            )
            continue
        if int(coverage.get("format") or 0) < FRAMES_FORMAT:
            problems.append(
                f"{row_dir.name}: 記録の形式が古い"
                f"（{coverage.get('format')} < {FRAMES_FORMAT}）。"
                "`analyze --reanalyze` で作り直すこと"
            )
            continue

        uncovered = sorted(wanted - set(declared))
        if uncovered:
            problems.append(
                f"{row_dir.name}: 解析していない run の軌道がある（{', '.join(uncovered[:3])}）"
            )
            continue

        # **フレームの数まで照合する。** 接触 0 のフレームも 1 行書く設計なので、
        # 記録に出る相異なるフレーム数は宣言と一致するはずである。
        seen_frames: dict[str, set[int]] = {}
        for record in records:
            run_id = str(record.get("run_id") or "")
            try:
                seen_frames.setdefault(run_id, set()).add(int(record.get("frame")))
            except (TypeError, ValueError):
                continue
        short = [
            f"{run_id}: 記録 {len(seen_frames.get(run_id, ()))} / 解析 {count} フレーム"
            for run_id, count in sorted(declared.items())
            if run_id in wanted and len(seen_frames.get(run_id, ())) < count
        ]
        if short:
            problems.append(f"{row_dir.name}: 記録が解析したフレームを覆っていない（{short[0]}）")
            continue

        # **削除対象のセグメントが解析済みか。** フレーム数が合っていても、
        # あとから増えたセグメントは未解析である（レビュー指摘 [P1]）。
        unanalysed = _unanalysed_segments(row_dir, coverage)
        if unanalysed:
            problems.append(f"{row_dir.name}: {unanalysed[0]}")
    return problems


#: 成果物が**確定していない**ジョブの状態。この中にあるジョブのディレクトリは
#: 掃除しない。`interrupted` と `abandoned` は `completed_ns` から続ける経路が
#: あり、`state.xml.gz` と既存の `traj.*.xtc` がその入力である。
UNFINISHED_JOB_STATES = ("pending", "claimed", "running", "interrupted", "abandoned")

#: **進捗があるなら掃除しない状態。** `failed` でも `completed_ns > 0` なら
#: `state.xml.gz` から続けられるので、消すと**記録上の進捗だけが残る**。
#:
#: レビュー指摘 [P1]: 完了レプリカと `failed, completed_ns=5` が同じ行にあると
#: `--keep analysis` が失敗レプリカの再開状態を消していた（実測で再現）。
#: 再投入すると「5 ns まで進んだ」という記録はあるのに続ける先が無く、
#: **最初からやり直す**ことになる（100 ns なら数時間）。
#:
#: `failed` を無条件に保護しないのは、1 フレームも進まずに落ちたジョブの
#: 空のチェックポイントまで残すと `analysis` が何も空けなくなるため。
RESUMABLE_IF_PROGRESSED = ("failed",)


def _unfinished_job_dirs(root: Path) -> list[Path]:
    """成果物が確定していないジョブのディレクトリ。

    レビュー指摘 [P1]: 行の単位でしか見ていなかったので、**同じ行に完了
    レプリカと中断レプリカが混在すると、完了分で行が「成功」になり
    `--keep results` が中断分の XTC と再開状態まで消した**。消したあとは
    `completed_ns` から続けられないので、その run は最初からやり直しになる。

    掃除の単位はジョブである（行ではない）。
    """
    unfinished: list[Path] = []
    for state_path in root.rglob("job.json"):
        try:
            record = read_json(state_path)
        except (OSError, ValueError):
            # 読めない記録は「確定していない」に倒す。**消す側に倒さない。**
            unfinished.append(state_path.parent)
            continue
        state = str(record.get("state") or "")
        if state in UNFINISHED_JOB_STATES:
            unfinished.append(state_path.parent)
            continue
        # **進捗のある `failed` も保護する。** `completed_ns > 0` なら
        # `state.xml.gz` から続けられるので、消すと記録上の進捗だけが残る
        # （レビュー指摘 [P1]、実測で再現）。
        if state in RESUMABLE_IF_PROGRESSED:
            try:
                progressed = float(record.get("completed_ns") or 0.0) > 0.0
            except (TypeError, ValueError):
                progressed = True  # 読めないなら保護側に倒す
            if progressed:
                unfinished.append(state_path.parent)
    return unfinished


def resume_point_problems(root: Path) -> list[str]:
    """**再開点と記録上の進捗が食い違っているジョブ。**

    レビュー指摘 [P1] の後半（「再開点と進捗の整合も検査してください」）。
    `completed_ns > 0` と書いてあるのに `state.xml.gz` が無いジョブは、
    再投入しても続けられない — それでも記録は「5 ns まで進んだ」と言う。
    どちらが正しいか機械には決められないので、**名指しして出す**。

    `status` と `gc --dry-run` がこれを返すので、再投入する前に気付ける。
    """
    problems: list[str] = []
    for state_path in sorted(root.rglob("job.json")):
        try:
            record = read_json(state_path)
        except (OSError, ValueError):
            continue
        try:
            completed = float(record.get("completed_ns") or 0.0)
        except (TypeError, ValueError):
            continue
        if completed <= 0.0:
            continue
        if (state_path.parent / "state.xml.gz").exists():
            continue
        job = record.get("job_id") or state_path.parent.name
        problems.append(
            f"{job}: completed_ns={completed} と記録されているが state.xml.gz が無い"
            "（再投入しても続けられない）"
        )
    return problems


def _matching(root: Path, patterns: tuple[str, ...]) -> list[Path]:
    """掃除の対象。**成果物が確定していないジョブのディレクトリは外す。**"""
    protected = _unfinished_job_dirs(root)
    found: list[Path] = []
    for pattern in patterns:
        for path in root.rglob(pattern):
            if not path.is_file():
                continue
            if any(path.is_relative_to(job_dir) for job_dir in protected):
                continue
            found.append(path)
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
        problems = _frame_record_problems(_root or root, only=_only_row)
        if problems:
            raise PostRunError(
                "frame_records_missing",
                f"{len(problems)} 行でフレーム単位の記録が使えないので軌道を消さない"
                f"（{'; '.join(problems[:3])}）。"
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
        # **再開点の食い違いを出す。** `completed_ns > 0` なのに
        # `state.xml.gz` が無いジョブは、再投入しても続けられない
        # （レビュー指摘 [P1]）。掃除で作らないようにしたうえで、
        # 既にそうなっている run を見えるようにする。
        "resume_point_problems": resume_point_problems(root),
        "note": (
            "出力 CSV と副産物には触らない。`results` は軌道も消すので、"
            "別の相互作用検出スキームで再解析はできなくなる"
        ),
    }


__all__ = [
    "CHECKPOINT_GLOBS",
    "GC_LEVELS",
    "RESUMABLE_IF_PROGRESSED",
    "TRAJECTORY_GLOBS",
    "UNFINISHED_JOB_STATES",
    "PostRunError",
    "collect_garbage",
    "collect_garbage_for_rows",
    "resume_point_problems",
]
