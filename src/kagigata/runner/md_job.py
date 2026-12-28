"""MD の 1 ジョブを子プロセスとして走らせる入口（`kagigata stage md-run`）。

**スーパーバイザが起動するのはここである。** `runner/supervisor.py` が
`kagigata stage md-run --output DIR --job-id ID` を 1 ジョブ 1 プロセスで起動し、
`CUDA_VISIBLE_DEVICES` に GPU の UUID を入れて渡す。

**なぜ CLI サブコマンドなのか。** 失敗したジョブを AI エージェント（や人）が
単体で再実行・デバッグできる。`status` が返すログパスと同じコマンドを手で叩ける。

**なぜ `stages/` ではなく `runner/` に居るのか。** これはステージ本体ではなく、
スーパーバイザが起こす子プロセスの入口である。`stages/*` は互いを import せず
上向きにも依存しない規約（CLAUDE.md）なので、`stages.md` と `runner.supervisor` の
両方を使うこのモジュールは runner 層に属する。

ここが持つ責務は 4 つだけで、MD の中身は `stages.md.run_md` にある:

1. `job.json` から再開地点（`completed_ns`）と目標と種を読む
2. 系をポーズ単位のディレクトリから読む（`prep/store.py`。レプリカ間で共有する）
3. SIGTERM を記録し、次のフレーム境界で停止する
4. 結果に応じて `job.json` を `done` / `interrupted` / `failed` にする

**状態を書くのはここ。** `run_md` は MD だけを見る。両方が `job.json` を書くと、
どちらが真かが曖昧になる。
"""

from __future__ import annotations

import itertools
import math
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..engines.md_state import PREVIOUS, restore_committed
from ..errors import ErrorCode, ExitCode, KagigataError, RunDirConflict
from ..files import quarantine_attempt, read_json, sha256_of
from ..prep.store import SYSTEM_DIRNAME
from ..stages.md import run_md
from .jobs import ensure_job_compatible
from .rundir import RunDir
from .supervisor import JobState, MDJob


class JobSpecError(KagigataError):
    """ジョブを特定できない。"""

    exit_code = ExitCode.USAGE


def parse_job_id(job_id: str) -> tuple[str, int, int]:
    """`<row_id>/pose_<p>/rep_<r>` を分解する。

    形は `MDJob.job_id` が作るものと同じでなければならない。ここが食い違うと
    スーパーバイザが起動したジョブが自分のディレクトリを見つけられない。
    """
    parts = job_id.split("/")
    if len(parts) != 3 or not parts[1].startswith("pose_") or not parts[2].startswith("rep_"):
        raise JobSpecError(
            ErrorCode.INVALID_ARGUMENT,
            f"--job-id の形が違う: {job_id!r}",
            "`<row_id>/pose_<番号>/rep_<番号>` の形で渡すこと"
            "（`kagigata status --output DIR` が各ジョブの id を返す）",
        )
    try:
        pose = int(parts[1].removeprefix("pose_"))
        replica = int(parts[2].removeprefix("rep_"))
    except ValueError as error:
        raise JobSpecError(
            ErrorCode.INVALID_ARGUMENT,
            f"--job-id のポーズ／レプリカ番号が整数でない: {job_id!r}",
            "`<row_id>/pose_<番号>/rep_<番号>` の形で渡すこと",
        ) from error
    return parts[0], pose, replica


def system_dir_for(run_dir: RunDir, row_id: str, pose: int) -> Path:
    """ポーズ単位の系ディレクトリ。**レプリカで共有する。**

    共有するのは速さのためだけではない。組み直すと `addSolvent` の水の配置が
    変わり、レプリカ間の違いに「溶媒配置の違い」が混ざって `sigma_between_run` が
    測りたいものを測らなくなる（`prep/store.py` に詳しく書いた）。
    """
    return run_dir.row_dir(row_id) / "md" / f"pose_{pose}" / SYSTEM_DIRNAME


#: ハートビートを書く間隔（秒）。`HEARTBEAT_STALE_SECONDS`（600）より十分短く、
#: かつ `job.json` を叩きすぎない値。20 ns の run で約 120 回。
HEARTBEAT_INTERVAL_SECONDS = 30.0


def _heartbeat_writer(job: MDJob) -> Callable[[int, float], None]:
    """走行中に `job.json` を更新する関数を作る。

    **`completed_ns` は書かない。** あれは「ここから再開してよい」地点であり、
    チェックポイントが置かれた後でなければ進めてはいけない（進めると、再開が
    終わっていない計算を終わったことにする）。ここが書くのは進捗の報告専用の
    `progress_ns` と、生存の印になる `updated_at` だけ。

    **生存の印が無いと何が起きるか。** `needs_running` は `running` のまま
    ハートビートが 600 秒古いジョブを「見捨てられた」とみなして再投入する。
    走行中の 20 ns のジョブがそう判定されると、**同じディレクトリに 2 つの
    プロセスが軌道を書く**。静かに壊れる種類の失敗で、孤児プロセスより重い。
    """
    last = [time.monotonic()]

    def write(frames: int, progress_ns: float) -> None:
        now = time.monotonic()
        if now - last[0] < HEARTBEAT_INTERVAL_SECONDS:
            return
        last[0] = now
        job.write_state(progress_ns=round(progress_ns, 4), n_frames_so_far=frames)

    return write


def _trajectory_time_span(
    job_dir: Path, save_interval_ps: float, *, through: int | None = None
) -> tuple[float, str]:
    """この試行の軌道が**連続して覆っている時間**（ns）と、その説明。

    読めない・連続していないときは `(0.0, 理由)` を返す。

    ## フレーム数の合計では駄目で、時刻軸で測らなければならない

    レビュー指摘 [P1]: 10〜2,500 ps の 250 フレームを**別名で複製**すると、
    合計は 500 フレームになり予定ぶん揃っているように見える。実際には
    **同じ期間を二重に数えている**だけで、後半 2.5 ns は計算されていない。
    一般化して測ると、**間に穴があるセグメント**も同じように通っていた。

    だから「本番開始時刻と保存間隔を基準に、各区間が重複せず目標まで連続して
    いること」を見る。XTC は絶対時刻を持っている（実測: 100 ns の run は
    1110.0 → 101100.0 ps、間隔 10.0 ps）ので、記録に頼らずに判定できる。

    **解析と同じ名前順**で読み、各セグメントの先頭が前のセグメントの末尾の
    1 保存間隔後であることを要求する。これで重複・穴・順序の食い違いが
    1 つの規則で落ちる。

    `previous.<n>/` は見ない（退避した別の試行なので、今回の目標の裏づけに
    ならない）。
    """
    segments = sorted(path for path in job_dir.glob("traj.*.xtc") if path.is_file())
    if not segments:
        return 0.0, "軌道が無い"
    if save_interval_ps <= 0:
        return 0.0, "保存間隔が不明"
    topology = job_dir / "subset_topology.pdb"
    if not topology.exists():
        return 0.0, "部分集合のトポロジが無い"

    tolerance = save_interval_ps / 2.0
    first_time: float | None = None
    last_time: float | None = None
    total_frames = 0
    for path in segments:
        if path.stat().st_size == 0:
            return 0.0, f"{path.name} が空"
        # **読み取りだけを `try` で囲む。** 判定の論理まで囲むと、こちらの
        # 誤りが「軌道が読めない」に化けて、未完了として黙って通り過ぎる。
        try:
            import mdtraj

            times = [
                float(value)
                for chunk in mdtraj.iterload(str(path), top=str(topology), chunk=128)
                for value in chunk.time
            ]
        except (OSError, ValueError, ImportError, RuntimeError) as error:
            return 0.0, f"{path.name} が読めない（{type(error).__name__}）"
        if not times or not all(map(math.isfinite, times)):
            return 0.0, f"{path.name} にフレームが無い"
        # 隣り合うフレームの間隔。
        steps = [b - a for a, b in itertools.pairwise(times)]
        if any(abs(step - save_interval_ps) > tolerance for step in steps):
            return 0.0, f"{path.name} の保存間隔が {save_interval_ps} ps と違う"
        if last_time is not None and abs(times[0] - (last_time + save_interval_ps)) > tolerance:
            # 重複（前の区間に戻る）・穴（飛ぶ）・順序の食い違いがここで落ちる。
            return 0.0, (
                f"{path.name} が {times[0]:.1f} ps から始まる"
                f"（前の区間は {last_time:.1f} ps で終わっている）"
            )
        if first_time is None:
            first_time = times[0]
        last_time = times[-1]
        total_frames += len(times)
        # 強制終了直前に書いた未確定の末尾は再開の裏付けに使わない。
        if through is not None and total_frames >= through:
            break

    if through is not None and total_frames != through:
        return 0.0, f"確定済みフレーム数が記録 {through} と実物 {total_frames} で違う"
    if first_time is None or last_time is None:
        return 0.0, "軌道が読めない"
    covered_ns = (last_time - first_time + save_interval_ps) / 1000.0
    return covered_ns, (
        f"traj.*.xtc（{total_frames} フレーム、{first_time:.1f}〜{last_time:.1f} ps で連続）"
    )


def _analysis_covers(job_dir: Path, planned: int) -> bool:
    """**現存する解析記録**がこの run の予定フレーム数を覆っているか。

    軌道を捨てたあと（`gc --level results`）に完了へ戻す唯一の根拠。
    `md_result.json` は**解析の前に**書かれるので、単独では解析完了を
    裏づけない（レビュー指摘）。

    **申告だけでは足りない。** レビュー指摘 [P1]: `frames_coverage.json` が
    500 フレームと言っていれば、**実際の `frames.parquet` が無い場合も
    1 フレームだけの場合も** `done / 5.0 ns` を返していた。coverage は解析が
    自分で書いた申告であって、成果物そのものではない。

    だから 3 つを揃って要求する:

    1. coverage が**この run**を予定ぶん覆っていると申告している
    2. `frames.parquet` が**実在して読める**
    3. その中に**この run ID のフレームが予定ぶん**あり、フレーム番号が
       0〜予定-1 の範囲を覆っている（別試行の記録や部分記録を弾く）
    """
    from ..io.frames import COVERAGE_NAME, analysed_frames

    try:
        row_dir = job_dir.parents[2]
        run_id = f"{row_dir.name}/{job_dir.parent.name}/{job_dir.name}"
        coverage = read_json(row_dir / "exports" / COVERAGE_NAME)
    except (OSError, ValueError, IndexError):
        return False
    try:
        sampling = coverage.get("sampling")
        if sampling is not None and sampling != {}:
            if not isinstance(sampling, dict) or not isinstance(sampling.get(run_id), dict):
                return False
            record = sampling[run_id]
            stride = record.get("stride")
            if type(stride) is not int or stride <= 0 or record.get("source_count") != planned:
                return False
            expected = list(range(0, planned, stride))
            if record.get("source_indices") != expected:
                return False
            planned = len(expected)
        declared = int((coverage.get("runs") or {}).get(run_id) or 0)
    except (AttributeError, TypeError, ValueError):
        return False
    if declared < planned:
        return False

    # **成果物そのものを見る。** 読めなければ「無い」と同じに扱う。
    # parquet と CSV フォールバックの読み分けは `gc` と共通（`analysed_frames`）。
    frames = analysed_frames(row_dir / "exports", run_id)
    # **フレーム集合が `0..planned-1` を覆っていること。**
    #
    # レビュー指摘 [P1]: 「異なるフレームの個数」と「最大番号」だけを見ていたので、
    # **250 番を落として 500 番を足した 500 件**が `done / 5.0 ns` になった。
    # 個数と端だけでは、途中の欠落を埋める別のフレームと区別できない。
    return frames.issuperset(range(planned))


def _completion_evidence(job_dir: Path, target_ns: float, save_interval_ps: float) -> str:
    """「目標 ns に達した」ことの**裏づけ**。無ければ空文字。

    レビュー指摘 [P1]: `completed_ns` だけを信じて `done` を返していたので、
    **軌道もチェックポイントも無いジョブが完了として扱われた**。次の巡では
    「ファイルがあるか」だけを見ていたので、**40 フレームの XTC が 500 フレームの
    目標の裏づけになっていた**。記録は壊れたり嘘になったりするが、
    **軌道の中身は嘘をつかない**。

    裏づけとして認めるのは:

    1. **今回の試行の軌道が、重複も穴も無く目標時刻まで連続している**
       （`_trajectory_time_span`。フレーム数の合計では別名複製を見逃す）
    2. 軌道を捨てたあとなら、**確定した解析記録が目標までを覆っている**。
       `md_result.json` はそれ自身が目標到達を言っていること（中断でなく、
       `completed_ns` が目標以上）に加えて、**解析記録の裏づけ**を要る。
       レビュー指摘: `md_result.json` は解析の前に書かれるので単独では
       解析完了を裏づけない。実測の反例 — 軌道も解析成果も無いのに
       `interrupted=false, n_frames=500, completed_ns=0.4` だけで 5 ns 完了に
       なっていた（`n_frames` は予定ぶんあるが、自分で 0.4 ns と言っている）。

    `state.xml.gz` は裏づけにしない。**中断した時点の状態**であって、
    目標に達した証拠ではない（検証した時点からの再開には使える）。
    """
    planned = round(target_ns * 1e6 / (save_interval_ps * 1000.0)) if save_interval_ps > 0 else 0
    if planned <= 0:
        return ""

    tolerance_ns = save_interval_ps / 2000.0
    covered_ns, note = _trajectory_time_span(job_dir, save_interval_ps)
    if covered_ns + tolerance_ns >= target_ns:
        return note

    # 軌道を捨てたあと（`gc --level results`）は、確定した解析記録で代える。
    result = job_dir / "md_result.json"
    if result.exists():
        try:
            record = read_json(result)
        except (OSError, ValueError):
            record = {}
        interrupted = bool(record.get("interrupted"))
        try:
            recorded = int(record.get("n_frames") or 0)
            completed_ns = float(record.get("completed_ns") or 0.0)
        except (TypeError, ValueError):
            return ""
        # **`n_frames` は「今回の呼び出しで書いたフレーム数」で、累計ではない。**
        #
        # レビュー指摘 [P2]: 2 フレームで中断して残り 3 フレームを正規の入口から
        # 再開したジョブは、最後の `md_result.json` に `n_frames=3` を書く。
        # これを目標の 5 と比べていたので、**正しく全長を解析したジョブが
        # GC 後に全長再計算**になった。累計を言っているのは `completed_ns` と
        # 解析記録なので、判定はその 2 つで行う（`n_frames` は診断として出す）。
        if (
            not interrupted
            # **記録自身が目標到達を言っていること。** これが無いと
            # `completed_ns=0.4` と矛盾する記録が通る（8 巡目の反例）。
            and completed_ns + tolerance_ns >= target_ns
            and _analysis_covers(job_dir, planned)
        ):
            return (
                f"md_result.json（最後の試行 {recorded} フレーム、累計 "
                f"{completed_ns:.3f} ns、解析記録が 0〜{planned - 1} を覆っている）"
            )
    return ""


def _stage_cofactors(run_dir: RunDir, job: MDJob, state: dict[str, Any]) -> frozenset[int]:
    """単独起動でも、完了扱いや進捗の変更より先に COFACTOR を照合する。"""
    import csv

    from ..frame.inputframe import FRAME_JSON
    from ..inputs.rows import PpiRow, SmallMoleculeRow, split_chains
    from ..prep.cofactors import check_cofactors_reusable
    from ..prep.store import META_JSON
    from .manifest import Manifest
    from .reset import require_dispatched

    require_dispatched(run_dir.row_dir(job.row_id))
    if not job.state_path.exists() and any(
        run_dir.path.glob(
            f"previous.*/rows/{job.row_id}/md/pose_{job.pose}/rep_{job.replica}/job.json"
        )
    ):
        raise RunDirConflict(
            ErrorCode.MANIFEST_MISMATCH,
            f"{job.job_id}: 本数を減らしたため退避済みのレプリカ",
            "本数を増やす場合は run でレプリカ数を指定すること",
        )
    system = system_dir_for(run_dir, job.row_id, job.pose)
    if state.get("reset_pending"):
        raise RunDirConflict(
            ErrorCode.MANIFEST_MISMATCH,
            f"{job.job_id}: 旧試行の退避が完了していない",
            "run を再開して退避を完了すること",
        )
    try:
        manifest = Manifest.load(run_dir.path)
        if manifest is None:
            # 入力構造のない単独の系には、CSV 由来の選択がない。
            meta = read_json(system / META_JSON) if (system / META_JSON).exists() else {}
            if (
                not (system / FRAME_JSON).exists()
                and not (system.parent / "pose.json").exists()
                and not meta.get("prep", {}).get("cofactor_resnames")
            ):
                return frozenset()
            raise ValueError("manifest.json が無い")
        # 検証済みの CSV と同じなら、対象行の選択だけを読む。全行の構造検査や
        # ドッキングボックスの検査をレプリカごとに繰り返さない。
        if manifest.input_sha256 and sha256_of(manifest.input_path) != manifest.input_sha256:
            raise ValueError("入力 CSV が変わっている")
        with Path(manifest.input_path).open(newline="", encoding="utf-8-sig") as handle:
            records = csv.DictReader(handle)
            for number, record in enumerate(records, start=2):
                if record["ID"].strip() != job.row_id:
                    continue
                names = split_chains(record.get("COFACTOR") or "")
                path = Path(record["PDB"].strip())
                row: PpiRow | SmallMoleculeRow
                if manifest.mode == "ppi":
                    row = PpiRow(
                        number,
                        job.row_id,
                        path,
                        cofactor_resnames=names,
                        ligand_chains=split_chains(record["LIGAND_CHAINS"]),
                        receptor_chains=split_chains(record.get("RECEPTOR_CHAINS") or ""),
                    )
                elif manifest.mode == "small-molecule":
                    row = SmallMoleculeRow(
                        number,
                        job.row_id,
                        path,
                        cofactor_resnames=names,
                        receptor_chains=split_chains(record.get("CHAIN") or ""),
                    )
                else:
                    raise ValueError("MD の入力ではない")
                resume = state.get("completed_ns") or state.get("state") == "done"
                return check_cofactors_reusable(
                    row, system, job_dir=job.job_dir if resume else None
                )
        raise ValueError("入力に行が無い")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as error:
        raise RunDirConflict(
            ErrorCode.MANIFEST_MISMATCH,
            f"{job.job_id}: 元の入力から COFACTOR を確認できない（{error}）",
            "元の CSV と参照構造、マニフェストを復元すること",
        ) from error


def run_md_job(run_dir_path: str | Path, job_id: str, config: Config) -> dict[str, Any]:
    """1 ジョブを走らせ、`job.json` を更新して結果を返す。"""
    from ..prep.store import load_built

    row_id, pose, replica = parse_job_id(job_id)
    run_dir = RunDir(Path(run_dir_path))
    job = MDJob(
        row_id=row_id,
        pose=pose,
        replica=replica,
        target_ns=0.0,
        seed=0,
        job_dir=run_dir.md_dir(row_id, pose, replica),
    )

    retained_metals = _stage_cofactors(run_dir, job, job.read_state())
    ensure_job_compatible(job, config)
    state = job.read_state()
    target_ns = float(state.get("target_ns") or config.md.ns)
    from ..seeds import seed_for

    seed = int(state.get("seed") or seed_for(config.seed, row_id, pose, replica))
    resume_from_ns = float(state.get("completed_ns") or 0.0)

    # **丸め誤差で照合に入らないようにする。** レビュー指摘 [P2]: 0.04 ps 間隔で
    # 2+3 フレームを完走したジョブは `completed_ns=0.00019999999999999998`、
    # 目標 `0.0002` になる。素の `>=` ではこの分岐に入らないので、確定した
    # 解析記録があっても**全長をもう一度計算した**。保存間隔の半分を許容幅に
    # 取る（1 フレーム欠けた記録は `_completion_evidence` が引き続き拒否する）。
    if resume_from_ns + config.md.save_interval_ps / 2000.0 >= target_ns:
        # **「目標に達した」は裏づけが要る。**
        #
        # レビュー指摘 [P1]: `completed_ns` と `target_ns` がともに 5 ns で
        # **軌道もチェックポイントも無い `failed` ジョブ**が、この分岐で
        # `done / 5.0 ns` を返していた。ジョブディレクトリには `job.json` しか
        # 残らないので、**計算結果が存在しないまま完了になる**。
        #
        # 裏づけは「軌道がある」か「解析成果が確定している」のどちらか。
        # どちらも無ければ進捗を 0 に戻して全長を計算し直す（古い試行は退避）。
        evidence = _completion_evidence(job.job_dir, target_ns, config.md.save_interval_ps)
        if evidence:
            job.write_state(state=str(JobState.DONE))
            return {
                "job_id": job_id,
                "state": str(JobState.DONE),
                "completed_ns": resume_from_ns,
                "note": f"目標 ns に達していたので何もしなかった（裏づけ: {evidence}）",
            }
        quarantined = quarantine_attempt(job.job_dir)
        jsonio.progress(
            "md_completion_without_evidence",
            job=job_id,
            completed_ns=resume_from_ns,
            target_ns=target_ns,
            quarantined=str(quarantined) if quarantined else None,
            note=(
                "completed_ns は目標に達しているが、軌道もチェックポイントも無い。"
                "計算結果が存在しないまま完了にはしないので、進捗を 0 に戻して"
                "全長を計算し直す"
            ),
        )
        job.write_state(state=str(JobState.PENDING), completed_ns=0.0)
        resume_from_ns = 0.0

    built, ligand_indices, _meta = load_built(system_dir_for(run_dir, row_id, pose))

    checkpoint = job.job_dir / "state.xml.gz"
    if resume_from_ns > 0:
        digest = state.get("checkpoint_sha256")
        restore_committed(checkpoint, digest)
        if checkpoint.is_file():
            interval = config.md.save_interval_ps
            covered, reason = _trajectory_time_span(
                job.job_dir, interval, through=round(resume_from_ns * 1000 / interval)
            )
            if abs(covered - resume_from_ns) > interval / 2000:
                raise RunDirConflict(
                    ErrorCode.RESUME_STATE_MISSING,
                    f"{job_id}: 確定済みの軌道を照合できない（{reason}）",
                    "確定済みの全区間を復元するか、run --force-rerun md で再計算すること",
                )
        if not digest and checkpoint.is_file():
            # 旧形式から最初に再開する際も、次の書き込みに先立ち確定状態を識別する。
            job.write_state(checkpoint_sha256=sha256_of(checkpoint))

    stopping = False

    def stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    started = time.perf_counter()
    heartbeat = _heartbeat_writer(job)
    try:
        output = run_md(
            job.job_dir,
            built,
            config,
            target_ns=target_ns,
            seed=seed,
            ligand_indices=ligand_indices,
            retained_metals=retained_metals,
            resume_from_ns=resume_from_ns,
            on_frame=heartbeat,
            stop_requested=lambda: stopping,
        )
    except BaseException as error:
        # **失敗も状態として書く。** 書かずに落ちると、スーパーバイザは
        # pid の消えた `running` を見て見捨てられたジョブとして再投入し、
        # 同じ失敗を繰り返す。
        job.write_state(
            state=str(JobState.FAILED),
            error=f"{type(error).__name__}: {error}",
            seconds=round(time.perf_counter() - started, 2),
        )
        raise

    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    final = JobState.INTERRUPTED if output.interrupted else JobState.DONE
    job.write_state(
        state=str(final),
        completed_ns=output.completed_ns,
        n_frames=output.n_frames,
        backend=output.backend,
        checkpoint_sha256=sha256_of(output.checkpoint),
        seconds=round(output.seconds, 2),
    )
    output.checkpoint.with_name(PREVIOUS).unlink(missing_ok=True)
    payload = {"job_id": job_id, "state": str(final), **output.to_payload()}
    if output.interrupted:
        # 中断は失敗ではない。再開できることを呼び出し側に伝える。
        raise JobInterrupted(payload)
    return payload


class JobInterrupted(Exception):
    """中断された。チェックポイントは書けており、同じコマンドで再開できる。

    例外にするのは、**終了コードを 130 にする**ため。正常終了として返すと
    スーパーバイザが `done` と区別できない。
    """

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(f"中断: {payload.get('job_id')}")
        self.payload = payload


__all__ = [
    "JobInterrupted",
    "JobSpecError",
    "parse_job_id",
    "run_md_job",
    "system_dir_for",
]
