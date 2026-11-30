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
3. SIGTERM を `SystemExit` に変えて、チェックポイントを書く経路に入れる
4. 結果に応じて `job.json` を `done` / `interrupted` / `failed` にする

**状態を書くのはここ。** `run_md` は MD だけを見る。両方が `job.json` を書くと、
どちらが真かが曖昧になる。
"""

from __future__ import annotations

import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, ExitCode, KagigataError
from ..files import quarantine_attempt
from ..prep.store import SYSTEM_DIRNAME
from ..stages.md import run_md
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


def _install_sigterm_handler() -> None:
    """SIGTERM を `SystemExit` に変える。

    スーパーバイザは中断時に SIGTERM を送り、120 秒だけ待つ。既定の SIGTERM は
    プロセスを即座に殺すので、**チェックポイントを書く経路に入らない**。
    `SystemExit` にすると `run_md` の中断経路が走り、実績が記録される。
    """

    def handler(signum: int, _frame: Any) -> None:
        jsonio.progress("md_signal", signal=int(signum), action="チェックポイントして終了する")
        raise SystemExit(ExitCode.INTERRUPTED)

    signal.signal(signal.SIGTERM, handler)


def _completion_evidence(job_dir: Path) -> str:
    """「目標 ns に達した」ことの**裏づけ**。無ければ空文字。

    レビュー指摘 [P1]: `completed_ns` だけを信じて `done` を返していたので、
    **軌道もチェックポイントも無いジョブが完了として扱われた**。記録は
    壊れたり（旧版の `gc`、手で消した、ディスク満杯）嘘になったりするが、
    **軌道は嘘をつかない**。

    裏づけとして認めるのは順に:

    1. 軌道セグメントがある（`traj.*.xtc`）
    2. 再開用の状態がある（`state.xml.gz`。中断から続ける入力）
    3. この試行の結果記録がある（`md_result.json`。解析が読む成果）
    """
    if any(job_dir.glob("traj.*.xtc")):
        return "traj.*.xtc"
    if (job_dir / "state.xml.gz").exists():
        return "state.xml.gz"
    if (job_dir / "md_result.json").exists():
        return "md_result.json"
    return ""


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

    state = job.read_state()
    target_ns = float(state.get("target_ns") or config.md.ns)
    seed = int(state.get("seed") or 0)
    resume_from_ns = float(state.get("completed_ns") or 0.0)

    if resume_from_ns >= target_ns:
        # **「目標に達した」は裏づけが要る。**
        #
        # レビュー指摘 [P1]: `completed_ns` と `target_ns` がともに 5 ns で
        # **軌道もチェックポイントも無い `failed` ジョブ**が、この分岐で
        # `done / 5.0 ns` を返していた。ジョブディレクトリには `job.json` しか
        # 残らないので、**計算結果が存在しないまま完了になる**。
        #
        # 裏づけは「軌道がある」か「解析成果が確定している」のどちらか。
        # どちらも無ければ進捗を 0 に戻して全長を計算し直す（古い試行は退避）。
        evidence = _completion_evidence(job.job_dir)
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

    _install_sigterm_handler()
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
            resume_from_ns=resume_from_ns,
            on_frame=heartbeat,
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

    final = JobState.INTERRUPTED if output.interrupted else JobState.DONE
    job.write_state(
        state=str(final),
        completed_ns=output.completed_ns,
        n_frames=output.n_frames,
        backend=output.backend,
        seconds=round(output.seconds, 2),
    )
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
