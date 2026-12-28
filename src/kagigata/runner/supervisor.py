"""MD ジョブのディスパッチ。**必須要件。**

`(ポーズ, レプリカ)` の独立ジョブをキューにし、GPU プールの数だけ並列に走らせる。

設計の要点:

**1 ジョブ 1 プロセス。** 逐次実行する長命ワーカーは segfault でキュー中のジョブを
巻き込む。CUDA OOM のあと CUDA 状態を確実にリセットする方法はプロセス終了だけ。
コストはプロセス＋CUDA コンテキスト起動の 5–15 秒 対 数十分の run で 1% 未満。

**`CUDA_VISIBLE_DEVICES` は UUID で渡す。** インデックスはコンテナ境界で意味が変わる
ので、UUID を渡せば読み替えが要らない。**OpenMM を import する前に**設定する必要が
あるので、子プロセスの環境に入れる（親で設定しても遅い）。

**ジョブは CLI サブコマンドとして起動する。** 失敗したジョブを AI エージェントが
単体で再実行・デバッグできる。

**ログはジョブごとに分ける。** 6 並列のマージログは解析不能。`status` が各ジョブの
ログパスを返すので、失敗したものだけ取れる。
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, ResourceRefused
from ..files import free_disk_gb
from ..gpu import PooledGpu, check_pool_is_free, mps_daemon_reachable
from .failure import log_has_cuda_failure
from .jobs import (  # 従来どおりここから import できるよう再公開する
    HEARTBEAT_STALE_SECONDS,
    JobState,
    MDJob,
    Running,
    Slot,
    _die_with_parent,
    build_slots,
    mark_pending_resets,
    needs_running,
    quarantine_previous_attempt,
)
from .reset import Row, prepare_resets

#: 中断時に子プロセスへ猶予を与える秒数。チェックポイントを書く時間。
STOP_GRACE_SECONDS = 120

#: `kagigata cancel` が run ディレクトリに置く中断要求の名前。
#:
#: **pid では中断できない。** ロックに書かれる pid はコンテナの名前空間のもので、
#: 別のコンテナから見ると別のプロセスを指す（実測でスーパーバイザもクライアントも
#: pid 1 だった）。GPU のインデックスと同型の問題なので、対処も同型 —
#: 両者が共有しているもの（run ディレクトリ）を媒体にする。
CANCEL_NAME = ".kagigata.cancel"


class Supervisor:
    """ジョブキューを GPU スロットに流す。"""

    def __init__(
        self,
        config: Config,
        pool: list[PooledGpu],
        *,
        run_dir: Path,
        executable: list[str] | None = None,
        deadline: float | None = None,
    ) -> None:
        self.config = config
        self.pool = pool
        self.run_dir = run_dir
        self.deadline = deadline
        self.force_rows: list[Row] | None = None
        self.slots = build_slots(pool, config.resources.jobs_per_gpu)
        # 既定はこの CLI 自身。ジョブを単体で再実行できるようにするため。
        self.executable = executable or [sys.executable, "-m", "kagigata.cli"]
        self._stopping = False
        self._second_signal = False
        #: 中断を要求された時刻（`time.monotonic`）。猶予の起点。
        self._stop_requested_at: float | None = None
        #: 子に SIGTERM を送ったか。1 回だけ送る。
        self._signalled_children = False
        #: 猶予後に SIGKILL したか。1 回だけ送る。
        self._killed_children = False
        #: MPS の到達性を確かめたか。1 回だけ確かめる。
        self._mps_checked = False
        #: `kagigata cancel` が置く中断要求の目印。
        self._cancel_path = run_dir / CANCEL_NAME
        #: 一度やり直したジョブ。**同じジョブは 1 回しかやり直さない**。
        self._retried: set[str] = set()
        #: プラグインが落ちたので stock でやり直すジョブ。
        self._fallback_to_stock: set[str] = set()
        #: ジョブが落ちた GPU の UUID。やり直しを同じ GPU に投げ返さないため。
        self._avoid_gpus: set[str] = set()

    def _cancel_requested(self) -> bool:
        """`kagigata cancel` が中断を要求しているか。

        **ファイルで受けるのは pid が使えないため。** ロックに書かれる pid は
        コンテナの名前空間のもので、別のコンテナから見ると別のプロセスを指す
        （実測でスーパーバイザもクライアントも pid 1 だった）。run ディレクトリは
        両者が共有しているので、そこを媒体にする。
        """
        try:
            return self._cancel_path.exists()
        except OSError:  # pragma: no cover - ファイルシステムが落ちている場合
            return False

    # -- 実行 --------------------------------------------------------------
    def stop_requested(self) -> bool:
        """行の境界と、1 ジョブを待つ間も同じ中断の判定を使う。"""
        if not self._stopping:
            if self.deadline is not None and time.monotonic() >= self.deadline:
                jsonio.progress("max_runtime_reached", run_dir=str(self.run_dir))
                self._on_signal(signal.SIGTERM, None)
            elif self._cancel_requested():
                jsonio.progress("md_cancel_requested", run_dir=str(self.run_dir))
                self._on_signal(signal.SIGTERM, None)
        return self._stopping

    def run(
        self, jobs: list[MDJob], made_from: dict[str, Any], *, force: bool = False
    ) -> dict[str, Any]:
        """ジョブを全部流す。返すのは集計。"""
        queue = [job for job in jobs if needs_running(job, made_from, force=force)[0]]
        skipped = len(jobs) - len(queue)
        jsonio.progress(
            "md_queue",
            total=len(jobs),
            queued=len(queue),
            skipped=skipped,
            slots=len(self.slots),
        )

        running: list[Running] = []
        done: list[str] = []
        failed: list[dict[str, Any]] = []
        interrupted: list[str] = []

        previous = self._install_signal_handlers()
        try:
            self.stop_requested()  # 調製中に届いた中断は、全 MD が完了済みでも尊重する。
            while queue or running:
                self.stop_requested()
                while queue and len(running) < len(self.slots) and not self.stop_requested():
                    slot = self._free_slot(running)
                    if slot is None:
                        break
                    job = queue.pop(0)
                    # 走っている自分のジョブの PID を渡す。渡さないと
                    # `jobs_per_gpu > 1` で自分の 1 本目を他ジョブとして拒否する。
                    self._check_resources(
                        job, slot, own_pids=[entry.process.pid for entry in running]
                    )
                    if force and not self.stop_requested():
                        if self.force_rows is None:
                            mark_pending_resets([job, *queue])
                        elif self.force_rows:
                            prepare_resets(self.run_dir, self.force_rows, self.config)
                            self.force_rows = []
                        force = False  # 再試行とバックエンド切替では進捗を維持
                    if self.stop_requested():
                        queue.insert(0, job)
                        break
                    running.append(self._launch(job, slot, made_from))

                if self._stopping and not self._signalled_children and running:
                    # **走っているジョブに SIGTERM を送る。** 投入を止めるだけでは
                    # 足りない。20 ns の run だと Ctrl-C が 20 分待ちになり、
                    # 「中断してチェックポイントする」という約束が守られない。
                    self._terminate_children(running)

                if not running:
                    if self._stopping:
                        interrupted.extend(job.job_id for job in queue)
                        break
                    continue

                if self._stopping and self._grace_expired():
                    # 猶予を過ぎた分は**プロセスグループごと** SIGKILL する。
                    # グループで落とすのは孤児を残さないため。
                    self._kill_children(running)

                finished = self._reap(running)
                for entry, code in finished:
                    running.remove(entry)
                    outcome = self._classify(entry, code)
                    if outcome == JobState.DONE:
                        done.append(entry.job.job_id)
                    elif outcome == JobState.INTERRUPTED:
                        interrupted.append(entry.job.job_id)
                        if not self._stopping:
                            self._on_signal(signal.SIGTERM, None)
                    elif self._should_fall_back_to_stock(entry):
                        # **プラグインが落ちたなら stock でやり直す。**
                        self._fallback_to_stock.add(entry.job.job_id)
                        jsonio.progress(
                            "md_backend_fallback",
                            job=entry.job.job_id,
                            returncode=code,
                            note=(
                                "cuPotential のカーネルが落ちたので stock OpenMM で"
                                "やり直す。**これは科学的な結論ではない**（同じ系が"
                                "stock では完走する）。使ったバックエンドは"
                                "`md_result.json` の backend に記録される"
                            ),
                        )
                        queue.insert(0, entry.job)
                    elif self._should_retry_elsewhere(entry, running):
                        # **別の GPU で 1 回やり直す**（計画 §8.2）。
                        self._retried.add(entry.job.job_id)
                        self._avoid_gpus.add(entry.slot.gpu.uuid)
                        jsonio.progress(
                            "md_retry",
                            job=entry.job.job_id,
                            failed_on=entry.slot.gpu.uuid,
                            returncode=code,
                        )
                        queue.insert(0, entry.job)
                    else:
                        failed.append(
                            {
                                "job_id": entry.job.job_id,
                                "returncode": code,
                                "log": str(entry.job.log_path),
                                "retried": entry.job.job_id in self._retried,
                            }
                        )
                time.sleep(0.05)
        finally:
            self._restore_signal_handlers(previous)

        return {
            "n_jobs": len(jobs),
            "n_skipped": skipped,
            "n_done": len(done),
            "n_failed": len(failed),
            "n_interrupted": len(interrupted),
            "done": done,
            "failed": failed,
            "interrupted": interrupted,
            "stopped": self._stopping,
        }

    # -- 1 ジョブ ----------------------------------------------------------
    def _launch(self, job: MDJob, slot: Slot, made_from: dict[str, Any]) -> Running:
        job.job_dir.mkdir(parents=True, exist_ok=True)
        state = job.read_state()

        # 強制再計算のときに旧 completed_ns を引き継ぐと、積分せずに完了してしまう。
        # 比較はここでしかできない（この直後に `made_from` を上書きするので、
        # 子が読むときには既に新しい値になっている）。一致しないなら旧
        # セグメントとチェックポイントを**退避**して 0 から走らせる。
        # 消さずに退避するのは、何が起きたか後から追えるようにするため。
        stored = state.get("made_from")
        if state.get("reset_pending") or (stored is not None and stored != made_from):
            # 途中で止まった退避を次の起動で完了する。退避し始めたジョブを
            # 「前回の完了」として飛ばしたり、中途のチェックポイントを読まない。
            if not state.get("reset_pending"):
                mark_pending_resets([job])
            moved = quarantine_previous_attempt(job)
            jsonio.progress(
                "md_force_rerun",
                job=job.job_id,
                quarantined=str(moved) if moved else None,
                had_completed_ns=float(state.get("completed_ns") or 0.0),
            )
            job.write_state(
                completed_ns=0.0,
                checkpoint_sha256=None,
                reset_pending=False,
                reset_archives=[],
                made_from=made_from,
                quarantined=str(moved or ""),
            )
            state = job.read_state()

        job.write_state(
            state=str(JobState.CLAIMED),
            pid=None,
            gpu_uuid=slot.gpu.uuid,
            made_from=made_from,
            fallback_backend="openmm" if job.job_id in self._fallback_to_stock else None,
            attempts=int(state.get("attempts", 0)) + 1,
            target_ns=job.target_ns,
            seed=job.seed,
        )

        environment = dict(os.environ)
        # **UUID で渡す。** インデックスはコンテナ境界で意味が変わる。
        # 子プロセスが OpenMM を import する前に効かせる必要があるので、
        # 親の環境ではなく子の環境に入れる。
        environment["CUDA_VISIBLE_DEVICES"] = slot.gpu.uuid
        environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if self.config.resources.mps:
            environment.setdefault("CUDA_MPS_PIPE_DIRECTORY", str(self.run_dir / ".mps"))

        command = [
            *self.executable,
            "stage",
            "md-run",
            "--output",
            str(self.run_dir),
            "--job-id",
            job.job_id,
        ]
        if job.job_id in self._fallback_to_stock:
            command += ["--backend", "openmm"]
        log = job.log_path.open("ab")
        log.write(
            f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} "
            f"gpu={slot.gpu.uuid} slot={slot.label} ===\n".encode()
        )
        log.flush()
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=environment,
            # **プロセスグループを分ける。** 中断時にグループごと止められる。
            start_new_session=True,
            # **親が死んだら SIGTERM を受け取る。** `start_new_session` は
            # 「親が死んでも生き残る」も意味するので、これだけだと
            # `kill -9` でスーパーバイザを落としたとき子が**孤児として走り続け、
            # GPU を掴んだままになる**（実測で 698 MiB × 2 が残った）。
            # SIGTERM にしておくと、子は中断の作法どおりチェックポイントを書いて
            # exit 130 で終わるので、再開が `completed_ns` から続けられる。
            preexec_fn=_die_with_parent,
        )
        job.write_state(state=str(JobState.RUNNING), pid=process.pid)
        jsonio.progress(
            "md_start", job=job.job_id, gpu=slot.gpu.uuid, pid=process.pid, ns=job.target_ns
        )
        return Running(job=job, slot=slot, process=process, log=log)

    def _should_fall_back_to_stock(self, entry: Running) -> bool:
        """プラグインのカーネルが落ちたジョブを **stock OpenMM で 1 回やり直す**か。

        **プラグインは直列化できないので、落ち方がプロセスの異常終了になる。**
        実測で踏んだ症状: 222,039 原子の膜系で
        `CudaNonbondedKernels.cu: unspecified launch failure` のあと
        `terminate called after throwing ... CUDA_ERROR_LAUNCH_FAILED (719)` で
        プロセスが abort した。C++ のデストラクタから投げるので、子プロセスの
        Python では捕まえられない。したがって**親が落ち方を見てやり直す**しかない。

        同じ系が stock では完走する（35,208 原子の膜系はプラグインでも完走するので、
        「膜だから駄目」ではない）。**どこで駄目になるかを事前に当てる安価な検査は
        無い**ので（別 GPU でのやり直しと同じ事情）、落ちてから切り替える。

        1 回だけ。設定が既に stock ならやり直さない。
        """
        if self._stopping:
            return False
        if entry.job.job_id in self._fallback_to_stock:
            return False
        if self.config.md.backend != "cupotential":
            return False
        return log_has_cuda_failure(entry.job.log_path)

    def _should_retry_elsewhere(self, entry: Running, running: list[Running]) -> bool:
        """失敗したジョブを**別の GPU で 1 回だけ**やり直すか。

        計画 §8.2 が「失敗時: 別スロットで 1 回リトライ → ジョブ失敗」と定めている
        のに、実装されていなかった（`attempts` を数えるだけだった）。

        **実測で踏んだ症状。** GPU 7 が実負荷で `CUDA_ERROR_LAUNCH_FAILED` を
        返す状態になり、barnase–barstar の run が 1 本失われた。あのとき GPU 6 は
        健全だったので、別スロットでやり直せば通っていた。

        **安価な事前検査では区別できないことも確かめた。** 3,000 原子の探針は
        stock CUDA でも cuPotential でも**壊れた GPU で通る**（実測）。
        37,266 原子の実系だけが落ちる。したがって「投入前に弾く」ことはできず、
        **落ちてから別の GPU でやり直す**のが唯一の手になる。

        同じジョブは 1 回しかやり直さない（無限に往復させない）。GPU が 1 枚しか
        無いときはやり直さない（同じ GPU で繰り返しても同じ結果になる）。
        """
        if self._stopping:
            return False
        if entry.job.job_id in self._retried:
            return False
        # 別の GPU が実際に存在するか（同じ GPU でのやり直しは意味が無い）。
        others = {slot.gpu.uuid for slot in self.slots} - {entry.slot.gpu.uuid}
        if not others:
            return False
        _ = running
        return True

    def _free_slot(self, running: list[Running]) -> Slot | None:
        """空いているスロット。**壊れた疑いのある GPU は後回しにする。**

        `_avoid_gpus` には、ジョブが落ちた GPU の UUID が入る。やり直しを
        同じ GPU に投げ返さないため、まずそれ以外から選ぶ。全部が疑わしく
        なったら、やむなく疑わしいものを使う（止まるより走らせる）。
        """
        busy = {entry.slot.label for entry in running}
        free = [slot for slot in self.slots if slot.label not in busy]
        for slot in free:
            if slot.gpu.uuid not in self._avoid_gpus:
                return slot
        return free[0] if free else None

    def _reap(self, running: list[Running]) -> list[tuple[Running, int]]:
        finished: list[tuple[Running, int]] = []
        for entry in running:
            code = entry.process.poll()
            if code is None:
                continue
            entry.log.close()
            finished.append((entry, int(code)))
        return finished

    def _classify(self, entry: Running, code: int) -> JobState:
        """終了コードから状態を決める。"""
        job = entry.job
        if code == 0:
            job.write_state(state=str(JobState.DONE), pid=None, returncode=0)
            jsonio.progress(
                "md_done", job=job.job_id, seconds=round(time.time() - entry.started_at, 1)
            )
            return JobState.DONE
        if code in (130, -signal.SIGTERM, -signal.SIGINT):
            job.write_state(state=str(JobState.INTERRUPTED), pid=None, returncode=code)
            jsonio.progress("md_interrupted", job=job.job_id)
            return JobState.INTERRUPTED
        job.write_state(
            state=str(JobState.FAILED),
            pid=None,
            returncode=code,
            reason=f"終了コード {code}（ログ: {job.log_path}）",
        )
        jsonio.progress("md_failed", job=job.job_id, returncode=code, log=str(job.log_path))
        return JobState.FAILED

    # -- 資源の見張り ------------------------------------------------------
    def _check_mps_once(self, pipe_directory: str) -> None:
        """MPS を要求しているのに**デーモンに届かない**なら拒否する。

        **届かないと CUDA は黙って時分割に落ちる。** 設定が
        `jobs_per_gpu > 1` に `mps=true` を要求しているのは、時分割では利得が
        出ないからだが、実測ではそれ以上に悪い:

        - 本番が支配する長さでスループットが **0.67 倍**（損失）
        - **cuPotential が Xid 43 で落ちた**（4 ジョブ同時に
          `CUDA_ERROR_LAUNCH_FAILED`。ハードは健全で、アプリ起因）

        黙って遅くなるだけなら警告で済むが、**壊れるなら止めるべき**である。
        """
        if self._mps_checked:
            return
        if os.environ.get("KAGIGATA_SKIP_MPS_CHECK") == "1":
            # **測定用の抜け道。** `spikes/m3_mps_measure.sh` が「止めなければ
            # どうなるか」を測るために使う。製品の経路では設定しない。
            jsonio.progress("mps_check_skipped", note="KAGIGATA_SKIP_MPS_CHECK=1")
            self._mps_checked = True
            return
        reachable, detail = mps_daemon_reachable(pipe_directory)
        if reachable:
            jsonio.progress("mps_ready", detail=detail)
            self._mps_checked = True
            return
        raise ResourceRefused(
            ErrorCode.GPU_BUSY,
            f"resources.mps=true なのに MPS デーモンに届かない: {detail}",
            "デーモンを起動すること（`CUDA_MPS_PIPE_DIRECTORY="
            f"{pipe_directory} nvidia-cuda-mps-control -d`）。"
            "あるいは resources.jobs_per_gpu を 1 に戻すこと。"
            "届かないまま走らせると時分割になり、実測でスループットが 0.67 倍に"
            "落ちたうえ cuPotential が Xid 43 で落ちた",
            details={"pipe_directory": pipe_directory},
        )

    def _check_resources(self, job: MDJob, slot: Slot, own_pids: Iterable[int] = ()) -> None:
        """**各ジョブの投入前に**確かめる。run の開始時だけでは足りない。

        他ジョブは run の途中で現れ、ディスクは途中で尽きる（4 ユーザと共有）。

        `own_pids` は走っている自分のジョブの PID。渡さないと `jobs_per_gpu > 1` で
        **自分の 1 本目を他ジョブとして拒否する**（実測で踏んだ）。
        """
        free = free_disk_gb(self.run_dir)
        if free < self.config.retention.min_free_gb:
            raise ResourceRefused(
                ErrorCode.DISK_SPACE_LOW,
                f"空きが {free:.1f} GB で下限 {self.config.retention.min_free_gb:.1f} GB を"
                f"下回った（{job.job_id} の投入前）",
                "`kagigata gc` で軌道を消すか、output.keep を results にすること",
            )
        if not self.config.resources.allow_busy_gpus:
            check_pool_is_free(
                [slot.gpu],
                min_free_vram_gb=self.config.resources.min_free_vram_gb,
                max_foreign_utilization_pct=self.config.resources.max_foreign_utilization_pct,
                own_pids=own_pids,
                mps_enabled=self.config.resources.mps,
            )
        if self.config.resources.mps:
            self._check_mps_once(
                os.environ.get("CUDA_MPS_PIPE_DIRECTORY", str(self.run_dir / ".mps"))
            )

    # -- 中断 --------------------------------------------------------------
    def _install_signal_handlers(self) -> dict[int, Any]:
        previous: dict[int, Any] = {}
        for number in (signal.SIGINT, signal.SIGTERM):
            # メインスレッド以外では設定できない。テストから呼ぶときに起きる。
            with contextlib.suppress(ValueError):
                previous[number] = signal.signal(number, self._on_signal)
        return previous

    def _restore_signal_handlers(self, previous: dict[int, Any]) -> None:
        for number, handler in previous.items():
            with contextlib.suppress(ValueError):
                signal.signal(number, handler)

    def _on_signal(self, _number: int, _frame: Any) -> None:
        """**2 回目の中断で止めてはいけない。**

        ジョブがまだチェックポイントを書いている最中にロックを落とすと、
        半端な状態が残る（cuFEP が学んだ点）。
        """
        if self._stopping:
            self._second_signal = True
            jsonio.progress("md_stop_again", note="停止処理中。ジョブの書き込みを待つ")
            return
        self._stopping = True
        self._stop_requested_at = time.monotonic()
        jsonio.progress("md_stopping", grace_seconds=STOP_GRACE_SECONDS)

    def _terminate_children(self, running: list[Running]) -> None:
        """走っているジョブに SIGTERM を送る（**プロセスグループごと**）。

        子は `start_new_session=True` で起きているので自分のグループを持つ。
        グループに送るのは、子がさらに起こしたプロセスを残さないため。

        子側は SIGTERM を `SystemExit` に変え、チェックポイントを書いて
        exit 130 で終わる（`runner/md_job.py`）。
        """
        self._signalled_children = True
        for entry in running:
            self._signal_group(entry, signal.SIGTERM)
        jsonio.progress(
            "md_terminating",
            jobs=[entry.job.job_id for entry in running],
            grace_seconds=STOP_GRACE_SECONDS,
        )

    def _grace_expired(self) -> bool:
        if self._stop_requested_at is None:
            return False
        return (time.monotonic() - self._stop_requested_at) > STOP_GRACE_SECONDS

    def _kill_children(self, running: list[Running]) -> None:
        """猶予を過ぎたジョブをプロセスグループごと SIGKILL する。"""
        if self._killed_children:
            return
        self._killed_children = True
        for entry in running:
            self._signal_group(entry, signal.SIGKILL)
        jsonio.progress(
            "md_killed",
            jobs=[entry.job.job_id for entry in running],
            note=f"{STOP_GRACE_SECONDS} 秒の猶予を過ぎたのでプロセスグループを落とした",
        )

    @staticmethod
    def _signal_group(entry: Running, number: int) -> None:
        """子のプロセスグループにシグナルを送る。

        グループが取れなければ（既に死んでいる等）プロセス単体に送る。
        どちらも失敗してよい — 相手が既に居ないだけなので、`_reap` が拾う。
        """
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(entry.process.pid), number)
            return
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            entry.process.send_signal(number)


__all__ = [
    "HEARTBEAT_STALE_SECONDS",
    "STOP_GRACE_SECONDS",
    "JobState",
    "MDJob",
    "Slot",
    "Supervisor",
    "build_slots",
    "needs_running",
]
