"""走っている run に介入する。いまは `cancel` だけ。

`postrun.py` が「終わったものを読み直す面」であるのに対し、ここは
「動いているものに触る面」である。

## なぜ pid ではなくファイルなのか（実測）

最初は run ディレクトリのロック `.kagigata.lock` に書かれた pid へ SIGINT を
送る実装にした。**動かなかった。**

    走っている run のロック: pid 1
    別コンテナから呼んだ cancel: os.getpid() == 1
    → 「自分自身を中断しようとしている」と誤認して拒否

ロックが記録しているのは**コンテナの名前空間の pid** である。別のコンテナから
見るとその番号は別のプロセスを指す（しかも `--user` で走らせるので 1 になりがち）。
これは計画が GPU について指摘した問題と同型である —
「インデックスはホストとコンテナで別の意味を持つ」。対処も同型で、
**両者が共有しているものを媒体にする**。ここでは run ディレクトリそのもの。

`cancel` は `.kagigata.cancel` を置き、スーパーバイザが投入ループの中で
それを見て自分の停止手順に入る（`runner/supervisor.py`）。

## なぜスーパーバイザ自身の手順を使うのか

あちらは「投入を止め → 全ジョブに SIGTERM → 各ジョブが最終状態を書いて軌道を
フラッシュ → 120 秒待って残りをプロセスグループごと SIGKILL → マニフェストを
書いて exit 130」という作法を持っている（計画 §8.2）。**その作法を起動するのが
`cancel` の仕事で、独自に kill してはいけない。** SIGKILL を直接送ると会計外の
フレームが残り、再開が壊れたチェックポイントを完成品と誤認しうる。
"""

from __future__ import annotations

import fcntl
import json
import time
from pathlib import Path
from typing import Any

from ..errors import ExitCode, KagigataError
from ..files import atomic_write_json
from .rundir import LOCK_NAME
from .supervisor import CANCEL_NAME


class CancelError(KagigataError):
    """中断を要求できない。"""

    exit_code = ExitCode.RESOURCE


def is_running(run_dir: str | Path) -> bool:
    """この run を誰かが持っているか。

    **`flock` が取れるかで判定する。** 取れたら誰も持っていない（走っていない）。
    pid の生死では判定できない — コンテナ越しに意味を持たないため。
    """
    lock_path = Path(run_dir) / LOCK_NAME
    if not lock_path.exists():
        return False
    try:
        handle = lock_path.open("a+", encoding="utf-8")
    except OSError:
        return False
    with handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return False


def cancel(run_dir: str | Path) -> dict[str, Any]:
    """走っている run に中断を要求する。

    **待たない**（AI エージェントが呼ぶ CLI なので無言で止まらない）。
    進み具合は `kagigata status --output DIR` で見る。

    走っていなければ目印を置かずに `cancelled: false` を返して正常終了する。
    **冪等にしておくのは**、エージェントが二度呼ぶのは普通で、2 回目が非ゼロで
    落ちると呼び側の分岐が増えるため。
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise CancelError(
            "no_run_dir",
            f"{root} が無い",
            "`kagigata run --output` で作ったディレクトリを渡すこと",
        )

    marker = root / CANCEL_NAME
    if not is_running(root):
        # **走っていないのに目印を置いてはいけない。** 残ると、次に同じ
        # ディレクトリで再開したとき即座に中断される。
        stale = marker.exists()
        marker.unlink(missing_ok=True)
        return {
            "cancelled": False,
            "reason": "この run を持っているプロセスが居ない（既に終わっているか中断済み）",
            "removed_stale_request": stale,
            "run_dir": str(root),
        }

    if (root / LOCK_NAME).read_text(encoding="utf-8").strip().endswith(" postrun"):
        return {"cancelled": False, "reason": "後処理が実行中", "run_dir": str(root)}
    atomic_write_json(marker, {"requested_at": time.time(), "requested_by": "kagigata cancel"})
    return {
        "cancelled": True,
        "request_path": str(marker),
        "run_dir": str(root),
        "note": (
            "スーパーバイザが投入を止め、各ジョブが最終状態を書いて exit 130 で終わる。"
            "待たないので、進み具合は `kagigata status --output DIR` で見ること。"
            "再開は同じコマンドで、完了した MD は再実行しない"
        ),
    }


def clear_cancel_request(run_dir: str | Path) -> bool:
    """中断要求の目印を消す。再開のときに呼ぶ。

    **消さないと、再開した run が即座に中断される。** 目印は run ディレクトリに
    残るので、`run` が始まるときに一度消しておく必要がある。
    """
    marker = Path(run_dir) / CANCEL_NAME
    existed = marker.exists()
    marker.unlink(missing_ok=True)
    return existed


def write_manifest(
    run_dir: Any,
    mode: str,
    input_path: str | Path,
    config: Any,
    plan: Any,
    *,
    snapshot_ids: list[str] | None = None,
) -> Path:
    """run のマニフェストを書く。**書かないと `check_compatible` が何も守らない。**

    実測で踏んだ: `Manifest.save()` がどこからも呼ばれておらず、`manifest.json`
    が存在しなかった。`check_compatible` は読めなければ `None` を返すので、
    **低分子で作った run ディレクトリに PPI の別入力を重ねても黙って通った**。
    計画が警告する「どの行がどの入力から来たのか追えなくなる」状態である。

    作成時刻は既にあるマニフェストから引き継ぐ（再開のたびに作り直さない）。
    """
    from ..seeds import seed_for
    from .manifest import Manifest

    existing = Manifest.load(run_dir.path)
    seeds = {job.job_id: job.seed for job in getattr(plan, "jobs", [])}
    ids = {job.row_id for job in getattr(plan, "jobs", [])}
    for row_id in snapshot_ids or []:
        ids.add(row_id)
        seeds[f"{row_id}/prep_snapshot"] = seed_for(
            config.seed, row_id, 0, 0, stage="prep_snapshot"
        )
    if existing is not None:
        # --rows で未指定の行の記録を落とさない。
        seeds.update(
            {
                key: value
                for key, value in existing.derived_seeds.items()
                if key.partition("/")[0] not in ids
            }
        )
        ids.update(existing.row_ids)
    manifest = Manifest.for_run(
        mode=mode,  # type: ignore[arg-type]
        input_path=input_path,
        config=config.dump(),
        seed=config.seed,
        # **導出した種を全部残す。** 種無しの RNG をどこにも置かない、という
        # 設計判断は「記録されている」ことまで含めて意味を持つ。
        derived_seeds=seeds,
        gpu_uuids=list(getattr(plan, "gpu_uuids", []) or []),
        allowed_busy_gpus=bool(config.resources.allow_busy_gpus),
        row_ids=sorted(ids),
    )
    if existing is not None:
        manifest.created_at = existing.created_at
        manifest.stages = existing.stages
    return manifest.save(run_dir.path)


def cancel_request_age_seconds(run_dir: str | Path) -> float | None:
    """中断要求が置かれてからの秒数。無ければ `None`。`status` が使う。"""
    marker = Path(run_dir) / CANCEL_NAME
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    requested = payload.get("requested_at")
    return None if requested is None else max(0.0, time.time() - float(requested))


__all__ = [
    "CancelError",
    "cancel",
    "cancel_request_age_seconds",
    "clear_cancel_request",
    "is_running",
]
