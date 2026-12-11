"""行ループ。**成果物の形を 1 か所で決める。**

MD を流す run とスナップショットの run は、やる仕事が全く違う（GPU プールと
供給者が居るか、秒で終わるか）。しかし**呼び手にとっては同じ形で返らなければ
ならない** — このツールは AI エージェントが駆動する前提で、1 回の起動につき
JSON オブジェクト厳密に 1 個を出し、`ExitCode.PARTIAL` と `FAILURE` を区別できる
ことが最も要る性質である（計画 §10）。

その形を 2 か所に書くと、片方だけに鍵が増える・片方だけ部分失敗の規則が違う、
という形で静かにずれる。**構造で揃える**ために、ループと payload をここに置いて
両方から呼ぶ。違うのは `run_one` に渡す関数だけである。
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from .. import jsonio
from ..errors import ErrorCode, ExitCode, KagigataError
from .rundir import RunDir


def collect_rows(
    rows: Sequence[Any],
    *,
    mode: str,
    run_dir: RunDir,
    gpu_uuids: list[str],
    run_one: Callable[[Any], dict[str, Any]],
    max_runtime_s: float | None = None,
    on_timeout: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], ExitCode]:
    """全行を通す。**部分失敗でも形は変えない。**

    返すのは (payload, 終了コード)。`ExitCode.PARTIAL` は「一部完了・一部失敗で、
    結果は書かれた」の意味で、`FAILURE` は全滅。

    `on_timeout` は時間上限に達したときに 1 回だけ呼ぶ（MD では走っている
    ジョブに中断を要求する。スナップショットには投入するものが無いので渡さない）。
    """
    done: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    timed_out = False

    started = time.monotonic()
    for row in rows:
        # **時間上限。** 超えたら中断を要求する（独自に止めない。走っている
        # ジョブに最終状態を書かせる）。
        if max_runtime_s is not None and time.monotonic() - started > max_runtime_s:
            if not timed_out:
                timed_out = True
                if on_timeout is not None:
                    on_timeout()
                jsonio.progress(
                    "max_runtime_reached",
                    elapsed_s=round(time.monotonic() - started, 1),
                    limit_s=max_runtime_s,
                )
            failed.append(
                {
                    "row_id": row.row_id,
                    "code": ErrorCode.UNEXPECTED,
                    "message": f"--max-runtime {max_runtime_s} 秒を超えたので投入しなかった",
                    "hint": "同じコマンドで再開できる（完了した MD は再実行しない）",
                }
            )
            continue
        jsonio.progress("row_start", row=row.row_id, mode=mode)
        try:
            done.append(run_one(row))
        except KagigataError as error:
            # **`to_payload()` は中身をそのまま返す**（`{"error": ...}` では包まない）。
            # 一度ここで `["error"]` を取ろうとして `KeyError` を出し、
            # **本当の失敗を隠した**。エラーの報告が落ちるのは最悪の壊れ方なので、
            # 以後ここは素直に展開する。
            failed.append({"row_id": row.row_id, **error.to_payload()})
            jsonio.progress("row_failed", row=row.row_id, code=error.code)
        except Exception as error:
            failed.append(
                {
                    "row_id": row.row_id,
                    "code": ErrorCode.UNEXPECTED,
                    "message": f"{type(error).__name__}: {error}",
                    "hint": "--debug を付けて再実行し、トレースバックを添えて報告すること",
                }
            )
            jsonio.progress("row_failed", row=row.row_id, code=ErrorCode.UNEXPECTED)

    payload = {
        "mode": mode,
        "run_dir": str(run_dir.path),
        "n_rows": len(rows),
        "n_done": len(done),
        "n_failed": len(failed),
        "rows": done,
        "failed": failed,
        "gpu_uuids": list(gpu_uuids),
    }
    if failed and done:
        return payload, ExitCode.PARTIAL
    if failed:
        return payload, ExitCode.FAILURE
    return payload, ExitCode.OK


__all__ = ["collect_rows"]
