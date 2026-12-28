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

from collections.abc import Callable, Sequence
from typing import Any

from .. import jsonio
from ..errors import EmptyResult, ErrorCode, ExitCode, Interrupted, KagigataError
from .rundir import RunDir


def collect_rows(
    rows: Sequence[Any],
    *,
    mode: str,
    run_dir: RunDir,
    gpu_uuids: list[str],
    run_one: Callable[[Any], dict[str, Any]],
    should_stop: Callable[[], bool] | None = None,
) -> tuple[dict[str, Any], ExitCode]:
    """全行を通す。**部分失敗でも形は変えない。**

    返すのは (payload, 終了コード)。`ExitCode.PARTIAL` は「一部完了・一部失敗で、
    結果は書かれた」の意味で、`FAILURE` は全滅。

    中断を最優先する。全行とも科学的に空なら 7 で、計算の失敗とは区別する。
    """
    done: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    interrupted = False
    n_empty = 0
    for row in rows:
        try:
            if interrupted or (should_stop is not None and should_stop()):
                raise Interrupted(
                    "interrupted",
                    "中断の要求があり投入しなかった",
                    "強制再実行の指定を外し、同じ出力先で再開すること",
                )
            jsonio.progress("row_start", row=row.row_id, mode=mode)
            result = run_one(row)
            if result.get("n_ranked") == 0:
                raise EmptyResult(
                    ErrorCode.NO_INTERACTIONS,
                    "相互作用が 1 件も得られなかった",
                    "対象の鎖・残基範囲と入力構造を確かめること",
                    details={"outputs": result.get("outputs", {})},
                )
            done.append(result)
        except KeyboardInterrupt:
            interrupted = True
            failed.append(
                {
                    "row_id": row.row_id,
                    "code": "interrupted",
                    "message": "処理を中断した",
                    "hint": "同じ出力先で再開すること",
                }
            )
        except KagigataError as error:
            # **`to_payload()` は中身をそのまま返す**（`{"error": ...}` では包まない）。
            # 一度ここで `["error"]` を取ろうとして `KeyError` を出し、
            # **本当の失敗を隠した**。エラーの報告が落ちるのは最悪の壊れ方なので、
            # 以後ここは素直に展開する。
            failed.append({"row_id": row.row_id, **error.to_payload()})
            interrupted |= error.exit_code == ExitCode.INTERRUPTED
            n_empty += int(
                error.exit_code == ExitCode.EMPTY or error.code == ErrorCode.NO_STABLE_POSE
            )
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
    if interrupted:
        return payload, ExitCode.INTERRUPTED
    if failed and done:
        return payload, ExitCode.PARTIAL
    if failed and len(failed) == n_empty:
        return payload, ExitCode.EMPTY
    if failed:
        return payload, ExitCode.FAILURE
    return payload, ExitCode.OK


__all__ = ["collect_rows"]
