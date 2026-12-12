"""失敗の分類。**「クラッシュ」と「科学的に空」を区別する。**

計画 §5 が専用終了コードを置いた理由がこれである —「**AI 呼び出し側が
「クラッシュ」と「科学的に空」を区別できる必要がある**」。

実測で踏んだ症状: GPU が固まって MD が落ちたのに `no_stable_pose` と報告された。
barnase–barstar は**剛直界面の陽性対照**なので、エージェントがあの結果を読めば
「安定な複合体を作らない」と結論する — 真実の逆である。

`runner/pipeline.py` が 600 行の上限に当たったときの継ぎ目。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import ErrorCode, KagigataError
from ..inputs.rows import PpiRow, SmallMoleculeRow, SnapshotRow

Row = SmallMoleculeRow | PpiRow | SnapshotRow


class PipelineError(KagigataError):
    """ステージの接続で止まった。"""


#: ジョブのログに出たら「環境の失敗」と見なす文字列。
#:
#: **全部実測で踏んだ。** barnase の検証中に GPU 7 が使用率 100%・メモリ 0 MiB・
#: プロセス 0 で固まり（`PROGRESS.md` が記録している Xid 後の症状）、
#: cuPotential のカーネルが `unspecified launch failure` で落ちた。
CUDA_FAILURE_SIGNATURES = (
    "unspecified launch failure",
    "CUDA_ERROR_LAUNCH_FAILED",
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "does not support all required kernels",
    "CUDA error",
    "cuStreamSynchronize",
    "no CUDA-capable device",
)


def log_has_cuda_failure(path: Any, limit: int = 20000) -> bool:
    """ジョブのログの末尾に CUDA の失敗の署名があるか。

    **スーパーバイザがバックエンドを切り替える判断に使う。** 分類と同じ署名を
    引くので、「落ち方の判定」が 1 か所で済む。
    """
    try:
        text = Path(str(path)).read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return False
    return any(signature in text for signature in CUDA_FAILURE_SIGNATURES)


def _no_inputs_error(row: Row, md_summary: dict[str, Any]) -> PipelineError:
    """解析できる軌道が無いときのエラー。**理由で分類する。**

    計画 §5 が要求しているのはこれである —「全ポーズ棄却時は専用終了コードで
    『安定ポーズなし』を返す。**AI 呼び出し側が「クラッシュ」と「科学的に空」を
    区別できる必要がある**」。

    **実測で踏んだ症状。** GPU が固まって MD が落ちたのに `no_stable_pose` と
    報告された。barnase–barstar は**剛直界面の陽性対照**なので、エージェントが
    読めば「安定な複合体を作らない」と結論する — 真実の逆である。

    したがって:

    - ジョブが CUDA / ドライバの失敗で落ちた → **環境の失敗**（科学的結論ではない）
    - 中断されている → 再開できる（科学的結論ではない）
    - ジョブは完走したが解析できる軌道が無い → **ここで初めて** `no_stable_pose`
    """
    failed = list(md_summary.get("failed") or [])
    n_done = int(md_summary.get("n_done") or 0)
    n_interrupted = int(md_summary.get("n_interrupted") or 0)
    counts = f"（完了 {n_done} / 失敗 {md_summary.get('n_failed')} / 中断 {n_interrupted}）"

    cuda_hits: list[str] = []
    for entry in failed:
        tail = _job_log_tail(entry)
        for signature in CUDA_FAILURE_SIGNATURES:
            if signature in tail:
                cuda_hits.append(f"{entry.get('job_id')}: {signature}")
                break
    if cuda_hits:
        return PipelineError(
            ErrorCode.CUDA_PLATFORM_UNAVAILABLE,
            f"{row.row_id}: MD が CUDA の失敗で落ちた{counts}。"
            f"**これは科学的な結論ではない** — {'; '.join(cuda_hits[:3])}",
            "GPU が壊れている疑いがある。`kagigata doctor --require-cuda` で"
            "実際に積分できるかを確かめ、別の GPU を `--gpu-ids` に指定して再実行すること"
            "（使用率 100% かつメモリ 0 MiB かつプロセス 0 は、固まった GPU の症状）",
            details={"md": md_summary, "cuda_failures": cuda_hits},
        )

    if n_interrupted:
        return PipelineError(
            ErrorCode.RESUME_STATE_MISSING,
            f"{row.row_id}: 解析できる MD が無く、{n_interrupted} 本が中断されている"
            f"{counts}。**これは科学的な結論ではない**",
            "同じコマンドで再開すること（完了した MD は再実行しない）",
            details={"md": md_summary},
        )

    if failed:
        return PipelineError(
            ErrorCode.MD_FAILED,
            f"{row.row_id}: MD が全部失敗した{counts}。**これは科学的な結論ではない**",
            "ジョブのログ（`kagigata status --output DIR` が場所を返す）を見ること",
            details={"md": md_summary},
        )

    # ここまで来たら、ジョブは完走したのに解析できる軌道が無い。**科学的に空**。
    return PipelineError(
        ErrorCode.NO_STABLE_POSE,
        f"{row.row_id}: MD は完走したが、解析できる軌道が 1 本も無い{counts}。"
        "軌道が書かれていないか、捨てられている",
        "`kagigata status --output DIR` でジョブの状態を見ること。"
        "`gc --level results` で軌道を捨てていないかも確かめること",
        details={"md": md_summary},
    )


def _job_log_tail(entry: dict[str, Any], limit: int = 4000) -> str:
    """失敗したジョブのログの末尾。分類の根拠にする。"""
    path = entry.get("log")
    if not path:
        return ""
    try:
        text = Path(str(path)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]
