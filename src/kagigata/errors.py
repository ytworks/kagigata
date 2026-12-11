"""終了コードと、機械が読めるエラー出力。

規約（`docs/protocol.md`）:

- 標準出力は機械が読む結果ドキュメント（`jsonio.emit` が1個だけ書く）。
  エラー・ログ・進捗は標準エラー出力。
- エラーは標準エラー出力に **1行の JSON** で出す。`code` / `message` / `hint` を
  必ず持ち、入力に紐づくエラーなら `locus`（file / row / column）も持つ。
- `hint` には「次に取るべき操作」を1文で書く。空文字は許さない。ankyra の規約で、
  「対処法を書けないエラーは AI エージェントにとって使えない」という理由による。

終了コードの番号について。計画では入力検証を 3、部分成功を 5 としていたが、
**ankyra が既に PARTIAL=3 / ENVIRONMENT=4 を使っている**ため、そちらに合わせた。
同じ番号が2つの兄弟ツールで別の意味を持つのは、両方を叩く AI エージェントにとって
最も困る。計画が重視した「入力エラー / 部分成功 / 全滅の三者を区別できること」は
ankyra の番号でも USAGE=2 / PARTIAL=3 / FAILURE=1 で満たされているので、
番号を振り直さず、kagigata 固有の失敗モードだけを 5 以降に**追加**する。
"""

from __future__ import annotations

import json
import sys
from enum import IntEnum
from typing import IO, Any, Final


class ExitCode(IntEnum):
    """終了コード。値を変えてはいけない（AI エージェントが分岐に使う）。"""

    OK = 0
    """全件成功。"""

    FAILURE = 1
    """想定外の失敗、または全件失敗。"""

    USAGE = 2
    """引数の誤り、または入力ファイルの内容の誤り。利用者が直せるもの。
    このコードで終わったとき、計算は一切行われておらず、何も書かれていない。"""

    PARTIAL = 3
    """一部の対象が失敗した。残りは成功し、結果は出力済み。
    JSON の形は全件成功時と同一で、`n_failed` と `failed` を読んで判断する。"""

    ENVIRONMENT = 4
    """実行環境の不足（GPU が無い、エンジンが無い、OpenMM の CUDA が動かない など）。"""

    RESOURCE = 5
    """資源の拒否。ディスクの空きが閾値を下回る、要求した GPU が他ジョブに使われている。
    ENVIRONMENT と分けているのは、こちらは時間を置けば解消し得るため。"""

    CONFLICT = 6
    """run ディレクトリの衝突。ロックが保持されている、設定がマニフェストと矛盾する。"""

    EMPTY = 7
    """科学的に空。ドッキングがポーズを 1 つも返さなかった、相互作用が 1 件も出なかった。
    クラッシュではないので 1 と分けている。AI エージェントが
    「壊れた」と「結果が無いという結果」を区別できる必要がある。"""

    INTERRUPTED = 130
    """中断された。チェックポイントは取れており、同じコマンドで再開できる。
    130 は SIGINT に対する慣例（128 + 2）。"""


class ErrorCode:
    """`code` フィールドに入る安定した識別子。

    文字列リテラルを散らさずここに集める。AI エージェントがこの値で分岐するので、
    既存の値を変えない（追加はよい）。
    """

    # -- 引数・設定 ---------------------------------------------------------
    INVALID_ARGUMENT: Final = "invalid_argument"
    CONFLICTING_ARGUMENTS: Final = "conflicting_arguments"
    MISSING_ARGUMENT: Final = "missing_argument"
    INVALID_CONFIG_FILE: Final = "invalid_config_file"
    UNKNOWN_SCHEMA: Final = "unknown_schema"

    # -- 入力ファイル -------------------------------------------------------
    INPUT_NOT_FOUND: Final = "input_not_found"
    INVALID_INPUT_CSV: Final = "invalid_input_csv"
    INPUT_ROW_INVALID: Final = "input_row_invalid"
    MODE_MISMATCH: Final = "mode_mismatch"
    INVALID_RECEPTOR: Final = "invalid_receptor"
    INVALID_SMILES: Final = "invalid_smiles"
    #: 配置済み配位子の SDF が読めない・分子が 1 つでない・3D でない・座標が壊れている。
    #: **`INVALID_SMILES` と分けてある** — SDF には名前が合わず、AI エージェントは
    #: このコードで分岐するので、直し方が違うものを同じ名前にしてはいけない。
    INVALID_LIGAND_SDF: Final = "invalid_ligand_sdf"
    INVALID_BOX: Final = "invalid_box"
    INVALID_CHAINS: Final = "invalid_chains"
    NO_INTERFACE: Final = "no_interface"

    # -- 実行環境 -----------------------------------------------------------
    DEPENDENCY_NOT_FOUND: Final = "dependency_not_found"
    ENGINE_NOT_FOUND: Final = "engine_not_found"
    NO_GPU: Final = "no_gpu"
    CUDA_PLATFORM_UNAVAILABLE: Final = "cuda_platform_unavailable"
    WORKDIR_NOT_WRITABLE: Final = "workdir_not_writable"

    # -- 資源 ---------------------------------------------------------------
    GPU_BUSY: Final = "gpu_busy"
    GPU_LOCKED: Final = "gpu_locked"
    DISK_SPACE_LOW: Final = "disk_space_low"
    DISK_BUDGET_EXCEEDED: Final = "disk_budget_exceeded"
    CPU_BUDGET_EXCEEDED: Final = "cpu_budget_exceeded"

    # -- 実行 ---------------------------------------------------------------
    LIGAND_PREPARATION_FAILED: Final = "ligand_preparation_failed"
    RECEPTOR_PREPARATION_FAILED: Final = "receptor_preparation_failed"
    DOCKING_FAILED: Final = "docking_failed"
    SYSTEM_BUILD_FAILED: Final = "system_build_failed"
    MD_FAILED: Final = "md_failed"
    OUT_OF_MEMORY: Final = "out_of_memory"
    FINGERPRINT_FAILED: Final = "fingerprint_failed"

    # -- 科学的に空・品質 ---------------------------------------------------
    NO_STABLE_POSE: Final = "no_stable_pose"
    NO_INTERACTIONS: Final = "no_interactions"
    REFERENCE_FRAME_UNRELIABLE: Final = "reference_frame_unreliable"

    # -- run ディレクトリ・再開 ---------------------------------------------
    RUNDIR_LOCKED: Final = "rundir_locked"
    MANIFEST_MISMATCH: Final = "manifest_mismatch"
    RESUME_STATE_MISSING: Final = "resume_state_missing"

    #: まだ実装されていない呼び出し。再試行しても変わらないことを伝えるために、
    #: 「想定外の失敗」(UNEXPECTED) と分けている。
    NOT_IMPLEMENTED: Final = "not_implemented"

    UNEXPECTED: Final = "unexpected"


class KagigataError(Exception):
    """機械が読める形に落とせる例外。

    `hint` は必須である。「次に何をすればよいか」を書けないエラーは AI エージェント
    にとって使えないため、空文字を禁止する（ankyra の規約）。
    """

    exit_code: ExitCode = ExitCode.FAILURE

    def __init__(
        self,
        code: str,
        message: str,
        hint: str,
        *,
        locus: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if not hint.strip():
            raise ValueError(f"hint は必須（code={code!r}）: 次に取るべき操作を1文で書くこと")
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.locus = locus
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        """標準エラー出力に出す1行 JSON の中身。"""
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
        }
        if self.locus:
            payload["locus"] = self.locus
        if self.details:
            payload["details"] = self.details
        return payload


class UsageError(KagigataError):
    """引数の誤り。終了コード 2。"""

    exit_code = ExitCode.USAGE


class InputError(KagigataError):
    """入力ファイルの内容がおかしい。終了コード 2（利用者が直せるもの）。

    このエラーで終わるときは**何も書いていない**こと。単体テストでそれを検査する。
    """

    exit_code = ExitCode.USAGE


class EnvironmentNotReady(KagigataError):
    """実行環境の不足。終了コード 4。

    組み込みの `EnvironmentError`（= `OSError`）と衝突しない名前にしている。
    """

    exit_code = ExitCode.ENVIRONMENT


class ResourceRefused(KagigataError):
    """資源の拒否（GPU が使用中、ディスク不足）。終了コード 5。"""

    exit_code = ExitCode.RESOURCE


class RunDirConflict(KagigataError):
    """run ディレクトリの衝突。終了コード 6。"""

    exit_code = ExitCode.CONFLICT


class PartialFailure(KagigataError):
    """一部の対象が失敗した。終了コード 3。結果は既に出力済みであること。"""

    exit_code = ExitCode.PARTIAL


class EmptyResult(KagigataError):
    """科学的に空（安定ポーズなし、相互作用なし）。終了コード 7。"""

    exit_code = ExitCode.EMPTY


class Interrupted(KagigataError):
    """中断された。終了コード 130。チェックポイントは取れている。"""

    exit_code = ExitCode.INTERRUPTED


def emit_error(error: KagigataError, stream: IO[str] | None = None) -> None:
    """エラーを標準エラー出力に1行の JSON で書く。

    `ensure_ascii=False` にして日本語のメッセージをそのまま読めるようにし、
    改行を1個だけ付ける（1行1件であることを守る）。
    """
    target = stream if stream is not None else sys.stderr
    target.write(json.dumps(error.to_payload(), ensure_ascii=False, sort_keys=True) + "\n")
    target.flush()


def exit_code_for(error: BaseException) -> ExitCode:
    """例外から終了コードを決める。"""
    if isinstance(error, KagigataError):
        return error.exit_code
    if isinstance(error, KeyboardInterrupt):
        return ExitCode.INTERRUPTED
    return ExitCode.FAILURE


__all__ = [
    "EmptyResult",
    "EnvironmentNotReady",
    "ErrorCode",
    "ExitCode",
    "InputError",
    "Interrupted",
    "KagigataError",
    "PartialFailure",
    "ResourceRefused",
    "RunDirConflict",
    "UsageError",
    "emit_error",
    "exit_code_for",
]
