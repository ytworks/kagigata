"""run ディレクトリとロック。

ロックを掛けるのは、**2つの run が1つのディレクトリに書くのを防ぐ**ため。
片方が書いたマニフェストをもう片方が上書きすると、どちらの状態も信じられなくなる。
`flock` は所有プロセスが死んだら自動で外れるので、`kill -9` のあとに手で消す
必要が無い（lock ファイルを自分で管理すると、そこが詰まる）。

ディレクトリの構成は計画どおり:

    <out>/
      manifest.json  resolved_config.yaml  kagigata.log  .kagigata.lock
      pharmacophores.csv  provenance.json
      inputs/validation_report.json
      rows/<ID>/
        prep/  dock/  md/pose_<p>/rep_<r>/  analysis/  exports/
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import TracebackType
from typing import IO, Any

import yaml

from ..config.schema import Config
from ..errors import ErrorCode, RunDirConflict
from ..files import atomic_write
from ..inputs.rows import Mode
from .manifest import Manifest

LOCK_NAME = ".kagigata.lock"
CONFIG_NAME = "resolved_config.yaml"
LOG_NAME = "kagigata.log"
PLAN_NAME = "plan.json"
RESULT_CSV = "pharmacophores.csv"
PROVENANCE = "provenance.json"


@dataclass
class RunDir:
    """run ディレクトリ1つ。ロックは `with` で持つ。"""

    path: Path
    _handle: IO[str] | None = None
    postrun: bool = False

    # -- 場所 -------------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.path / Manifest.FILENAME

    @property
    def config_path(self) -> Path:
        return self.path / CONFIG_NAME

    @property
    def log_path(self) -> Path:
        return self.path / LOG_NAME

    @property
    def plan_path(self) -> Path:
        return self.path / PLAN_NAME

    @property
    def result_csv(self) -> Path:
        return self.path / RESULT_CSV

    @property
    def provenance_path(self) -> Path:
        return self.path / PROVENANCE

    @property
    def inputs_dir(self) -> Path:
        return self.path / "inputs"

    def row_dir(self, row_id: str) -> Path:
        return self.path / "rows" / row_id

    def md_dir(self, row_id: str, pose: int, replica: int) -> Path:
        return self.row_dir(row_id) / "md" / f"pose_{pose}" / f"rep_{replica}"

    # -- 作成と確認 -------------------------------------------------------
    @classmethod
    def create(cls, path: str | Path) -> RunDir:
        """ディレクトリ自体だけを作る。中の骨組みは `prepare()` で作る。

        分けてあるのは `--dry-run` のため。見積りを出すだけの呼び出しが run の状態を
        作ってしまってはいけない（ロックと plan.json だけに留める）。
        """
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        return cls(path=directory)

    def prepare(self) -> None:
        """実際に走らせるときの骨組みを作る。"""
        self.inputs_dir.mkdir(parents=True, exist_ok=True)
        (self.path / "rows").mkdir(parents=True, exist_ok=True)

    def check_compatible(self, mode: Mode, input_path: str | Path) -> Manifest | None:
        """既にあるマニフェストが、今回の指定と噛み合うか。

        噛み合わないなら拒否する。モードや入力が違う run を同じディレクトリに重ねると、
        どの行がどの入力から来たのか追えなくなる。
        """
        manifest = Manifest.load(self.path)
        if manifest is None:
            return None
        if manifest.mode != mode:
            raise RunDirConflict(
                ErrorCode.MANIFEST_MISMATCH,
                f"この run ディレクトリは --mode {manifest.mode} で作られている（今回は {mode}）",
                "別の出力先を指定するか、既存のディレクトリを片付けること",
                locus={"dir": str(self.path)},
            )
        wanted = str(Path(input_path).resolve())
        if manifest.input_path and manifest.input_path != wanted:
            raise RunDirConflict(
                ErrorCode.MANIFEST_MISMATCH,
                f"この run ディレクトリは別の入力で作られている: {manifest.input_path}",
                "別の出力先を指定すること（入力を混ぜると行の出自が追えなくなる）",
                locus={"dir": str(self.path)},
            )

        # **パスが同じでも中身が変わっていたら拒否する。**
        #
        # レビュー指摘 [P1]: 同じパスの CSV の内容を差し替えて sha が変わっても
        # 通っていた。同じ行 ID で SMILES や参照 PDB を更新すると、**以前の系・
        # 軌道を再利用したまま、新しい入力の manifest で結果を説明し得る**。
        # どの行がどの入力から来たのか追えなくなるという、まさに避けたい状態。
        #
        # 行単位で何が変わったかはここでは分からないので、別の出力先を要求する
        # （部分的な再計算は `--force-rerun` が担う）。
        if manifest.input_sha256:
            from ..files import sha256_of

            try:
                actual = sha256_of(input_path)
            except OSError:
                actual = ""
            if actual != manifest.input_sha256:
                raise RunDirConflict(
                    ErrorCode.MANIFEST_MISMATCH,
                    f"入力 {wanted} の中身が変わっている"
                    f"（記録 {manifest.input_sha256[:12]}… / 現在 {actual[:12]}…）。"
                    "以前の系と軌道を再利用したまま新しい入力の結果として"
                    "説明することになる",
                    # **`--force-rerun` を案内しない**（レビュー指摘 12 巡目 [P3]）。
                    # この検査は `check_compatible` の中で走り、`force_rerun` を
                    # 受け取りもしないので、**どのステージを指定しても直らない**。
                    # 実測で `--force-rerun md` は snapshot に無く終了コード 2、
                    # 在る `prep_snapshot` を指定しても同じ `manifest_mismatch` で
                    # 止まった。実行できないコマンドを案内するのは、案内が無いより
                    # 悪い。実際に通る 2 つの手順を出す。
                    "直し方は 2 つある: (1) 変更後の入力を**新しい出力先**で走らせる（`--output` に別のディレクトリを渡す）。(2) 入力を**元に戻して**この出力先を使い続ける。**`--force-rerun` では直らない** — あれはステージの選択で、入力の同一性の検査はその前に走る",
                    locus={"dir": str(self.path), "input": wanted},
                )
        return manifest

    def write_resolved_config(self, config: Config) -> Path:
        """実際に使った設定を残す。**既定値も含めて全部**書く。

        既定値を省くと、後から既定値が変わったときに何が使われたか分からなくなる。
        """
        with atomic_write(self.config_path) as handle:
            yaml.safe_dump(
                config.dump(), handle, allow_unicode=True, sort_keys=True, default_flow_style=False
            )
        return self.config_path

    # -- ロック -----------------------------------------------------------
    def acquire(self) -> None:
        """排他ロックを取る。取れなければ拒否する（待たない）。

        待たないのは、AI エージェントが呼ぶ CLI だから。無言で止まるより、
        誰が持っているかを言って落ちるほうが次の手を打てる。
        """
        self.path.mkdir(parents=True, exist_ok=True)
        # **"w" で開いてはいけない。** flock を取る前にファイルを切り捨ててしまい、
        # 先行プロセスが書いた pid が消えて「誰が持っているか」を言えなくなる。
        # "a+" は切り捨てないので、ロックを取ったあとで中身を入れ替える。
        handle = (self.path / LOCK_NAME).open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            holder = _read_holder(self.path / LOCK_NAME)
            handle.close()
            raise RunDirConflict(
                ErrorCode.RUNDIR_LOCKED,
                f"{self.path} は他の run が使っている{holder}",
                "その run が終わるのを待つか、別の出力先を指定すること",
                locus={"dir": str(self.path)},
            ) from None
        handle.seek(0)
        handle.truncate()
        role = " postrun" if self.postrun else ""
        handle.write(f"{os.getpid()}{role}\n")
        handle.flush()
        self._handle = handle

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> RunDir:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


def _read_holder(lock_path: Path) -> str:
    """ロックを持っている pid を読む。読めなければ空文字。"""
    try:
        pid = lock_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return f"（pid {pid}）" if pid else ""


def exclusive_postrun(operation: Callable[..., Any]) -> Callable[..., Any]:
    """公開の後処理だけがロックを取る。run 内から呼ぶ処理では取り直さない。"""

    @wraps(operation)
    def locked(run_dir: str | Path, *args: Any, **kwargs: Any) -> Any:
        from .retention import PostRunError

        root = Path(run_dir)
        if not root.is_dir():
            raise PostRunError(
                "no_run_dir", f"{root} が無い", "既存の run ディレクトリを指定すること"
            )
        with RunDir(root, postrun=True):
            return operation(root, *args, **kwargs)

    return locked


__all__ = [
    "CONFIG_NAME",
    "LOCK_NAME",
    "LOG_NAME",
    "PLAN_NAME",
    "PROVENANCE",
    "RESULT_CSV",
    "RunDir",
]
