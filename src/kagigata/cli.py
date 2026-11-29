"""`kagigata` コマンド。

AI エージェントが駆動することを前提にした約束（`docs/protocol.md`）:

- 標準出力は1回の起動につき JSON オブジェクト厳密に1個（`jsonio.emit`）。
  ログ・進捗・エラーはすべて標準エラー出力。
- `--format json` が既定。人間向けの整形は `--format text` でオプトイン。
- 終了コードは `errors.ExitCode` の値で安定。意味で分岐できる。
- 対話的な問い返しを一切しない。破壊的な操作は明示フラグを要求し、フラグが確認。
- `schema` が契約そのものを JSON で出す。散文を読まずに使えるようにする。

click を `standalone_mode=False` で動かし、**例外から終了コードへの対応を自分で持つ**。
click に任せると使用法エラーも内部エラーも 1/2 に丸められ、区別が消える。
"""

from __future__ import annotations

import os
import sys

import click

from . import PROGRAM_NAME, SCHEMA_VERSION, __version__, jsonio
from . import schemas as schema_module
from .envcheck import doctor_report
from .errors import (
    ErrorCode,
    ExitCode,
    KagigataError,
    UsageError,
    emit_error,
    exit_code_for,
)

#: `click.Context` に持たせる共通設定の入れ物のキー。
_SETTINGS = "kagigata_settings"

CONTEXT_SETTINGS = {
    "help_option_names": ["-h", "--help"],
    "max_content_width": 100,
}


class Settings:
    """全サブコマンドで共通の出力設定。"""

    def __init__(self, *, fmt: str, progress: str, debug: bool) -> None:
        self.fmt = fmt
        self.progress = progress
        self.debug = debug


def _settings(ctx: click.Context) -> Settings:
    found = ctx.find_root().meta.get(_SETTINGS)
    if not isinstance(found, Settings):  # 到達しないが、型を狭めるために置く
        raise RuntimeError("共通設定が初期化されていない")
    return found


@click.group(context_settings=CONTEXT_SETTINGS)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["json", "text"]),
    default="json",
    show_default=True,
    help="結果の形式。既定が json なのは主たる利用者が AI エージェントであるため。",
)
@click.option(
    "--progress",
    type=click.Choice(["none", "jsonl", "text"]),
    default="jsonl",
    show_default=True,
    help="進捗の出し方。標準エラー出力に出る。スピナーは使わない。",
)
@click.option("--debug", is_flag=True, help="トレースバックを標準エラー出力に出す。")
@click.option("--no-color", is_flag=True, help="色を使わない（NO_COLOR 環境変数も尊重する）。")
@click.version_option(__version__, "-V", "--version", prog_name=PROGRAM_NAME)
@click.pass_context
def cli(ctx: click.Context, fmt: str, progress: str, debug: bool, no_color: bool) -> None:
    """MD から重要なファーマコフォアとその三次元座標を抽出する。"""
    if no_color or os.environ.get("NO_COLOR"):
        ctx.color = False
    ctx.find_root().meta[_SETTINGS] = Settings(fmt=fmt, progress=progress, debug=debug)
    jsonio.configure_progress(enabled=progress != "none")


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------
@cli.command()
@click.option(
    "--require-cuda",
    is_flag=True,
    help="OpenMM の CUDA が動かないことを失敗とみなす。GPU のあるマシンではこれを付けて使う。",
)
@click.option(
    "--gpu-ids",
    default=None,
    help="CUDA 検査に使う device 番号（例 0,1）。省略すると OpenMM に選ばせる。",
)
@click.option(
    "--work-dir",
    default=".",
    show_default=True,
    help="空き容量を調べる場所。",
)
@click.option(
    "--min-free-gb",
    type=float,
    default=20.0,
    show_default=True,
    help="空き容量の下限（GB）。",
)
@click.pass_context
def doctor(
    ctx: click.Context,
    require_cuda: bool,
    gpu_ids: str | None,
    work_dir: str,
    min_free_gb: float,
) -> None:
    """実行環境を検査する。

    GPU を UUID 付きで一覧し、**OpenMM の CUDA で実際に 10 ステップ積分**して、
    必須モジュールの版数と空き容量を報告する。import が通ることと sm_120 向けの
    カーネルが吐けることは別なので、本当に積分するところが要点。
    """
    settings = _settings(ctx)
    report, ok = doctor_report(
        require_cuda=require_cuda,
        gpu_ids=gpu_ids,
        work_dir=work_dir,
        min_free_gb=min_free_gb,
    )
    # 失敗していても報告は標準出力に出す。AI エージェントが「何が駄目か」を
    # 読めないと次の手を打てない。終了コードで失敗を伝える。
    jsonio.emit(jsonio.ok(report), fmt=settings.fmt)
    if not ok:
        raise SystemExit(ExitCode.ENVIRONMENT)


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------
@cli.command(name="schema")
@click.argument("name", required=False)
@click.option("--list", "list_only", is_flag=True, help="出せるスキーマの名前を一覧する。")
@click.pass_context
def schema_command(ctx: click.Context, name: str | None, list_only: bool) -> None:
    """契約そのものを JSON Schema で出す。

    AI エージェントがドキュメントを読まずに入出力の形を知れるようにするためのもの。
    `schema cli` はコマンド木を click から生成するので、実装とずれ得ない。
    """
    settings = _settings(ctx)
    if list_only or name in (None, "list"):
        jsonio.emit(
            jsonio.ok({"schemas": schema_module.available(), "schema_version": SCHEMA_VERSION}),
            fmt=settings.fmt,
        )
        return
    assert name is not None  # list_only で返っているので、ここでは必ず名前がある
    try:
        payload = schema_module.get(name, root=cli)
    except KeyError:
        raise UsageError(
            ErrorCode.UNKNOWN_SCHEMA,
            f"{name!r} というスキーマは無い",
            f"`{PROGRAM_NAME} schema --list` が出す名前の中から選ぶこと",
            details={"available": schema_module.available()},
        ) from None
    jsonio.emit(jsonio.ok({"name": name, "schema": payload}), fmt=settings.fmt)


# --------------------------------------------------------------------------
# version（--version とは別に、機械可読な形で版を出す口）
# --------------------------------------------------------------------------
@cli.command(name="version")
@click.pass_context
def version_command(ctx: click.Context) -> None:
    """版を機械可読に出す。"""
    settings = _settings(ctx)
    jsonio.emit(
        jsonio.ok(
            {
                "program": PROGRAM_NAME,
                "version": __version__,
                "python": sys.version.split()[0],
            }
        ),
        fmt=settings.fmt,
    )


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """`kagigata` の入口。終了コードを返す（`sys.exit` はしない）。

    click の `standalone_mode=False` にしているので、例外から終了コードへの対応を
    ここで持つ。これが「終了コードが意味で分岐できる」という約束の実装箇所。
    """
    args = sys.argv[1:] if argv is None else argv
    try:
        cli.main(args=args, prog_name=PROGRAM_NAME, standalone_mode=False)
    except KagigataError as error:
        emit_error(error)
        if _debug_requested(args):
            import traceback

            traceback.print_exc(file=sys.stderr)
        return int(exit_code_for(error))
    except click.UsageError as error:
        emit_error(
            UsageError(
                ErrorCode.INVALID_ARGUMENT,
                error.format_message(),
                f"`{PROGRAM_NAME} --help` で使い方を確かめること",
            )
        )
        return int(ExitCode.USAGE)
    except click.exceptions.Exit as error:  # --help / --version
        return int(error.exit_code)
    except click.Abort:
        return int(ExitCode.INTERRUPTED)
    except KeyboardInterrupt:
        return int(ExitCode.INTERRUPTED)
    except SystemExit as error:
        code = error.code
        return int(code) if isinstance(code, int) else int(ExitCode.FAILURE)
    except jsonio.AlreadyEmitted as error:
        # 設計の崩れ。標準出力はもう使えないので標準エラー出力だけで伝える。
        emit_error(
            UsageError(
                ErrorCode.UNEXPECTED,
                str(error),
                "呼び出し側の不具合。issue として報告すること",
            )
        )
        return int(ExitCode.FAILURE)
    except Exception as error:
        emit_error(
            UsageError(
                ErrorCode.UNEXPECTED,
                f"{type(error).__name__}: {error}",
                "--debug を付けて再実行し、トレースバックを添えて報告すること",
            )
        )
        if _debug_requested(args):
            import traceback

            traceback.print_exc(file=sys.stderr)
        return int(ExitCode.FAILURE)
    return int(ExitCode.OK)


def _debug_requested(args: list[str]) -> bool:
    return "--debug" in args


# `[project.scripts]` の `kagigata = "kagigata.cli:main"` は、console_scripts の
# 既定のラッパが `sys.exit(main())` を呼ぶので、int を返すだけでよい。
if __name__ == "__main__":
    raise SystemExit(main())
