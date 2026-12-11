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
import time
from typing import Any, cast

import click

from . import PROGRAM_NAME, SCHEMA_VERSION, __version__, jsonio
from . import cli_postrun as _postrun
from . import cli_stage as _stage
from . import schemas as schema_module
from .cli_support import CONTEXT_SETTINGS, SETTINGS_KEY, Settings, settings_of
from .config.load import load_config
from .envcheck import doctor_report
from .errors import (
    ErrorCode,
    ExitCode,
    KagigataError,
    UsageError,
    emit_error,
    exit_code_for,
)
from .files import atomic_write_json
from .gpu import resolve_pool
from .inputs import validate_file
from .inputs.rows import Mode
from .runner import RunDir, build_plan
from .runner.control import clear_cancel_request, write_manifest
from .runner.plan import check_no_override_conflict
from .runner.postrun import GC_LEVELS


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
    ctx.find_root().meta[SETTINGS_KEY] = Settings(fmt=fmt, progress=progress, debug=debug)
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
    settings = settings_of(ctx)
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
# validate
# --------------------------------------------------------------------------
@cli.command()
@click.option(
    "--mode",
    type=click.Choice(["small-molecule", "ppi", "snapshot"]),
    required=True,
    help="入力の種類。必須。ヘッダからの自動判定はしない（惜しい間違いに不可解なエラーを出すため）。"
    "snapshot は MD を流さず、投入した構造 1 つを解析する。",
)
@click.option("--input", "input_path", required=True, help="入力 CSV。")
@click.option("--config", "config_path", default=None, help="設定 YAML。省くと既定値。")
@click.option(
    "--gpu-ids", default=None, help="使う GPU（例 6,7）。検証では使わないが設定の整合を見る。"
)
@click.option("--check-disk", is_flag=True, help="見積りディスク量が空きに収まるかも見る。")
@click.option("--strict", is_flag=True, help="警告も失敗として扱う。")
@click.pass_context
def validate(
    ctx: click.Context,
    mode: str,
    input_path: str,
    config_path: str | None,
    gpu_ids: str | None,
    check_disk: bool,
    strict: bool,
) -> None:
    """入力 CSV を検査する。**計算は一切せず、何も書かない。**

    全ての問題を1パスでまとめて報告する。最初の誤りで止めると、直して走らせ直すのを
    何度も繰り返させることになる。問題があれば終了コード 2 で終わる。
    """
    settings = settings_of(ctx)
    overrides: dict[str, Any] = {}
    if gpu_ids:
        overrides["resources"] = {"gpu_ids": gpu_ids}
    config = load_config(config_path, overrides)

    report = validate_file(
        input_path,
        cast("Mode", mode),
        config,
        strict=strict,
        check_disk=check_disk,
    )
    jsonio.emit(jsonio.ok(report.to_payload()), fmt=settings.fmt)
    if not report.ok:
        raise SystemExit(ExitCode.USAGE)


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
@cli.command()
@click.option(
    "--mode",
    type=click.Choice(["small-molecule", "ppi"]),
    required=True,
    help="入力の種類。必須。",
)
@click.option("--input", "input_path", required=True, help="入力 CSV。")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.option("--config", "config_path", default=None, help="設定 YAML。省くと既定値。")
@click.option(
    "--gpu-ids",
    default=None,
    help="使う GPU（例 6,7）。**既定値は無い。** `kagigata doctor` が空きを一覧する。",
)
@click.option("--jobs-per-gpu", type=int, default=None, help="1枚に載せる MD ジョブ数。")
@click.option("--mps/--no-mps", default=None, help="NVIDIA MPS を使うか。")
@click.option(
    "--allow-busy-gpus",
    is_flag=True,
    help="他ジョブが載った GPU を意図して共有する。使ったことはマニフェストに残る。",
)
@click.option("--ns", type=float, default=None, help="1 run の MD の長さ（ns）。")
@click.option("--replicas", type=int, default=None, help="1 ポーズあたりのレプリカ数。")
@click.option("--n-poses", "top_n", type=int, default=None, help="MD に回すポーズ数。")
@click.option("--seed", type=int, default=None, help="乱数の種。")
@click.option(
    "--rows",
    "row_filter",
    default=None,
    help="この ID の行だけを走らせる（カンマ区切り）。**入力 CSV は変えない**ので、"
    "同じ入力で行ごとに分けて流せる。",
)
@click.option(
    "--keep",
    type=click.Choice(GC_LEVELS),
    default=None,
    help="終わったあとに残す度合い。`output.keep` を上書きし、最後に `gc` と同じ掃除をする。",
)
@click.option(
    "--max-runtime",
    type=float,
    default=None,
    help="この秒数を超えたら中断を要求する（`cancel` と同じ経路でチェックポイントする）。",
)
@click.option(
    "--resume/--no-resume",
    "resume",
    default=True,
    show_default=True,
    help="完了した MD を飛ばすか。**既定は飛ばす。** `--no-resume` は完了記録を無視して"
    "全部やり直す（`--force-rerun md` と同じ）。",
)
@click.option(
    "--force-rerun",
    "force_rerun",
    default=None,
    help="このステージを完了記録に関わらずやり直す（いまは `md` のみ）。危険な操作なので"
    "**フラグが確認そのもの**である。",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="計画だけを出す。**着手前にコストを知るための口。** plan.json 以外は書かない。",
)
@click.pass_context
def run(
    ctx: click.Context,
    mode: str,
    input_path: str,
    output_dir: str,
    config_path: str | None,
    gpu_ids: str | None,
    jobs_per_gpu: int | None,
    mps: bool | None,
    allow_busy_gpus: bool,
    ns: float | None,
    replicas: int | None,
    top_n: int | None,
    seed: int | None,
    row_filter: str | None,
    keep: str | None,
    max_runtime: float | None,
    resume: bool,
    force_rerun: str | None,
    dry_run: bool,
) -> None:
    """ワークフローを走らせる。

    `--dry-run` は全ジョブ（ポーズ × レプリカ）、GPU の割り当て、所要ディスク、
    そして実時間の見積りを出す。**踏み込む前に数字を見ること。**

    実測（2 GPU、既定の top_n=4 × replicas=1 × 100 ns）では、cuPotential で
    低分子 1 行（= リガンド 1 個）が約 1.5 時間、ディスク 0.22 GB。stock OpenMM では
    約 4.4 時間。見積りは仮定したバックエンド・原子数・ns/day を併記するので検算できる。
    """
    settings = settings_of(ctx)
    config = load_config(
        config_path, _run_overrides(gpu_ids, jobs_per_gpu, mps, ns, replicas, top_n, seed)
    )
    typed_mode = cast("Mode", mode)

    report = validate_file(input_path, typed_mode, config, check_disk=not dry_run)
    if not report.ok:
        jsonio.emit(jsonio.ok(report.to_payload()), fmt=settings.fmt)
        raise SystemExit(ExitCode.USAGE)

    pool = resolve_pool(
        config.resources.gpu_ids,
        min_free_vram_gb=config.resources.min_free_vram_gb,
        max_foreign_utilization_pct=config.resources.max_foreign_utilization_pct,
        allow_busy=allow_busy_gpus or config.resources.allow_busy_gpus,
        mps_enabled=config.resources.mps,
    )
    # **CLI のフラグと行の指定が衝突していたら、ここで拒む。** 黙って片方を
    # 選ぶと、利用者は 100 ns を頼んで 2 ns を得る（実測で踏んだ）。
    check_no_override_conflict(report.rows, ns=ns, replicas=replicas, n_poses=top_n)

    # **行を絞る。** 入力 CSV は変えないので、同じ入力で行ごとに分けて流せる。
    # 知らない ID は黙って無視しない（絞ったつもりで全部走るのを防ぐ）。
    if row_filter:
        wanted = [name.strip() for name in row_filter.split(",") if name.strip()]
        known = {row.row_id for row in report.rows}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                f"--rows に無い ID がある: {', '.join(unknown)}",
                f"入力にある ID は {', '.join(sorted(known))}",
            )
        report.rows = [row for row in report.rows if row.row_id in wanted]
    plan = build_plan(report.rows, config, typed_mode, [gpu.uuid for gpu in pool])

    directory = RunDir.create(output_dir)
    with directory:
        directory.check_compatible(typed_mode, input_path)
        if dry_run:
            # **plan.json とロック以外は書かない。** 着手前の見積りが run の状態を
            # 作ってしまってはいけないので、骨組み（inputs/ rows/）もマニフェストも
            # 作らない。ロックは同時実行の排除に要るので例外。
            atomic_write_json(directory.plan_path, plan.to_payload())
            jsonio.emit(
                jsonio.ok(
                    {"dry_run": True, "plan_path": str(directory.plan_path), **plan.to_payload()}
                ),
                fmt=settings.fmt,
            )
            return

        directory.prepare()
        directory.write_resolved_config(config)
        atomic_write_json(directory.plan_path, plan.to_payload())

        # **前回の中断要求を消す。** 残っていると、再開した run が投入ループの
        # 最初でそれを見て即座に中断する（`runner/control.py`）。
        if clear_cancel_request(directory.path):
            jsonio.progress("cancel_request_cleared", run_dir=str(directory.path))

        # **マニフェストを書く。** 書かれていなかったので `check_compatible` が
        # 常に None を返し、何も守っていなかった（実測: 低分子で作った run
        # ディレクトリに PPI の別入力を重ねても黙って通った）。これが
        # 「どの行がどの入力から来たのか追えなくなる」状態そのものである。
        # `analyze` が入力とモードをここから読むので、復元の土台でもある。
        write_manifest(directory, typed_mode, input_path, config, plan)

        from .runner.pipeline import run_pipeline

        payload, code = run_pipeline(
            report.rows,
            config,
            directory,
            typed_mode,
            pool,
            # 再開の判定に使うフィンガープリント。**科学的な設定だけ**を入れる
            # （`resources` は入れない。GPU を変えただけで全部やり直すのは馬鹿げている）。
            # 再開の判定に使うフィンガープリント。**`--no-resume` と
            # `--force-rerun md` は、意図的に一致しない値を混ぜて無効化する**
            # （記録を消すのではなく、比較を外させる。消すと「いつ完了したか」が
            # 失われ、後から何が起きたか追えなくなる）。
            made_from=(
                {
                    "md": config.md.model_dump(),
                    "prep": config.prep.model_dump(),
                    "membrane": config.membrane.model_dump(),
                    "seed": config.seed,
                }
                if resume and force_rerun not in ("md",)
                else {"force_rerun": time.time()}
            ),
            max_runtime_s=max_runtime,
        )
        # **部分失敗でも形は同じ。** 呼び出し側は `n_failed` と `failed[]` を読む。
        # **`--keep` の掃除は最後に。** 解析が終わってから捨てる
        # （先に捨てると解析できない。`gc` と同じ実装を呼ぶ）。
        if keep is not None:
            from .runner.postrun import collect_garbage_for_rows

            # **成果物が確定した行だけを掃除する。**
            #
            # 以前は run ディレクトリ全体に掛けていたので、MD が完了して解析
            # だけ失敗した行で `--keep results` を指定すると、**修正後の再解析に
            # 必要な XTC まで消えた**（レビュー指摘 [P1]）。中断・失敗した行の
            # 軌道とチェックポイントは残す。
            done_rows = [str(entry.get("row_id")) for entry in payload.get("rows") or []]
            payload["gc"] = collect_garbage_for_rows(directory.path, keep, row_ids=done_rows)
        jsonio.emit(jsonio.ok(payload), fmt=settings.fmt)
        if code != ExitCode.OK:
            raise SystemExit(code)


def _run_overrides(
    gpu_ids: str | None,
    jobs_per_gpu: int | None,
    mps: bool | None,
    ns: float | None,
    replicas: int | None,
    top_n: int | None,
    seed: int | None,
) -> dict[str, Any]:
    """CLI のフラグを設定の上書きに変える。設定ファイルより強い。"""
    resources: dict[str, Any] = {}
    if gpu_ids is not None:
        resources["gpu_ids"] = gpu_ids
    if jobs_per_gpu is not None:
        resources["jobs_per_gpu"] = jobs_per_gpu
    if mps is not None:
        resources["mps"] = mps

    md: dict[str, Any] = {}
    if ns is not None:
        md["ns"] = ns
    if replicas is not None:
        md["replicas"] = replicas

    docking: dict[str, Any] = {}
    if top_n is not None:
        docking["top_n"] = top_n

    overrides: dict[str, Any] = {}
    if resources:
        overrides["resources"] = resources
    if md:
        overrides["md"] = md
    if docking:
        overrides["docking"] = docking
    if seed is not None:
        overrides["seed"] = seed
    return overrides


# --------------------------------------------------------------------------
# status（副作用のないポーリング面）
# --------------------------------------------------------------------------
@cli.command(name="status")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.pass_context
def status_command(ctx: click.Context, output_dir: str) -> None:
    """run の現状を返す。**何も書かない。ロックも取らない。**

    走っている run に並べて何度でも呼べる。返すのはステージ別の進捗、ジョブごとの
    状態・`completed_ns`・試行回数・**ログの場所**、GPU（UUID）、ディスクの空き、
    そして ETA（仮定した値も併記するので検算できる）。

    `running` と書いてあるのに pid が消えているジョブには印が付く。`kill -9` された
    ジョブはそう見えるので、「走っている」と誤解しないための区別である。
    """
    from .runner.status import status_report

    settings = settings_of(ctx)
    jsonio.emit(jsonio.ok(status_report(output_dir)), fmt=settings.fmt)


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
    settings = settings_of(ctx)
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
    settings = settings_of(ctx)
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


# **終わった run への後処理は別モジュールにある**（`cli_postrun.py`）。
# あちらはグループを import せず素の `click.Command` を並べ、ここで登録する。
# 向きを片方向にしておかないと循環 import になる。
for _command in _postrun.COMMANDS:
    cli.add_command(_command)

# **`stage` も別モジュールにある**（`cli_stage.py`）。1 ステージだけを走らせる口で、
# スーパーバイザが子プロセスから呼ぶ経路でもある。
cli.add_command(_stage.stage_group)


# `[project.scripts]` の `kagigata = "kagigata.cli:main"` は、console_scripts の
# 既定のラッパが `sys.exit(main())` を呼ぶので、int を返すだけでよい。
if __name__ == "__main__":
    raise SystemExit(main())
