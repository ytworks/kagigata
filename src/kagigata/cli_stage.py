"""`stage` サブコマンド。**1 ステージだけを走らせる口。**

スーパーバイザが子プロセスからここを呼ぶ（1 ジョブ 1 プロセスにするため。
計画 §8.2）。`cli.py` が 600 行の上限に当たったときの継ぎ目で、区切りとしても
自然である — あちらは「人とエージェントが叩く面」、ここは「内側から叩かれる面」。
"""

from __future__ import annotations

from pathlib import Path

import click

from . import jsonio
from .cli_support import settings_of
from .config.load import load_config, load_recorded_config
from .errors import ExitCode
from .runner import RunDir


# --------------------------------------------------------------------------
# stage（1 ステージだけを走らせる口。スーパーバイザもここを呼ぶ）
# --------------------------------------------------------------------------
@click.group(name="stage")
def stage_group() -> None:
    """1 ステージだけを走らせる。

    **`run` が内部で使う口でもある。** MD はジョブごとに別プロセスで走るので、
    スーパーバイザが `stage md-run` を起動する。同じコマンドを手で叩けるので、
    失敗した 1 ジョブだけを再実行・デバッグできる。
    """


@stage_group.command(name="md-run")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.option(
    "--job-id",
    "job_id",
    required=True,
    help="走らせるジョブ（`<row_id>/pose_<p>/rep_<r>`）。",
)
@click.option(
    "--config", "config_path", default=None, help="設定 YAML。省くと run の解決済み設定。"
)
@click.option(
    "--backend",
    "backend",
    type=click.Choice(["cupotential", "openmm"]),
    default=None,
    help=(
        "バックエンドを上書きする。**親がプラグインの落ちたジョブを "
        "stock でやり直すときだけ渡す。** 省くと設定の値。"
    ),
)
@click.pass_context
def stage_md_run(
    ctx: click.Context,
    output_dir: str,
    job_id: str,
    config_path: str | None,
    backend: str | None,
) -> None:
    """MD の 1 ジョブ（1 ポーズ × 1 レプリカ）を走らせる。

    `job.json` の `completed_ns` から再開する。SIGTERM を受けるとチェックポイントを
    書いて **exit 130** を返し、同じコマンドで続けられる。

    **GPU の指定はこのコマンドの引数ではない。** 親が `CUDA_VISIBLE_DEVICES` に
    GPU の UUID を入れて渡す（OpenMM を import する前に効かせる必要があるため）。
    """
    from .runner.md_job import JobInterrupted, run_md_job

    settings = settings_of(ctx)
    run_dir = RunDir(Path(output_dir))
    # 既定は run ディレクトリの解決済み設定。ジョブごとに設定が変わらないことが
    # 再現性の前提なので、`--config` は明示的に上書きしたいときだけ使う。
    resolved = config_path or (str(run_dir.config_path) if run_dir.config_path.exists() else None)
    # **バックエンドの上書きは設定の層で渡す。** こうしておけば、やり直した
    # ジョブの `resolved_config` と記録が実際に走った構成と一致する。
    overrides = {"md": {"backend": backend}} if backend else {}
    # run ディレクトリの記録を読むときは廃止した鍵を読み飛ばす
    # （`--config` で明示されたものは従来どおり拒否する）。
    config = (
        load_recorded_config(resolved, overrides)
        if resolved and not config_path
        else load_config(resolved, overrides)
    )
    if config.resources.numa_pin:
        from .runner.resources import pin_md_process

        pin_md_process()
    try:
        payload = run_md_job(output_dir, job_id, config)
    except JobInterrupted as interrupted:
        jsonio.emit(jsonio.ok(interrupted.payload), fmt=settings.fmt)
        raise SystemExit(ExitCode.INTERRUPTED) from None
    jsonio.emit(jsonio.ok(payload), fmt=settings.fmt)
