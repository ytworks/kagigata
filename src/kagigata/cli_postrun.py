"""終わった run に対するサブコマンド。`rank` / `report` / `gc` / `inspect`。

**どれも MD をやり直さない。** 中身は `runner/postrun.py` にあり、ここは click の
薄い層である。`cli.py` から切り出したのは行数の上限（600）に当たったためで、
区切りとしては自然でもある — あちらは「計算を始める面」、こちらは
「終わったものを読み直す面」。
"""

from __future__ import annotations

import math
from typing import Any

import click

from . import jsonio
from .cli_support import settings_of
from .config.load import load_config
from .errors import ExitCode, UsageError
from .runner.postrun import GC_LEVELS

#: `rank --weights` が受ける名前 → 設定のフィールド名。
#:
#: **短い名前で受ける。** `w_occupancy=0.6` と書かせるのは、設定の内部名を
#: 利用者に覚えさせることになる。計画 §17 の例も `occupancy=0.6` の形である。
WEIGHT_ALIASES = {
    "occupancy": "w_occupancy",
    "reproducibility": "w_reproducibility",
    "persistence": "w_persistence",
    "geometry": "w_geometry",
    "precision": "w_precision",
}


def _weight_overrides(weights: str | None) -> dict[str, Any]:
    """`occupancy=0.6,reproducibility=0.1` を設定の上書きに変える。

    **知らない名前は黙って捨てない。** 綴りを間違えたまま「重みを変えた」と
    思い込むのが一番困るので、名指しで落ちる。
    """
    if not weights:
        return {}
    ranking: dict[str, Any] = {}
    for piece in weights.split(","):
        piece = piece.strip()
        if not piece:
            continue
        name, _, value = piece.partition("=")
        name = name.strip()
        field = WEIGHT_ALIASES.get(name)
        if field is None:
            raise UsageError(
                "unknown_weight",
                f"重み {name!r} は無い",
                f"使えるのは {', '.join(sorted(WEIGHT_ALIASES))}",
            )
        try:
            ranking[field] = float(value)
            if not math.isfinite(ranking[field]):
                raise ValueError
        except ValueError:
            raise UsageError(
                "bad_weight",
                f"重み {name} の値 {value!r} が有限な数でない",
                "`occupancy=0.6` のように数を書くこと",
            ) from None
    if not ranking:
        return {}
    # **`score_profile` を変える。** 変えないと、重みを上書きした表が
    # `score_profile=default` と自称して出る（どの重みで出した表か分からなくなる。
    # 出力の自己文書化という設計判断に反する）。名前は決定的にする。
    overrides = ",".join(
        f"{name}={ranking[field]:g}"
        for name, field in sorted(WEIGHT_ALIASES.items())
        if field in ranking
    )
    ranking["profile"] = f"custom({overrides})"
    return {"ranking": ranking}


# --------------------------------------------------------------------------
# 終わった run への後処理（MD をやり直さない面）
# --------------------------------------------------------------------------
@click.command(name="inspect")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.option("--row", "row_id", default=None, help="1 行だけ見る。")
@click.pass_context
def inspect_command(ctx: click.Context, output_dir: str, row_id: str | None) -> None:
    """出た結果の内訳を返す。**何も書かない。**

    `status` が「いま何が動いているか」を返すのに対し、こちらは「何が出たか」:
    ティアの内訳、相互作用種の内訳、`frame_verdict` の内訳、そして
    **中身が空の列**。空の列を数えて出すのは、「列はあるが何も入っていない」を
    見えるようにするため。
    """
    from .runner.postrun import collect

    settings = settings_of(ctx)
    jsonio.emit(jsonio.ok(collect(output_dir, row_id=row_id)), fmt=settings.fmt)


@click.command(name="rank")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.option("--config", "config_path", default=None, help="設定 YAML。重みはここで変える。")
@click.option(
    "--weights",
    default=None,
    help="重みの上書き（例 occupancy=0.6,reproducibility=0.1）。残りは設定の値を使う。",
)
@click.pass_context
def rank_command(
    ctx: click.Context, output_dir: str, config_path: str | None, weights: str | None
) -> None:
    """**MD を再計算せずに**順位を付け直す。

    重みを変えて見比べるための口。`pharmacophores.csv` を読み直し、
    `score` / `tier` / `rank` / `rank_within_type` とスコア成分を書き換える。

    これができるのは、**全ての入力指標を列として出している**から（計画 §4.4）。
    複合値だけを出していたら、この操作は MD のやり直しになっていた。
    """
    from .runner.postrun import rerank

    settings = settings_of(ctx)
    config = load_config(config_path, _weight_overrides(weights))
    result = rerank(output_dir, config)
    has_output = bool(result["reranked_rows"])
    jsonio.emit(jsonio.ok({**result, "ok": has_output}), fmt=settings.fmt)
    if not has_output:
        raise SystemExit(ExitCode.FAILURE)
    if result["skipped_rows"]:
        raise SystemExit(ExitCode.PARTIAL)


@click.command(name="report")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.option("--pymol", is_flag=True, help="PyMOL スクリプトを書き直す。")
@click.option("--query", is_flag=True, help="kagiana の feature-point CSV を書き直す。")
@click.option("--top-k", default=4, show_default=True, help="クエリに入れる上位の点の数。")
@click.option(
    "--viewer",
    is_flag=True,
    help="自己完結の 3D ビューア（1 枚の HTML。ブラウザで開くだけ）を書き直す。",
)
@click.option(
    "--lignetwork",
    is_flag=True,
    help="低分子の 2D 相互作用図（HTML）を書き直す。PPI では出ない。",
)
@click.option(
    "--min-occupancy",
    default=0.1,
    show_default=True,
    help="2D 図に出す最小の占有率。",
)
@click.pass_context
def report_command(
    ctx: click.Context,
    output_dir: str,
    pymol: bool,
    query: bool,
    top_k: int,
    viewer: bool,
    lignetwork: bool,
    min_occupancy: float,
) -> None:
    """副産物を書き直す。**解析も MD もやり直さない。**

    主な用途は `--top-k` を変えて kagiana のクエリを作り直すこと。あちらは
    **全点一致を要求する**ので、点が多いと何もヒットしない。

    `--viewer` / `--lignetwork` は視覚出力を**既存の run に後付けする**口。
    映すのは入力座標系に既にある構造（入力 PDB と `ligand.sdf`）なので、
    軌道を読み直さない。
    """
    from .runner.postrun import report

    settings = settings_of(ctx)
    jsonio.emit(
        jsonio.ok(
            report(
                output_dir,
                pymol=pymol,
                query=query,
                top_k=top_k,
                viewer=viewer,
                lignetwork=lignetwork,
                min_occupancy=min_occupancy,
            )
        ),
        fmt=settings.fmt,
    )


@click.command(name="gc")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.option(
    "--level",
    type=click.Choice(GC_LEVELS),
    required=True,
    help="残す度合い。`output.keep` と同じ語彙。",
)
@click.option("--dry-run", is_flag=True, help="消さずに数えるだけ。")
@click.pass_context
def gc_command(ctx: click.Context, output_dir: str, level: str, dry_run: bool) -> None:
    """中間生成物を消す。**出力 CSV と副産物には触らない。**

    `analysis` は再開用の全系状態（`state.xml.gz`）を捨てる。`results` はさらに
    軌道を捨てる — 統計は parquet から再計算できるが、**別の相互作用検出スキームで
    再解析はできなくなる**。意図したトレードオフなので、フラグが確認そのものである。
    """
    from .runner.postrun import collect_garbage

    settings = settings_of(ctx)
    jsonio.emit(jsonio.ok(collect_garbage(output_dir, level, dry_run=dry_run)), fmt=settings.fmt)


@click.command(name="analyze")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.option("--row", "row_id", default=None, help="1 行だけやり直す。")
@click.option(
    "--reanalyze",
    is_flag=True,
    required=True,
    help="既にある軌道から解析と出力をやり直す。**このフラグが確認そのもの**（出力を上書きする）。",
)
@click.pass_context
def analyze_command(
    ctx: click.Context, output_dir: str, row_id: str | None, reanalyze: bool
) -> None:
    """**MD をやり直さず**、ディスクの軌道から解析と出力をやり直す。

    解析の数値が変わる変更（`ANALYSIS_VERSION` を上げるような）を既存の run に
    当て直すための口。ドッキングも系の組み立ても平衡化もやり直さない。

    設定は `resolved_config.yaml`、モードと入力は `manifest.json`、結合モードは
    `pose_*/pose.json` から復元する。それらが無い古い run は、推測で埋めずに
    名指しで落ちる。

    **出力を上書きするので `--reanalyze` を必須にしている**（フラグが確認そのもの。
    対話的な問い返しを一切しないという規約のため）。
    """
    from .runner.postrun import reanalyze as run_reanalysis

    settings = settings_of(ctx)
    _ = reanalyze
    result = run_reanalysis(output_dir, row_id=row_id)
    jsonio.emit(jsonio.ok(result), fmt=settings.fmt)
    empty = sum(row.get("n_ranked") == 0 for row in result["reanalyzed"])
    if empty:
        raise SystemExit(ExitCode.EMPTY if empty == len(result["reanalyzed"]) else ExitCode.PARTIAL)


@click.command(name="cancel")
@click.option("--output", "output_dir", required=True, help="run ディレクトリ。")
@click.pass_context
def cancel_command(ctx: click.Context, output_dir: str) -> None:
    """走っている run に中断を要求する。**SIGINT を送る。**

    スーパーバイザ自身の作法で止まる（投入を止め、各ジョブが最終状態を書き、
    exit 130）。**独自に kill しない** — SIGKILL だと会計外のフレームが残り、
    再開が壊れたチェックポイントを完成品と誤認しうる。

    待たないので、進み具合は `kagigata status --output DIR` で見る。
    走っていなければ `cancelled: false` を返して正常終了する（冪等）。
    """
    from .runner.control import cancel

    settings = settings_of(ctx)
    jsonio.emit(jsonio.ok(cancel(output_dir)), fmt=settings.fmt)


#: `cli.py` が登録するコマンド。**グループを import しない**（循環を避ける）。
COMMANDS = (
    inspect_command,
    rank_command,
    report_command,
    gc_command,
    cancel_command,
    analyze_command,
)

__all__ = ["COMMANDS"]
