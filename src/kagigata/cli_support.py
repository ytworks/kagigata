"""サブコマンドが共有する出力設定。`cli.py` と `cli_postrun.py` が使う。

**ここを独立させたのは循環 import を避けるため。** 後処理のサブコマンドを
別モジュールに出すと、あちらが `cli.py` の `Settings` を要り、`cli.py` が
あちらのコマンドを要る。共有部分を下に置けば両方が片方向に依存できる。
"""

from __future__ import annotations

from typing import Any

import click

#: `click.Context` に持たせる共通設定の入れ物のキー。
SETTINGS_KEY = "kagigata_settings"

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


def settings_of(ctx: click.Context) -> Settings:
    """`click` の文脈から共通設定を取り出す。"""
    found = ctx.find_root().meta.get(SETTINGS_KEY)
    if not isinstance(found, Settings):  # 到達しないが、型を狭めるために置く
        raise RuntimeError("共通設定が初期化されていない")
    return found


def run_overrides(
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


__all__ = [
    "CONTEXT_SETTINGS",
    "SETTINGS_KEY",
    "Settings",
    "run_overrides",
    "settings_of",
]
