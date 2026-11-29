"""標準出力への唯一の出口。

**このモジュールだけが標準出力に書く。** パッケージ内の他の場所に `print` があると、
AI エージェントの JSON 解析が静かに壊れる。それを防ぐ仕組みは3つ重ねてある:

1. ruff の `T20`（flake8-print）をパッケージ全体で有効にし、例外をこのファイル
   だけに与えている（`pyproject.toml` の per-file-ignores）。
2. `tests/unit/test_stdout_purity.py` が `src/kagigata` を走査して、この
   モジュール以外に `print(` / `sys.stdout` が無いことを検査する。
3. `emit` は1プロセスにつき1回しか呼べない。2回目は設計の崩れなので例外にする。

標準出力は「1回の起動につき JSON オブジェクト厳密に1個」。ログ・進捗・警告は
すべて標準エラー出力に出す（`progress` と `errors.emit_error`）。
"""

from __future__ import annotations

import json
import sys
import time
from typing import IO, Any, Final

from . import SCHEMA_VERSION

#: `emit` が既に呼ばれたか。1プロセス1回の規約を守るための印。
_emitted: bool = False

#: 進捗イベントを出すか。`--progress none` で切る。
_progress_enabled: bool = True

#: 進捗の形式。"jsonl"（既定）または "text"。
_progress_format: Final = "jsonl"


class AlreadyEmitted(RuntimeError):
    """標準出力に2回書こうとした。呼び出し側の設計の誤り。"""


def reset_for_tests() -> None:
    """テストのあいだだけ `emit` の「1回だけ」を解除する。

    本番の経路からは呼ばない。CliRunner で複数回コマンドを走らせるために要る。
    """
    global _emitted
    _emitted = False


def ok(payload: dict[str, Any]) -> dict[str, Any]:
    """成功を表す結果ドキュメントを組み立てる。

    `ok` と `schema_version` を必ず先に置く。**部分失敗のときも同じ形**にすること
    （`ok` は true のまま、`n_failed` と `failed` で判断させる）。形が変わらないから
    こそ、AI エージェントはパーサを1つだけ書けばよい。
    """
    return {"ok": True, "schema_version": SCHEMA_VERSION, **payload}


def emit(
    payload: dict[str, Any],
    *,
    fmt: str = "json",
    stream: IO[str] | None = None,
) -> None:
    """結果ドキュメントを標準出力に書く。1回の起動で1回だけ。

    `fmt="text"` のときは人間向けに整形する。既定が JSON であることが本プロダクトの
    方針（主たる利用者が AI エージェント）。
    """
    global _emitted
    if _emitted:
        raise AlreadyEmitted("標準出力には1回の起動につき1個の JSON しか書けない")
    _emitted = True

    target = stream if stream is not None else sys.stdout
    if fmt == "text":
        for line in _render_text(payload):
            print(line, file=target)
    else:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True), file=target)
    target.flush()


def _render_text(payload: dict[str, Any], indent: int = 0) -> list[str]:
    """人間向けの素朴な整形。見た目のためのもので、解析させる形ではない。"""
    pad = "  " * indent
    lines: list[str] = []
    for key, value in payload.items():
        if key in {"ok", "schema_version"} and indent == 0:
            continue
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            lines.extend(_render_text(value, indent + 1))
        elif isinstance(value, list):
            lines.append(f"{pad}{key}: ({len(value)} 件)")
            for item in value:
                if isinstance(item, dict):
                    lines.extend(_render_text(item, indent + 1))
                    lines.append("")
                else:
                    lines.append(f"{pad}  - {item}")
        else:
            lines.append(f"{pad}{key}: {value}")
    return lines


# --------------------------------------------------------------------------
# 進捗。標準エラー出力に JSON Lines で出す。
# スピナーも復帰文字も使わない（TTY を仮定しない）。
# --------------------------------------------------------------------------
def configure_progress(*, enabled: bool) -> None:
    """進捗を出すかどうかを決める。`--progress none` で切る。"""
    global _progress_enabled
    _progress_enabled = enabled


def progress(event: str, **fields: Any) -> None:
    """進捗イベントを標準エラー出力に1行の JSON で出す。

    例: `progress("stage_start", stage="md", jobs=15)`
    """
    if not _progress_enabled:
        return
    record = {"event": event, "ts": round(time.time(), 3), **fields}
    sys.stderr.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    sys.stderr.flush()


__all__ = [
    "AlreadyEmitted",
    "configure_progress",
    "emit",
    "ok",
    "progress",
    "reset_for_tests",
]
