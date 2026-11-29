#!/usr/bin/env python3
"""層の規約を検査する。`harness` ジョブと手元で走らせる。

    python scripts/check_layering.py

## 検査する規約（CLAUDE.md）

1. **`stages/*` は互いを import しない。** 下向き（`analysis` / `engines` / `prep` /
   `frame` / `pharm` / `stats` / `io` / `config`）だけ。隣の cuFEP で
   `workflow.py` が 4,700 行・モジュールレベル関数 200 個に達した実例があり、
   そこへ至る最初の一歩が「ステージ同士が呼び合う」である。

2. **下の層は上の層を import しない。** `stages/*` と `engines/*` などが
   `runner/*` や `cli` を import すると、オーケストレーションと計算が絡んで
   テストできなくなる。

実際にこの検査で 2 件捕まえた: `runner/md_job.py`（`stages` と `runner` の両方を
使うので runner 層に属する）と `engines/poses.py`（ドッキング出力の後処理なので
stages ではない）。

AST を読むだけで import は実行しない（重い科学スタックを読み込まない）。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "kagigata"

#: 層の順序。後ろの層は前の層を import してよいが、逆は駄目。
#: 同じ層の中での相互 import は、`stages` だけ禁止する（下記）。
LAYERS: tuple[tuple[str, ...], ...] = (
    ("errors", "jsonio", "files", "schemas"),
    ("config",),
    ("io", "inputs"),
    ("frame", "pharm", "stats"),
    ("engines", "prep"),
    ("analysis",),
    ("exports",),
    ("stages",),
    ("runner",),
    ("cli",),
)

#: 同じ層の中でも相互 import を禁じるパッケージ。
NO_SIBLING_IMPORTS = frozenset({"stages"})

#: 層の表に無いもの（`specs.py` のような接合型）はどこからでも使ってよい。
LAYER_OF: dict[str, int] = {name: index for index, names in enumerate(LAYERS) for name in names}


def module_key(path: Path) -> str:
    """`src/kagigata/stages/md.py` → `stages`、`src/kagigata/cli.py` → `cli`。"""
    relative = path.relative_to(PACKAGE)
    return relative.parts[0] if len(relative.parts) > 1 else relative.stem


def imported_modules(tree: ast.AST, own_key: str) -> set[tuple[str, str]]:
    """このファイルが import しているパッケージ内モジュール。`(鍵, 書き方)`。"""
    found: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            text = ("." * (node.level or 0)) + (node.module or "")
            if node.level == 0:
                if not (node.module or "").startswith("kagigata"):
                    continue
                parts = (node.module or "").split(".")[1:]
            elif node.level == 1:
                # `from .x import y` — 同じパッケージの中。
                parts = (node.module or "").split(".") if node.module else []
                parts = [own_key, *parts] if parts else [own_key]
            else:
                # `from ..x import y` — 1 つ上から。
                parts = (node.module or "").split(".") if node.module else []
            if parts and parts[0]:
                found.add((parts[0], f"from {text} import ..."))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("kagigata."):
                    parts = alias.name.split(".")[1:]
                    if parts:
                        found.add((parts[0], f"import {alias.name}"))
    return found


def main() -> int:
    problems: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        own_key = module_key(path)
        own_layer = LAYER_OF.get(own_key)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        where = path.relative_to(ROOT)

        for key, how in sorted(imported_modules(tree, own_key)):
            if key == own_key:
                continue
            target_layer = LAYER_OF.get(key)
            if own_layer is None or target_layer is None:
                continue  # 層の表に無いもの（接合型など）はどこからでも使える

            if key == own_key and own_key in NO_SIBLING_IMPORTS:
                problems.append(f"{where}: 同じ層の {key} を import している（{how}）")
            elif target_layer > own_layer:
                problems.append(
                    f"{where}: **上の層**を import している（{how}）。"
                    f"{own_key} は {key} を知ってはいけない"
                )

    # `stages/*` 同士の相互 import は、ファイル単位で見る必要がある
    # （同じ `stages` パッケージなので上の層比較では捕まらない）。
    stages = PACKAGE / "stages"
    for path in sorted(stages.glob("*.py")):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                problems.append(
                    f"{path.relative_to(ROOT)}: 隣のステージ "
                    f"`{node.module}` を import している。"
                    "stages/* は互いを import しない（下向きのみ）"
                )

    if problems:
        print("層の規約に反している:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(
            "\n規約は CLAUDE.md にある。上向きの依存が要るなら、"
            "そのモジュールは上の層（ふつう runner/）に属する。",
            file=sys.stderr,
        )
        return 1

    n_files = sum(1 for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)
    print(f"層の規約 OK（{n_files} ファイル）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
