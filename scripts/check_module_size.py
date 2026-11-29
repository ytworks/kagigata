#!/usr/bin/env python3
"""モジュールが大きくなりすぎていないかを検査する（CI の `harness` ジョブ）。

隣の cuFEP で `workflow.py` が 4,700 行・モジュールレベル関数 200 個近くに達した
実例がある。動いてはいるがレビューが難しく、**これは起こると分かっている**ので
機械的な上限を置く。

上限に当たったときの直し方は「無効にする」ではなく「分ける」。どこで分けるかは
`CLAUDE.md` の「どこに何があるか」に沿わせる。
"""

from __future__ import annotations

import sys
from pathlib import Path

#: 1モジュールの行数の上限。
MAX_LINES = 600

#: この上限を適用しない相対パス（理由を必ず添える）。
EXEMPT: dict[str, str] = {}


def main() -> int:
    root = Path(__file__).resolve().parent.parent / "src" / "kagigata"
    if not root.is_dir():
        sys.stderr.write(f"{root} が無い\n")
        return 1

    offenders: list[tuple[str, int]] = []
    for path in sorted(root.rglob("*.py")):
        relative = str(path.relative_to(root))
        if relative in EXEMPT:
            continue
        lines = len(path.read_text(encoding="utf-8").splitlines())
        if lines > MAX_LINES:
            offenders.append((relative, lines))

    if offenders:
        sys.stderr.write(f"1モジュール {MAX_LINES} 行の上限を超えている:\n")
        for relative, lines in offenders:
            sys.stderr.write(f"  {relative}: {lines} 行\n")
        sys.stderr.write("分けること。無効にするのではなく、CLAUDE.md の構成に沿って切り出す。\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
