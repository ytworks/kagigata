#!/usr/bin/env python3
"""`docs/configuration.md` の既定値ブロックがコードと byte 一致することを検査する。

    python scripts/check_config_docs.py          # 検査
    python scripts/check_config_docs.py --write   # ドキュメントを書き直す

**なぜ byte 一致を要求するか。** 設定の既定値は「この数字はなぜその値か」を
説明する文書と対になっていないと意味がない。コードだけ変えると文書が嘘になり、
文書だけ変えると読者が実在しない設定を書く。どちらも静かに起きるので、機械に
検査させる（cuFEP の慣習）。

`--write` は、既定値を**意図して**変えたときに使う。根拠の表は手で直すこと
（値が変わった理由は機械には書けない）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCUMENT = ROOT / "docs" / "configuration.md"

#: 生成ブロックの目印。この間を置き換える。
BEGIN = "```yaml\n"
END = "```\n"
MARKER = "<!-- GENERATED: scripts/check_config_docs.py が検査する。手で書き換えないこと -->"


def rendered_defaults() -> str:
    """コードから既定値の YAML を出す。

    `gpu_ids` だけは既定値が無い（必須）ので、文書用に例の値を入れる。
    """
    import yaml

    sys.path.insert(0, str(ROOT / "src"))
    from kagigata.config.schema import Config

    return yaml.safe_dump(
        Config(resources={"gpu_ids": "6,7"}).dump(),  # type: ignore[arg-type]
        allow_unicode=True,
        sort_keys=True,
        default_flow_style=False,
    )


def split_document(text: str) -> tuple[str, str, str]:
    """(目印まで, 現在のブロック, その後ろ)。"""
    marker_at = text.index(MARKER)
    begin_at = text.index(BEGIN, marker_at) + len(BEGIN)
    end_at = text.index(END, begin_at)
    return text[:begin_at], text[begin_at:end_at], text[end_at:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="ドキュメントの既定値ブロックを書き直す。"
    )
    arguments = parser.parse_args()

    if not DOCUMENT.exists():
        print(f"{DOCUMENT} が無い", file=sys.stderr)
        return 1

    text = DOCUMENT.read_text(encoding="utf-8")
    try:
        head, current, tail = split_document(text)
    except ValueError:
        print(
            f"{DOCUMENT.name} に生成ブロックの目印が無い。"
            f"`{MARKER}` の直後に ```yaml ブロックを置くこと",
            file=sys.stderr,
        )
        return 1

    expected = rendered_defaults()
    if current == expected:
        print(f"設定の既定値とドキュメントが一致している（{len(expected.splitlines())} 行）")
        return 0

    if arguments.write:
        DOCUMENT.write_text(head + expected + tail, encoding="utf-8")
        print(f"{DOCUMENT.name} の既定値ブロックを書き直した")
        return 0

    import difflib

    print(
        f"{DOCUMENT.name} の既定値ブロックがコードと一致しない。"
        "意図した変更なら `python scripts/check_config_docs.py --write` で直し、"
        "**根拠の表も手で更新すること**:",
        file=sys.stderr,
    )
    for line in difflib.unified_diff(
        current.splitlines(),
        expected.splitlines(),
        fromfile=f"docs/{DOCUMENT.name}",
        tofile="config/schema.py",
        lineterm="",
    ):
        print(f"  {line}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
