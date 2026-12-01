#!/usr/bin/env python3
"""`README.md` と `README.ja.md` の構造が対応していることを検査する。

    python scripts/check_readme_pair.py

**何を検査し、何を検査しないか。** 翻訳の正しさは機械で検査できないので試みない。
検査するのは**構造のドリフト**だけ、つまり「片方にだけ節を足した」「片方の表に行を
足した」「片方のコードブロックだけ直した」である。これは実際に起きる失敗であり、
起きると片方の言語の読者だけが古い情報を読むことになる。

見出しは文言が違う（訳されている）ので**レベルの並びだけ**を比べる。表・コード
ブロック・箇条書きは**個数**を比べる。コードブロックの中身は**コメントを落としてから**
比べる — コマンドは訳さないので一致すべきだが、`# CPU only` のようなコメントは訳される。
ここがいちばんドリフトしやすく、しかも利用者が貼り付けて実行する部分なので、
コマンドが合っていることに意味がある。

CI の `harness` ジョブが走らせる。CLAUDE.md の開発コマンドにも載っている。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGLISH = ROOT / "README.md"
JAPANESE = ROOT / "README.ja.md"

HEADING = re.compile(r"^(#+)\s")
FENCE = re.compile(r"^```")

#: コードブロックの中身の一致を免除する言語。散文を含むものだけを挙げる。
#: `text` は出力例（日本語のメッセージを含み得る）。
TRANSLATABLE_FENCES = {"text"}


def headings(text: str) -> list[int]:
    """見出しのレベルの並び。文言は訳されるので比べない。"""
    return [len(match.group(1)) for line in text.splitlines() if (match := HEADING.match(line))]


def fences(text: str) -> list[tuple[str, str]]:
    """(言語, 中身) の並び。"""
    blocks: list[tuple[str, str]] = []
    language = ""
    body: list[str] = []
    inside = False
    for line in text.splitlines():
        if FENCE.match(line):
            if inside:
                blocks.append((language, "\n".join(body).strip()))
                body = []
                inside = False
            else:
                language = line[3:].strip()
                inside = True
            continue
        if inside:
            body.append(line)
    return blocks


def count_lines(text: str, prefix: str) -> int:
    return sum(1 for line in text.splitlines() if line.lstrip().startswith(prefix))


def strip_comments(body: str) -> str:
    """コメントを落としたコマンドだけを返す。

    コメントは訳されるので比べない。`#` が引用符の中にある場合は落とさない
    （引用符の数を数える素朴な判定。README のコマンドではこれで足りる）。
    """
    kept: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        position = 0
        while True:
            position = line.find("#", position)
            if position <= 0:
                break
            before = line[:position]
            in_quotes = (before.count('"') % 2) or (before.count("'") % 2)
            if not in_quotes and line[position - 1].isspace():
                line = before
                break
            position += 1
        if line.strip():
            kept.append(line.rstrip())
    return "\n".join(kept)


def main() -> int:
    english = ENGLISH.read_text(encoding="utf-8")
    japanese = JAPANESE.read_text(encoding="utf-8")
    problems: list[str] = []

    english_headings, japanese_headings = headings(english), headings(japanese)
    if english_headings != japanese_headings:
        problems.append(
            f"見出しの構造が違う: README.md は {len(english_headings)} 個 "
            f"{english_headings}、README.ja.md は {len(japanese_headings)} 個 "
            f"{japanese_headings}。片方にだけ節を足していないか"
        )

    for label, prefix in (("表の行", "|"), ("箇条書き", "- ")):
        in_english = count_lines(english, prefix)
        in_japanese = count_lines(japanese, prefix)
        if in_english != in_japanese:
            problems.append(
                f"{label}の数が違う: README.md が {in_english}、README.ja.md が {in_japanese}"
            )

    english_fences, japanese_fences = fences(english), fences(japanese)
    if len(english_fences) != len(japanese_fences):
        problems.append(
            f"コードブロックの数が違う: README.md が {len(english_fences)}、"
            f"README.ja.md が {len(japanese_fences)}"
        )
    else:
        # strict=True: 上で個数が等しいことを確かめた分岐なので、違ったら不整合。
        for index, (left, right) in enumerate(zip(english_fences, japanese_fences, strict=True)):
            language_en, body_en = left
            language_ja, body_ja = right
            if language_en != language_ja:
                problems.append(
                    f"コードブロック {index + 1} の言語が違う: `{language_en}` と `{language_ja}`"
                )
            elif language_en not in TRANSLATABLE_FENCES and strip_comments(
                body_en
            ) != strip_comments(body_ja):
                problems.append(
                    f"コードブロック {index + 1}（`{language_en or 'なし'}`）の"
                    f"コマンドが違う（コメントの違いは許す）。訳さない部分なので揃えること"
                )

    if problems:
        print("README の対応が崩れている:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(
        f"README の対応 OK（見出し {len(english_headings)}、コードブロック {len(english_fences)}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
