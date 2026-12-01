"""標準出力の純度。

AI エージェントは標準出力を JSON として解析する。パッケージ内に野良の `print` が
1つあるだけで、その解析が静かに壊れる。ruff の T20 でも拾うが、`sys.stdout` への
直接の書き込みは T20 では拾えないので、ここで走査する。

例外を認めるのは2ファイルだけで、理由はそれぞれ違う:

- `jsonio.py` は標準出力への唯一の出口。そういう設計なので当然。
- `_cuda_probe.py` は**別プロセス**として走り、その標準出力は親が読むパイプである。
  CLI の標準出力ではないので、純度の対象外。
"""

from __future__ import annotations

import re
from pathlib import Path

import kagigata

#: 走査の対象。インストール先ではなくソースを見る。
PACKAGE_ROOT = Path(kagigata.__file__).parent

#: 標準出力に書いてよいファイル（理由は本モジュールの docstring）。
ALLOWED = {"jsonio.py", "_cuda_probe.py"}

#: 標準出力に触る書き方。`print(` と `sys.stdout`。
FORBIDDEN = re.compile(r"\bprint\s*\(|\bsys\.stdout\b")


def _sources() -> list[Path]:
    return sorted(p for p in PACKAGE_ROOT.rglob("*.py") if p.name not in ALLOWED)


def test_package_has_sources_to_scan() -> None:
    """走査対象が空なら、このテストは何も守っていない。"""
    assert _sources(), f"{PACKAGE_ROOT} に .py が見つからない"


def test_no_stdout_writes_outside_the_emitter() -> None:
    offenders: list[str] = []
    for path in _sources():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if FORBIDDEN.search(line):
                offenders.append(f"{path.relative_to(PACKAGE_ROOT)}:{number}: {stripped}")
    assert not offenders, "標準出力に書いている箇所がある。jsonio.emit を通すこと:\n" + "\n".join(
        offenders
    )


def test_allowed_files_exist() -> None:
    """許可リストが古くなって、実在しないファイルを守り続けるのを防ぐ。"""
    for name in ALLOWED:
        assert (PACKAGE_ROOT / name).exists(), f"許可リストの {name} が無い"
