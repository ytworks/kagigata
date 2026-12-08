"""標準出力の純度。

AI エージェントは標準出力を JSON として解析する。パッケージ内に野良の `print` が
1つあるだけで、その解析が静かに壊れる。ruff の T20 でも拾うが、`sys.stdout` への
直接の書き込みは T20 では拾えないので、ここで走査する。

例外を認めるのは2ファイルだけで、理由はそれぞれ違う:

- `jsonio.py` は標準出力への唯一の出口。そういう設計なので当然。
- `_cuda_probe.py` は**別プロセス**として走り、その標準出力は親が読むパイプである。
  CLI の標準出力ではないので、純度の対象外。

## なぜ AST で見るか（正規表現をやめた）

走査は `print\\s*\\(` の正規表現だった。**文字列リテラルの中を区別できない**ので、
**他の実行環境のソースを文字列定数として持つモジュール**の `print(...)` を違反
として挙げた。実際に踏んだのは Jupyter のセルの中身を持っていたモジュールで、
あれは CLI が実行する文ではなく、出力先は Jupyter のセルだった（いまは
`exports/viewer_assets.py` がビューアの JavaScript を同じ形で持つ）。
docstring の中の `print(` でも同じことが起きる。

許可リストに足して逃げると、そのファイルで**本物の** `print()` を書いたときに
捕まらなくなる。だから問いを正確に聞く形に変えた: 構文木に `print` の名前と
`sys.stdout` が現れるか。文字列の中身は構文木に名前として現れないので、
そういうモジュールも走査対象のままでよい。

**走査そのものを positive control で縛る**（`test_the_scan_catches_real_writes`）。
検査器が何も捕まえなくなったら、こちらが落ちる。
"""

from __future__ import annotations

import ast
from pathlib import Path

import kagigata

#: 走査の対象。インストール先ではなくソースを見る。
PACKAGE_ROOT = Path(kagigata.__file__).parent

#: 標準出力に書いてよいファイル（理由は本モジュールの docstring）。
ALLOWED = {"jsonio.py", "_cuda_probe.py"}


def stdout_writes(source: str) -> list[str]:
    """そのソースが標準出力に触っている箇所。`<行>: <理由>` の並び。

    捕まえるもの:

    - `print` という名前（呼び出しでも `f = print` の束縛でも）
    - `sys.stdout`（`.write` でも `print(file=sys.stdout)` でも）
    - `from sys import stdout`

    **文字列リテラルの中身は見ない。** 構文木に名前として現れないので、
    ノートブックのソースを持つ文字列定数は素通りする。
    """
    found: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "print":
            found.append(f"{node.lineno}: print")
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "stdout"
            and isinstance(node.value, ast.Name)
            and node.value.id == "sys"
        ):
            found.append(f"{node.lineno}: sys.stdout")
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            for alias in node.names:
                if alias.name == "stdout":
                    found.append(f"{node.lineno}: from sys import stdout")
    return sorted(found)


def _sources() -> list[Path]:
    return sorted(p for p in PACKAGE_ROOT.rglob("*.py") if p.name not in ALLOWED)


def test_package_has_sources_to_scan() -> None:
    """走査対象が空なら、このテストは何も守っていない。"""
    assert _sources(), f"{PACKAGE_ROOT} に .py が見つからない"


def test_the_scan_catches_real_writes() -> None:
    """**検査器そのものを縛る。** 捕まえるべきものを捕まえ、文字列は見逃す。

    正規表現から AST に変えたので、**精度が上がった代わりに緩くなっていない**
    ことをここで確かめる。これが無いと、検査器が壊れても上のテストは「違反 0」
    として通る。
    """
    assert stdout_writes("print('x')")
    assert stdout_writes("import sys\nsys.stdout.write('x')")
    assert stdout_writes("import sys\nprint('x', file=sys.stdout)")
    assert stdout_writes("from sys import stdout")
    # `print` を値として持ち回すのも捕まえる（後で呼ばれる）。
    assert stdout_writes("emit = print")

    # **文字列の中身は違反ではない。** ノートブックのソースを文字列定数として
    # 持つモジュールのため（`exports/notebook_cells.py`）。
    assert not stdout_writes('CELL = "print(42)"')
    assert not stdout_writes('def f():\n    """print(42) と書く"""\n    return 1')
    assert not stdout_writes("import sys\nsys.stderr.write('x')")


def test_no_stdout_writes_outside_the_emitter() -> None:
    offenders: list[str] = []
    for path in _sources():
        for where in stdout_writes(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.relative_to(PACKAGE_ROOT)}:{where}")
    assert not offenders, "標準出力に書いている箇所がある。jsonio.emit を通すこと:\n" + "\n".join(
        offenders
    )


def test_modules_holding_foreign_source_are_still_scanned() -> None:
    """**他言語のソースを文字列で持つモジュールも走査対象のまま。**

    `exports/viewer_assets.py` はビューアの JavaScript と CSS を文字列定数として
    持つ。許可リストに足して逃げると、そのファイルで**本物の** `print()` を
    書いたときに捕まらない。構文木を見るようにしたので、走査から外す必要が無い。
    """
    assets = PACKAGE_ROOT / "exports" / "viewer_assets.py"
    assert assets.exists()
    assert assets in _sources(), "viewer_assets.py が走査から外れている"
    assert not stdout_writes(assets.read_text(encoding="utf-8"))


def test_allowed_files_exist() -> None:
    """許可リストが古くなって、実在しないファイルを守り続けるのを防ぐ。"""
    for name in ALLOWED:
        assert (PACKAGE_ROOT / name).exists(), f"許可リストの {name} が無い"
