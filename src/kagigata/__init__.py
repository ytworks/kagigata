"""kagigata — MD から重要なファーマコフォアとその三次元座標を抽出するワークフロー。

名前の由来は「鍵型」。結合サイトが要求するファーマコフォアの鋳型を取る、という
機能そのものを指す。取った型で SMILES ライブラリを探すのが対になるツール kagiana
（鍵穴）であり、`kagigata report --query` の出力はそちらの `pharm3d --pharmacophore`
がそのまま読める形式にしてある。

このパッケージの CLI は人間よりも AI エージェントが駆動することを前提にしている
（`docs/protocol.md`）。その帰結として:

- 標準出力は1回の起動につき JSON オブジェクト厳密に1個だけ（`jsonio.emit`）
- ログ・進捗・警告はすべて標準エラー出力
- 終了コードは安定していて、意味で分岐できる（`errors.ExitCode`）
- 対話的な問い返しを一切しない
"""

from __future__ import annotations

from typing import Final

#: パッケージ名の定義箇所 ②/②（もう一方は pyproject.toml の [project].name）。
PROGRAM_NAME: Final = "kagigata"

#: パッケージの版。pyproject.toml の version と一致させる。
__version__: Final = "0.1.0"

#: 出力スキーマの版。出力 CSV の列や JSON の形を変えたら上げる。
#: AI エージェントがこれを見て自分のパーサが通用するか判断できるようにしている。
SCHEMA_VERSION: Final = "1"

__all__ = ["PROGRAM_NAME", "SCHEMA_VERSION", "__version__"]
