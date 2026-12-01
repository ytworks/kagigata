"""設定。

`schema.py` が pydantic のモデルで、既定値とその根拠を持つ。根拠を description に
書くのは、`kagigata schema config` がそれを運ぶため。設定の意味を知るのにソースを
読ませない。
"""

from .schema import Config

__all__ = ["Config"]
