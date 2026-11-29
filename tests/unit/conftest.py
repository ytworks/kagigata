"""単体テスト共通のしつけ。"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from kagigata import jsonio


@pytest.fixture(autouse=True)
def reset_emitter() -> Iterator[None]:
    """`jsonio.emit` の「1プロセス1回」をテストごとに解除する。

    本番では1回しか呼べないのが約束だが、1つのテストプロセスで何度もコマンドを
    走らせるためにここで戻す。本番経路から `reset_for_tests` は呼ばない。
    """
    jsonio.reset_for_tests()
    yield
    jsonio.reset_for_tests()
