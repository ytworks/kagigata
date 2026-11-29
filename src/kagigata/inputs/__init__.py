"""入力 CSV のパースと検証。

`rows.py` が2つのモードの行モデルと列名、`structure.py` が PDB の中身を見る道具、
`report.py` が結果の器、`checks*.py` が検査、`validate.py` が組み立て役。
`checks_smallmol` と `checks_ppi` は互いを import しない。

**検証は何も書かない。** 拒否で終わったとき run ディレクトリが無傷であることを
単体テストで保証している。5 日の計算に踏み込む前に、直せる問題は全部まとめて返す。
"""

from .report import Issue, ValidationReport
from .rows import Box, Mode, PpiRow, SmallMoleculeRow
from .validate import validate_file

__all__ = [
    "Box",
    "Issue",
    "Mode",
    "PpiRow",
    "SmallMoleculeRow",
    "ValidationReport",
    "validate_file",
]
