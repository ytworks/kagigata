"""成果物を書く。

- `csv_out.py` … 出力 CSV（列の定義は `io/schema.py` が持つ）＋但し書きのヘッダ
- `pymol_out.py` … PyMOL スクリプト。**行数あたりの QC 価値が最も高い出力**
- `kagiana_query.py` … 対になるツール kagiana がそのまま読める feature-point CSV
- `sidecar.py` … provenance（版数・シード・全カットオフ・スコア式）
"""

from .csv_out import rows_for, write_csv
from .kagiana_query import write_query
from .pymol_out import write_pymol
from .sidecar import write_provenance

__all__ = [
    "rows_for",
    "write_csv",
    "write_provenance",
    "write_pymol",
    "write_query",
]
