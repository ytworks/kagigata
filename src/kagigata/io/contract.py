"""`kagigata schema output-csv` が出す契約。**自己記述が嘘をつけないようにする。**

列の定義（`io/schema.py`）から生成するので、ドリフトし得ない。単体テストが
`schema output-csv` の列リストと `COLUMNS` の一致を検査する。

`io/schema.py` から切り出してある（1 モジュール 600 行の上限）。
"""

from __future__ import annotations

from .claims import CLAIMS, SNAPSHOT_CLAIMS
from .schema import COLUMN_NAMES, COLUMNS, COORD_FRAME, CORE_COLUMN_NAMES
from .single_frame import payload as single_frame_payload
from .versions import ANALYSIS_VERSION, RANKING_VERSION, SNAPSHOT_SCORE_VERSION
from .vocabulary import (
    DIRECTION_KINDS,
    FRAME_VERDICTS,
    INTERACTION_TYPES,
    PHARMACOPHORE_TYPES,
    SOURCE_MODES,
    TIERS,
)


def output_csv_schema() -> dict[str, object]:
    """`kagigata schema output-csv` が出す内容。

    手書きの表ではなくこのモジュールから作るので、実装とずれ得ない。
    """
    return {
        "title": "kagigata pharmacophores.csv",
        "analysis_version": ANALYSIS_VERSION,
        "ranking_version": RANKING_VERSION,
        "snapshot_score_version": SNAPSHOT_SCORE_VERSION,
        "coord_frame": COORD_FRAME,
        "row_meaning": (
            "1行 = (結合モード, タンパク質残基, 相互作用の種類, リガンドフィーチャ, サブサイト)。"
            "結合モードごとに MD は rank 順、snapshot は snapshot_rank 順。"
            "同順位では主の行に続けて候補を載せる"
        ),
        "claims": CLAIMS,
        "claims_snapshot": SNAPSHOT_CLAIMS,
        "single_frame": single_frame_payload(),
        "vocabularies": {
            "tier": list(TIERS),
            "pharmacophore_type": list(PHARMACOPHORE_TYPES),
            "dir_kind": list(DIRECTION_KINDS),
            "frame_verdict": list(FRAME_VERDICTS),
            "interaction_type": list(INTERACTION_TYPES),
            "source_mode": list(SOURCE_MODES),
        },
        "columns": [column.to_payload() for column in COLUMNS],
        "column_names": list(COLUMN_NAMES),
        "core_column_names": list(CORE_COLUMN_NAMES),
    }


#: 出力に必ず添える但し書き。CSV のヘッダコメント、`provenance.json`、
#: `schema output-csv` の3箇所に同じ本文が入る。
#: 利用者は `score` を因果的に読んでしまうので、1箇所に書くだけでは足りない。
