"""成果物と保持の設定ブロック（`output` / `retention`）。

`config/blocks.py` から切り出してある（1 モジュール 600 行の上限）。
区切りとしては自然でもある — あちらは**計算をどう回すか**（資源・ドッキング・
調製・MD・座標系・解析・順位付け・ポーズの品質）、こちらは**何を残すか**
（どの成果物を書き、どの中間生成物を捨てるか）である。
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .blocks import _Block


class Output(_Block):
    """出力と保持。"""

    keep: Literal["all", "analysis", "results"] = Field(
        default="analysis",
        description=(
            "保持レベル。all は全部（約 260 MB/行）、analysis は再開用の全系状態を捨てる、"
            "results は軌道を捨てて parquet と出力を残す（約 5 MB/行）"
        ),
    )
    kagiana_top_k: int = Field(
        default=4,
        ge=1,
        description=(
            "kagiana 用クエリに出す点の数。**kagiana は全点一致を要求する**ので、"
            "多く出すとヒットが出なくなる"
        ),
    )
    pymol_script: bool = Field(
        default=True,
        description=(
            "PyMOL スクリプトを出すか。既定 true。**行数あたりの QC 価値が最も高い**出力で、"
            "座標系の取り違えを 10 秒で目視判定できる"
        ),
    )
    viewer_html: bool = Field(
        default=True,
        description=(
            "自己完結の 3D ビューア（1 枚の HTML）を出すか。既定 true。"
            "**低分子のリガンドが映る唯一の出力**（入力 PDB に低分子は無いので、"
            "PyMOL スクリプトには受容体しか出ない）。構造も点も埋め込むので"
            "**ブラウザで開くだけ**（3Dmol.js だけは表示時に CDN から読む）"
        ),
    )
    lignetwork: bool = Field(
        default=True,
        description=(
            "低分子の 2D 相互作用図（ProLIF の LigNetwork、HTML）を出すか。既定 true。"
            "**辺の太さが占有率**。PPI では出ない（リガンドの分子が要る）。"
            "画像ではなく HTML で、PNG はノートブックの `save_png()` セルから出る"
        ),
    )
    lignetwork_min_occupancy: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description=(
            "2D 図に出す最小の占有率。既定 0.1 は `n_runs_observed` の観測判定と"
            "同じ値で、「その run で見えた」と言える下限。下げると一過性の接触で"
            "図が埋まる。落とした行の数と理由は " + "`report` の JSON 出力の\n"
            "`rows[].lignetwork[<ポーズ>].dropped` に残る"
        ),
    )


class Retention(_Block):
    """ディスクの見張り。4ユーザと共有していて書き込み中に空きが尽き得る。"""

    min_free_gb: float = Field(
        default=20.0,
        gt=0,
        description=(
            "確保し続ける空き容量。**各 MD ジョブの投入前に検査する**。run の開始時だけでは"
            "足りない（共有ファイルシステムなので途中で消える）"
        ),
    )
    max_project_gb: float = Field(
        default=20.0, gt=0, description="1 run ディレクトリの上限。投入時に見積って超えたら拒否"
    )
    decimate_after_analysis: bool = Field(
        default=True,
        description=(
            "解析後に軌道を間引くか（10 ps → 100 ps、約 10 分の 1）。統計は全て "
            "frames.parquet から再計算できる。別の検出スキームで再解析する場合のみ"
            "元の軌道が要るので、これは意図したトレードオフ"
        ),
    )
