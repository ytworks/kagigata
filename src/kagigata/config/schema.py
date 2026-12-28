"""設定のモデルと既定値。

**設定モデルは `extra="forbid"`。** 綴りを間違えた鍵は黙って無視されるのではなく
失敗する。黙って無視されると、設定したつもりの値が効いていないまま 5 日の計算が走る。
（結果モデルは逆に `extra="allow"`。出力に鍵が増えても消費側が壊れないように。
ankyra の規約。）

既定値の根拠を `description` に書くのは、`kagigata schema config` がそれを運ぶため。
AI エージェントにも人間にも、設定の意味を知るのにソースを読ませない。

`docs/configuration.md` はこのモジュールから生成し、単体テストで byte 一致を保つ
（cuFEP の規約）。まだ未作成。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .blocks import (
    MD,
    Analysis,
    Docking,
    Frame,
    Membrane,
    Prep,
    QualityControl,
    Ranking,
    Resources,
)
from .cutoffs import PRESENCE_CUTOFFS, STRICT_CUTOFFS
from .keeping import Output, Retention

# **成果物と保持は `keeping.py`。** `blocks.py` が 600 行の上限に当たったときの
# 継ぎ目で、区切りとしても自然（あちらは計算をどう回すか、こちらは何を残すか）。
from .snapshot import Snapshot


class Config(BaseModel):
    """kagigata の設定の全体。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = Field(
        default=0,
        description=(
            "乱数の種。ジョブごとの種はここから導出し、**導出された全ての種を"
            "マニフェストに記録する**。種無しの RNG をどこにも置かない"
        ),
    )
    resources: Resources = Field(default_factory=Resources)
    docking: Docking = Field(default_factory=Docking)
    prep: Prep = Field(default_factory=Prep)
    md: MD = Field(default_factory=MD)
    membrane: Membrane = Field(default_factory=Membrane)
    frame: Frame = Field(default_factory=Frame)
    analysis: Analysis = Field(default_factory=Analysis)
    ranking: Ranking = Field(default_factory=Ranking)
    qc: QualityControl = Field(default_factory=QualityControl)
    snapshot: Snapshot = Field(default_factory=Snapshot)
    output: Output = Field(default_factory=Output)
    retention: Retention = Field(default_factory=Retention)

    @model_validator(mode="after")
    def _check_consistency(self) -> Config:
        if not self.md.hmr_solute_only and self.md.timestep_fs > 2.0:
            raise ValueError("md.hmr_solute_only=false では md.timestep_fs は 2.0 以下が必要")
        if self.retention.decimate_after_analysis and self.analysis.stride != 1:
            raise ValueError("retention.decimate_after_analysis=true には analysis.stride=1 が必要")
        d = self.docking
        if d.cpu_budget is not None and d.workers * d.threads_per_worker > d.cpu_budget:
            raise ValueError("docking.workers × threads_per_worker が docking.cpu_budget を超える")
        if self.analysis.water_bridge:
            # **提供できない機能を黙って受け取らない。**
            #
            # `water_bridge=true` は ProLIF の相互作用名を足すだけで、
            # (a) XTC 保存時に水が除かれ、(b) ProLIF に渡す水選択が無く、
            # (c) 仕様にある水媒介接触の別出力も無い（レビュー指摘 [P2]）。
            # **長い MD の後に「水媒介が 1 件も出ない」と気づくのが最悪**なので、
            # 設定を読んだ時点で落とす。
            raise ValueError(
                "analysis.water_bridge はこの版では提供できない。"
                "軌道に水を保存しておらず（md.keep_water が無い）、ProLIF へ渡す"
                "水の選択も水媒介接触の別出力も実装していない。"
                "**長い MD の後に発覚させないため、ここで拒否する。**"
                "有効にしたいなら、水を保存する経路と検出器の配線が先に要る"
            )
        if self.resources.jobs_per_gpu > 1 and not self.resources.mps:
            raise ValueError(
                "resources.jobs_per_gpu > 1 には resources.mps=true が要る。"
                "MPS 無しでは並行 CUDA コンテキストがタイムスライスしてスループットが"
                "上がらない。MPS はマシン全体のグローバル状態なので、意図して有効にすること"
            )
        if self.docking.top_n > self.docking.n_poses:
            raise ValueError(
                f"docking.top_n ({self.docking.top_n}) が docking.n_poses "
                f"({self.docking.n_poses}) より多い。Vina が保持しないポーズは選べない"
            )
        if self.frame.verdict_green_a >= self.frame.verdict_amber_a:
            raise ValueError(
                "frame.verdict_green_a は frame.verdict_amber_a より小さくなければならない"
            )
        return self

    def dump(self) -> dict[str, Any]:
        """マニフェストに書く形。"""
        return self.model_dump(mode="json")


__all__ = [
    "MD",
    "PRESENCE_CUTOFFS",
    "STRICT_CUTOFFS",
    "Analysis",
    "Config",
    "Docking",
    "Frame",
    "Membrane",
    "Output",
    "Prep",
    "QualityControl",
    "Ranking",
    "Resources",
    "Retention",
]
