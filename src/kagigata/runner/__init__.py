"""ステージの DAG と、その実行の面倒。

- `dag.py` … ステージの定義と、どの設定ブロックに依存するか
- `manifest.py` … 進行の記録と、**設定が変わったことを名指しで報告する**再開判定
- `rundir.py` … run ディレクトリとロック
- `plan.py` … `--dry-run` が出すジョブ計画と、実時間・ディスクの見積り
"""

from .dag import STAGES, Stage, stages_for
from .manifest import Manifest, StageRecord, StageState
from .plan import RunPlan, build_plan
from .rundir import RunDir

__all__ = [
    "STAGES",
    "Manifest",
    "RunDir",
    "RunPlan",
    "Stage",
    "StageRecord",
    "StageState",
    "build_plan",
    "stages_for",
]
