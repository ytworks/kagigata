"""MD のフレームを入力 PDB の座標系に戻す。**本プロダクトの中核で、最大のリスク。**

出力座標は入力 PDB の座標系でなければ使えないが、MD 中にタンパク質は並進・回転・
呼吸運動をする。しかもここは**明らかに壊れるのではなく数 Å ずれる形で失敗する**ので、
目で見て気付けない。だから数値で縛る（`tests/unit/test_frame.py` の往復テスト）。

- `superpose.py` … Kabsch 重ね合わせと、フレームごとの復元
- `rigidcore.py` … 何の上に重ねるか（結合サイト近傍の主鎖重原子、全 run プール）
- `diagnostics.py` … フィット RMSD と信頼度の判定
"""

from .diagnostics import FrameVerdict, verdict_for
from .rigidcore import RigidCore, rigid_core_from_reference
from .superpose import kabsch, rmsd, superpose

__all__ = [
    "FrameVerdict",
    "RigidCore",
    "kabsch",
    "rigid_core_from_reference",
    "rmsd",
    "superpose",
    "verdict_for",
]
