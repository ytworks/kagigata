"""リガンド側ファーマコフォアの同定と幾何。

- `mapping.py` … 相互作用 → ファーマコフォア種・点の取り方・方向の種類。
  **取り違えると出力の化学的な意味が反転する**ので、規約は実測で固定してある。
- `features.py` … フィーチャの同一性と**対称等価原子の畳み込み**。
  畳まないと1つのファーマコフォアが占有率半分の2行に割れ、どちらも消える。
- `points.py` … 原子群から点と方向を作る幾何。方向の平均は種類で変える。
"""

from .features import LigandFeature, build_feature, feature_key, fold_symmetry
from .mapping import (
    EXCLUDED,
    MAPPINGS,
    DirectionKind,
    InteractionMapping,
    PointRule,
    mapping_for,
    residue_group,
)
from .points import (
    mean_direction,
    orient_towards,
    point_from_atoms,
    position_statistics,
    ring_normal,
)

__all__ = [
    "EXCLUDED",
    "MAPPINGS",
    "DirectionKind",
    "InteractionMapping",
    "LigandFeature",
    "PointRule",
    "build_feature",
    "feature_key",
    "fold_symmetry",
    "mapping_for",
    "mean_direction",
    "orient_towards",
    "point_from_atoms",
    "position_statistics",
    "residue_group",
    "ring_normal",
]
