"""軌道から相互作用を拾う層。

- `molecules.py` … 軌道を ProLIF に渡せる分子にする。**MDAnalysis の結合次数推測は
  実在のタンパク質で破綻するので使わない**（理由はモジュールの docstring）。
- `fingerprint.py` … ProLIF による検出。**入力は重ね合わせ済みの座標**なので、
  「重ね合わせてから点を拾う」順序が構造として現れる。
- `rank.py` … 指標の集計とティア・順位付け。
"""

from .fingerprint import (
    FingerprintResult,
    Observation,
    interaction_names,
    run_fingerprint,
)
from .molecules import ChainTemplate, TopologyTemplates, load_templates, to_prolif
from .rank import GroupedObservations, RankedInteraction, rank_groups

__all__ = [
    "ChainTemplate",
    "FingerprintResult",
    "GroupedObservations",
    "Observation",
    "RankedInteraction",
    "TopologyTemplates",
    "interaction_names",
    "load_templates",
    "rank_groups",
    "run_fingerprint",
    "to_prolif",
]
