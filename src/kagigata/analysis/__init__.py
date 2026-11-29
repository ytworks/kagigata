"""軌道から相互作用を拾う層。

`fingerprint.py` が ProLIF のラッパ。本プロダクト固有なのは、**フレームを参照
座標系に戻してから点を拾う**ところと、presence / strict の 2 セットのカットオフで
2 回かけて**カットオフ感度を出す**ところ。
"""

from .fingerprint import (
    FingerprintResult,
    Observation,
    interaction_names,
    occupancy_series,
    run_fingerprint,
    with_rdkit_aromaticity,
)

__all__ = [
    "FingerprintResult",
    "Observation",
    "interaction_names",
    "occupancy_series",
    "run_fingerprint",
    "with_rdkit_aromaticity",
]
