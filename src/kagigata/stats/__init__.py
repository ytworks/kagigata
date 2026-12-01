"""統計。**MD も GPU も要らず、完全に単体テストできる。**

だから `pharm/` より先に固める。相互作用の検出より、そこから数字を作る過程のほうが
静かに間違いやすい。

- `bootstrap.py` … 自己相関を考慮した信頼区間と有効サンプル数
- `lifetimes.py` … フリッカーフィルタ、イベント検出、Kaplan–Meier の寿命
- `cluster.py` … 点群の多峰性の検出とサブサイトへの分割
"""

from .bootstrap import (
    effective_sample_size,
    integrated_autocorrelation_time,
    moving_block_bootstrap,
    occupancy_with_ci,
)
from .cluster import ClusterResult, Subsite, split_point_cloud
from .lifetimes import debounce, episodes, lifetime_stats

__all__ = [
    "ClusterResult",
    "Subsite",
    "debounce",
    "effective_sample_size",
    "episodes",
    "integrated_autocorrelation_time",
    "lifetime_stats",
    "moving_block_bootstrap",
    "occupancy_with_ci",
    "split_point_cloud",
]
