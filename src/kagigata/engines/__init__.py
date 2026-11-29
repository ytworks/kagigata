"""計算エンジン。狭いインタフェース越しに置き、差し替えられるようにする。

- `backend.py` … MD のバックエンド（cuPotential / stock OpenMM）。**既定は
  cuPotential**で、実測で stock の約 2.9 倍。無ければ stock に落ち、落ちたことを記録する。
"""

from .backend import (
    Backend,
    BackendError,
    CuPotential,
    StockOpenMM,
    get_backend,
    resolve_backend,
)

__all__ = [
    "Backend",
    "BackendError",
    "CuPotential",
    "StockOpenMM",
    "get_backend",
    "resolve_backend",
]
