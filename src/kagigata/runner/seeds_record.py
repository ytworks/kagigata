"""どの run にどの種を使ったかの記録。**種無しの RNG をどこにも置かない。**

`provenance.json` の `seeds` に入る。乱数を使う経路（ドッキングと MD）では
run ごとの種を導出して記録し、使わない経路では**何も記録しない** — 種の記録は
「この run はこの種で走った」という主張なので、走っていない run の行は嘘になる。

調製の水素付加の種はここではなく系の記録（`system.json` の `hydrogen_seed`）が
持つ。あちらは run ではなく**構造**に属するからである（1 つの構造を複数の run が
共有する）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..config.schema import Config
from ..io.vocabulary import SNAPSHOT_MODE
from ..seeds import seed_for

if TYPE_CHECKING:  # pragma: no cover - 型のためだけの import
    from ..specs import PoseSpec


@dataclass(frozen=True)
class NamedRun:
    """`run_id` だけを持つ入れ物（種の記録に使う）。"""

    run_id: str


def seeds_of(row: Any, poses: list[PoseSpec], config: Config) -> list[tuple[Any, int]]:
    """導出した種を (run_id, 種) で列挙する。**全部 provenance に記録する**
    （種無しの RNG をどこにも置かない、が設計判断。計画 §10）。

    **スナップショットは空を返す。** 乱数を 1 つも使わない（ドッキングも MD も
    最小化も無く、解析は同じ構造に対して決定的である）ので、導出した種を
    記録すると**存在しない run の種**が provenance に並ぶ。種の記録は
    「この run はこの種で走った」という主張なので、走っていない run の行は嘘になる。
    """
    if row.mode == SNAPSHOT_MODE:
        return []
    replicas = row.replicas or config.md.replicas
    out: list[tuple[Any, int]] = []
    for pose in poses:
        for replica in range(replicas):
            run_id = f"{row.row_id}/pose_{pose.pose_index}/rep_{replica}"
            out.append(
                (NamedRun(run_id), seed_for(config.seed, row.row_id, pose.pose_index, replica))
            )
    return out


@dataclass(frozen=True)
class _NamedRun:
    """`run_id` だけを持つ入れ物（種の記録に使う）。"""

    run_id: str


__all__ = ["NamedRun", "seeds_of"]
