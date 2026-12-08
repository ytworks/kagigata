"""2D 図の**辺ごとの占有率**をフレーム記録から数える。

`lignetwork.py` から切り出した（600 行の上限）。あちらは「どんな辺を引くか」、
`ligand_atoms.py` は「辺がどの原子に付くか」、ここは「その辺が何フレーム
成立していたか」。

## 数える単位は**辺の端点**である

レビュー指摘 [P1] 3 巡。単位を 2 回間違えた:

| 巡 | 数えた単位 | 反例（実測） |
|---|---|---|
| 1 | 群（`occupancy`）× 観測点の割合（`subsite_occupancy`） | 同じ残基に 2 原子が**同時に** 12/12 フレーム接触する入力で、どちらも 50%（正しくは各 100%）|
| 2 | 座標を決めた原子（`point_atoms`） | 同じ芳香環の C1 と C2 が 3/12 と 9/12 回接触する入力で、**両者の `point_atoms` は環全体なので同じ桶に入り**、C1 に 100% の辺が 1 本だけ付いた。ProLIF 付属の 5-HT1B–エルゴタミン軌道でも、PHE330.B と C30 の疎水接触が `ligand_atoms` では 35/84 フレームなのに図は 65/84 相当だった |

**絵の中で区別されている単位で数えなければ、絵と数が食い違う。** 絵の単位は
「その辺がリガンドのどの原子から出ているか」なので、**各観測の接触原子から
端点を決め、端点ごとに `(run, フレーム)` を重複除去する**。

π 系（環の重心に辺が付く種）だけは端点が環そのものなので、座標を決めた原子
（`point_atoms`）で桶を分ける。

## 記録から決められないときは推定と言う

形式 7 以前のフレーム記録には `point_atoms` 列が無い（レビュー指摘 [P2]）。
列が無いことを「0 フレーム成立」と読むと、**12/12 フレーム接触していた辺が
消えて `estimated_occupancy=False`（実測値のつもり）になる**。帰属の根拠が
記録に無いなら、群の占有率を使って**推定と明示する**。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .cooccurrence import _is_true
from .ligand_atoms import PI_INTERACTIONS, names_of, residue_label, text_of

#: 群の同定（出力 CSV の行とフレーム記録を突き合わせる鍵）。
GroupKey = tuple[str, str, str]

#: 辺の端点の同定。非 π は原子番号の並び、π は定義原子のラベル。
EndpointKey = tuple[int, ...] | str


@dataclass
class GroupFrames:
    """1 つの群について、run ごとの解析フレームと端点ごとの成立フレーム。"""

    #: run → その群について記録があるフレーム（成立・不成立の両方）。**分母。**
    frames: dict[str, set[int]] = field(default_factory=dict)
    #: 端点 → run → 成立したフレーム。**分子。**
    hits: dict[EndpointKey, dict[str, set[int]]] = field(default_factory=dict)
    #: 端点を決められなかった成立記録があるか（列が無い・原子名が引けない）。
    unattributable: bool = False

    def occupancy_of(self, endpoint: EndpointKey) -> float | None:
        """その端点の占有率。**run 等重み**（CSV の `occupancy` と同じ定義）。

        重み付けをそろえるのは、同じ成果物の中に 2 つの占有率の定義を作らない
        ため（計画 §4.1 は run 等重みを要求する）。
        """
        per_run = self.hits.get(endpoint)
        if per_run is None:
            return None
        values: list[float] = []
        for run, frames in self.frames.items():
            if not frames:
                continue
            values.append(len(per_run.get(run, set()) & frames) / len(frames))
        return sum(values) / len(values) if values else None


def group_key_of_row(row: dict[str, Any], protein: str) -> GroupKey:
    return (protein, text_of(row.get("interaction_type")), text_of(row.get("ligand_feature_id")))


def _group_key_of_record(record: dict[str, Any]) -> GroupKey:
    return (
        residue_label(
            record.get("protein_resname"),
            record.get("protein_resseq"),
            record.get("protein_icode"),
            record.get("protein_chain"),
        ),
        text_of(record.get("interaction_type")),
        text_of(record.get("ligand_feature_id")),
    )


def usable_modes(records: list[dict[str, Any]], modes: set[str]) -> set[str]:
    """`binding_mode_id` を持たない記録を**どのモードに使ってよいか**。

    レビュー指摘 [P2]: 旧形式の記録はモードを持たない。空文字を全モードで
    採用していたので、`pose_0` が 25%・`pose_1` が 75% の入力で**両方の図が
    50%**（混ざった値）になった。

    **区別できないなら使わない。** モードが 1 つしか無い成果物では空文字に
    曖昧さが無いので使う。2 つ以上あるなら、その記録は捨てて CSV から推定する。
    """
    if len(modes) <= 1:
        return set(modes)
    return {
        mode for mode in modes if any(text_of(r.get("binding_mode_id")) == mode for r in records)
    }


def build(
    records: list[dict[str, Any]],
    *,
    endpoint_of: Any,
) -> dict[GroupKey, GroupFrames]:
    """フレーム記録を群 → 端点 → フレームに畳む。

    `endpoint_of(record, interaction)` は**その観測の端点**を返す呼び出し可能。
    `None` を返したら帰属不能として印を付ける（`unattributable`）。
    """
    index: dict[GroupKey, GroupFrames] = {}
    for record in records:
        key = _group_key_of_record(record)
        group = index.setdefault(key, GroupFrames())
        run = text_of(record.get("run_id"))
        frame_number = record.get("frame")
        try:
            frame = int(float(str(frame_number)))
        except (TypeError, ValueError):
            continue
        group.frames.setdefault(run, set()).add(frame)
        # **`_is_true` を通す。** CSV から読み直すと `present` は文字列になり、
        # `bool("False")` は真である（レビュー指摘 [P2]: Parquet で 25% の接触が
        # `frames.csv` 経由では 100% になった）。既にある正規化を使う。
        if not _is_true(record.get("present")):
            continue
        endpoint = endpoint_of(record, key[1])
        if endpoint is None:
            group.unattributable = True
            continue
        group.hits.setdefault(endpoint, {}).setdefault(run, set()).add(frame)
    return index


def pi_endpoint(record: dict[str, Any]) -> str | None:
    """π 系の端点。**環そのもの**（座標を決めた原子のラベル）。

    列が無い記録（形式 7 以前）では `None` — 帰属の根拠が無いので推定に倒す。
    """
    atoms = names_of(record.get("point_atoms"), ";")
    return "+".join(sorted(atoms)) if atoms else None


def is_pi(interaction: str) -> bool:
    return interaction in PI_INTERACTIONS


__all__ = [
    "EndpointKey",
    "GroupFrames",
    "GroupKey",
    "build",
    "group_key_of_row",
    "is_pi",
    "pi_endpoint",
    "usable_modes",
]
