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
    #: 端点 → prolif に渡す原子の組 → 現れた回数。**描画に使う組を選ぶため。**
    #: 鍵は描かれる原子だが、prolif には角度に使う隣の原子まで渡す必要がある。
    tuples: dict[EndpointKey, dict[tuple[int, ...], int]] = field(default_factory=dict)
    #: 端点 → 帰属した観測の距離（Å）。**辺ごとの距離を出すため**（レビュー指摘
    #: [P2]: 群平均を全ての辺に渡していたので、3.50 Å と 4.50 Å の接触が
    #: どちらも `4.25Å` と表示された）。
    distances: dict[EndpointKey, list[float]] = field(default_factory=dict)
    #: 端点を決められなかった成立記録があるか（列が無い・原子名が引けない）。
    unattributable: bool = False

    def atoms_for(self, endpoint: EndpointKey) -> tuple[int, ...] | None:
        """その端点を描くために prolif に渡す原子の組。**最も多く現れた組**。

        同数なら並びで決める（経路によって図が変わらないように）。
        """
        counts = self.tuples.get(endpoint)
        if not counts:
            return None
        return max(sorted(counts), key=lambda atoms: counts[atoms])

    def distance_of(self, endpoint: EndpointKey) -> float | None:
        """その端点に帰属した観測の平均距離（Å）。無ければ `None`。"""
        values = self.distances.get(endpoint) or []
        return sum(values) / len(values) if values else None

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


def untagged_records_are_usable(modes: set[str]) -> bool:
    """`binding_mode_id` が空の記録を使ってよいか。**候補が 1 つのときだけ。**

    レビュー指摘 [P2] 2 巡。1 巡目は旧形式の記録が全モードに混ざっていた
    （`pose_0` 25%・`pose_1` 75% の入力で両方 50%）。2 巡目は**タグ付きと
    タグなしが混在する**場合で、`pose_0` のタグ付き run が 1/4、もう一方の run が
    3/4 でタグなしという入力で、`pose_0` の図が 25% のはずが **50%（実測扱い）**
    になった。

    **候補が複数あるなら、空タグはどのモードにも入れない。** 帰属を特定できた
    記録だけを渡し、足りなければ CSV から推定する。
    """
    return len(modes) <= 1


def build(
    records: list[dict[str, Any]],
    *,
    endpoint_of: Any,
    expected_frames: dict[str, int] | None = None,
) -> dict[GroupKey, GroupFrames]:
    """フレーム記録を群 → 端点 → フレームに畳む。

    `endpoint_of(record, interaction)` は**その観測の `(端点, 原子の組)`** を返す
    呼び出し可能。`None` を返したら帰属不能として印を付ける（`unattributable`）。

    `expected_frames`（run → 解析フレーム数）を渡すと**分母を照合する**。
    レビュー指摘 [P2]: 記録から不成立の末尾 6 フレームだけが欠けると、
    3/12（25%）の接触が **3/6（50%）**になり、推定の注記も付かなかった。
    記録が宣言より短い群は帰属不能に倒す。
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
        found = endpoint_of(record, key[1])
        if found is None:
            group.unattributable = True
            continue
        endpoint, atoms = found
        group.hits.setdefault(endpoint, {}).setdefault(run, set()).add(frame)
        if atoms:
            counts = group.tuples.setdefault(endpoint, {})
            counts[atoms] = counts.get(atoms, 0) + 1
        distance = _float_of(record.get("distance_a"))
        if distance is not None:
            group.distances.setdefault(endpoint, []).append(distance)

    if expected_frames:
        _flag_short_records(index, expected_frames)
    return index


def _float_of(value: Any) -> float | None:
    text = text_of(value)
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return None if number != number else number


def _flag_short_records(index: dict[GroupKey, GroupFrames], expected: dict[str, int]) -> None:
    """宣言されたフレーム数より記録が短い群を**帰属不能**にする。

    分母が縮むと占有率が過大になり、しかも「実測値」として出てしまう
    （レビュー指摘 [P2] の実測: 3/12 が 3/6 になった）。宣言は
    `frames_coverage.json` が持つ（記録とは独立した記録）。
    """
    for group in index.values():
        for run, declared in expected.items():
            frames = group.frames.get(run)
            if frames is None or len(frames) >= declared:
                continue
            group.unattributable = True
            break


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
    "untagged_records_are_usable",
]
