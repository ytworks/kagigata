"""2D 図の**辺ごとの占有率**をフレーム記録から数える。

`lignetwork.py` から切り出した（600 行の上限）。あちらは「どんな辺を引くか」、
`ligand_atoms.py` は「辺がどの原子に付くか」、ここは「その辺が何フレーム
成立していたか」。

## 数える単位は**図に描かれる辺**である

レビュー指摘 [P1] 4 巡。単位を 3 回間違えた。どれも「絵が区別している単位で
数える」という同じ問いに半歩ずつ近づいていた:

| 巡 | 数えた単位 | 反例（実測） |
|---|---|---|
| 1 | 群の `occupancy` × 観測点の割合 | 2 原子が**同時に** 12/12 接触して各 50%（正しくは各 100%）|
| 2 | 座標を決めた原子（`point_atoms`） | 同じ環の C1 と C2 が同じ桶に入り、C1 に 100% の辺 1 本 |
| 3 | prolif の一致した原子の**組** | ジメチルエーテルの O2 で、角度に使う隣接炭素が替わると組が分かれ、12/12 が 50% の辺 2 本（閾値 0.6 で両方消えた）|
| 4 | **(残基, 種, 描かれる原子)** ← いま | メトキシエタンで `ligand_feature_id` が `c1-2` と `c2-3` に分かれても、描かれるのは同じ O3 → 和集合を取る |

**図は `ligand_feature_id` を区別しない。** 描かれるのは「どの原子から、どの残基へ、
どの種で」の 3 つだけなので、集計もそれで行い、**閾値はその統合後の値に当てる**。

## 分母は宣言（`frames_coverage.json`）が決める

レビュー指摘 [P2] 2 巡。記録の中のフレーム数を分母にすると、記録が欠けたときに
**分母も一緒に縮んで占有率が過大になり、しかも実測値として出る**:

- 不成立の末尾 6 フレームが欠けると 3/12（25%）が 3/6（50%）に
- 宣言されたレプリカが**丸ごと**欠けると、rep0 12/12・rep1 0/12 の 50% が 100% に

だから `runs_by_mode` が宣言する **run の集合と各 run のフレーム数の両方**を
照合し、どちらかが足りなければ**推定に倒す**。宣言が無い・ポーズに帰属できない
（旧形式の `runs` だけ）場合も照合できないので推定にする。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from .cooccurrence import _is_true
from .ligand_atoms import PI_INTERACTIONS, names_of, residue_label, text_of

#: 辺の端点。非 π は描かれる原子の番号、π は環の定義原子のラベル。
EndpointKey = int | str

#: 図に描かれる辺の同定。**`ligand_feature_id` は入らない**（図が区別しない）。
EdgeKey = tuple[str, str, EndpointKey]


@dataclass
class EdgeFrames:
    """1 本の辺について、run ごとの成立フレームと描画に要るもの。"""

    #: run → 成立したフレーム。**分子。** 分母は宣言が決める。
    hits: dict[str, set[int]] = field(default_factory=dict)
    #: prolif に渡す原子の組 → 現れた回数。**描画に使う組を選ぶため。**
    #: 鍵は描かれる原子 1 つだが、prolif には角度に使う隣の原子まで渡す。
    tuples: dict[tuple[int, ...], int] = field(default_factory=dict)
    #: 帰属した観測の距離（Å）。辺ごとの距離を出すため。
    distances: list[float] = field(default_factory=list)

    def atoms(self) -> tuple[int, ...] | None:
        """prolif に渡す原子の組。**最も多く現れた組**（同数なら並びで決める）。"""
        if not self.tuples:
            return None
        return max(sorted(self.tuples), key=lambda atoms: self.tuples[atoms])

    def distance(self) -> float | None:
        return sum(self.distances) / len(self.distances) if self.distances else None

    def occupancy(self, declared: dict[str, int]) -> float | None:
        """占有率。**run 等重み**（CSV の `occupancy` と同じ定義）。

        分母は宣言された各 run のフレーム数。重み付けをそろえるのは、同じ
        成果物の中に 2 つの占有率の定義を作らないため（計画 §4.1）。
        """
        values = [
            len(self.hits.get(run, set())) / total for run, total in declared.items() if total
        ]
        return sum(values) / len(values) if values else None


@dataclass
class Index:
    """ある成果物（1 ポーズ）の辺ごとの記録と、照合の結果。"""

    edges: dict[EdgeKey, EdgeFrames] = field(default_factory=dict)
    #: 記録を実測として使えるか。偽なら呼び出し側は CSV から推定する。
    trustworthy: bool = False
    #: 使えない理由（記録に残す）。
    reason: str = ""


def _coverage_of(record: dict[str, Any]) -> tuple[str, str, str]:
    """網羅性を見る単位。**`ligand_feature_id` まで入れる。**

    レビュー指摘 [P2]: 辺の鍵（`ligand_feature_id` を畳んだもの）で網羅性も見て
    いたので、**ある特徴群の欠損が別の特徴群の不成立行に隠れた**。実測 —
    メトキシエタンで `c2-3` のフレーム 6〜11 を抜いても、`c1-2` の不成立行が
    その番号を埋めるので照合が素通りし、12/12 の辺が 50%（推定注記なし）に
    なって閾値 60% で消えた。

    **統合するのは成立フレーム、照合するのは元の群。** 単位が違う。
    """
    residue, interaction = _group_of(record)
    return (residue, interaction, text_of(record.get("ligand_feature_id")))


def _group_of(record: dict[str, Any]) -> tuple[str, str]:
    """(残基ラベル, 相互作用種)。**`ligand_feature_id` は入らない**（辺の鍵）。"""
    return (
        residue_label(
            record.get("protein_resname"),
            record.get("protein_resseq"),
            record.get("protein_icode"),
            record.get("protein_chain"),
        ),
        text_of(record.get("interaction_type")),
    )


def edge_key_of_row(row: dict[str, Any], protein: str, endpoint: EndpointKey) -> EdgeKey:
    return (protein, text_of(row.get("interaction_type")), endpoint)


def untagged_records_are_usable(modes: set[str]) -> bool:
    """`binding_mode_id` が空の記録を使ってよいか。**候補が 1 つのときだけ。**

    レビュー指摘 [P2] 2 巡。空タグを全モードで採用していたので、`pose_0` 25%・
    `pose_1` 75% の入力で両方 50% になり、タグ付きと混在する場合でも `pose_0` の
    25% が 50%（実測扱い）になった。**run の所属は宣言が持つ**ので、候補を絞る
    前に run で濾すのが本筋である（`runner/viewer.py`）。これはその補助。
    """
    return len(modes) <= 1


def is_pi(interaction: str) -> bool:
    return interaction in PI_INTERACTIONS


def pi_endpoint(record: dict[str, Any]) -> str | None:
    """π 系の端点。**環そのもの**（座標を決めた原子のラベル）。

    列が無い記録（形式 7 以前）では `None` — 帰属の根拠が無いので推定に倒す。
    """
    atoms = names_of(record.get("point_atoms"), ";")
    return "+".join(sorted(atoms)) if atoms else None


def _coverage_problem(
    seen: dict[tuple[str, str, str], dict[str, set[int]]], declared: dict[str, int]
) -> str:
    """宣言と記録を照合する。問題が無ければ空文字。

    **フレーム番号の集合が宣言と厳密に一致することを見る**（レビュー指摘 [P2]
    3 巡）。

    | 巡 | 見ていたもの | 素通りした反例 |
    |---|---|---|
    | 1 | 記録の中のフレーム数を分母にする | 不成立の末尾 6 件が欠けて 3/12 が 3/6 |
    | 2 | `len(frames) < total` | レプリカが**丸ごと**欠けると `None` を素通り |
    | 3 | 同上 | **宣言の範囲外**のフレーム 12・13・14 を足すと 15/12 = **125%**（幅 7.5）|

    だから `frames == {0, …, total-1}` を要求する。多い・少ない・番号が違う、の
    3 通りを 1 つの比較で捕まえる（実測で、本番の記録はこの形になっている）。
    """
    for group, by_run in seen.items():
        where = f"{group[0]} {group[1]} {group[2]}".rstrip()
        for run, total in declared.items():
            frames = by_run.get(run)
            if frames is None:
                return f"宣言された run {run} の記録が無い（{where}）"
            expected = set(range(total))
            if frames == expected:
                continue
            extra = sorted(frames - expected)[:3]
            missing = sorted(expected - frames)[:3]
            return (
                f"run {run} の記録が宣言（{total} フレーム）と一致しない"
                f"（記録 {len(frames)} 件"
                + (f"、範囲外 {extra}" if extra else "")
                + (f"、欠け {missing}" if missing else "")
                + f"、{where}）"
            )
    return ""


def coverage_keys_of_rows(rows: list[dict[str, Any]], protein_of: Any) -> set[tuple[str, str, str]]:
    """出力 CSV の**主の行**が名乗る特徴群。照合の対象はこれである。

    レビュー指摘 [P2]: 照合を記録の側から回していたので、**ある特徴群の記録が
    丸ごと無いと、その群が `seen` に現れず照合が空振りした**（実測: メトキシエタンの
    `c2-3` の記録を全件消すと 50% が実測扱いで出た）。
    **「有るものを検める」のではなく「有るべきものが有るか」を検める**必要がある。
    """
    found: set[tuple[str, str, str]] = set()
    for row in rows:
        if text_of(row.get("candidate_of")):
            continue
        found.add(
            (
                protein_of(row),
                text_of(row.get("interaction_type")),
                text_of(row.get("ligand_feature_id")),
            )
        )
    return found


def build(
    records: list[dict[str, Any]],
    *,
    endpoint_of: Any,
    declared: dict[str, int] | None,
    expected_groups: set[tuple[str, str, str]] | None = None,
) -> Index:
    """フレーム記録を**辺ごと**に畳む。

    `endpoint_of(record, interaction)` は `(端点, prolif に渡す組)` を返す。
    `None` なら帰属不能。

    `declared` は `frames_coverage.json` が宣言する run → フレーム数。
    **`None` なら照合できないので実測として使わない。**

    `expected_groups` は出力 CSV の主の行が名乗る特徴群。**記録が丸ごと無い群を
    捕まえるのに要る**（`coverage_keys_of_rows`）。
    """
    index = Index()
    if not declared:
        index.reason = "解析フレーム数の宣言が無い（またはポーズに帰属できない）"
        return index
    if not records:
        index.reason = "フレーム記録が無い"
        return index

    # **網羅性は元の特徴群ごとに、成立フレームは辺ごとに。** 単位が違う
    # （レビュー指摘 [P2]: 辺の鍵で網羅性を見ると、ある群の欠損が別の群の
    # 不成立行に隠れた）。
    seen: dict[tuple[str, str, str], dict[str, set[int]]] = {}
    unattributable = ""
    bad_frame = ""
    for record in records:
        group = _group_of(record)
        run = text_of(record.get("run_id"))
        frame = frame_number(record.get("frame"))
        if frame is None:
            # **丸めない・落とさない。** 落としても数が変わるので、
            # 記録そのものを信用しないほうが正しい。
            bad_frame = f"フレーム番号が整数でない（{record.get('frame')!r}、run {run}）"
            continue
        seen.setdefault(_coverage_of(record), {}).setdefault(run, set()).add(frame)
        # **`_is_true` を通す。** CSV から読み直すと `present` は文字列になり、
        # `bool("False")` は真である（実測: Parquet で 25% が CSV 経由で 100%）。
        if not _is_true(record.get("present")):
            continue
        found = endpoint_of(record, group[1])
        if found is None:
            unattributable = f"端点を決められない記録がある（{group[0]} {group[1]}）"
            continue
        endpoint, atoms = found
        edge = index.edges.setdefault((group[0], group[1], endpoint), EdgeFrames())
        edge.hits.setdefault(run, set()).add(frame)
        if atoms:
            edge.tuples[atoms] = edge.tuples.get(atoms, 0) + 1
        distance = _float_of(record.get("distance_a"))
        if distance is not None:
            edge.distances.append(distance)

    # **CSV が名乗る群が記録に 1 件も無い**のを先に捕まえる（記録の側から
    # 回すだけでは、丸ごと無い群が現れないので空振りする）。
    missing_group = ""
    for key in sorted(expected_groups or ()):
        if key not in seen:
            missing_group = (
                f"出力 CSV が名乗る特徴群の記録が無い（{key[0]} {key[1]} {key[2]})".rstrip()
            )
            break

    problem = bad_frame or unattributable or missing_group or _coverage_problem(seen, declared)
    if problem:
        index.reason = problem
        return index
    index.trustworthy = True
    return index


def frame_number(value: Any) -> int | None:
    """フレーム番号。**有限で整数を表す値だけを受ける。** それ以外は `None`。

    レビュー指摘 [P3]: `int(float(...))` で丸めていたので、番号を
    `[0, 1, 2, 3.5]` にして 0 と 3.5 に成立記録を置くと **3.5 が 3 に変わり**、
    4 フレームの宣言と一致した扱いになって CSV の 25% が実測 50% になった。
    `inf` を混ぜると `OverflowError: cannot convert float infinity to integer` で
    `report` ごと停止した。

    **丸めない。落としもしない。** 落とすと数が変わるので、呼び出し側は
    「記録を信用しない」（推定に倒す）という扱いにする。
    """
    number = _float_of(value)
    if number is None or not isfinite(number) or not float(number).is_integer():
        return None
    return int(number)


def _float_of(value: Any) -> float | None:
    text = text_of(value)
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return None if number != number else number


__all__ = [
    "EdgeFrames",
    "EdgeKey",
    "EndpointKey",
    "Index",
    "build",
    "coverage_keys_of_rows",
    "edge_key_of_row",
    "frame_number",
    "is_pi",
    "pi_endpoint",
    "untagged_records_are_usable",
]
