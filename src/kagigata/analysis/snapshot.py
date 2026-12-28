"""投入構造 1 つの行から、測っていない数値を落とす。**唯一の絞り口。**

## なぜ `analysis/rank.py` を分岐させないか

あのモジュールの docstring は「スコアは物理量ではない」から始まる MD についての
一貫した主張で、`if mode == "snapshot"` を足すと**全ての行の前提が二重になる**。
だから `rank_groups` は今までどおり走らせ（計算するのはスナップショットが残す量
そのもの — 距離・点・クラスタ・fdef の印）、**そのあとで落とす**。

退化した値を計算して捨てるのは無駄に見えるが、1 行あたり 1 ms 程度である。
代わりに得られるのは「MD の数値が 1 つも動かない」という保証で、
`ANALYSIS_VERSION` と `RANKING_VERSION` を上げなくてよい根拠がそこにある。

## 2 か所で落とす（どちらも同じ表を読む）

1. `finalise` — `analyse_and_export` が `rows_for` のあとに呼ぶ。本線。
2. `redact_row` — `exports/csv_out.rows_for` の各行の最後。**保険。**
   `rank_groups → rows_for` を直に呼ぶ経路（テストと `rank` の一部）があるので、
   行自身の `source_mode` を見て効くようにしてある。候補の行の印が落ちた
   という過去の壊れ方（`_mark_candidate` が `csv_out` に在る理由）と同じ形である。

落とす列の表は `io/single_frame.py` にあり、**既定は「空にする」**。あとで
判断せずに足された列は、未獲得の数値を漏らすのではなく消える。
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Final

from ..io.columns import flag_names
from ..io.single_frame import BLANK
from ..io.vocabulary import SNAPSHOT_MODE

#: 検出されたことを残す列。`occupancy` を空にする代わりにこれが持つ。
#:
#: **`occupancy = 1.0` を出さない理由。** あれは `core=True` でファイル中で最も
#: 読まれる数であり、全行 1.00 は持続性指標の最大値として読まれる。しかも
#: 消費先が 4 つ（2D 図の辺の太さ・ビューアのつまみ・`.pml` のラベル・
#: 候補の行の印）あり、それぞれ別の形で悪化させる。
DETECTED_COLUMN = "snapshot_detected"

#: `flags` から落とす印。**測っていない量について主張する印である。**
#:
#: `flags` は列としては `measured`（候補の印や帰属の不定はそのまま意味を持つ）だが、
#: 中身に MD 由来の印が混ざる。1 フレームでは:
#:
#: - `lifetime_mostly_censored` が**全行に必ず付く**（1 つのエピソードが
#:   最初と最後のフレームに触るので定義上すべて打ち切り）。空にした寿命について
#:   主張する印になる
#: - `no_ci_low_n_eff` は「区間を出していない」の注記だが、スナップショットでは
#:   `n_eff` の概念自体が無い（指標の系列が存在しない）
#: - `pose_drifted` / `frame_unreliable` は動く機会と重ね合わせを前提にしている
#: - `not_localized` は多峰性の検査を通ったことを含意する（1 点では検査が走らない）
MD_ONLY_FLAGS: Final[frozenset[str]] = frozenset(
    {
        "lifetime_mostly_censored",
        "no_ci_low_n_eff",
        "pose_drifted",
        "frame_unreliable",
        "not_localized",
    }
)


def is_snapshot_row(row: dict[str, Any]) -> bool:
    """その行が投入構造 1 つから出たものか。**行自身が名乗る値で見る。**"""
    return str(row.get("source_mode") or "") == SNAPSHOT_MODE


def was_detected(row: dict[str, Any]) -> bool:
    """この接触が観測されたか。**モードに依らない述語。**

    候補の行の印（`alternative_point_definition` / `candidate_not_observed`）は
    「観測されたか」で決まる。MD では `occupancy > 0` がそれを表すが、
    スナップショットでは `occupancy` を空にするので、同じ問いに 2 つの出所で答える:
    `snapshot_detected` が既に書かれていればそれ、無ければ占有率。

    **ここを分けないと検索クエリから候補の行が静かに消える** —
    `exports/query_points._unusable_reason` が `candidate_not_observed` の行を
    落とすので、全候補が未観測の印を付けられると実在の候補まで落ちる。
    """
    value = row.get(DETECTED_COLUMN)
    if isinstance(value, bool):
        return value
    text = str(value if value is not None else "").strip().lower()
    if text in ("true", "false"):
        return text == "true"
    try:
        return float(row.get("occupancy") or 0.0) > 0.0
    except (TypeError, ValueError):  # pragma: no cover - 占有率は必ず数値で入る
        return False


def redact_row(row: dict[str, Any]) -> None:
    """1 行から、測っていない数値を落とす。**スナップショットの行だけ。**

    **検出の事実を先に取り出してから空にする。** 順序を逆にすると
    `snapshot_detected` が全行 `False` になる（一度そうなった。`rows_for` が
    行ごとに空にするので、あとの工程からは占有率が見えない）。

    `BLANK` の列を空文字にする。削除ではなく空にするのは、出力 CSV の列の集合が
    モードで変わらないこと（`extrasaction="ignore"` と `dict.fromkeys` の前提）を
    保つためである。**何度呼んでも同じ結果になる**（2 つの入口があるので要る性質）。
    """
    if not is_snapshot_row(row):
        return
    if not str(row.get(DETECTED_COLUMN) if row.get(DETECTED_COLUMN) is not None else "").strip():
        row[DETECTED_COLUMN] = was_detected(row)
    for name in BLANK:
        if name in row:
            row[name] = ""
    if "flags" in row:
        row["flags"] = strip_md_flags(row.get("flags"))


def strip_md_flags(flags: Any) -> str:
    """`flags` から MD 由来の印を落とす。**順序は保つ。**

    空にした列について主張する印を残すと、列が空であることの意味が壊れる
    （`lifetime_mostly_censored` は 1 フレームでは全行に必ず付く）。
    """
    return ";".join(flag for flag in flag_names(flags) if flag not in MD_ONLY_FLAGS)


def finalise(
    rows: list[dict[str, Any]],
    ranked: list[Any],
    *,
    config: Any = None,
    burial_a2: dict[str, float] | None = None,
) -> None:
    """ポーズ 1 つぶんの行を仕上げる。本線の絞り口。

    順に 3 つやる。**順序が意味を持つ**:

    1. 測っていない数値を落とす（`redact_row`）。検出の事実はその中で先に取り出す。
    2. 幾何スコアの `Q_*` を入れる（`config` が渡されたときだけ）。
    3. **選択順を振る。** これが無いと kagiana のクエリの上位 K が「CSV の先頭
       K 行」に静かに変わる（`query_points._rank_of` が空を `10**9` に落とすため）。

    `config` を渡さない呼び手（旧いテストなど）では 1 だけを行う。
    """
    for row in rows:
        redact_row(row)
    if config is None:
        return

    # **行と `ranked` の対応は `rows_for` の入れ子をそのまま再現する。**
    # あちらは `for item in ranked: for subsite in (subsites or [None])` で
    # 行を出すので、同じ数だけ item を並べれば 1 対 1 になる。添字や鍵で
    # 突き合わせようとすると、サブサイトが 2 つある接触でずれる。
    paired: list[tuple[Any, Any]] = []
    for item in ranked:
        for site in getattr(item.cluster, "subsites", None) or [None]:
            paired.append((item, site))
    for row, (item, site) in zip(rows, paired, strict=False):
        if is_snapshot_row(row):
            group = getattr(item, "group", None)
            if group is not None and getattr(site, "records", None):
                group = replace(group, records=list(site.records))
            _apply_score(row, group, config, burial_a2 or {})
    _assign_snapshot_ranks(rows)


def _apply_score(row: dict[str, Any], group: Any, config: Any, burial_a2: dict[str, float]) -> None:
    """1 行に `Q_*` と `snapshot_score` を入れる。"""
    from .snapshot_score import burial_of, group_metrics, score_of

    metrics: dict[str, Any] = {}
    if group is not None:
        metrics.update(group_metrics(group))
    quality, area = burial_of(row, burial_a2, config.snapshot.burial_saturate_a2)
    if quality is not None:
        metrics["Q_burial"] = round(quality, 6)
        metrics["contact_buried_a2"] = area

    # **観測されていない行には合成値を出さない。**
    #
    # 未観測の候補（`candidate_not_observed`）には接触の幾何が無いので、
    # 計算できる項は相手残基の埋没度だけである。`score_of` は計算できた項で
    # 再正規化するので、**埋没度 1 つが満点のスコアになる**（実測: A:7 の
    # `MetalDonor` が `snapshot_detected=False` / `n_pair_observations=0` のまま
    # `snapshot_score=1.0` を出し、観測された接触の 0.576792 を上回って
    # 選択順の 1 位に座った）。
    #
    # `Q_burial` と `contact_buried_a2` は残基について測った値なので残す。
    # **合成値だけを止める** — 止めるべきは「接触の質」を名乗ることである。
    score = score_of(metrics, config) if was_detected(row) else None
    for name, value in metrics.items():
        if name in row:
            row[name] = value

    # **観測が 1 つなら、ばらつきを出さない。**
    #
    # `sd_distance_a` / `sd_angle_deg` は原子対の組み合わせの標準偏差なので、
    # 観測が 1 つだと必ず 0.0 になる。あれは「ばらつきが無い」ではなく
    # 「ばらつきを測る 2 点目が無い」である（`sigma_within_run` が 1 点では
    # 空になるのと同じ理屈。`analysis/rank.py` の `position_spread`）。
    # 実測で 48 行のうち 8 行が 0.0 を出していた。
    if int(metrics.get("n_pair_observations") or 0) < 2:
        for name in ("sd_distance_a", "sd_angle_deg"):
            if name in row:
                row[name] = ""
    if "snapshot_score" in row:
        row["snapshot_score"] = "" if score is None else score
    if "snapshot_score_profile" in row:
        row["snapshot_score_profile"] = config.snapshot.profile


def _assign_snapshot_ranks(rows: list[dict[str, Any]]) -> None:
    """選択順と種内順位。**候補の行は主の行から受け継ぐ。**

    主の行だけを採番するのは MD 経路と同じ規則である（`analysis/rank.py`）。
    候補が独立に並ぶと、1 つの部位が上位を占める。
    """

    def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
        score = row.get("snapshot_score")
        value = float(score) if isinstance(score, int | float) else None
        return (
            value is None,
            -(value or 0.0),
            str(row.get("interaction_type") or ""),
            int(float(row.get("protein_resseq") or 0)),
            str(row.get("interaction_id") or ""),
        )

    snapshot_rows = [row for row in rows if is_snapshot_row(row)]
    primaries = [row for row in snapshot_rows if not str(row.get("candidate_of") or "").strip()]
    ordered = sorted(primaries, key=sort_key)

    ranks: dict[str, int] = {}
    within: dict[str, int] = {}
    by_type: dict[str, int] = {}
    # **採番の単位は「相互作用」で、行ではない。** `rows_for` はサブサイトごとに
    # 行を出すので、同じ接触の 2 行は同じ順位を持つ（MD 経路と同じ規則）。
    for row in ordered:
        key = _primary_key_of(row)
        if key in ranks:
            row["snapshot_rank"] = ranks[key]
            row["snapshot_rank_within_type"] = within[key]
            continue
        interaction = str(row.get("interaction_type") or "")
        by_type[interaction] = by_type.get(interaction, 0) + 1
        ranks[key] = len(ranks) + 1
        within[key] = by_type[interaction]
        row["snapshot_rank"] = ranks[key]
        row["snapshot_rank_within_type"] = within[key]

    for row in snapshot_rows:
        parent = str(row.get("candidate_of") or "").strip()
        if not parent:
            continue
        # **親の順位を受け継ぐ。** 親が引けないときは空のまま（推測しない）。
        for source, name in ((ranks, "snapshot_rank"), (within, "snapshot_rank_within_type")):
            value = source.get(parent)
            row[name] = value if value is not None else ""

    # 採番後に並べる。先に動かすと finalise で ranked との対応が壊れる。
    # 同順位では主のサブサイトが先、次に候補。親不明は末尾に置く。
    snapshot_rows.sort(
        key=lambda row: (
            row.get("snapshot_rank") or len(rows) + 1,
            bool(row.get("candidate_of")),
        )
    )
    ordered_rows = iter(snapshot_rows)
    rows[:] = [next(ordered_rows) if is_snapshot_row(row) else row for row in rows]


def _primary_key_of(row: dict[str, Any]) -> str:
    """主の行の識別子。**サブサイトの接尾辞を落とす。**

    `candidate_of` 列が指すのがこの形である（`exports/csv_out._candidate_of`）。
    """
    return re.sub(r"-s\d+$", "", str(row.get("interaction_id") or ""))


__all__ = [
    "DETECTED_COLUMN",
    "MD_ONLY_FLAGS",
    "finalise",
    "is_snapshot_row",
    "redact_row",
    "strip_md_flags",
    "was_detected",
]
