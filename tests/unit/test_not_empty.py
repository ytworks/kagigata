"""**MD まで実行できた限り、結果が出る**（オーナーの要求仕様 2026-12-01）。

これは**機能のテスト**である。科学的な主張（「この接触は重要だ」）は検査しない。
検査するのは「出力が出ること」だけ:

- 退化した入力でも行が出る
- 退化した入力でも検索点が 1 点以上出る
- 全行にティアが付く（「ティア無し」という状態が無い）
- 不確かさ（`frame_verdict=RED`、`localized=False`、区間が出ない）で消えない

**なぜ要るか（実測）**: 手元の 9 run すべてで `core` が 0 件、`occupancy_ci95_lo`
が 553 行すべて空だった。GIPR は `frame_verdict` の境界を 0.044 Å 超えただけで
検索クエリが 0 点になった。どちらも「測った後の処理」が出力を消していた。

**短い run で `core` に入るべきかはここでは問わない。** 独立観測数は物理時間で
決まるので、2 ns で core に入らないのは統計として正しい。科学的な判定は本番の
長さ（100 ns）で行う（`docs/validation.md`）。
"""

from __future__ import annotations

from typing import Any

import pytest

from kagigata.analysis.rank import tier_of
from kagigata.config.schema import Config
from kagigata.exports.kagiana_query import select_points
from kagigata.io.vocabulary import TIERS


def _config() -> Config:
    return Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# ティアは必ず付く
# --------------------------------------------------------------------------
def test_every_row_gets_a_tier() -> None:
    """**「ティア無し」という状態が無い。** 条件に合わなければ `marginal`。

    ティアが付かない行があると、その行はリストに載っていても「仕分けされて
    いない」ことになる。退化した入力でも 3 つのうち 1 つを返すことを固定する。
    """
    config = _config()
    degenerate: list[dict[str, Any]] = [
        {},  # 何も無い
        {"occupancy": 0.0},
        {"occupancy": 0.05, "n_runs_observed": 0, "frame_verdict": "RED"},
        {"occupancy": 1.0, "occupancy_ci95_lo": None},
        {"occupancy": 1.0, "occupancy_ci95_lo": 0.05},
        {"occupancy": 0.5, "occupancy_ci95_lo": 0.74, "frame_verdict": "RED"},
    ]
    for metrics in degenerate:
        assert tier_of(metrics, config) in TIERS, f"ティアが付かない: {metrics}"


def test_the_tier_uses_the_bound_when_there_is_one_and_the_estimate_otherwise() -> None:
    """**規則が入力どおりに動くこと**だけを見る（機能のテスト）。

    下限が出ていればその下限で切り、出ていなければ点推定で切る。
    どの run 長で core に入るべきかは、ここでは問わない。
    """
    config = _config()
    core_cut = config.ranking.tier_core_ci_lo

    # 下限が無い → 点推定で切る。
    assert tier_of({"occupancy": core_cut}, config) == "core"
    assert tier_of({"occupancy": core_cut - 0.01}, config) != "core"

    # 下限がある → 下限で切る（点推定が高くても下限が低ければ core にしない）。
    assert tier_of({"occupancy": 1.0, "occupancy_ci95_lo": core_cut}, config) == "core"
    assert tier_of({"occupancy": 1.0, "occupancy_ci95_lo": core_cut - 0.01}, config) != "core"


def test_the_tier_ignores_the_frame_residual() -> None:
    """**座標のずれでティアを下げない。**

    `frame_verdict` は入力 PDB への重ね合わせ残差（出力座標がその分ずれる）で、
    占有率・寿命・再現性は MD 自身の座標系で測るので**残差とは独立**。
    実測で GIPR が境界を 0.044 Å 超えただけで主たる出力が空になった。
    """
    config = _config()
    base = {"occupancy": 1.0, "occupancy_ci95_lo": 0.9}
    for verdict in ("GREEN", "AMBER", "RED", "", None):
        assert tier_of(dict(base, frame_verdict=verdict), config) == "core", verdict


# --------------------------------------------------------------------------
# 検索点は空にならない
# --------------------------------------------------------------------------
def _point(rank: int, feature: str, **extra: Any) -> dict[str, Any]:
    return {
        "rank": rank,
        "pharmacophore_type": "Donor",
        "point_from_fdef": True,
        "x": float(rank),
        "y": 0.0,
        "z": 0.0,
        "protein_resseq": 100 + rank,
        "ligand_feature_id": feature,
        **extra,
    }


def test_uncertainty_does_not_empty_the_query() -> None:
    """**不確かさを理由に検索点を落とさない。**

    `frame_verdict=RED`（座標のずれ）と `localized=False`（点の雲が多峰）は
    どちらも測った不確かさで、点を出せない理由ではない。列に出して読み手に
    渡す。実測で GIPR はこの 2 つのうち前者だけで 0 点になった。
    """
    rows = [
        _point(1, "c0", frame_verdict="RED", localized=False),
        _point(2, "c1", frame_verdict="RED", localized=False),
    ]
    chosen = select_points(rows, top_k=4)
    assert len(chosen) == 2, f"不確かさで点が落ちた: {chosen}"


def test_the_query_is_not_empty_when_cooccurrence_cannot_be_checked() -> None:
    """**共起を確かめられなくても 1 点は出す。**

    1 点だけなら共起の問いが立たない（同じ考え方が `write_queries_per_mode` の
    `top_k if verified else 1` に既にある）。緩めたことは `report` に出る。
    """
    rows = [_point(1, "c0"), _point(2, "c1")]
    report: dict[str, Any] = {}
    chosen = select_points(rows, top_k=4, cooccurrence={}, report=report)
    assert len(chosen) == 1, f"共起が確かめられないと 0 点になった: {chosen}"
    assert report["relaxed"], "緩めたことが記録されていない"


def test_the_report_says_how_many_qualified_and_why_the_rest_fell() -> None:
    """**残した数だけでなく、満たした数と落とした理由を出す。**

    `n_query_points` は残した数なので、それだけでは「出せる点が他に無かったのか、
    上限で切ったのか」が区別できない。
    """
    rows = [
        _point(1, "c0"),
        _point(2, "c1"),
        _point(3, "c2", point_from_fdef=False),  # 形式を満たさない
    ]
    report: dict[str, Any] = {}
    chosen = select_points(rows, top_k=1, report=report)
    assert len(chosen) == 1, "上限どおりに切れていない"
    assert report["n_rows"] == 3
    assert report["n_usable"] == 2, report
    assert report["n_written"] == 1
    assert report["rejected"] == {"fdef にその族の定義が無い": 1}, report


def test_only_the_consumer_format_can_empty_the_query() -> None:
    """形式を満たす点が 1 つも無いときだけ 0 点になる。

    kagiana は同じ fdef で候補分子のフィーチャを探すので、**fdef に族の定義が
    無い点は原理的に当たらない**。これは消費側の形式の限界であり、こちらが
    勝手に作った理由ではない。このときも `pharmacophores.csv` の行は出る。
    """
    rows = [_point(1, "c0", point_from_fdef=False), _point(2, "c1", point_from_fdef=False)]
    report: dict[str, Any] = {}
    assert select_points(rows, top_k=4, report=report) == []
    assert report["n_usable"] == 0
    assert report["rejected"]["fdef にその族の定義が無い"] == 2


# --------------------------------------------------------------------------
# 区間が出せない行も順位に入る
# --------------------------------------------------------------------------
def test_a_short_constant_series_gets_a_low_bound_not_an_empty_one() -> None:
    """**厳密下限は捨てない。** 標本が少なければ低く出るだけ。

    実測でこのゲートが手元の 9 run すべての `occupancy_ci95_lo` を空にして
    いた（553 行）。下限の値そのものは run の長さで決まる。
    """
    import numpy as np

    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    short = occupancy_with_ci_by_run(
        {"r0": np.ones(100)},  # 1 ns = 独立観測 1 個
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
    )
    assert short["ci_lo"] == pytest.approx(0.05), short
    assert short["ci_basis"] == "zero_failure_exact"

    full = occupancy_with_ci_by_run(
        {"r0": np.ones(10000)},  # 100 ns = 独立観測 10 個
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
    )
    assert full["ci_lo"] == pytest.approx(0.7411, abs=1e-4), full
