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

from kagigata.analysis.rank import score_of, tier_of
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
    """**共起を確かめられなくても点は出す。**

    共起は点の採否ではなく**書き出した点集合に対する診断**である
    （オーナー判断 2026-12-01）。確かめられないことは
    `cooccurrence_support.verified` で言う。
    """
    rows = [_point(1, "c0"), _point(2, "c1")]
    report: dict[str, Any] = {}
    from kagigata.exports.cooccurrence import Occupancy

    chosen = select_points(rows, top_k=4, cooccurrence=Occupancy(), report=report)
    assert len(chosen) == 2, f"共起が確かめられないと点が減った: {chosen}"
    assert report["cooccurrence_support"]["verified"] is False, report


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
    # **上限で落ちた点も理由として数える。** 以前は上限に達した時点で走査を
    # 打ち切っていたので、残りの行が内訳に出なかった（レビュー指摘 [P2] で
    # 打ち切りをやめた。「出せる点が他に無かったのか、上限で切ったのか」を
    # 読む側が区別できる必要がある）。
    assert report["rejected"] == {
        "fdef にその族の定義が無い": 1,
        "上限 1 点に達した後の点": 1,
    }, report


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


# --------------------------------------------------------------------------
# 上位 K 点が順位どおりに出ること（レビューの受け入れ条件）
# --------------------------------------------------------------------------
def _cooccurrence_for(rows: list[dict[str, Any]], frames: dict[int, int]) -> Any:
    """`rank -> フレーム` の指定から共起の記録を作る。座標は点そのもの。

    **原子名は行の `ligand_atom_names` を使う**（記録と同じ形）。同じ原子なら
    同じ点に畳まれ、違う原子なら別の点になり得る — 判定が実原子に依るので、
    フィクスチャもそこを持つ。
    """
    from kagigata.exports.cooccurrence import cooccurrence_from_records

    return cooccurrence_from_records(
        [
            {
                "run_id": "r0",
                "frame": frames[int(row["rank"])],
                "binding_mode_id": "pose_0",
                "protein_chain": row.get("protein_chain", "A"),
                "protein_resseq": row.get("protein_resseq"),
                "protein_icode": row.get("protein_icode", ""),
                "interaction_type": row.get("interaction_type", ""),
                "ligand_feature_id": row.get("ligand_feature_id", ""),
                "present": True,
                "ligand_atoms": row.get("ligand_atom_names", ""),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "z": float(row["z"]),
            }
            for row in rows
        ],
        "pose_0",
    )


def test_the_top_k_points_come_out_in_rank_order() -> None:
    """**上位 K 点が順位どおりに出ること。**

    レビューの受け入れ条件: 件数だけを検査すると「2 位を 5 位に置き換える」
    ケースが通る。だから**どの順位が出たか**を検査する。実測した修正前の帰結:

    | 与えたフレーム | 期待 | 修正前 |
    |---|---|---|
    | 5 点ともフレーム 0 | 1,2,3,4 | 1,2,3,4 |
    | 2 位だけフレーム 1 | 1,2,3,4 | **1,3,4,5** |
    | 上位 4 点がフレーム 1,2,3,4 | 1,2,3,4 | **1** |
    | フレーム記録なし | 1,2,3,4 | 1,2,3,4 |

    共起は点の採否ではなく診断なので、**どのフレーム配置でも上位 4 点が出る**。
    """
    rows = [_point(rank, f"c{rank}") for rank in range(1, 6)]

    def ranks(frames: dict[int, int] | None) -> list[int]:
        table = _cooccurrence_for(rows, frames) if frames else None
        return [int(row["rank"]) for row in select_points(rows, 4, table)]

    assert ranks(dict.fromkeys(range(1, 6), 0)) == [1, 2, 3, 4]
    assert ranks({1: 0, 2: 1, 3: 0, 4: 0, 5: 0}) == [1, 2, 3, 4], "2 位が置き換わっている"
    assert ranks({1: 1, 2: 2, 3: 3, 4: 4, 5: 0}) == [1, 2, 3, 4], "共起で点を削っている"
    assert ranks(None) == [1, 2, 3, 4]


def test_the_backbone_donor_and_acceptor_of_one_residue_are_two_points() -> None:
    """**同じ残基の主鎖 N と O は別の点。**

    PPI の `ligand_feature_id` は残基単位なので、主鎖 N（Donor）と O（Acceptor）が
    どちらも `ALA2.L:backbone` になる。レビュー指摘 — ID だけで重複を見ていたので
    **化学も位置も違う点が消えていた**（実測で 5 点中 1,3,5 の 3 点だけ出た）。
    """
    rows = [
        _point(1, "ALA2.L:backbone", pharmacophore_type="Donor", ligand_atom_names="N"),
        _point(2, "ALA2.L:backbone", pharmacophore_type="Acceptor", ligand_atom_names="O"),
        _point(3, "ALA1.L:backbone", pharmacophore_type="Donor", ligand_atom_names="N"),
        _point(4, "ALA1.L:backbone", pharmacophore_type="Acceptor", ligand_atom_names="O"),
        _point(5, "ALA3.L:backbone", pharmacophore_type="Donor", ligand_atom_names="N"),
    ]
    chosen = select_points(rows, 4, _cooccurrence_for(rows, dict.fromkeys(range(1, 6), 0)))
    assert [int(row["rank"]) for row in chosen] == [1, 2, 3, 4], chosen


def test_one_ligand_group_is_not_asked_to_sit_in_two_places() -> None:
    """**同じ基を 2 箇所に置く条件は出さない**（この規約は残す）。

    リガンドは 1 つの基を同時に 2 箇所に置けないので、そういうクエリは
    どの分子も満たせない。点の同一性に**座標を入れてはいけない**
    （一度入れて、この検査で捕まえた）。
    """
    rows = [
        _point(1, "c0", ligand_atom_names="N1", protein_resseq=189),
        _point(2, "c0", ligand_atom_names="N1", protein_resseq=220),
        _point(3, "c1", ligand_atom_names="O1", protein_resseq=57),
    ]
    chosen = select_points(rows, 4, _cooccurrence_for(rows, dict.fromkeys(range(1, 4), 0)))
    assert [row["ligand_feature_id"] for row in chosen] == ["c0", "c1"], chosen


# --------------------------------------------------------------------------
# 複合スコアは「出せないなら出さない」
#
# 「空にしない」というこのファイルの方針の**例外ではない**。行は出るし、
# 測れた成分（`S_occ` / `S_rep` / `S_geom` / `S_prec`）も出る。出さないのは
# **分母が無い量**だけである。以前はここを `or 1.0` で埋めていたので、
# 軌道長を持たない入力に架空の 1 ns が入り、保存間隔 1 つぶんの寿命から
# `S_pers = 0.01` が出ていた（走っていない MD の設定だけから作られた数）。
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "md_ns",
    [
        pytest.param(None, id="列が無い"),
        pytest.param(0.0, id="0"),
        pytest.param(-1.0, id="負"),
        pytest.param(float("nan"), id="NaN"),
        pytest.param(float("inf"), id="inf"),
        pytest.param("", id="空欄"),
    ],
)
def test_the_persistence_term_is_not_invented_without_a_trajectory_length(md_ns: Any) -> None:
    """**軌道長が無ければ `S_pers` も複合値も空。** 0 でも 1 でもない。

    修正前はどの入力でも `S_pers = 0.01`（= 寿命 0.01 ns ÷ 架空の 1 ns）と
    `score` が出ていた。
    """
    metrics: dict[str, Any] = {
        "occupancy": 1.0,
        "reproducibility": 1.0,
        "mean_lifetime_ns": 0.01,
        "geom_quality": 1.0,
        "rmsf": 0.0,
    }
    if md_ns is not None:
        metrics["md_ns_per_run"] = md_ns

    score, components = score_of(metrics, _config())

    assert components["S_pers"] is None, components
    assert score is None, score
    # **測れた成分は出る。** 分母が無いのは持続性だけである。
    assert components["S_occ"] == 1.0, components
    assert components["S_rep"] == 1.0, components
    assert components["S_geom"] == 1.0, components


def test_a_real_trajectory_length_still_scores_exactly_as_before() -> None:
    """**MD の経路の数値は動かない。** だから `RANKING_VERSION` を上げない。

    既定の重み（0.40 / 0.25 / 0.15 / 0.10 / 0.10）で手計算した値と照合する。
    """
    score, components = score_of(
        {
            "occupancy": 1.0,
            "reproducibility": 1.0,
            "mean_lifetime_ns": 50.0,
            "md_ns_per_run": 100.0,
            "geom_quality": 1.0,
            "rmsf": 0.0,
        },
        _config(),
    )

    assert components["S_pers"] == 0.5, components
    assert components["S_prec"] == 1.0, components
    assert score == pytest.approx(0.40 + 0.25 + 0.15 * 0.5 + 0.10 + 0.10), score
