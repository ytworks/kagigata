"""統計。**MD も GPU も要らず、真値を仕込んで検査できる。**

ここで守るのは3つの「もっともらしい誤り」。どれも素朴な実装が、見た目では
おかしくない数字を出す。

1. i.i.d. ブートストラップが信頼区間を約 10 倍狭く見せる
2. フリッカーフィルタ無しのイベント計数が 10〜100 倍に膨らむ
3. 右打ち切りを無視した平均寿命が、最も強い相互作用を系統的に不利にする

合成した列で真値を仕込めるので、「コードがその真値を復元するか」を直接検査できる。
実 MD だとこの形の検査そのものが作れない（何が正解か分からない）。
"""

from __future__ import annotations

import numpy as np
import pytest

from kagigata.stats.bootstrap import (
    MIN_BLOCK_LENGTH,
    block_length_for,
    effective_sample_size,
    iid_bootstrap,
    integrated_autocorrelation_time,
    moving_block_bootstrap,
    occupancy_with_ci,
)
from kagigata.stats.cluster import LOCALIZED_SPREAD_A, SPLIT_GAIN, split_point_cloud
from kagigata.stats.lifetimes import debounce, episodes, kaplan_meier_mean, lifetime_stats


def correlated_series(n: int = 2000, rho: float = 0.95, seed: int = 0) -> np.ndarray:
    """既知の相関を持つ 0/1 列。AR(1) を閾値で2値化する。

    真値（相関の強さ）を仕込めるのが要点。
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=n)
    latent = np.empty(n)
    latent[0] = noise[0]
    for index in range(1, n):
        latent[index] = rho * latent[index - 1] + np.sqrt(1 - rho**2) * noise[index]
    return (latent > 0).astype(float)


# --------------------------------------------------------------------------
# 自己相関時間と有効サンプル数
# --------------------------------------------------------------------------
def test_white_noise_has_tau_near_one() -> None:
    """独立な列なら積分自己相関時間は 1。定義の確認。"""
    rng = np.random.default_rng(1)
    series = rng.integers(0, 2, size=4000).astype(float)
    assert integrated_autocorrelation_time(series) == pytest.approx(1.0, abs=0.5)


def test_white_noise_keeps_its_sample_size() -> None:
    rng = np.random.default_rng(2)
    series = rng.integers(0, 2, size=4000).astype(float)
    assert effective_sample_size(series) == pytest.approx(4000, rel=0.4)


def test_correlated_series_has_a_large_tau() -> None:
    """**これが区間を広げる理由。** 相関が強いと独立な情報は少ない。"""
    series = correlated_series(n=2000, rho=0.95)
    tau = integrated_autocorrelation_time(series)
    assert tau > 5.0, f"相関のある列で tau が {tau:.2f} しかない"


def test_correlated_series_loses_most_of_its_samples() -> None:
    """2000 フレームあっても、独立な標本はその何分の一しかない。"""
    series = correlated_series(n=2000, rho=0.95)
    n_eff = effective_sample_size(series)
    assert n_eff < 2000 / 5
    assert n_eff > 1


def test_stronger_correlation_means_fewer_effective_samples() -> None:
    weak = effective_sample_size(correlated_series(rho=0.5, seed=3))
    strong = effective_sample_size(correlated_series(rho=0.98, seed=3))
    assert strong < weak


def test_constant_series_has_no_meaningful_statistics() -> None:
    """定数列には相関の概念が無い。区間も意味を持たない。"""
    result = occupancy_with_ci(np.ones(100))
    assert result["occupancy"] == pytest.approx(1.0)
    assert result["ci_lo"] is None, "定数列に区間を出してはいけない"


def test_short_series_does_not_crash() -> None:
    assert integrated_autocorrelation_time([1.0, 0.0]) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# **中心のテスト** — 正しくやると区間は広くなる
# --------------------------------------------------------------------------
def test_block_bootstrap_is_wider_than_iid_for_correlated_data() -> None:
    """**i.i.d. ブートストラップは区間を約 10 倍狭く見せる。**

    しかも見た目では分からない（区間が出ているので精度が高いように見える）。
    ここで「正しくやると広くなる」ことを数値で示し、間違った方法に戻れないようにする。
    """
    series = correlated_series(n=2000, rho=0.95)

    block = moving_block_bootstrap(series, n_resamples=500, seed=0)
    iid = iid_bootstrap(series, n_resamples=500, seed=0)

    block_width = float(np.percentile(block, 97.5) - np.percentile(block, 2.5))
    iid_width = float(np.percentile(iid, 97.5) - np.percentile(iid, 2.5))

    assert block_width > iid_width * 2.0, (
        f"ブロック {block_width:.4f} が i.i.d. {iid_width:.4f} に対して広くない。"
        "ブロック長が相関を壊してしまっている可能性がある"
    )


def test_both_methods_agree_for_independent_data() -> None:
    """独立な列なら差は出ない。上のテストが相関を見ていることの裏取り。"""
    rng = np.random.default_rng(5)
    series = rng.integers(0, 2, size=2000).astype(float)

    block = moving_block_bootstrap(series, n_resamples=500, seed=0)
    iid = iid_bootstrap(series, n_resamples=500, seed=0)
    block_width = float(np.percentile(block, 97.5) - np.percentile(block, 2.5))
    iid_width = float(np.percentile(iid, 97.5) - np.percentile(iid, 2.5))

    assert block_width == pytest.approx(iid_width, rel=0.5)


def test_block_length_follows_the_correlation() -> None:
    """ブロック長は実測した自己相関時間から決める（固定値ではない）。"""
    rng = np.random.default_rng(6)
    independent = rng.integers(0, 2, size=2000).astype(float)
    correlated = correlated_series(n=2000, rho=0.98, seed=6)
    assert block_length_for(correlated) > block_length_for(independent)


def test_block_length_has_a_floor() -> None:
    """短すぎるブロックでは相関を壊せない。"""
    rng = np.random.default_rng(7)
    independent = rng.integers(0, 2, size=2000).astype(float)
    assert block_length_for(independent) >= MIN_BLOCK_LENGTH


def test_bootstrap_is_reproducible() -> None:
    """同じ種なら同じ区間。判定が run ごとに揺れないこと。"""
    series = correlated_series(n=500)
    first = occupancy_with_ci(series, n_resamples=200, seed=42)
    second = occupancy_with_ci(series, n_resamples=200, seed=42)
    assert first == second


def test_occupancy_is_the_mean() -> None:
    series = np.array([1.0, 1.0, 0.0, 0.0] * 50)
    assert occupancy_with_ci(series, n_resamples=100)["occupancy"] == pytest.approx(0.5)


def test_ci_brackets_the_occupancy() -> None:
    series = correlated_series(n=1000, rho=0.9)
    result = occupancy_with_ci(series, n_resamples=500)
    assert result["ci_lo"] is not None
    assert result["ci_lo"] <= result["occupancy"] <= result["ci_hi"]  # type: ignore[operator]


# --------------------------------------------------------------------------
# n_eff が小さいときは区間を出さない
# --------------------------------------------------------------------------
def test_no_ci_when_there_is_too_little_information() -> None:
    """**偽の精度を出すより、出せないと言う。**

    出力列 `occupancy_ci95_lo/hi` が空になるのはこの場合。
    """
    # 20 フレームで相関が極端に強い = 独立な情報がほとんど無い
    series = np.array([1.0] * 10 + [0.0] * 10)
    result = occupancy_with_ci(series, min_n_eff=10.0)
    assert result["occupancy"] == pytest.approx(0.5)
    assert result["n_eff"] is not None and result["n_eff"] < 10.0
    assert result["ci_lo"] is None
    assert result["ci_hi"] is None


def test_ci_appears_once_there_is_enough_information() -> None:
    rng = np.random.default_rng(8)
    series = rng.integers(0, 2, size=1000).astype(float)
    result = occupancy_with_ci(series, min_n_eff=10.0)
    assert result["ci_lo"] is not None


def test_empty_series_reports_nothing() -> None:
    result = occupancy_with_ci([])
    assert result["occupancy"] is None
    assert result["n_eff"] == 0.0


# --------------------------------------------------------------------------
# フリッカーフィルタ
# --------------------------------------------------------------------------
def test_debounce_fills_single_frame_gaps() -> None:
    series = [True, False, True, True, False, True]
    assert debounce(series, max_gap=1).tolist() == [True, True, True, True, True, True]


def test_debounce_leaves_long_gaps_alone() -> None:
    """本当に解離した区間を埋めてはいけない。"""
    series = [True, False, False, False, True]
    assert debounce(series, max_gap=1).tolist() == series


def test_debounce_does_not_extend_the_ends() -> None:
    """両端の脱落は「まだ始まっていない／もう終わった」であって、ちらつきではない。"""
    series = [False, False, True, True, False, False]
    assert debounce(series, max_gap=2).tolist() == series


def test_debounce_off_is_a_no_op() -> None:
    series = [True, False, True]
    assert debounce(series, max_gap=0).tolist() == series


def test_flicker_inflates_the_raw_event_count_enormously() -> None:
    """**カットオフのちらつきは、素朴に数えるとイベント数を 10〜100 倍にする。**

    1 フレームおきに on/off する列は、実際には1つの長い接触である。
    """
    series = np.array([True, False] * 50)
    stats = lifetime_stats(series, frame_interval_ns=0.01, flicker_frames=1)
    assert stats["n_events_raw"] == 50, "素朴な計数では 50 イベント"
    assert stats["n_events"] == 1, "フィルタ後は 1 つの接触"


def test_both_counts_are_reported() -> None:
    """差を見せることで、カットオフ近くで揺れている行だと分かる。"""
    stats = lifetime_stats(np.array([True, False] * 20), frame_interval_ns=0.01)
    assert stats["n_events_raw"] > stats["n_events"]


# --------------------------------------------------------------------------
# イベントの検出
# --------------------------------------------------------------------------
def test_episodes_finds_contiguous_runs() -> None:
    assert episodes([True, True, False, True, True, True]) == [(0, 1), (3, 5)]


def test_episodes_of_an_empty_or_absent_signal() -> None:
    assert episodes([]) == []
    assert episodes([False, False]) == []


def test_episodes_covering_everything() -> None:
    assert episodes([True, True, True]) == [(0, 2)]


# --------------------------------------------------------------------------
# Kaplan–Meier の寿命
# --------------------------------------------------------------------------
def test_uncensored_mean_matches_the_plain_mean() -> None:
    """打ち切りが無ければ、制限平均は素朴な平均と一致する。定義の確認。"""
    mean, is_lower = kaplan_meier_mean([1.0, 2.0, 3.0], [False, False, False])
    assert mean == pytest.approx(2.0)
    assert is_lower is False


def test_censoring_raises_the_estimate_above_the_naive_mean() -> None:
    """**素朴な平均は最も強い相互作用を系統的に不利にする。**

    打ち切られた区間は「まだ続いていた」ので、観測長は下限にすぎない。
    それを真の長さとして平均すると、長い寿命が過小評価される。
    """
    durations = [1.0, 2.0, 10.0]
    censored = [False, False, True]
    naive = float(np.mean(durations))
    km, _ = kaplan_meier_mean(durations, censored)
    assert km > naive, f"Kaplan-Meier {km:.2f} が素朴な平均 {naive:.2f} を上回らない"


def test_all_censored_reports_a_lower_bound() -> None:
    """常時成立している相互作用。平均は定義できないので下限だと言う。

    黙って軌道長を返すと、利用者はそれを測定値だと思ってしまう。
    """
    mean, is_lower = kaplan_meier_mean([5.0, 5.0], [True, True])
    assert mean == pytest.approx(5.0)
    assert is_lower is True


def test_no_durations() -> None:
    assert kaplan_meier_mean([], []) == (0.0, False)


# --------------------------------------------------------------------------
# まとめ（真値を仕込んで復元を確かめる）
# --------------------------------------------------------------------------
def test_always_on_interaction_is_one_censored_episode() -> None:
    """仕込み: 常時成立。真値は 1 区間・全打ち切り・寿命 = 軌道長。"""
    stats = lifetime_stats(np.ones(100, dtype=bool), frame_interval_ns=0.01)
    assert stats["n_events"] == 1
    assert stats["censored_fraction"] == pytest.approx(1.0)
    assert stats["lifetime_is_lower_bound"] is True
    assert stats["max_lifetime_ns"] == pytest.approx(1.0)  # 100 × 0.01 ns


def test_half_occupancy_block_has_a_known_lifetime() -> None:
    """仕込み: 前半だけ成立。真値は 1 区間、長さ = 軌道の半分、端にかかるので打ち切り。"""
    series = np.array([True] * 50 + [False] * 50)
    stats = lifetime_stats(series, frame_interval_ns=0.01)
    assert stats["n_events"] == 1
    assert stats["max_lifetime_ns"] == pytest.approx(0.5)
    assert stats["censored_fraction"] == pytest.approx(1.0), "開始が端にかかっている"


def test_interior_episode_is_not_censored() -> None:
    """仕込み: 真ん中だけ成立。両端にかからないので打ち切られない。"""
    series = np.array([False] * 20 + [True] * 10 + [False] * 20)
    stats = lifetime_stats(series, frame_interval_ns=0.01)
    assert stats["n_events"] == 1
    assert stats["censored_fraction"] == pytest.approx(0.0)
    assert stats["mean_lifetime_ns"] == pytest.approx(0.1)
    assert stats["lifetime_is_lower_bound"] is False


def test_absent_interaction() -> None:
    stats = lifetime_stats(np.zeros(100, dtype=bool), frame_interval_ns=0.01)
    assert stats["n_events"] == 0
    assert stats["mean_lifetime_ns"] == 0.0


def test_empty_series() -> None:
    stats = lifetime_stats([], frame_interval_ns=0.01)
    assert stats["n_frames"] == 0
    assert stats["n_events"] == 0


def test_lifetime_scales_with_the_save_interval() -> None:
    """**寿命の分解能は保存間隔が床になる。** 間隔を変えれば寿命も変わる。"""
    series = np.array([False] * 10 + [True] * 10 + [False] * 10)
    fine = lifetime_stats(series, frame_interval_ns=0.01)
    coarse = lifetime_stats(series, frame_interval_ns=0.1)
    assert coarse["max_lifetime_ns"] == pytest.approx(
        fine["max_lifetime_ns"] * 10  # type: ignore[operator]
    )


# --------------------------------------------------------------------------
# サブサイトの分割
#
# **多峰の雲を平均するのが、本プロダクトで単独で最も危険な失敗。** 平均は
# どちらでもない点になり、そこに基を設計するとタンパク質と衝突する。しかも出力は
# 「座標が1つある」という同じ形なので、利用者には区別が付かない。
# --------------------------------------------------------------------------
def _blob(n: int, scale: float, offset: tuple[float, float, float], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(scale=scale, size=(n, 3)) + np.array(offset)


def test_a_tight_unimodal_cloud_is_one_localized_subsite() -> None:
    result = split_point_cloud(_blob(200, 0.4, (0, 0, 0), 0))
    assert result.n_subsites == 1
    assert result.localized is True


def test_a_diffuse_unimodal_cloud_is_not_localized() -> None:
    """**単峰でも広がりすぎていれば1点として信じてはいけない。**

    平均は返すが `localized=False` と言う。
    """
    result = split_point_cloud(_blob(200, 1.5, (0, 0, 0), 1))
    assert result.n_subsites == 1
    assert result.localized is False
    assert result.subsites[0].spread_a > LOCALIZED_SPREAD_A


def test_a_bimodal_cloud_is_split() -> None:
    """**これが分割の存在理由。** 平均はどちらでもない点になる。"""
    left = _blob(100, 0.3, (0, 0, 0), 2)
    right = _blob(100, 0.3, (4, 0, 0), 3)
    points = np.vstack([left, right])

    result = split_point_cloud(points)
    assert result.n_subsites == 2
    assert result.localized is True

    centres = sorted(float(site.centre[0]) for site in result.subsites)
    assert centres[0] == pytest.approx(0.0, abs=0.3)
    assert centres[1] == pytest.approx(4.0, abs=0.3)

    # 素朴な平均は中点に落ちる。そこには点がほとんど無い。
    naive = points.mean(axis=0)
    assert naive[0] == pytest.approx(2.0, abs=0.3)
    for site in result.subsites:
        assert abs(float(site.centre[0]) - naive[0]) > 1.5


def test_a_trimodal_cloud_is_split_into_three() -> None:
    points = np.vstack([_blob(70, 0.25, (x, 0, 0), 4 + i) for i, x in enumerate((0.0, 4.0, 8.0))])
    result = split_point_cloud(points)
    assert result.n_subsites == 3


def test_splitting_never_exceeds_the_cap() -> None:
    """4 つ以上のサブサイトは設計の制約として使えない（どこに置くか決まらない）。"""
    points = np.vstack(
        [_blob(50, 0.2, (x, 0, 0), 10 + i) for i, x in enumerate((0.0, 4.0, 8.0, 12.0, 16.0))]
    )
    result = split_point_cloud(points, max_subsites=3)
    assert result.n_subsites <= 3


def test_a_minority_cluster_is_not_reported_but_warns() -> None:
    """**閾値未満の小塊は報告できないが、平均も信じられない。**

    15% の塊は `min_fraction` を下回るのでサブサイトにしない。しかし平均は
    どちらでもない点に寄るので `localized=False` にする。黙って平均を返すのが
    最も危ない。
    """
    main = _blob(170, 0.3, (0, 0, 0), 20)
    minor = _blob(30, 0.3, (4, 0, 0), 21)
    result = split_point_cloud(np.vstack([main, minor]))
    assert result.n_subsites == 1
    assert result.localized is False


def test_close_clusters_are_not_split() -> None:
    """1 Å しか離れていない2つの塊は、1 つの広がった分布として扱うほうが正しい。"""
    left = _blob(100, 0.3, (0, 0, 0), 22)
    right = _blob(100, 0.3, (1.0, 0, 0), 23)
    result = split_point_cloud(np.vstack([left, right]), min_separation_a=2.0)
    assert result.n_subsites == 1


def test_split_records_the_gain() -> None:
    """判定の根拠を残す。provenance と notes に入る。"""
    points = np.vstack([_blob(100, 0.3, (0, 0, 0), 24), _blob(100, 0.3, (4, 0, 0), 25)])
    result = split_point_cloud(points)
    assert result.diagnostics["split_gain"] >= SPLIT_GAIN
    assert "within_spread_a" in result.diagnostics


def test_subsite_fractions_sum_to_one() -> None:
    points = np.vstack([_blob(100, 0.3, (0, 0, 0), 26), _blob(100, 0.3, (4, 0, 0), 27)])
    result = split_point_cloud(points)
    assert sum(site.fraction for site in result.subsites) == pytest.approx(1.0)


def test_subsite_radii_are_ordered() -> None:
    """r68 <= r90。許容半径として使うので順序が崩れていてはいけない。"""
    result = split_point_cloud(_blob(200, 0.5, (0, 0, 0), 28))
    site = result.subsites[0]
    assert site.r68_a <= site.r90_a


def test_too_few_points_is_not_split() -> None:
    """点が少ないと、2 群に分かれて見えても偶然と区別が付かない。"""
    points = np.vstack([_blob(3, 0.1, (0, 0, 0), 29), _blob(3, 0.1, (4, 0, 0), 30)])
    assert split_point_cloud(points).n_subsites == 1


def test_empty_cloud() -> None:
    result = split_point_cloud(np.empty((0, 3)))
    assert result.n_subsites == 0
    assert result.localized is False


def test_identical_points_are_localized() -> None:
    points = np.zeros((50, 3))
    result = split_point_cloud(points)
    assert result.n_subsites == 1
    assert result.localized is True
    assert result.subsites[0].spread_a == pytest.approx(0.0)


def test_bad_shape_is_refused() -> None:
    with pytest.raises(ValueError, match=r"\(n, 3\)"):
        split_point_cloud(np.zeros((10, 2)))


def test_splitting_is_reproducible() -> None:
    points = np.vstack([_blob(100, 0.3, (0, 0, 0), 31), _blob(100, 0.3, (4, 0, 0), 32)])
    first = split_point_cloud(points, seed=7)
    second = split_point_cloud(points, seed=7)
    assert first.n_subsites == second.n_subsites
    assert np.allclose(
        sorted(site.centre[0] for site in first.subsites),
        sorted(site.centre[0] for site in second.subsites),
    )
