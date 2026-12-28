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
from kagigata.stats.lifetimes import (
    debounce,
    episodes,
    kaplan_meier_mean,
    kaplan_meier_median,
    lifetime_stats,
    lifetimes_across_runs,
)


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


def test_a_constant_series_needs_physical_time_not_save_frequency() -> None:
    """**退行テスト。保存頻度を細かくするだけで信頼区間が狭くなっていた。**

    レビュー指摘 [P1]: 全期間 ON の 10 ns 軌道を 10 ps 間隔で保存すると
    `n_eff=100`、95% 下限 0.970 が出た。**物理時間を固定して保存間隔を
    短くするだけで下限がさらに 1 に近づく。** 定数列から相関時間は推定できず、
    10 フレームの独立性を裏づける観測は無い。

    独立標本数は**物理時間**で数える（`analysis.independent_block_ns`）。
    同じ 10 ns を 10 ps 保存と 1 ps 保存で与えて、区間が変わらないことを見る。
    """
    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    coarse = occupancy_with_ci_by_run(
        {"r0": np.ones(1000)},  # 10 ns を 10 ps 保存
        frame_interval_ns=0.01,
        independent_block_ns=1.0,
        min_n_eff=5.0,
        seed=1,
    )
    fine = occupancy_with_ci_by_run(
        {"r0": np.ones(10000)},  # 同じ 10 ns を 1 ps 保存
        frame_interval_ns=0.001,
        independent_block_ns=1.0,
        min_n_eff=5.0,
        seed=1,
    )
    assert coarse["n_time_blocks"] == pytest.approx(fine["n_time_blocks"]), (
        "保存間隔で独立標本数が変わっている"
    )
    assert float(coarse["ci_lo"]) == pytest.approx(float(fine["ci_lo"])), (
        f"保存間隔で下限が変わっている: {coarse['ci_lo']} 対 {fine['ci_lo']}"
    )


def test_a_short_constant_trajectory_gets_an_honest_low_bound() -> None:
    """**物理時間が足りない定数列には、低い下限を出す。空にしない。**

    ゼロ失敗の Clopper-Pearson の境界は**自己相関の推定を必要としない**ので、
    標本が少なくても計算できる。出てくるのは「標本数を正直に反映した低い下限」で、
    偽の精度ではない。独立観測 1 個なら 0.05、10 個なら 0.741。

    **空にすると主たる出力が消える**（オーナーの要求仕様 2026-12-01）。
    実測で、以前はこのゲートのせいで手元の 9 run すべてで `occupancy_ci95_lo` が
    空（553 行）になり、`core` が 0 件だった。「3 フレーム連続で成立したから
    信頼できる」と言わせないという元の目的は、**下限が 0.05 と低く出ること自体**が
    果たしている（`tier_core_ci_lo = 0.5` に届かない）。
    """
    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    result = occupancy_with_ci_by_run(
        {"r0": np.ones(100)},  # 1 ns しかない = 独立観測 1 個
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
        min_n_eff=10.0,
    )
    assert result["ci_lo"] == pytest.approx(0.05), f"1 ns の定数列の下限が 0.05 でない: {result}"
    assert result["ci_basis"] == "zero_failure_exact"

    # 100 ns なら独立観測 10 個で下限 0.741。**同じ式で、標本が増えた分だけ上がる。**
    longer = occupancy_with_ci_by_run(
        {"r0": np.ones(10000)},
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
        min_n_eff=10.0,
    )
    assert longer["ci_lo"] == pytest.approx(0.7411, abs=1e-4), longer


def test_the_run_count_and_block_count_are_reported_separately() -> None:
    """**1 本の軌道に「3 run」と出してはいけない**（レビュー指摘 [P1]）。

    時間ブロックは独立性の根拠として使うが、実 run 数とは別の列に出す。
    """
    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    result = occupancy_with_ci_by_run(
        {"r0": np.ones(10000)},
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
        min_n_eff=5.0,
    )
    assert result["n_runs"] == 1, "run は 1 本である"
    assert float(result["n_time_blocks"]) == pytest.approx(10.0), "100 ns / 10 ns = 10 ブロック"


def test_an_always_absent_contact_gets_an_upper_bound() -> None:
    """全フレーム不成立なら、下限 0 と**上限**が出ること（対称に扱う）。"""
    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    result = occupancy_with_ci_by_run(
        {"r0": np.zeros(10000)},
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
        min_n_eff=5.0,
    )
    assert result["occupancy"] == pytest.approx(0.0)
    assert result["ci_lo"] == pytest.approx(0.0)
    assert result["ci_hi"] == pytest.approx(1 - 0.05**0.1)


@pytest.mark.parametrize("interval", [0.01, 0.1])
@pytest.mark.parametrize(
    ("runs", "constant_ns", "expected_n_eff"),
    [(2, 100, 8.366), (2, 1, 2.902), (3, 1, 5.124), (4, 1, 7.496), (3, 100, 10.511)],
)
def test_mixed_runs_count_constant_evidence_in_physical_time(
    interval: float, runs: int, constant_ns: int, expected_n_eff: float
) -> None:
    """100 ns の単一遷移は約 2.645 標本。定数 run は 100 ns で 10、1 ns で 1 標本。"""
    from kagigata.analysis.rank import GroupedObservations, rank_groups
    from kagigata.config import Config

    group = GroupedObservations("A", 1, "ALA", "Hydrophobic", "c1")
    group.series_by_run["constant"] = np.ones(round(constant_ns / interval), dtype=bool)
    for index in range(runs - 1):
        group.series_by_run[str(index)] = np.arange(round(100 / interval)) < round(50 / interval)
    row = rank_groups([group], Config(), frame_interval_ns=interval, md_ns_per_run=100)[0]
    assert row.metrics["occupancy"] == pytest.approx((1 + 0.5 * (runs - 1)) / runs)
    assert row.metrics["n_eff"] == pytest.approx(expected_n_eff)
    assert row.metrics["ci_basis"] == "within_run_time_blocks_insufficient_runs"
    if expected_n_eff < 10:
        assert row.metrics["occupancy_ci95_lo"] is row.metrics["occupancy_ci95_hi"] is None
        assert row.tier == "supporting"
    else:
        # 区間には個々の run の占有率 0.5 と 1 を含める。
        assert 0 < row.metrics["occupancy_ci95_lo"] <= 0.5
        assert row.metrics["occupancy_ci95_hi"] == 1


def test_five_short_identical_runs_use_one_sided_total_time_bound() -> None:
    """全 ON なら合計 5 ns で 1 標本。1 フレームでも異なれば 5 run で推定する。"""
    from kagigata.analysis.rank import GroupedObservations, rank_groups
    from kagigata.config import Config

    group = GroupedObservations("A", 1, "ALA", "Hydrophobic", "c1")
    group.series_by_run = {str(i): np.ones(100, dtype=bool) for i in range(5)}
    row = rank_groups([group], Config(), frame_interval_ns=0.01, md_ns_per_run=1)[0]
    assert row.metrics["ci_basis"] == "zero_failure_exact"
    assert row.metrics["ci_method"] == "exact_bound"
    assert row.metrics["n_eff"] == row.metrics["n_time_blocks"] == 1
    assert row.metrics["occupancy_ci95_lo"] == pytest.approx(0.05)
    assert row.metrics["occupancy_ci95_hi"] == 1
    assert row.tier == "supporting"

    group.series_by_run["0"][50] = False
    varied = rank_groups([group], Config(), frame_interval_ns=0.01, md_ns_per_run=1)[0]
    assert varied.metrics["ci_basis"] == "nested_run_then_block"
    assert varied.metrics["n_eff"] == 5
    assert varied.metrics["occupancy_ci95_lo"] > 0.9
    assert varied.tier == "core"


def test_degenerate_nonconstant_interval_is_two_sided() -> None:
    """どの時間ブロックも半数が ON。10 標本中 5 成功の両側 95% 二項区間と比較。"""
    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    pytest.importorskip("scipy.stats")
    result = occupancy_with_ci_by_run(
        {"r0": np.tile([0, 1], 5000)},
        frame_interval_ns=0.01,
        independent_block_ns=10,
        n_resamples=20,
    )
    assert result["ci_method"] == "exact_binomial_degenerate_resample"
    assert result["ci_lo"] == pytest.approx(0.18708603)
    assert result["ci_hi"] == pytest.approx(0.81291397)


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


def test_kaplan_meier_median_uses_both_ends_of_the_half_survival_plateau() -> None:
    # 非打ち切りなら標本中央値と一致する。24 件では S(12) が 0.5 をわずかに超える。
    for count in (1, 2, 5, 24):
        durations = np.arange(1, count + 1, dtype=float)
        assert kaplan_meier_median(durations, [False] * count) == np.median(durations)
    # 同時刻の解離で S(1) = 0.5 に達し、時刻 2 の打ち切りでは下がらない。
    assert kaplan_meier_median([1, 1, 2, 4], [False, False, True, False]) == 2.5
    assert kaplan_meier_median([1, 2], [False, True]) is None
    assert kaplan_meier_median([1, 2], [True, True]) is None
    assert kaplan_meier_median([], []) is None


def test_unfinished_median_plateau_is_blank_for_single_and_pooled_runs() -> None:
    single = lifetime_stats([True, False, False, True, True], frame_interval_ns=1)
    pooled = lifetimes_across_runs(
        {"a": np.array([True, False]), "b": np.array([True, True])}, frame_interval_ns=1
    )
    for stats in (single, pooled):
        assert stats["n_events"] == 2
        assert stats["censored_fraction"] == 0.5
        assert stats["median_lifetime_ns"] == ""
        assert stats["mean_lifetime_ns"] == 1.5


def test_half_occupancy_block_has_a_known_lifetime() -> None:
    """仕込み: 前半だけ成立。真値は 1 区間、長さ = 軌道の半分、端にかかるので打ち切り。"""
    series = np.array([True] * 50 + [False] * 50)
    stats = lifetime_stats(series, frame_interval_ns=0.01)
    assert stats["n_events"] == 1
    assert stats["max_lifetime_ns"] == pytest.approx(0.5)
    assert stats["censored_fraction"] == pytest.approx(0.0), (
        "観測中に解離した接触は右打ち切りではない"
    )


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


def test_a_lone_point_is_not_a_subsite() -> None:
    """**1 点だけの塊はサブサイトにしない。** 外れ値と区別が付かない。

    割合のしきい値（`MIN_FRACTION = 0.2`）は点が少ないと 1 点でも満たせるので、
    点の数でも見る（`MIN_POINTS_PER_SUBSITE`）。
    """
    points = np.vstack([_blob(4, 0.1, (0, 0, 0), 29), _blob(1, 0.1, (4, 0, 0), 30)])
    assert split_point_cloud(points).n_subsites == 1


def test_two_small_clusters_are_split() -> None:
    """**点が少なくても、離れた 2 つの塊は 2 つである。**

    以前は `n < 8` で点群ごと分割の対象外にしていた。ファーマコフォア抽出の
    レビュー F2 の条件そのまま（中性酢酸の 2 つの酸素に 4 フレームで各 2 回の
    H 結合）を流すと、2.3 Å 離れた 2 つの塊が 1 つに潰れ、中心が**各酸素から
    1.1485 Å の中点**になった。そこには一度も原子が無い。
    """
    points = np.vstack([_blob(2, 0.01, (0, 0, 0), 29), _blob(2, 0.01, (2.3, 0, 0), 30)])
    result = split_point_cloud(points)
    assert result.n_subsites == 2, result.diagnostics
    centres = np.array([site.centre for site in result.subsites])
    # どの中心も、実際に観測した点のそばにある（中点ではない）。
    for centre in centres:
        nearest = float(np.min(np.linalg.norm(points - centre, axis=1)))
        assert nearest < 0.1, f"観測点から {nearest:.3f} Å 離れた中心を出している"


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


def test_lifetimes_do_not_cross_run_boundaries() -> None:
    """**退行テスト。独立な軌道の境界をまたいだ寿命を報告していた。**

    レビュー指摘 [P1]: 独立な 20 ns 軌道 2 本で同じ接触を全期間 ON にすると、
    連結列に `lifetime_stats` を掛けて「イベント 1 件・平均・最大 40 ns」を
    返していた。**連続して観測した最長区間は 20 ns である。**
    観測していない持続を報告していたことになる。

    run ごとにイベントを取ってから合わせる。
    """
    from kagigata.stats.lifetimes import lifetime_stats, lifetimes_across_runs

    first = np.ones(2000, dtype=bool)
    second = np.ones(2000, dtype=bool)

    # 連結（間違った方法）がどう出るかも固定しておく。直し方を戻せないように。
    joined = lifetime_stats(
        np.concatenate([first, second]), frame_interval_ns=0.01, flicker_frames=1
    )
    assert joined["n_events"] == 1, "前提が崩れている（連結すると 1 イベント）"
    assert float(joined["max_lifetime_ns"]) == pytest.approx(40.0, abs=0.05)

    result = lifetimes_across_runs(
        {"r0": first, "r1": second}, frame_interval_ns=0.01, flicker_frames=1
    )
    assert result["n_events"] == 2, "run をまたいで 1 イベントに数えている"
    assert float(result["max_lifetime_ns"]) == pytest.approx(20.0, abs=0.05), (
        f"観測していない持続を報告している: {result['max_lifetime_ns']} ns"
    )
    assert result["n_runs_for_lifetime"] == 2


def test_lifetimes_are_marked_as_a_lower_bound_when_censored() -> None:
    """**軌道が短くて切れた寿命は下限である。** どれか 1 本でも打ち切られていれば真。"""
    from kagigata.stats.lifetimes import lifetimes_across_runs

    # 片方は全期間 ON（= 両端で打ち切り）、もう片方は途中で切れる。
    result = lifetimes_across_runs(
        {"r0": np.ones(100, dtype=bool), "r1": np.r_[np.ones(50), np.zeros(50)].astype(bool)},
        frame_interval_ns=0.01,
        flicker_frames=1,
    )
    assert result["lifetime_is_lower_bound"] is True
    assert 0.0 < float(result["censored_fraction"]) <= 1.0


def test_the_default_run_length_fits_in_memory() -> None:
    """**退行テスト。既定 100 ns でメモリが破裂していた。**

    レビュー指摘 [P1]: `_pairwise_max_distance` と `_kmedoids` が全点 × 全点の
    一時配列を作っていた。「点は数百個」という前提だったが、既定が 100 ns
    （10 ps 保存で 10,000 フレーム）になると、1 点/フレームの持続接触だけで
    `(10000, 10000, 3)` の float64 が **2.4 GB**、二乗の一時配列でさらに同じだけ
    要る。PPI で 10 原子対/フレームあれば差分だけで 240 GB になる。

    直径は塊ごとに分割して計算する（最大値は分割しても厳密に同じ）。
    クラスタリングは代表点で行い、全点は最近傍で割り当てる。

    **分割しても答えが変わらないこと**も見る（2 つの塊を 2 つと数える）。
    """
    import tracemalloc

    from kagigata.stats.cluster import split_point_cloud

    rng = np.random.default_rng(0)
    points = np.r_[
        rng.normal(0.0, 0.3, (5000, 3)),
        rng.normal(0.0, 0.3, (5000, 3)) + np.array([5.0, 0.0, 0.0]),
    ]

    tracemalloc.start()
    result = split_point_cloud(points, min_fraction=0.2, min_separation_a=2.0, seed=1)
    peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()

    assert result.n_subsites == 2, f"2 つの塊を {result.n_subsites} 個と数えた"
    assert peak_mb < 600, f"ピーク {peak_mb:.0f} MB（全点 × 全点を作っていないか）"


def test_chunked_diameter_matches_the_direct_computation() -> None:
    """**分割しても直径は厳密に同じ。** 最大値は塊ごとの最大値の最大である。

    平均や分散と違って分割が近似にならないことを、小さな点群で確かめる。
    """
    from kagigata.stats.cluster import _pairwise_max_distance

    rng = np.random.default_rng(1)
    points = rng.normal(0.0, 1.0, (300, 3))
    direct = float(np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1)).max())
    assert _pairwise_max_distance(points) == pytest.approx(direct)


# --------------------------------------------------------------------------
# run をまたぐ寿命の集計
# --------------------------------------------------------------------------
def test_a_single_frame_episode_lasts_one_save_interval() -> None:
    """**退行テスト。1 フレームのイベントが寿命 0 ns になっていた。**

    レビュー指摘 [P1] `stats/lifetimes.py:218`: `(stop - start)` で長さを
    計算していたが、`episodes` が返す区間は**終了を含む**。10 ps 間隔の
    `OFF, ON, OFF` で寿命 0 ns になった。

    **保存間隔が寿命の分解能の床である。** 1 フレーム成立したなら、観測できる
    最短の持続は 1 保存間隔であって 0 ではない（0 ns の接触は存在しない）。
    `lifetime_stats` の中では `+1` していたのに、run をまたぐ経路だけ落ちていた。
    """
    import numpy as np

    from kagigata.stats.lifetimes import lifetimes_across_runs

    result = lifetimes_across_runs(
        {"r0": np.array([False, True, False])}, frame_interval_ns=0.01, flicker_frames=1
    )
    assert result["n_events"] == 1
    assert result["mean_lifetime_ns"] == pytest.approx(0.01), result["mean_lifetime_ns"]
    assert result["max_lifetime_ns"] == pytest.approx(0.01)
    # 両端に OFF があるので打ち切られていない。
    assert result["censored_fraction"] == pytest.approx(0.0)
    assert result["lifetime_is_lower_bound"] is False


def test_the_pooled_lifetime_uses_kaplan_meier_not_a_plain_mean() -> None:
    """**退行テスト。run をまたぐ平均が単純平均だった。**

    レビュー指摘 [P1]: `lifetime_stats` は `kaplan_meier_mean` を使うのに、
    `lifetimes_across_runs` は長さの単純平均を取っていた。

    **打ち切り寿命の単純平均は最も強い相互作用を系統的に不利にする** —
    全期間続いた接触は必ず打ち切られるので、観測長で頭を打つ。計画 §4.2 が
    Kaplan-Meier を指定しているのはそのため。

    ここでは「全部打ち切り」の場合に下限値として報告されることを見る
    （単純平均なら黙って「平均 20 ns」と言ってしまう）。
    """
    import numpy as np

    from kagigata.stats.lifetimes import lifetimes_across_runs

    result = lifetimes_across_runs(
        {"r0": np.ones(2000, dtype=bool), "r1": np.ones(2000, dtype=bool)},
        frame_interval_ns=0.01,
        flicker_frames=1,
    )
    # 独立な軌道 2 本なので 2 イベント（境界をまたいだ 1 件ではない）。
    assert result["n_events"] == 2
    # 連続して観測した最長は 20 ns。40 ns ではない。
    assert result["max_lifetime_ns"] == pytest.approx(20.0)
    assert result["mean_lifetime_ns"] == pytest.approx(20.0)
    assert result["censored_fraction"] == pytest.approx(1.0)
    assert result["lifetime_is_lower_bound"] is True, (
        "全部打ち切りなのに下限値だと言っていない（平均が定義できない場合）"
    )


def test_the_mean_is_a_lower_bound_exactly_when_the_curve_has_not_reached_zero() -> None:
    """**制限平均かどうかは生存曲線で決まる。**

    レビュー指摘 [P2]: 「0.67 ns は 1 ns までの制限平均です。積分上限を出力し、
    観測期間を超える平均を確定値として表示しないようにしてください」。

    `S(最長) > 0` なら真の平均はそれ以上なので下限値。打ち切りのあとに
    **より長い完了イベント**があれば曲線は 0 に届くので、平均は確定する。
    「1 本でも打ち切りがあれば下限」は強すぎ、「打ち切りを無視」は弱すぎる。
    """
    from kagigata.stats.lifetimes import kaplan_meier_mean

    # 打ち切りが最長 → 制限平均。
    _mean, restricted = kaplan_meier_mean([0.04, 0.07], [False, True])
    assert restricted is True

    # 打ち切りのあとに長い完了がある → 曲線が 0 に届くので確定。
    _mean, restricted = kaplan_meier_mean([0.04, 0.07, 0.20], [False, True, False])
    assert restricted is False, "曲線が 0 に届いているのに下限値だと言っている"

    # 全部完了 → 確定。
    _mean, restricted = kaplan_meier_mean([0.04, 0.07, 0.20], [False, False, False])
    assert restricted is False


def test_representative_sampling_does_not_sync_with_the_input_order() -> None:
    """**退行テスト。代表点の等間隔抽出が入力の周期と同期していた。**

    レビュー指摘 [P1] `stats/cluster.py:160`: 1 万点を超えると代表点を
    `arange(0, n, step)` で取っていた。実測の反例 — 0 Å と 5 Å の状態が
    `0,0,0,5,5` の順に繰り返す 1 万点では `step = 5` が周期と一致し、
    **代表点が全部 0 Å になって 40% の状態が消え、観測されなかった 2 Å が
    単一の中心になった**。

    多峰の雲を平均して「一度も存在しない座標」を出すのは、このモジュールが
    避けるためにある失敗そのものである（計画 §4.1）。**そこに基を設計すると
    衝突する。**
    """
    import numpy as np

    from kagigata.stats.cluster import split_point_cloud

    xs = np.tile(np.array([0.0, 0.0, 0.0, 5.0, 5.0]), 2000)
    points = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    assert len(points) == 10000

    result = split_point_cloud(points, min_fraction=0.2, min_separation_a=2.0, seed=0)
    assert len(result.subsites) == 2, (
        f"2 つの状態が {len(result.subsites)} 個のサブサイトになった"
        f"（中心 {[float(s.centre[0]) for s in result.subsites]}）"
    )
    centres = sorted(float(subsite.centre[0]) for subsite in result.subsites)
    assert centres[0] == pytest.approx(0.0, abs=0.2), centres
    assert centres[1] == pytest.approx(5.0, abs=0.2), centres
    # **観測されなかった座標を中心にしていないこと。**
    assert all(abs(centre - 2.0) > 1.0 for centre in centres), (
        f"一度も存在しない 2 Å を中心にしている: {centres}"
    )
    fractions = sorted(subsite.fraction for subsite in result.subsites)
    assert fractions[0] == pytest.approx(0.4, abs=0.05), fractions
    assert fractions[1] == pytest.approx(0.6, abs=0.05), fractions


def test_representative_sampling_is_deterministic() -> None:
    """無作為抽出にしても**同じ入力・同じシードで同じ結果**になること。

    決定性は製品の要件（同一シードの 2 回の run が byte 一致する）。
    """
    import numpy as np

    from kagigata.stats.cluster import split_point_cloud

    xs = np.tile(np.array([0.0, 0.0, 0.0, 5.0, 5.0]), 2000)
    points = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    first = split_point_cloud(points, min_fraction=0.2, min_separation_a=2.0, seed=0)
    second = split_point_cloud(points, min_fraction=0.2, min_separation_a=2.0, seed=0)
    assert [tuple(s.centre) for s in first.subsites] == [tuple(s.centre) for s in second.subsites]
