"""再現性を測る軸。**`md.replicas: 1` のとき、これが無いと出力が全部 `marginal` になる。**

オーナーの判断で既定が「上位 4 ポーズ・各 1 レプリカ・100 ns」になった。ポーズは別々の
結合仮説で、解析は `binding_mode_id` ごとに分けるので、**どの仮説も軌道は 1 本**である。
そこで露出するのが
`tier_of` の条件である（`analysis/rank.py`）:

    core       : occupancy_ci95_lo >= 0.5 かつ **n_runs_observed >= 2** かつ verdict != RED
    supporting : occupancy >= 0.2 かつ **n_runs_observed >= 2**

レプリカが 1 本だと `n_runs_observed` は最大 1 なので、**どの相互作用も core にも
supporting にも入れない**。ティアは計画 §4.3 の主たる出力なので、それでは成果物が
意味を失う。そこで 1 本の軌道を時間ブロックに割って代用する。

**保証は弱い。** 同じ軌道から来るので初期条件依存性は検出できず、
`sigma_between_run` は真の run 間σを過小評価する。だから黙って同じ列に入れず、
`reproducibility_basis` に `time_blocks` と出す。この検査はその区別を固定する。
"""

from __future__ import annotations

import numpy as np
import pytest

from kagigata.analysis.rank import GroupedObservations, replicate_axis, tier_of
from kagigata.config.schema import Config


def _group(series_by_run: dict[str, np.ndarray], **kwargs) -> GroupedObservations:
    return GroupedObservations(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction="Cationic",
        ligand_feature_id="PosIonizable:0",
        series_by_run=series_by_run,
        **kwargs,
    )


def test_two_runs_use_the_runs_themselves() -> None:
    """レプリカが 2 本以上あれば、それが軸。代用してはいけない。"""
    series = {
        "rep_0": np.ones(60, dtype=bool),
        "rep_1": np.ones(60, dtype=bool),
    }
    axis, basis = replicate_axis(_group(series), n_blocks=3)
    assert basis == "runs"
    assert sorted(axis) == ["rep_0", "rep_1"], axis


def test_one_run_is_split_into_time_blocks() -> None:
    """1 本なら時間ブロックに割り、軸の名前を変えて返すこと。"""
    series = {"rep_0": np.ones(60, dtype=bool)}
    axis, basis = replicate_axis(_group(series), n_blocks=3)
    assert basis == "time_blocks"
    assert sorted(axis) == ["rep_0:block0", "rep_0:block1", "rep_0:block2"], axis
    # フレームを失わないこと（端数は最後のブロックに入る）。
    assert sum(len(block) for block in axis.values()) == 60
    assert all(len(block) > 0 for block in axis.values())


def test_blocks_preserve_the_time_order_of_the_signal() -> None:
    """**ブロックは時間で切る（間引きではない）。**

    前半だけ成立する列なら、最初のブロックは 1 で最後のブロックは 0 になる。
    間引きで割ると全ブロックが同じ占有率になり、**非定常性が見えなくなる**
    （1 本の長い軌道で最も危ないのがそこなので、取り違えると代用の意味が消える）。
    """
    series = np.zeros(60, dtype=bool)
    series[:20] = True
    axis, _ = replicate_axis(_group({"rep_0": series}), n_blocks=3)
    occupancies = [float(np.mean(axis[name])) for name in sorted(axis)]
    assert occupancies == [1.0, 0.0, 0.0], occupancies


def test_a_trajectory_too_short_to_split_is_left_alone() -> None:
    """ブロックが 2 フレームに満たないなら代用しない（割っても意味が無い）。"""
    axis, basis = replicate_axis(_group({"rep_0": np.ones(4, dtype=bool)}), n_blocks=3)
    assert basis == "runs"
    assert sorted(axis) == ["rep_0"]


def test_blocks_do_not_fill_the_between_run_sigma_column() -> None:
    """**ブロックで `sigma_between_run` を埋めてはいけない。**

    一度ブロックで計算してみたら、合成フィクスチャで **0.0011 Å** が出た。
    あの列は「別の軌道では数 Å 違う場所に座ることがある」という量を意味するので、
    1/1000 Å の数字が入ると**空欄より悪い**（偽の精度）。レプリカが 1 本では
    位置の不確かさが推定できない、というのが事実そのものである。

    `position_spread` に実際の run を渡しているかを、結果の形で固定する。
    """
    from kagigata.analysis.rank import position_spread

    points = [np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.0, 0.0])]
    spread = position_spread({"rep_0": points}, np.asarray(points))
    assert spread.get("sigma_between_run") == "", (
        f"1 run なのに run 間σが埋まっている: {spread.get('sigma_between_run')!r}"
    )
    # run 内のばらつきは出る（これは 1 本でも測れる量）。
    assert float(spread["sigma_within_run"]) > 0.0


def test_the_tier_does_not_depend_on_the_number_of_observed_units() -> None:
    """**ティアは `n_runs_observed` を見ない**（オーナーの要求仕様 2026-12-01）。

    以前は `core` と `supporting` の両方が `n_runs_observed >= 2` を要求していた。
    1 レプリカが既定で、時間ブロックで代用する設計なのに、**弱い接触では代用が
    0 になる**（`reproducibility` が run 内占有率 0.1 以上を「観測」と数えるため。
    実測で 30/96 行が 0）。その結果、下限が出ている行まで marginal に落ちていた。

    再現性そのものは `reproducibility` 列と `reproducibility_basis` 列に出るので、
    情報は失われない。**代用の機構（`replicate_axis`）はそのまま残す** — 消したのは
    ティアがその数に依存することだけ。
    """
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    base = {"occupancy_ci95_lo": 0.9, "frame_verdict": "GREEN", "occupancy": 0.9}

    # 観測単位の数が 0 でも 1 でも 3 でも、下限が同じなら同じティア。
    for observed in (0, 1, 2, 3):
        metrics = dict(base, n_runs_observed=observed)
        assert tier_of(metrics, config) == "core", f"n_runs_observed={observed} で core を外した"


def test_the_default_number_of_blocks_can_measure_reproducibility() -> None:
    """既定のブロック数で**再現性が測れる**こと。

    ブロックが 1 本では「別の区間でも同じ接触が立つか」を比べる相手が無く、
    `reproducibility` が測れない（`replicate_axis` も代用に落ちない）。
    ティアはもうこの数に依存しないが、**測定としては 2 本以上が要る**。
    """
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    assert config.analysis.reproducibility_blocks >= 2, "ブロックが 1 本では再現性を測る相手が無い"


# --------------------------------------------------------------------------
# 占有率と strict 占有率の重み付けが揃っていること
# --------------------------------------------------------------------------
def test_strict_occupancy_uses_the_same_run_weighting_as_occupancy() -> None:
    """**退行テスト。2 つの数が別の重み付けで並んでいた。**

    レビュー指摘 [P1] `analysis/rank.py:403`: `occupancy` は run 等重み、
    `occupancy_strict` は `len(strict_frames) / 全フレーム数`（フレーム重み）
    だった。実測の反例 — 1 万フレームで 90%、1,000 フレームで 10%、
    **どちらも全部 strict** という 2 run で `occupancy=0.500` に対し
    `occupancy_strict=0.827`。

    strict は presence の部分集合なので `strict <= presence` は構造的に
    保たれるべき性質で、重み付けが違うとその保証が壊れる。
    """
    import numpy as np

    from kagigata.analysis.rank import GroupedObservations, rank_groups
    from kagigata.config import Config

    long_run = np.zeros(10000, dtype=bool)
    long_run[:9000] = True  # 90%
    short_run = np.zeros(1000, dtype=bool)
    short_run[:100] = True  # 10%

    group = GroupedObservations(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction="HBDonor",
        ligand_feature_id="c0",
    )
    group.series_by_run = {"r0": long_run, "r1": short_run}
    group.strict_frames = {("r0", i) for i in range(9000)} | {("r1", i) for i in range(100)}

    ranked = rank_groups([group], Config(), frame_interval_ns=0.01, md_ns_per_run=100.0)[0]
    occupancy = ranked.metrics["occupancy"]
    strict = ranked.metrics["occupancy_strict"]

    assert occupancy == pytest.approx(0.5, abs=1e-9), occupancy
    # 全フレームが strict なので、同じ重み付けなら両者は一致する。
    assert strict == pytest.approx(occupancy, abs=1e-9), (
        f"occupancy={occupancy} に対し occupancy_strict={strict}。重み付けが違う"
    )
    assert strict <= occupancy, "strict が presence を超えた（不可能な値）"


def test_runs_that_disagree_do_not_get_the_zero_failure_bound() -> None:
    """**退行テスト。点推定が区間の外に落ちていた。**

    レビュー指摘 [P1] `stats/bootstrap.py:328`: 「全 run が定数列か」だけを
    見てゼロ失敗の厳密境界を当てていた。全期間 ON の run と全期間 OFF の run を
    1 本ずつ渡すと、run 等重みの占有率 0.50 に対し **95% CI が [0, 0.139]**
    になった（全 OFF 用の上限を 0.50 の点推定に当てていた）。

    **点推定が区間の外にあるのは、どの区間の定義を採っても擁護できない。**

    この入力では run 内に情報が無く（各 run は定数）、不確かさは run 間の
    ばらつきだけから来る。独立標本は run の数（2 本）なので、既定の
    `min_n_eff_for_ci=10` を下回り **区間は出さない**のが正しい。
    割れていること自体は `n_eff` と `occupancy_per_run` で分かる。
    """
    import numpy as np

    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    result = occupancy_with_ci_by_run(
        {"r0": np.ones(10000, dtype=bool), "r1": np.zeros(10000, dtype=bool)},
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
    )
    assert result["occupancy"] == pytest.approx(0.5, abs=1e-9)
    assert result["ci_lo"] is None and result["ci_hi"] is None, (
        f"2 本の run が 0 と 1 に割れているのに区間を出した: [{result['ci_lo']}, {result['ci_hi']}]"
    )
    assert result["n_eff"] == pytest.approx(2.0), result["n_eff"]
    assert result["ci_basis"] == "between_run_only", result["ci_basis"]
    assert result["occupancy_per_run"] == {"r0": 1.0, "r1": 0.0}


def test_runs_that_agree_still_get_the_exact_bound() -> None:
    """**全 run が同じ定数なら、ゼロ失敗の厳密境界は正しい。**

    上の修正で「定数列は全部区間なし」にしてしまうと、**100% 成立する接触が
    `core` に入れない**という以前直した退行（`ANALYSIS_VERSION` 3）に戻る。
    分けたことをここで固定する。
    """
    import numpy as np

    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    result = occupancy_with_ci_by_run(
        {"r0": np.ones(10000, dtype=bool), "r1": np.ones(10000, dtype=bool)},
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
    )
    assert result["occupancy"] == pytest.approx(1.0)
    assert result["ci_lo"] is not None, "全 run 一致なのに区間が出ない"
    assert result["ci_lo"] <= 1.0 and result["ci_lo"] > 0.5, result["ci_lo"]
    assert result["ci_basis"] == "zero_failure_exact", result["ci_basis"]


def test_one_real_run_is_reported_as_one_run_not_three_blocks() -> None:
    """**退行テスト。実 run 1 本の軌道に `n_runs_analysed=3` と出ていた。**

    レビュー指摘 [P1] `analysis/rank.py:421`: `reproducibility()` に渡すのは
    時間ブロックで代用した列なので（1 run のとき）、そのままだと「品質管理を
    通った run の数」という列が**ブロックの数**を報告していた。

    ブロック数は `n_time_blocks` に出す。`n_runs_observed` は代用の値で正しい
    （ティア判定の入力であり、`reproducibility_basis` でどちらかが分かる）。
    """
    import numpy as np

    from kagigata.analysis.rank import GroupedObservations, rank_groups
    from kagigata.config import Config

    series = np.ones(10000, dtype=bool)
    group = GroupedObservations(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction="HBDonor",
        ligand_feature_id="c0",
    )
    group.series_by_run = {"r0": series}

    ranked = rank_groups([group], Config(), frame_interval_ns=0.01, md_ns_per_run=100.0)[0]
    metrics = ranked.metrics

    assert metrics["reproducibility_basis"] == "time_blocks"
    assert metrics["n_runs_analysed"] == 1, (
        f"実 run は 1 本なのに n_runs_analysed={metrics['n_runs_analysed']}"
    )
    # ブロック数は別の列に、実際の値で出る。
    assert float(metrics["n_time_blocks"]) == pytest.approx(10.0), metrics["n_time_blocks"]
    # ティア判定の入力はブロックの数（代用）。
    assert metrics["n_runs_observed"] == 3


def test_two_real_runs_report_two_runs() -> None:
    """独立 run が 2 本なら、代用を使わないので両方 2 になる。"""
    import numpy as np

    from kagigata.analysis.rank import GroupedObservations, rank_groups
    from kagigata.config import Config

    group = GroupedObservations(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction="HBDonor",
        ligand_feature_id="c0",
    )
    group.series_by_run = {"r0": np.ones(5000, dtype=bool), "r1": np.ones(5000, dtype=bool)}
    metrics = rank_groups([group], Config(), frame_interval_ns=0.01, md_ns_per_run=50.0)[0].metrics
    assert metrics["reproducibility_basis"] == "runs"
    assert metrics["n_runs_analysed"] == 2
    assert metrics["n_runs_observed"] == 2


def test_between_run_spread_enters_the_interval() -> None:
    """**退行テスト。run 間のばらつきが区間に入っていなかった。**

    レビュー指摘 [P1] `stats/bootstrap.py:398`: 再標本化が毎回**すべての run**
    を使って内側（時間ブロック）だけ振っていたので、run 間のばらつきが
    区間に出なかった。実測の反例 — 周期的に観測して 90% と 10% になる独立
    2 本で、等重みの推定値 0.50 に対し 95% 区間が **[0.50, 0.50]**（幅ゼロ）。
    **2 本が真っ二つに割れているのに「0.50 で確実」**と言っていた。

    外側で run を復元抽出すれば、割れていることが区間に出る。
    """
    import numpy as np

    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    high = np.tile(np.array([True] * 9 + [False]), 1000)  # 90%
    low = np.tile(np.array([True] + [False] * 9), 1000)  # 10%
    result = occupancy_with_ci_by_run(
        {"r0": high, "r1": low}, frame_interval_ns=0.01, independent_block_ns=10.0
    )
    assert result["occupancy"] == pytest.approx(0.5, abs=1e-9)
    # **run 2 本では「run 間を含む区間」と称さず、計算も run を固定する。**
    #
    # レビュー指摘 [P1]（5 巡目）: 表示は「run 内の時間ブロックに基づく区間」
    # なのに、実際は run も復元抽出していた（計算と表示が一致していない）。
    # いまは根拠を先に決め、run 内なら run を固定してブロックだけ振る。
    assert result["ci_basis"] == "within_run_time_blocks_insufficient_runs", result["ci_basis"]
    # **run 間のばらつきは区間ではなくこちらで伝える。**
    assert result["occupancy_per_run"] == {"r0": 0.9, "r1": 0.1}
    assert result["n_runs"] == 2
    # **`core` に入らないこと**（下限 0.5 未満）。割れている接触を
    # 「頼れる相互作用」として出さない。
    assert result["ci_lo"] is not None and result["ci_lo"] < 0.5


def test_the_between_run_basis_needs_enough_runs() -> None:
    """**run 間を含む区間と称するには run の数が要る。**

    レビュー指摘 [P1]: `n_eff` が常に時間ブロック数だったので独立 2 本でも
    門を通っていた。各 run が等確率で 90% か 10% を取るモデル（真の平均 0.50）
    で全 4 通りを測ると被覆率は 2/4 — 95% 区間として機能していない。

    **区間自体は消さない。** `core` ティアは区間の下限を要求するので、消すと
    「レプリカを増やした人だけ core が出ない」という逆転が起きる。出す数の
    意味を `ci_basis` で正直に言う。
    """
    import numpy as np

    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    high = np.tile(np.array([True] * 9 + [False]), 1000)
    low = np.tile(np.array([True] + [False] * 9), 1000)

    def basis_for(n_runs: int) -> str:
        series = {f"r{i}": (high if i % 2 == 0 else low) for i in range(n_runs)}
        result = occupancy_with_ci_by_run(series, frame_interval_ns=0.01, independent_block_ns=10.0)
        assert result["ci_lo"] is not None, f"run {n_runs} 本で区間が消えている"
        return str(result["ci_basis"])

    assert basis_for(2).startswith("within_run_time_blocks")
    assert basis_for(3).startswith("within_run_time_blocks")
    # 既定の閾値（5 本）以上なら run 間の根拠になる。
    assert basis_for(5) == "nested_run_then_block"


def test_a_zero_width_interval_is_never_reported() -> None:
    """**幅ゼロの 95% 区間は出さない。**

    `0 < p < 1` で幅 0 の区間は、どの標本モデルでもあり得ない。周期的な列では
    どのブロックも同じ占有率になるので再標本化した分布が退化し、
    パーセンタイルが 1 点に潰れる。標本数だけから出る厳密な二項区間に落とす。

    これは上の修正で**新しく露出した**壊れ方である（run を 1 本にすると
    外側の抽出が退化するので、内側だけが残る）。
    """
    import numpy as np

    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    periodic = np.tile(np.array([True] * 9 + [False]), 1000)  # 厳密に 90%
    for series in ({"r0": periodic}, {"r0": periodic, "r1": periodic.copy()}):
        result = occupancy_with_ci_by_run(series, frame_interval_ns=0.01, independent_block_ns=10.0)
        assert result["ci_lo"] is not None
        width = result["ci_hi"] - result["ci_lo"]
        assert width > 1e-6, f"幅 {width} の 95% 区間を出している（run {len(series)} 本）"
        # 点推定を含むこと。
        assert result["ci_lo"] <= result["occupancy"] <= result["ci_hi"]


def test_a_realistic_correlated_series_uses_the_block_bootstrap() -> None:
    """**現実的な列では二段のブートストラップがそのまま働く**（受け皿に落ちない）。

    受け皿（厳密二項）は退化した入力のためのもので、常用する経路ではない。
    常用経路が壊れていないことを固定する。
    """
    import numpy as np

    from kagigata.stats.bootstrap import occupancy_with_ci_by_run

    rng = np.random.default_rng(3)

    def correlated(probability: float, n: int = 10000, stay: float = 0.98) -> np.ndarray:
        out = np.zeros(n, dtype=bool)
        state = True
        for index in range(n):
            if rng.random() > stay:
                state = rng.random() < probability
            out[index] = state
        return out

    result = occupancy_with_ci_by_run(
        {f"r{i}": correlated(0.9 - 0.02 * i) for i in range(5)},
        frame_interval_ns=0.01,
        independent_block_ns=10.0,
    )
    # 5 本あるので run 間の根拠になる。
    assert result["ci_basis"] == "nested_run_then_block", result["ci_basis"]
    assert result["ci_lo"] < result["occupancy"] < result["ci_hi"]
    assert 0.0 < result["ci_hi"] - result["ci_lo"] < 0.5
