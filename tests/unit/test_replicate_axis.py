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


def test_blocks_are_what_lets_a_single_replica_reach_core() -> None:
    """**これが代用を入れた理由そのもの。**

    1 レプリカで `n_runs_observed` が 1 のままだと core に届かない。
    ブロックで測れば届く。両方を固定して、どちらの経路も見えるようにする。
    """
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    metrics_one_run = {
        "occupancy_ci95_lo": 0.9,
        "n_runs_observed": 1,
        "frame_verdict": "GREEN",
        "occupancy": 0.9,
    }
    assert tier_of(metrics_one_run, config) == "marginal", (
        "1 レプリカをそのまま測ると core に届かない（これが代用の動機）"
    )

    metrics_blocked = dict(metrics_one_run, n_runs_observed=3)
    assert tier_of(metrics_blocked, config) == "core"


def test_the_default_number_of_blocks_can_reach_the_tier_threshold() -> None:
    """既定のブロック数が `n_runs_observed >= 2` を満たせること。

    既定を 1 に下げると代用が効かなくなるので、設定とティア条件の整合を固定する。
    """
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    assert config.analysis.reproducibility_blocks >= 2, (
        "ブロック数が 2 未満だと 1 レプリカでは全て marginal になる"
    )
