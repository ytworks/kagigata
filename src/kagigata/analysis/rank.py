"""観測を集計してティアと順位を付ける。

**スコアは物理量ではない。** 「シミュレーション中でその接触がどれだけ持続的・
再現的か」の順位であって、結合自由エネルギーへの寄与の測定ではない。だから:

- 主たる出力は**ティアと種内順位**。固定電荷力場は π スタッキングとカチオン–π を
  系統的に過小安定化し塩橋を過大安定化するので、**種をまたいだ全順序は支持できない**。
- 順位付けに使った**全ての量を列として出す**。複合値は利便性であり、列が成果物。
- 式と重みをバージョン付きで記録する。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config.schema import Config
from ..io.schema import RANKING_VERSION
from ..stats.bootstrap import occupancy_with_ci_by_run
from ..stats.cluster import ClusterResult, split_point_cloud
from ..stats.lifetimes import lifetimes_across_runs
from .groups import (
    FrameRecord,
    GroupedObservations,
    RankedInteraction,
)


def pooled_occupancy(series_by_run: dict[str, np.ndarray]) -> tuple[float, np.ndarray]:
    """run 等重みの占有率と、連結した列。

    **フレーム数で重み付けしない。** フレーム数の多い run が支配すると、
    再現性の指標が飾りになる。
    """
    if not series_by_run:
        return 0.0, np.array([])
    per_run = [float(np.mean(series)) for series in series_by_run.values() if len(series)]
    joined = np.concatenate([series for series in series_by_run.values() if len(series)])
    return (float(np.mean(per_run)) if per_run else 0.0), joined


def strict_occupancy_by_run(group: GroupedObservations) -> float:
    """strict な占有率。**`occupancy` と同じ run 等重みで集計する。**

    レビュー指摘 [P1]: 以前は `len(strict_frames) / 全フレーム数` だった。
    つまり `occupancy` は run 等重み、`occupancy_strict` はフレーム重みで、
    **2 つの数が別の重み付けで並んでいた**。実測の反例 — 1 万フレームで 90%、
    1,000 フレームで 10%、どちらも全部 strict という 2 run で
    `occupancy=0.500` に対し `occupancy_strict=0.827`。

    strict は presence の部分集合なので `strict <= presence` は保たれるべき
    性質だが、重み付けが違うと**その保証が壊れる**（上の例がまさにそれ）。
    """
    if not group.series_by_run:
        return 0.0
    strict_per_run: dict[str, int] = {}
    for run_id, _frame in group.strict_frames:
        strict_per_run[run_id] = strict_per_run.get(run_id, 0) + 1
    fractions = [
        strict_per_run.get(run_id, 0) / len(series)
        for run_id, series in group.series_by_run.items()
        if len(series)
    ]
    return float(np.mean(fractions)) if fractions else 0.0


def replicate_axis(group: GroupedObservations, n_blocks: int) -> tuple[dict[str, np.ndarray], str]:
    """**再現性だけ**を測る軸と、その名前を返す。

    **run が 2 本以上あるなら、それが軸である。** 独立な run は独立な初期条件と
    独立な速度から始まるので、「別の軌道でも同じ接触が立つか」を本当に測れる。

    **run が 1 本のときは、その軌道を時間ブロックに割って代用する。** これは
    既定（上位 4 ポーズ・各 1 レプリカ・100 ns）で必要になる経路である。各ポーズの軌道が
    1 本ずつなので、ポーズを 4 本にしても独立レプリカにはならない。
    `tier_of` が `n_runs_observed >= 2` を要求するので、代用が無いと
    **どの相互作用も `core` にも `supporting` にも入れず、全部 `marginal` になる**
    （ティアは計画 §4.3 の主たる出力なので、それでは出力が無意味になる）。

    **保証は弱い。黙って同じ列に入れてはいけない。** 時間ブロックは
    同じ初期条件・同じ 1 本の軌道から来るので:

    - 初期条件依存性は検出できない（独立 run なら検出できる）
    - 1 つの基底に捕まったままの軌道を「再現性が高い」と報告してしまう

    検出できるのは非定常性（遅いドリフト、終盤の 1 回の遷移）で、100 ns 1 本で
    最も危ないのはそこである。どちらの軸を使ったかは `reproducibility_basis`
    列に出すので、読む人が取り違えない。

    **`sigma_between_run` にはこの軸を使わない。** 一度ブロックで計算してみたら、
    合成フィクスチャで **0.0011 Å** が出た。これは「位置が 1/1000 Å の精度で
    分かっている」と読まれる数字で、**空欄より悪い**。あの列はブロック間の一致では
    なく run 間のばらつきを意味するので、レプリカが 1 本なら**空のままにする**
    （`position_spread` は実際の run を受け取る）。1 本では位置の不確かさが推定
    できない、というのが事実そのものである。
    """
    series_by_run = group.series_by_run
    if len(series_by_run) >= 2 or n_blocks < 2 or not series_by_run:
        return series_by_run, "runs"

    ((run_id, series),) = series_by_run.items()
    if len(series) < n_blocks * 2:
        # ブロックが 2 フレームに満たない。割っても意味が無いので代用しない。
        return series_by_run, "runs"

    # フレームを等分する。端数は最後のブロックに入れる。
    edges = [round(index * len(series) / n_blocks) for index in range(n_blocks + 1)]
    blocked = {
        f"{run_id}:block{index}": series[edges[index] : edges[index + 1]]
        for index in range(n_blocks)
    }
    return blocked, "time_blocks"


def reproducibility(series_by_run: dict[str, np.ndarray], threshold: float = 0.1) -> dict[str, Any]:
    """run 間の再現性。`run 内 occupancy >= threshold` を「観測」とする。"""
    per_run = {
        name: float(np.mean(series)) for name, series in series_by_run.items() if len(series)
    }
    if not per_run:
        return {
            "reproducibility": 0.0,
            "n_runs_observed": 0,
            "n_runs_analysed": 0,
            "occupancy_between_run_sd": 0.0,
            "occupancy_per_run": {},
        }
    observed = [name for name, value in per_run.items() if value >= threshold]
    return {
        "reproducibility": len(observed) / len(per_run),
        "n_runs_observed": len(observed),
        "n_runs_analysed": len(per_run),
        "occupancy_between_run_sd": float(np.std(list(per_run.values()))),
        "occupancy_per_run": {name: round(value, 4) for name, value in per_run.items()},
    }


def convergence(series_by_run: dict[str, np.ndarray]) -> dict[str, float]:
    """前半と後半の占有率。差が大きい行は MD 途中で形成・破壊された = 未収束。"""
    first: list[float] = []
    second: list[float] = []
    for series in series_by_run.values():
        if len(series) < 4:
            continue
        middle = len(series) // 2
        first.append(float(np.mean(series[:middle])))
        second.append(float(np.mean(series[middle:])))
    return {
        "occupancy_first_half": float(np.mean(first)) if first else 0.0,
        "occupancy_second_half": float(np.mean(second)) if second else 0.0,
    }


def geometric_quality(group: GroupedObservations, n_present: int) -> float:
    """strict のカットオフでも成立した割合。幾何が窓の中心に寄っているかの代理。"""
    if n_present <= 0:
        return 0.0
    return float(min(1.0, group.n_strict / n_present))


def position_spread(
    points_by_run: dict[str, list[np.ndarray]], all_points: np.ndarray
) -> dict[str, Any]:
    """位置のばらつきを **run 内と run 間に分けて**出す。

    **分けるのが要点である。** run 内のばらつきだけを位置の不確かさとして報告すると
    2–3 倍過小評価する（計画 §1.3）。設計で同じ点に見えても、別の軌道では
    数 Å 違う場所に座ることがある。

    - `sigma_within_run`: 各 run の中での中心からの RMS を、run 間で平均したもの
    - `sigma_between_run`: run ごとの中心が互いにどれだけ散っているか

    併せて共分散の主軸（`cov_axis1_*`）と非等方性も出す。H 結合の点群は結合の
    向きに伸びるので、等方な半径だけでは形が伝わらない。
    """
    out: dict[str, Any] = {}
    per_run_centres: list[np.ndarray] = []
    within: list[float] = []
    for run_points in points_by_run.values():
        array = np.asarray(run_points, dtype=float)
        if array.ndim != 2 or len(array) == 0:
            continue
        centre = array.mean(axis=0)
        per_run_centres.append(centre)
        if len(array) > 1:
            within.append(float(np.sqrt(np.mean(np.sum((array - centre) ** 2, axis=1)))))

    if within:
        out["sigma_within_run"] = round(float(np.mean(within)), 4)
    if len(per_run_centres) > 1:
        centres = np.asarray(per_run_centres, dtype=float)
        grand = centres.mean(axis=0)
        out["sigma_between_run"] = round(
            float(np.sqrt(np.mean(np.sum((centres - grand) ** 2, axis=1)))), 4
        )
    elif per_run_centres:
        # **1 run では run 間のばらつきを測れない。** 0 と書くと「ばらつきが無い」に
        # 読めるので、空のままにする（偽の精度を出さない）。
        out["sigma_between_run"] = ""

    array = np.asarray(all_points, dtype=float)
    if array.ndim == 2 and len(array) >= 3:
        centred = array - array.mean(axis=0)
        covariance = (centred.T @ centred) / len(centred)
        values, vectors = np.linalg.eigh(covariance)
        axis = vectors[:, -1]
        total = float(values.sum())
        largest = float(values[-1])
        out["anisotropy"] = (
            round(1.0 - (total - largest) / (2.0 * largest), 4) if largest > 1e-12 else 0.0
        )
        out["cov_axis1_x"] = round(float(axis[0]), 4)
        out["cov_axis1_y"] = round(float(axis[1]), 4)
        out["cov_axis1_z"] = round(float(axis[2]), 4)
    return out


def _trajectory_length_ns(value: Any) -> float | None:
    """軌道長として使える値だけを返す。使えなければ `None`（「計算できない」）。

    **有限かつ正**を要求する。欠落・非数・0・負・inf・NaN はどれも
    「持続性を 0-1 に正規化する分母が無い」という同じ事実であって、
    別の数で埋めてよいものではない。
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0.0:
        return None
    return number


def score_of(metrics: dict[str, Any], config: Config) -> tuple[float | None, dict[str, Any]]:
    """複合スコアと、その成分。

    成分を返すのは**全部を列として出す**ため。複合値だけでは、なぜその順位なのかが
    追えない。

    **持続性が計算できない入力では、`S_pers` も複合値も出さない**（どちらも
    `None` を返し、`csv_out` が空欄にする）。`md_ns_per_run` は平均寿命を 0-1 に
    正規化する分母で、以前はここを `or 1.0` で埋めていた。軌道長が無い入力では
    **架空の 1 ns が分母になり**、保存間隔 1 つぶんの寿命（既定 0.01 ns）から
    `S_pers = 0.01` という、**走っていない MD の設定だけから作られた数**が出ていた。
    不完全な入力から合成値を作るより、出さないほうがよい。

    **計算できた項での再正規化はしない**（重み和の形を変えると、同じ列が
    run によって違う式の値になる）。MD の経路では `md_ns_per_run` は常に正なので、
    この分岐には到達しない — したがって `RANKING_VERSION` は動かない。
    """
    ranking = config.ranking
    occupancy = float(metrics.get("occupancy") or 0.0)
    repro = float(metrics.get("reproducibility") or 0.0)

    # 持続性は、平均寿命を軌道長で割って 0-1 にする。
    md_ns = _trajectory_length_ns(metrics.get("md_ns_per_run"))
    lifetime = float(metrics.get("mean_lifetime_ns") or 0.0)
    persistence = None if md_ns is None else float(min(1.0, lifetime / md_ns))

    geometry = float(metrics.get("geom_quality") or 0.0)
    rmsf = float(metrics.get("rmsf") or 0.0)
    precision = 1.0 / (1.0 + (rmsf / 1.5) ** 2)

    components: dict[str, Any] = {
        "S_occ": round(occupancy, 6),
        "S_rep": round(repro, 6),
        "S_pers": None if persistence is None else round(persistence, 6),
        "S_geom": round(geometry, 6),
        "S_prec": round(precision, 6),
    }
    if persistence is None:
        return None, components
    raw = (
        ranking.w_occupancy * occupancy
        + ranking.w_reproducibility * repro
        + ranking.w_persistence * persistence
        + ranking.w_geometry * geometry
        + ranking.w_precision * precision
    )
    # 相互作用種の事前重み。**既定は空（全種 1.0）。** cuFEP の重みを流用すると
    # 疎水・芳香が系統的に沈み、MDM2-p53 の正解を自分で埋めてしまう。
    prior = ranking.interaction_prior.get(metrics.get("interaction_type", ""), 1.0)
    return round(float(raw * prior), 6), components


def tier_of(metrics: dict[str, Any], config: Config) -> str:
    """ティア。**これが主たる出力。**

    **計算できた指標だけで決める**（オーナーの要求仕様 2026-12-01: 計算できなかった
    指標は使わず、計算できた指標だけで優先順位をつける）。下限（`occupancy_ci95_lo`）
    が出せたならそれで切り、出せなかったなら点推定（`occupancy`）で切る。
    **どちらを使ったかは `ci_basis` 列に出る。**

    ## なぜ 3 つのゲートを外したか（実測）

    以前は `core` に「下限が存在すること」「`n_runs_observed >= 2`」
    「`frame_verdict != RED`」の 3 つが掛かっていた。手元の 9 run を調べたら
    **全部 core 0 件**で、`occupancy_ci95_lo` は **553 行すべて空**だった。

    - barnase は **3 レプリカ・600 フレーム**・残差 1.1 Å でも core 0。
      レプリカ数も fit 残差も原因ではなかった
    - その結果 **既知の正解が主たる出力に入らなかった** — barnase の
      Asp39 ↔ Arg87 / Arg83 / Lys27（占有率 0.998–1.0）、グリコフォリン A の
      ILE76 ↔ ILE76（既知の二量体界面）

    `frame_verdict` は**入力 PDB への重ね合わせ残差**（出力座標がその分ずれる）で、
    占有率・寿命・再現性は MD 自身の座標系で測っているので**残差とは独立**。
    座標のずれを理由に順位を下げる根拠が無い（列は出し続ける）。

    `n_runs_observed` は独立単位の数で、1 レプリカでは時間ブロックで代用される
    設計なのに、弱い接触では代用が 0 になる（`reproducibility` が run 内占有率
    0.1 以上を「観測」と数えるため。実測で 30/96 行が 0）。再現性そのものは
    `reproducibility` 列と `reproducibility_basis` 列に出る。

    ## 短い run でここが何を返すか

    下限は独立観測数で決まる（`independent_block_ns`、既定 10 ns）。
    2 ns なら独立観測 1 個でゼロ失敗の 95% 下限は 0.05、100 ns なら 10 個で 0.741。
    **短い run で `core` に入らないのは統計として正しい挙動**であって欠陥ではない
    （`docs/protocol.md`）。短い run の結果を「この接触は重要でない」と読まないこと。
    """
    ranking = config.ranking
    ci_lo = metrics.get("occupancy_ci95_lo")
    occupancy = float(metrics.get("occupancy") or 0.0)
    # **使えるうちで最も保守的な下限。** 下限が出ていればそれ、無ければ点推定。
    bound = float(ci_lo) if ci_lo is not None else occupancy

    if bound >= ranking.tier_core_ci_lo:
        return "core"
    if occupancy >= ranking.tier_supporting_occupancy:
        return "supporting"
    return "marginal"


def rank_groups(
    groups: list[GroupedObservations],
    config: Config,
    *,
    frame_interval_ns: float,
    md_ns_per_run: float,
    frame_verdict: str = "GREEN",
) -> list[RankedInteraction]:
    """束を集計し、ティアと順位を付ける。"""
    ranked: list[RankedInteraction] = []

    for group in groups:
        # **再現性の軸を決める。** run が 1 本なら時間ブロックで代用し、
        # どちらを使ったかを `reproducibility_basis` に出す（`replicate_axis`）。
        repro_series, basis = replicate_axis(group, config.analysis.reproducibility_blocks)
        occupancy, joined = pooled_occupancy(group.series_by_run)
        # **run を独立な単位として区間を出す。** 連結列から出すと、点推定が
        # 区間の外に落ちる（レビュー指摘 [P1]: 1000 フレーム 90% の run と
        # 100 フレーム 10% の run で、占有率 0.500 に対し CI [0.743, 0.902]）。
        ci = occupancy_with_ci_by_run(
            group.series_by_run,
            frame_interval_ns=frame_interval_ns,
            independent_block_ns=config.analysis.independent_block_ns,
            n_resamples=config.analysis.bootstrap_resamples,
            min_n_eff=config.analysis.min_n_eff_for_ci,
            seed=config.seed,
            min_runs_for_between_run=config.analysis.min_runs_for_between_run_ci,
        )
        # **寿命は run ごとに出してから合わせる。** 連結した列に掛けると、
        # 独立な軌道の境界をまたいだ 1 イベントとして数える（レビュー指摘 [P1]:
        # 20 ns 2 本で全期間 ON の接触が「イベント 1 件・寿命 40 ns」になった。
        # 連続して観測した最長区間は 20 ns である）。
        lifetime = lifetimes_across_runs(
            group.series_by_run,
            frame_interval_ns=frame_interval_ns,
            flicker_frames=config.analysis.flicker_frames,
        )
        points = np.array(group.points) if group.points else np.empty((0, 3))
        cluster = (
            split_point_cloud(
                points,
                min_fraction=config.analysis.subsite_min_fraction,
                min_separation_a=config.analysis.subsite_min_separation_a,
                seed=config.seed,
            )
            if len(points)
            else ClusterResult([], False, {"reason": "点が無い"})
        )

        n_present = int(np.count_nonzero(joined)) if len(joined) else 0
        metrics: dict[str, Any] = {
            "interaction_type": group.interaction,
            "occupancy": occupancy,
            "occupancy_strict": strict_occupancy_by_run(group),
            "occupancy_ci95_lo": ci["ci_lo"],
            "occupancy_ci95_hi": ci["ci_hi"],
            "tau_int_ns": (ci["tau_int"] or 0.0) * frame_interval_ns,
            "n_eff": ci["n_eff"],
            # **実 run 数と物理時間ブロック数を別に出す。** 1 本の軌道に
            # `n_runs_analysed=3` と出す誤解を避ける（レビュー指摘 [P1]）。
            "n_time_blocks": ci.get("n_time_blocks", ""),
            # **区間の根拠を出す。** 空の区間を見たときに「なぜ出ていないか」が
            # 分かるようにする（レビュー指摘 [P1]）。
            "ci_basis": ci.get("ci_basis", ""),
            "ci_method": ci.get("ci_method", ""),
            "occupancy_per_run": ci.get("occupancy_per_run", {}),
            "n_frames_analyzed": len(joined),
            "geom_quality": geometric_quality(group, n_present),
            "mean_distance_a": float(np.mean(group.distances)) if group.distances else float("nan"),
            "sd_distance_a": float(np.std(group.distances)) if group.distances else float("nan"),
            "mean_angle_deg": _nanmean(group.angles),
            "sd_angle_deg": _nanstd(group.angles),
            "md_ns_per_run": md_ns_per_run,
            "frame_verdict": frame_verdict,
            # **再現性だけは軸を差し替える。** 収束列（前半・後半）は run 内の
            # 時間依存性を見るものなので、こちらは実際の run のまま。
            **reproducibility(repro_series),
            # **`n_runs_analysed` は実 run の数にする。**
            #
            # レビュー指摘 [P1]: `reproducibility()` に渡すのは時間ブロックで
            # 代用した列なので（1 run のとき）、そのままだと**実 run 1 本の
            # 軌道に 3 と出た**。
            #
            # ブロックの数は `n_time_blocks` に、観測されたブロック／run の数は
            # `n_runs_observed` に出る（後者はティア判定の入力なので代用の値で
            # 正しい。`reproducibility_basis` でどちらかが分かる）。
            "n_runs_analysed": len([s for s in group.series_by_run.values() if len(s)]),
            "reproducibility_basis": basis,
            **convergence(group.series_by_run),
            **lifetime,
        }
        if cluster.subsites:
            metrics["rmsf"] = cluster.subsites[0].spread_a
        # **位置のばらつきは実際の run で測る。** ブロックで測ると
        # `sigma_between_run` に 0.001 Å 級の偽の精度が入る（`replicate_axis`）。
        metrics.update(position_spread(group.points_by_run, points))

        score, components = score_of(metrics, config)
        metrics.update(components)
        metrics["score_profile"] = config.ranking.profile
        metrics["ranking_version"] = RANKING_VERSION

        ranked.append(
            RankedInteraction(
                group=group,
                metrics=metrics,
                cluster=cluster,
                tier=tier_of(metrics, config),
                score=score,
            )
        )

    _assign_ranks(ranked)
    return ranked


def _nanmean(values: list[float]) -> float:
    usable = [value for value in values if not np.isnan(value)]
    return float(np.mean(usable)) if usable else float("nan")


def _nanstd(values: list[float]) -> float:
    usable = [value for value in values if not np.isnan(value)]
    return float(np.std(usable)) if usable else float("nan")


#: ティアの並び順。出力はこの順に並ぶ。
TIER_ORDER = {"core": 0, "supporting": 1, "marginal": 2}


def _assign_ranks(ranked: list[RankedInteraction]) -> None:
    """ティア順→スコア順に並べ、3 種類の順位を振る。

    同点は `occupancy_ci95_lo` で解く（下限が高いほうを上に）。決定的にするため。

    **候補の行は順位に並べない。** 同じ部位の別の座標定義や、観測されていない
    族の行が独立な発見として並ぶと、1 つの部位が上位を占める。順位は属する主の
    行から受け継ぎ、その直後に置く（`analysis/candidates.py` に経緯）。
    """

    def sort_key(item: RankedInteraction) -> tuple[Any, ...]:
        ci_lo = item.metrics.get("occupancy_ci95_lo")
        # **複合値を出せなかった行は末尾へ。** `score_of` が `None` を返すのは
        # 「持続性の分母が無い」ときで、そういう行を 0 点として他と混ぜると
        # 「最下位と同点」という測っていない主張になる。残りの鍵で決定的に並べる。
        return (
            TIER_ORDER.get(item.tier, 9),
            item.score is None,
            -(item.score or 0.0),
            -(float(ci_lo) if ci_lo is not None else -1.0),
            item.group.protein_resseq,
            item.group.interaction,
        )

    primaries = [item for item in ranked if item.group.candidate_of is None]
    candidates = [item for item in ranked if item.group.candidate_of is not None]

    primaries.sort(key=sort_key)
    for position, item in enumerate(primaries, start=1):
        item.rank = position

    # 種内順位。**種をまたいだ比較より確かなのはこちら。**
    by_type: dict[str, int] = {}
    for item in primaries:
        by_type[item.group.interaction] = by_type.get(item.group.interaction, 0) + 1
        item.rank_within_type = by_type[item.group.interaction]

    # 占有率だけで並べた順位。スコアの効き方を見るための対照。
    for position, item in enumerate(
        sorted(primaries, key=lambda x: -float(x.metrics.get("occupancy") or 0.0)), start=1
    ):
        item.rank_occupancy_only = position

    # **候補は主の行の順位とスコアを受け継ぐ。**
    by_key = {_primary_key(item): item for item in primaries}
    attached: dict[int, list[RankedInteraction]] = {}
    orphans: list[RankedInteraction] = []
    for item in candidates:
        primary = by_key.get(tuple(item.group.candidate_of or ()))
        if primary is None:  # pragma: no cover - 主の行が消えることは無い
            orphans.append(item)
            continue
        item.rank = primary.rank
        item.rank_within_type = primary.rank_within_type
        item.rank_occupancy_only = primary.rank_occupancy_only
        item.score = primary.score
        attached.setdefault(id(primary), []).append(item)

    ranked.clear()
    for item in primaries:
        ranked.append(item)
        ranked.extend(
            sorted(
                attached.get(id(item), ()),
                key=lambda other: (other.group.geometry_family, other.group.point_definition),
            )
        )
    ranked.extend(orphans)


def _primary_key(item: RankedInteraction) -> tuple[Any, ...]:
    """`candidate_of` が指す主の行の鍵。"""
    return (
        item.group.protein_chain,
        item.group.protein_resseq,
        item.group.protein_icode,
        item.group.ligand_feature_id,
        item.group.interaction,
    )


__all__ = [
    "TIER_ORDER",
    # **データ構造は `analysis/groups.py` が持つ。** ここから再公開するのは、
    # 呼び出し側がどちらを import しても同じ型を指すようにするため
    # （型が分かれると `isinstance` と `except` が片方を取り落とす）。
    "FrameRecord",
    "GroupedObservations",
    "RankedInteraction",
    "convergence",
    "geometric_quality",
    "pooled_occupancy",
    "position_spread",
    "rank_groups",
    "reproducibility",
    "score_of",
    "tier_of",
]
