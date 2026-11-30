"""観測を集計してティアと順位を付ける。

**スコアは物理量ではない。** 「シミュレーション中でその接触がどれだけ持続的・
再現的か」の順位であって、結合自由エネルギーへの寄与の測定ではない。だから:

- 主たる出力は**ティアと種内順位**。固定電荷力場は π スタッキングとカチオン–π を
  系統的に過小安定化し塩橋を過大安定化するので、**種をまたいだ全順序は支持できない**。
- 順位付けに使った**全ての量を列として出す**。複合値は利便性であり、列が成果物。
- 式と重みをバージョン付きで記録する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config.schema import Config
from ..io.schema import RANKING_VERSION
from ..stats.bootstrap import occupancy_with_ci_by_run
from ..stats.cluster import ClusterResult, split_point_cloud
from ..stats.lifetimes import lifetimes_across_runs


@dataclass(frozen=True)
class FrameRecord:
    """**1 観測**ぶんの生記録。`frames.parquet` の 1 行になる。

    レビュー指摘 [P1]: 以前は `(run, frame)` を鍵にした辞書から書いていたので、
    (a) 距離と角度が常に空で、(b) **同一 run・同一フレームに 2 つの原子対が
    あると最後の 1 件だけが残った**。`gc --level results` はファイルの存在だけで
    XTC を消すので、消えたあとに幾何統計を再現できない — 「統計は全てここから
    再計算できる」（計画 §1.3）が嘘になっていた。

    だから**観測を単位にする**。同じフレームに何件あっても全部残る。
    """

    run_id: str
    frame: int
    distance_a: float
    angle_deg: float
    strict: bool
    #: 参照座標系に戻した点。定義できない観測では None。
    point: tuple[float, float, float] | None
    #: 関与した原子名（部分集合トポロジ）。別のカットオフでの再解析に要る。
    protein_atoms: str = ""
    ligand_atoms: str = ""


@dataclass
class GroupedObservations:
    """同じグルーピングキーに属する観測の束。

    キーは (鎖, 残基番号, 相互作用種, リガンドフィーチャ)。**リガンドフィーチャを
    入れるのが要点** — 入れないと、1 つの残基を叩く 2 つの別の基が平均され、
    その間の何も無い点が出る。
    """

    protein_chain: str
    protein_resseq: int
    protein_resname: str
    interaction: str
    ligand_feature_id: str
    #: run ごとの成立／不成立の列。**run を混ぜない**（run 等重みにするため）。
    series_by_run: dict[str, np.ndarray] = field(default_factory=dict)
    #: 参照座標系に戻した点。
    points: list[np.ndarray] = field(default_factory=list)
    #: run ごとの点。**`sigma_between_run` を出すために分けて持つ。**
    #: run 内のばらつきだけを位置の不確かさとして報告すると 2–3 倍過小評価する
    #: （計画 §1.3）。混ぜてしまうと分離できないので、ここで分けておく。
    points_by_run: dict[str, list[np.ndarray]] = field(default_factory=dict)
    #: 方向ベクトル（定義できる種のみ）。
    directions: list[np.ndarray] = field(default_factory=list)
    distances: list[float] = field(default_factory=list)
    angles: list[float] = field(default_factory=list)
    #: **観測単位の生記録。** `frames.parquet` の素。`distances` / `angles` と
    #: 重複するが、あちらは集計用の平坦な列で、こちらは (run, frame) に紐づく。
    #: 紐づけが無いと「どのフレームのどの原子対が何 Å だったか」が復元できず、
    #: 軌道を消したあとで別のカットオフを当てられない。
    records: list[FrameRecord] = field(default_factory=list)
    #: strict でも成立したフレーム数。
    #: strict でも成立した **(run, frame)** の集合。
    #:
    #: **件数ではなく集合で持つ。** 以前は組み合わせごとに `+= 1` していたので、
    #: 同一フレームに strict な原子対が 2 組あると `occupancy_strict` が 2.0 に
    #: なった（占有率が 1 を超えるという不可能な値。レビュー指摘 [P1]）。
    #: フレームを単位にすれば `0 <= strict <= presence <= 1` が構造的に保たれる。
    strict_frames: set[tuple[str, int]] = field(default_factory=set)

    @property
    def n_strict(self) -> int:
        """strict でも成立したフレーム数（組み合わせ数ではない）。"""
        return len(self.strict_frames)

    #: タンパク質側で関与した原子名。`backbone_mediated` の判定に使う
    #: （主鎖が媒介する H 結合は側鎖の改変では消せないので、設計上の意味が違う）。
    protein_atom_names: set[str] = field(default_factory=set)
    #: リガンド側で関与した原子名。**低分子モードの出力列 `ligand_atom_names`。**
    #:
    #: どの原子がそのファーマコフォアを作っているかは、設計上そのまま使う情報で
    #: ある（「この窒素を外せるか」の答えが変わる）。タンパク質側は
    #: `protein_atom_names` で出していたのに、リガンド側は列だけあって
    #: 空のままだった。
    ligand_atom_names: set[str] = field(default_factory=set)
    #: `points_by_run` の各点がどのフレームのものか。
    #:
    #: **`frames.parquet` に座標を書くのに要る**（点は観測の順に積むだけなので、
    #: 点の本数から成立フレームを逆算すると合わない。点が定義できない観測が
    #: あるため）。一度「消費者が無い」として外したが、フレーム単位の生記録を
    #: 書くようになって消費者ができた。
    frames_by_run: dict[str, list[int]] = field(default_factory=dict)
    #: リガンド側で関与した原子の番号（部分集合トポロジ）。
    #: `ligand_feature_env_smiles` を作るのに要る（名前では分子の中の位置が決まらない）。
    ligand_atom_indices: set[int] = field(default_factory=set)
    #: 補助情報（PPI のリガンド側残基など）。
    extra: dict[str, Any] = field(default_factory=dict)
    #: 点の座標を**実際に計算した** fdef の族。対応表の族と違うことがある。
    #:
    #: 疎水接触がそれで、fdef は `Hydrophobe` を**原子 1 個**、環や脂肪鎖の
    #: 全体を `LumpedHydrophobe` として定義している。点が飛ばないよう後者を
    #: 使うので、**出力する族名もそちらにしないとクエリが成立しない** —
    #: kagiana は同じ族名のフィーチャを候補分子に探し、点の**距離**で照合する
    #: ので、族が違えば比べる相手が違う（`analysis/grouping.py` に経緯）。
    geometry_family: str = ""
    #: 点を **fdef のフィーチャから**出せたか。
    #:
    #: レビュー指摘 [P1]: 出せないときは接触原子の重心に落ちるが、そのとき
    #: `pharmacophore_type` は対応表の族名（例 `NegIonizable`）のまま出ていた。
    #: 実測 — **フェノキシドには `BaseFeatures.fdef` の `NegIonizable` が
    #: 0 件**（あるのは `Aromatic` / `Hydrophobe` / `LumpedHydrophobe` だけ）。
    #: kagiana は同じ fdef で候補分子のフィーチャを探すので、その族が無い
    #: 化学には**原理的に当たらない点**を必須条件として出していたことになる。
    #:
    #: 接触そのものは実在するので行は残す。**検索用の点から外す**のが正しい。
    point_from_fdef: bool = False

    @property
    def key(self) -> tuple[str, int, str, str]:
        return (
            self.protein_chain,
            self.protein_resseq,
            self.interaction,
            self.ligand_feature_id,
        )


@dataclass
class RankedInteraction:
    """順位付けが終わった 1 件。出力 CSV の 1 行に対応する。"""

    group: GroupedObservations
    metrics: dict[str, Any]
    cluster: ClusterResult
    tier: str = "marginal"
    score: float = 0.0
    rank: int = 0
    rank_within_type: int = 0
    rank_occupancy_only: int = 0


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
            "n_runs_qc_pass": 0,
            "occupancy_between_run_sd": 0.0,
            "occupancy_per_run": {},
        }
    observed = [name for name, value in per_run.items() if value >= threshold]
    return {
        "reproducibility": len(observed) / len(per_run),
        "n_runs_observed": len(observed),
        "n_runs_qc_pass": len(per_run),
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


def score_of(metrics: dict[str, Any], config: Config) -> tuple[float, dict[str, float]]:
    """複合スコアと、その成分。

    成分を返すのは**全部を列として出す**ため。複合値だけでは、なぜその順位なのかが
    追えない。
    """
    ranking = config.ranking
    occupancy = float(metrics.get("occupancy") or 0.0)
    repro = float(metrics.get("reproducibility") or 0.0)

    # 持続性は、平均寿命を軌道長で割って 0-1 にする。
    md_ns = float(metrics.get("md_ns_per_run") or 1.0)
    lifetime = float(metrics.get("mean_lifetime_ns") or 0.0)
    persistence = float(min(1.0, lifetime / md_ns)) if md_ns > 0 else 0.0

    geometry = float(metrics.get("geom_quality") or 0.0)
    rmsf = float(metrics.get("rmsf") or 0.0)
    precision = 1.0 / (1.0 + (rmsf / 1.5) ** 2)

    components = {
        "S_occ": round(occupancy, 6),
        "S_rep": round(repro, 6),
        "S_pers": round(persistence, 6),
        "S_geom": round(geometry, 6),
        "S_prec": round(precision, 6),
    }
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

    `core` に `occupancy_ci95_lo` を要求するのは、**点推定ではなく下限で切る**ため。
    短い MD で偶然高く出た占有率を core に入れない。CI が出せない（n_eff が小さい）
    行は core にしない。
    """
    ranking = config.ranking
    ci_lo = metrics.get("occupancy_ci95_lo")
    observed = int(metrics.get("n_runs_observed") or 0)
    verdict = str(metrics.get("frame_verdict") or "GREEN")

    if (
        ci_lo is not None
        and float(ci_lo) >= ranking.tier_core_ci_lo
        and observed >= 2
        and verdict != "RED"
    ):
        return "core"
    if (
        float(metrics.get("occupancy") or 0.0) >= ranking.tier_supporting_occupancy
        and observed >= 2
    ):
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
            # `n_runs_qc_pass=3` と出す誤解を避ける（レビュー指摘 [P1]）。
            "n_time_blocks": ci.get("n_time_blocks", ""),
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
            # **`n_runs_qc_pass` は実 run の数にする。**
            #
            # レビュー指摘 [P1]: `reproducibility()` に渡すのは時間ブロックで
            # 代用した列なので（1 run のとき）、そのままだと**実 run 1 本の
            # 軌道に `n_runs_qc_pass=3` と出た**。「品質管理を通った run の数」
            # という列の意味と食い違う。
            #
            # ブロックの数は `n_time_blocks` に、観測されたブロック／run の数は
            # `n_runs_observed` に出る（後者はティア判定の入力なので代用の値で
            # 正しい。`reproducibility_basis` でどちらかが分かる）。
            "n_runs_qc_pass": len([s for s in group.series_by_run.values() if len(s)]),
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
    """

    def sort_key(item: RankedInteraction) -> tuple[Any, ...]:
        ci_lo = item.metrics.get("occupancy_ci95_lo")
        return (
            TIER_ORDER.get(item.tier, 9),
            -item.score,
            -(float(ci_lo) if ci_lo is not None else -1.0),
            item.group.protein_resseq,
            item.group.interaction,
        )

    ranked.sort(key=sort_key)
    for position, item in enumerate(ranked, start=1):
        item.rank = position

    # 種内順位。**種をまたいだ比較より確かなのはこちら。**
    by_type: dict[str, int] = {}
    for item in ranked:
        by_type[item.group.interaction] = by_type.get(item.group.interaction, 0) + 1
        item.rank_within_type = by_type[item.group.interaction]

    # 占有率だけで並べた順位。スコアの効き方を見るための対照。
    for position, item in enumerate(
        sorted(ranked, key=lambda x: -float(x.metrics.get("occupancy") or 0.0)), start=1
    ):
        item.rank_occupancy_only = position


__all__ = [
    "TIER_ORDER",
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
