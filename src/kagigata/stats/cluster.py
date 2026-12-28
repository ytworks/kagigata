"""点群をサブサイトに分ける。

**多峰の雲を平均するのが、本プロダクトで単独で最も危険な失敗。** リガンドのある基が
2 箇所を行き来しているとき、その平均位置は**どちらでもない点**になる。そこに基を
設計すると、タンパク質と衝突する。しかも出力は「座標が1つある」という同じ形なので、
利用者には区別が付かない。

だから分けられるときは分け、分けられないときは `localized=false` と言う。

判定は2段。まず「分けるべきか」を安価に見て、分けるべきなら k-medoids で分ける。
GMM の BIC を使う手もあるが、点が 3 次元で数百個という規模では、分布の形を仮定しない
ほうが素直である（H 結合の点群は等方ガウスではない — 結合の向きに伸びる）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: サブサイトとして報告するのに要る、最低の点の割合。
#: これ未満の塊は、ちらついた外れ値であってサブサイトではない。
MIN_FRACTION = 0.20

#: 2 つのサブサイトと認めるのに要る重心間距離（Å）。
#: これ未満なら、1 つの広がった分布として扱うほうが正しい。
MIN_SEPARATION_A = 2.0

#: 分けるかどうかの判定。**群内の広がりがこの倍率以上縮むなら分ける。**
#:
#: 当初は「最も離れた2点の距離 ÷ 平均からの広がり」で見ようとしたが、**判定が
#: 反転していた。** 3 次元ガウスでは n=200 で extent/spread ≈ 4 になる一方、
#: 4 Å 離れた2つの塊では ≈ 2.7 にしかならない（塊が離れるほど spread も大きく
#: なるので比が縮む）。つまり単峰のほうが比が大きく、まさに防ぐべき失敗
#: （二峰を単一分布と誤認して中点を返す）を引き起こしていた。
#:
#: 群内の広がりの縮み率なら素直に分かれる。実測で単峰 1.13 倍、二峰 4.17 倍。
SPLIT_GAIN = 2.0

#: 単一のサブサイトとして「位置が決まっている」と言える広がりの上限（Å）。
#: これを超える単峰は、平均は返すが localized=False にする（1点として信じるな）。
#: 1.5 Å は geom_confidence の基準と同じ値。
LOCALIZED_SPREAD_A = 1.5

#: 分割を試す最大数。3 を超えるサブサイトは、設計の制約としては使えない
#: （どこに置けばよいか決まらない）ので、そこで打ち切って localized=false にする。
MAX_SUBSITES = 3

#: サブサイトとして認めるのに要る最低の点の数。
#:
#: **以前は `n < 8` で点群ごと分割の対象外にしていた。** 割合のしきい値
#: （`MIN_FRACTION`）は点が少ないと 1 点でも満たせるので、外れ値 1 個が
#: サブサイトになるのを防ぐ意図だった。ところが**二峰そのものを見逃す**。
#: 実測（ファーマコフォア抽出のレビュー F2 の条件そのまま）— 中性酢酸の
#: 2 つの酸素に 4 フレームで各 2 回の H 結合を検出した入力で、
#: `Acceptor` 1 行・占有率 1.0・`localized=true`・中心は**各酸素から 1.1485 Å**
#: の中点になった。4 回しか見ていなくても、2.3 Å 離れた 2 つの塊は 2 つである。
#:
#: 「各塊が 2 点以上」に替えると、外れ値 1 個は依然サブサイトにならず、
#: **n >= 8 では挙動が変わらない**（`MIN_FRACTION = 0.2` のとき 0.2 × 8 = 1.6
#: なので、割合の条件が既に 2 点以上を要求している）。
MIN_POINTS_PER_SUBSITE = 2


@dataclass(frozen=True)
class Subsite:
    """1 つのサブサイト。"""

    centre: np.ndarray
    #: この塊に属する点の添字。
    members: np.ndarray
    #: 全点に対する割合。出力列 `subsite_occupancy`。
    fraction: float
    #: この塊の中での位置のゆらぎ（Å）。出力列 `rmsf`。
    spread_a: float
    #: 中心からの距離の 68 / 90 パーセンタイル（Å）。許容半径になる。
    r68_a: float
    r90_a: float
    metrics: dict[str, Any] = field(default_factory=dict, compare=False)
    records: tuple[Any, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class ClusterResult:
    """点群を分けた結果。"""

    subsites: list[Subsite]
    #: 単一点として報告してよいか。偽なら平均に意味が無い。
    localized: bool
    #: 判定の根拠。provenance と `notes` に入れる。
    diagnostics: dict[str, Any]

    @property
    def n_subsites(self) -> int:
        return len(self.subsites)


#: 直径の計算を分割する塊の大きさ（点の数）。
#:
#: **総当たりの一時配列を作らないため。** 以前は `points[:, None, :] -
#: points[None, :, :]` を一度に作っていて、「点は数百個」という前提だった。
#: 既定が 100 ns（10 ps 保存で 10,000 フレーム）になると、1 点/フレームの
#: 持続接触だけで `(10000, 10000, 3)` の float64 が **2.4 GB**、二乗の一時配列で
#: さらに同じだけ要る（レビュー指摘 [P1]）。PPI で 10 原子対/フレームあれば
#: 差分だけで 240 GB になる。
#:
#: 512 なら 1 塊あたり 512 × 10000 × 3 × 8 B ≈ 123 MB で収まる。
DIAMETER_CHUNK = 512

#: 全点 × 全点の距離行列を作ってよい点数の上限。
#:
#: これを超えたら**代表点でクラスタリングして全点は最近傍で割り当てる**。
#: 2,000 点なら `(2000, 2000)` の float64 で 32 MB。既定 100 ns の 10,000 点を
#: そのまま作ると 800 MB になる。
MAX_POINTS_FOR_FULL_MATRIX = 2000


def _pairwise_max_distance(points: np.ndarray) -> float:
    """点群の直径。**分割して計算する**（総当たりの一時配列を作らない）。

    最大値は塊ごとの最大値の最大なので、分割しても厳密に同じ値が出る
    （平均や分散と違って、分割で近似にならない）。
    """
    n = len(points)
    if n < 2:
        return 0.0
    from scipy.spatial import ConvexHull, QhullError
    from scipy.spatial.distance import cdist

    if n > MAX_POINTS_FOR_FULL_MATRIX:
        # 最遠対は凸包の頂点にある。退化した点群では通常の分割計算に戻る。
        try:
            points = points[ConvexHull(points).vertices]
            n = len(points)
        except QhullError:
            pass
    largest = 0.0
    for start in range(0, n, DIAMETER_CHUNK):
        block = points[start : start + DIAMETER_CHUNK]
        # (塊, 全点) の距離だけを作る。全点 × 全点は作らない。
        distances = cdist(block, points)
        largest = max(largest, float(distances.max()))
    return largest


def run_weights(runs: list[str]) -> np.ndarray:
    """寄与した各 run の総重みを等しくする。"""
    from collections import Counter

    counts = Counter(runs)
    return np.array([1.0 / (len(counts) * counts[name]) for name in runs])


def _spread(points: np.ndarray, weights: np.ndarray | None = None) -> float:
    if not len(points):
        return 0.0
    centre = np.average(points, axis=0, weights=weights)
    return float(np.sqrt(np.average(np.sum((points - centre) ** 2, axis=1), weights=weights)))


def _make_subsite(
    points: np.ndarray, members: np.ndarray, runs: list[str], weights: np.ndarray
) -> Subsite:
    chosen = points[members]
    w = run_weights([runs[i] for i in members])
    centre = np.average(chosen, axis=0, weights=w)
    distances = np.linalg.norm(chosen - centre, axis=1)
    if np.allclose(w, w[0]):
        radii = np.percentile(distances, [68, 90])
    else:
        order = np.argsort(distances)
        radii = np.interp([0.68, 0.9], np.cumsum(w[order]) - w[order] / 2, distances[order])
    return Subsite(
        centre,
        members,
        float(weights[members].sum()),
        round(_spread(chosen, w), 4),
        round(float(radii[0]), 4),
        round(float(radii[1]), 4),
    )


def _medoid(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    from scipy.spatial.distance import cdist

    return points[np.argmin(cdist(points, points) @ weights)]


def _kmedoids(
    points: np.ndarray, k: int, seed: int = 0, weights: np.ndarray | None = None
) -> np.ndarray:
    """k-medoids（PAM の簡易版）。ラベルの配列を返す。

    k-means ではなく medoids にするのは、中心が**実際に観測された点**になるため。
    多峰の分布で k-means の中心は点の無い場所に落ちることがあり、まさにこの
    モジュールが避けたい失敗を中心の決め方で再現してしまう。
    """
    n = len(points)
    if weights is None:
        weights = np.ones(n) / n

    # **点が多いときは代表点でクラスタリングし、全点は最近傍で割り当てる。**
    #
    # 全点 × 全点の距離行列は `(n, n)` の float64 で、既定 100 ns（10,000
    # フレーム）だと 800 MB になる（レビュー指摘 [P1]）。サブサイトの判定に要るのは**塊の位置と大きさ**で、
    # 1 点ごとの所属は最近傍で復元できる。
    if n > MAX_POINTS_FOR_FULL_MATRIX:
        # **等間隔に取ってはいけない。**
        #
        # レビュー指摘 [P1]: `arange(0, n, step)` は入力の順序と同期しうる。
        # 実測の反例 — 0 Å と 5 Å の状態が `0,0,0,5,5` の順に繰り返す 1 万点では
        # `step = 5` が周期と一致し、**代表点が全部 0 Å になって 40% の状態が
        # 消え、観測されなかった 2 Å が単一の中心になった**。多峰の雲を平均して
        # 「一度も存在しない座標」を出すのは、このモジュールが避けるために
        # ある失敗そのものである（計画 §4.1）。
        #
        # 固定シードの無作為抽出なら、入力の並び方と無関係になる。
        # 決定性は保たれる（同じ入力・同じシードで同じ標本）。
        sample_indices = np.sort(
            np.random.default_rng(seed).choice(
                n, size=MAX_POINTS_FOR_FULL_MATRIX, replace=False, p=weights
            )
        )
        sample = points[sample_indices]
        sample_labels = _kmedoids(sample, k, seed=seed)
        # 実際に存在する塊の medoid だけを使う。空の塊は呼出側が棄却する。
        centres = np.stack(
            [
                _medoid(sample[sample_labels == index], np.ones(np.sum(sample_labels == index)))
                for index in np.unique(sample_labels)
            ]
        )
        # 全点を最近傍の中心へ。**分割して計算する**（ここでも一時配列を作らない）。
        labels = np.empty(n, dtype=int)
        for start in range(0, n, DIAMETER_CHUNK):
            block = points[start : start + DIAMETER_CHUNK]
            to_centres = np.sqrt(((block[:, None, :] - centres[None, :, :]) ** 2).sum(axis=-1))
            labels[start : start + DIAMETER_CHUNK] = np.argmin(to_centres, axis=1)
        return labels

    from scipy.spatial.distance import cdist

    distances = cdist(points, points)

    # 初期の medoid は最も離れた点から順に取る（k-means++ の発想）。
    medoids = [int(np.argmax(distances @ weights))]
    while len(medoids) < k:
        nearest = distances[:, medoids].min(axis=1)
        medoids.append(int(np.argmax(nearest)))

    labels = np.zeros(n, dtype=int)
    for _ in range(50):
        labels = np.argmin(distances[:, medoids], axis=1)
        moved = False
        for index in range(k):
            members = np.flatnonzero(labels == index)
            if members.size == 0:
                continue
            within = distances[np.ix_(members, members)] @ weights[members]
            best = int(members[int(np.argmin(within))])
            if best != medoids[index]:
                medoids[index] = best
                moved = True
        if not moved:
            break
    return labels


def split_point_cloud(
    points: np.ndarray,
    *,
    min_fraction: float = MIN_FRACTION,
    min_separation_a: float = MIN_SEPARATION_A,
    max_subsites: int = MAX_SUBSITES,
    seed: int = 0,
    runs: list[str] | None = None,
    snapshot: bool = False,
    source_flags: list[bool] | None = None,
) -> ClusterResult:
    """点群を 1〜`max_subsites` 個のサブサイトに分ける。

    分けないと判断したときは 1 つのサブサイトを返し、広がりが大きければ
    `localized=False` にする（平均は返すが「単一点として信じるな」と言う）。
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"(n, 3) が必要: {points.shape}")

    n = len(points)
    if n == 0:
        return ClusterResult([], False, {"reason": "点が無い"})

    runs = runs or [""] * n
    weights = run_weights(runs)
    spread = _spread(points, weights)
    extent = _pairwise_max_distance(points)
    diagnostics: dict[str, Any] = {
        "n_points": n,
        "spread_a": round(spread, 4),
        "max_extent_a": round(extent, 4),
    }

    single = [_make_subsite(points, np.arange(n), runs, weights)]

    unresolved = False

    def single_result(reason: str) -> ClusterResult:
        """分けないときの答え。広がりが大きければ「1点として信じるな」と言う。"""
        localized = not unresolved and spread <= LOCALIZED_SPREAD_A
        return ClusterResult(
            single,
            localized,
            {
                **diagnostics,
                "reason": reason,
                "localized_threshold_a": LOCALIZED_SPREAD_A,
            },
        )

    # 端から端が最小分離に届かないなら、条件を満たす2つのサブサイトは作れない。
    # 点が `MIN_POINTS_PER_SUBSITE` の 2 倍に届かないなら 2 つに割れない。
    minimum = 1 if snapshot else MIN_POINTS_PER_SUBSITE
    if n < 2 * minimum or spread <= 1e-9 or extent < min_separation_a:
        return single_result("分けるほどの広がりが無い")

    # 分けてみる。**群内の広がりが十分縮むか**で判断する。
    best: ClusterResult | None = None
    best_gain = 0.0

    def consider(labels: np.ndarray, k: int, *, by_source: bool = False) -> None:
        nonlocal best, best_gain, unresolved
        groups = [np.flatnonzero(labels == index) for index in range(k)]
        # **塊ごとに点が 2 個以上あること。** 割合だけでは、点が少ないときに
        # 外れ値 1 個がサブサイトになる（`MIN_POINTS_PER_SUBSITE`）。
        if min(group.size for group in groups) < minimum:
            return
        fractions = [float(weights[group].sum()) for group in groups]

        sites = [_make_subsite(points, g, runs, weights) for g in groups]
        centres = np.array([site.centre for site in sites])
        separations = [
            float(np.linalg.norm(centres[a] - centres[b]))
            for a in range(k)
            for b in range(a + 1, k)
        ]
        if min(separations) < min_separation_a:
            return

        # 群内の広がりの、点数で重み付けした平均。
        within = sum(site.fraction * site.spread_a for site in sites)
        gain = spread / max(within, 1e-9)
        if gain < SPLIT_GAIN:
            # 小さい峰でも、分離軸上で群内標準偏差の 3 倍以上離れていれば残す。
            if k != 2:
                return
            axis = (centres[0] - centres[1]) / separations[0]
            widths = [np.std(points[g] @ axis) for g in groups]
            if separations[0] < 3 * max(widths):
                return

        if min(fractions) + 1e-12 < min_fraction:
            # 報告できない小さな峰でも、離れた二峰の中点を局在としない。
            unresolved = True
            return

        if by_source or gain > best_gain:
            sites.sort(key=lambda site: (-site.fraction, *site.centre))
            fractions = [site.fraction for site in sites]
            best_gain = gain
            best = ClusterResult(
                sites,
                all(site.spread_a <= LOCALIZED_SPREAD_A for site in sites),
                {
                    **diagnostics,
                    **({"partition": "point_source"} if by_source else {}),
                    "reason": f"{k} 個のサブサイトに分けた（群内の広がりが {gain:.2f} 倍縮む）",
                    "split_gain": round(gain, 4),
                    "within_spread_a": round(within, 4),
                    "min_separation_a": round(min(separations), 4),
                    "fractions": [round(value, 4) for value in fractions],
                },
            )

    for k in range(2, min(max_subsites, n) + 1):
        consider(_kmedoids(points, k, seed=seed, weights=weights), k)

    # 化学的に異なる由来の点が二峰を作るとき、揺らぎで境界を越えた数点が
    # 隣の峰の定義を消してしまう。幾何だけでも二峰が成立し、各峰の多数を
    # 占める由来が逆のときに限り、由来別の割当を同じ基準でもう一度検定する。
    # 単峰を割ったり、少数点を捨てたり、由来のない点に定義を補ったりしない。
    if best is not None and best.n_subsites == 2 and source_flags is not None:
        sources = np.asarray(source_flags, dtype=bool)
        if sources.shape != (n,):
            raise ValueError("点の由来と座標の件数が異なる")
        a, b = (np.average(sources[s.members], weights=weights[s.members]) for s in best.subsites)
        if (a - 0.5) * (b - 0.5) < 0 and (0 < a < 1 or 0 < b < 1):
            consider(sources, 2, by_source=True)

    if best is not None:
        return best

    if unresolved:
        return single_result("分離した峰の占有割合が最低条件を満たさない")
    # 分けられなかった。単峰か、塊が小さすぎるか近すぎる。
    return single_result("群内の広がりが十分に縮まないので、単一の分布として扱う")


__all__ = [
    "LOCALIZED_SPREAD_A",
    "MAX_SUBSITES",
    "MIN_FRACTION",
    "MIN_SEPARATION_A",
    "SPLIT_GAIN",
    "ClusterResult",
    "Subsite",
    "split_point_cloud",
]
