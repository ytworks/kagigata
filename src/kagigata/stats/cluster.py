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

from dataclasses import dataclass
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


def _pairwise_max_distance(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    # 点は数百個なので総当たりで足りる。
    diffs = points[:, None, :] - points[None, :, :]
    return float(np.sqrt((diffs**2).sum(axis=-1)).max())


def _spread(points: np.ndarray) -> float:
    """平均位置からの二乗平均距離（位置の RMSF）。"""
    if len(points) == 0:
        return 0.0
    centre = points.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((points - centre) ** 2, axis=1))))


def _make_subsite(points: np.ndarray, members: np.ndarray, n_total: int) -> Subsite:
    """塊から Subsite を作る。広がりと許容半径もここで測る。"""
    chosen = points[members]
    centre = chosen.mean(axis=0)
    distances = np.linalg.norm(chosen - centre, axis=1)
    return Subsite(
        centre=centre,
        members=members,
        fraction=float(len(members) / n_total),
        spread_a=round(_spread(chosen), 4),
        r68_a=round(float(np.percentile(distances, 68)), 4),
        r90_a=round(float(np.percentile(distances, 90)), 4),
    )


def _kmedoids(points: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """k-medoids（PAM の簡易版）。ラベルの配列を返す。

    k-means ではなく medoids にするのは、中心が**実際に観測された点**になるため。
    多峰の分布で k-means の中心は点の無い場所に落ちることがあり、まさにこの
    モジュールが避けたい失敗を中心の決め方で再現してしまう。
    """
    n = len(points)
    rng = np.random.default_rng(seed)
    distances = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1))

    # 初期の medoid は最も離れた点から順に取る（k-means++ の発想）。
    medoids = [int(np.argmax(distances.sum(axis=1)))]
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
                members = np.array([int(rng.integers(0, n))])
            within = distances[np.ix_(members, members)].sum(axis=1)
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

    spread = _spread(points)
    extent = _pairwise_max_distance(points)
    diagnostics: dict[str, Any] = {
        "n_points": n,
        "spread_a": round(spread, 4),
        "max_extent_a": round(extent, 4),
    }

    single = [_make_subsite(points, np.arange(n), n)]

    def single_result(reason: str) -> ClusterResult:
        """分けないときの答え。広がりが大きければ「1点として信じるな」と言う。"""
        localized = spread <= LOCALIZED_SPREAD_A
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
    if n < 8 or spread <= 1e-9 or extent < min_separation_a:
        return single_result("分けるほどの広がりが無い")

    # 分けてみる。**群内の広がりが十分縮むか**で判断する。
    best: ClusterResult | None = None
    best_gain = 0.0
    for k in range(2, min(max_subsites, n) + 1):
        labels = _kmedoids(points, k, seed=seed)
        groups = [np.flatnonzero(labels == index) for index in range(k)]
        if any(group.size == 0 for group in groups):
            continue

        fractions = [group.size / n for group in groups]
        if min(fractions) < min_fraction:
            continue

        centres = np.array([points[group].mean(axis=0) for group in groups])
        separations = [
            float(np.linalg.norm(centres[a] - centres[b]))
            for a in range(k)
            for b in range(a + 1, k)
        ]
        if min(separations) < min_separation_a:
            continue

        # 群内の広がりの、点数で重み付けした平均。
        within = sum(group.size * _spread(points[group]) for group in groups) / n
        gain = spread / max(within, 1e-9)
        if gain < SPLIT_GAIN:
            continue

        if gain > best_gain:
            best_gain = gain
            best = ClusterResult(
                [_make_subsite(points, groups[index], n) for index in range(k)],
                True,
                {
                    **diagnostics,
                    "reason": f"{k} 個のサブサイトに分けた（群内の広がりが {gain:.2f} 倍縮む）",
                    "split_gain": round(gain, 4),
                    "within_spread_a": round(within, 4),
                    "min_separation_a": round(min(separations), 4),
                    "fractions": [round(value, 4) for value in fractions],
                },
            )

    if best is not None:
        return best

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
