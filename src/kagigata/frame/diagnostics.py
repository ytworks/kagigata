"""参照座標系の信頼度。

座標が信じられるかどうかを**成果物の中で言う**ための判定。出力列 `frame_verdict`
になる。座標系の取り違えは数 Å ずれる形で失敗するので、「ずれている可能性がある」
と言える仕組みがないと、利用者は誤った座標に基を設計してしまう。
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np


class FrameVerdict(StrEnum):
    """参照座標系の信頼度。"""

    GREEN = "GREEN"
    """フィットが良い。座標を信じてよい。"""

    AMBER = "AMBER"
    """フィットが緩い。座標は目安。"""

    RED = "RED"
    """フィットが悪い。**座標を信じてはいけない。** ポケットが大きく動いたか、
    剛直コアの選択が誤っている。"""


def verdict_for(
    fit_rmsd: float, green_below: float = 1.0, amber_below: float = 2.0
) -> FrameVerdict:
    """フィット RMSD から信頼度を決める。"""
    if fit_rmsd < green_below:
        return FrameVerdict.GREEN
    if fit_rmsd < amber_below:
        return FrameVerdict.AMBER
    return FrameVerdict.RED


#: 2 つのポケット状態とみなすのに要る、フィット RMSD の隔たり（Å）。
#: これ未満の差は数値の揺れであって、別の構造状態ではない。
BIMODAL_FLOOR_A = 0.5


def bimodal_split(values: list[float] | np.ndarray, min_fraction: float = 0.2) -> float | None:
    """1 次元の最小二乗 2 群分割。両側に十分な質量と群内幅に比べ明瞭な隔たりを要求。"""
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    if n < 6 or not np.isfinite(x).all():
        return None
    # 各切断位置での群間平方和を一度に評価する。外れ値だけの群を棄却するため
    # 制約なしの最適分割を先に求め、小群なら強引に近隣の点を引き込まない。
    k = np.arange(1, n)
    sums = np.cumsum(x)
    left = sums[:-1] / k
    right = (sums[-1] - sums[:-1]) / (n - k)
    gain = k * (n - k) * (right - left) ** 2
    index = int(np.argmax(gain))
    count = index + 1
    if min(count, n - count) < max(2, n * min_fraction):
        return None
    separation = right[index] - left[index]
    width = max(np.std(x[:count]), np.std(x[count:]))
    if separation < BIMODAL_FLOOR_A or separation < 3.0 * width:
        return None
    return float((left[index] + right[index]) / 2)


def _looks_bimodal(values: np.ndarray, min_fraction: float = 0.2) -> bool:
    return bimodal_split(values, min_fraction) is not None


def not_superposed(n_frames: int) -> dict[str, object]:
    """重ね合わせをしなかった run の診断。**判定を出さない。**

    座標が既に入力 PDB の座標系にあるとき（MD を流していない経路）は、戻す
    手続きが無いのでフィット RMSD が存在しない。

    **`GREEN` を出してはいけない。** あの判定の意味は「入力座標系の復元が
    信頼できる」であり、**復元という手続きが行われ、失敗し得た**ことを前提に
    した合格証である。失敗し得ないものへの合格証は、検査が無いより悪い。
    恒等変換の RMSD 0.0 も、算術的には真で認識的には空である。

    **`RED` も出してはいけない**（`summarise([])` はそう返す）。あれは
    「座標を信じてはいけない」という強い主張で、ここでは逆のことが言える。

    だから `verdict` は `None` にして、言葉で理由を置く。語彙
    （`FRAME_VERDICTS`）は閉じたまま保つ — モードごとに語を増やすと、
    MD の成果物と並べたときに同じ語が違うものを指すようになる。
    """
    return {
        "n_frames": int(n_frames),
        "mean_a": None,
        "max_a": None,
        "verdict": None,
        "possibly_bimodal": False,
        "superposed": False,
        "note": (
            "座標は入力 PDB のものそのままで、重ね合わせをしていない"
            "（MD を流していないので戻す必要が無い）。"
            "フィット RMSD は 0 ではなく**存在しない**"
        ),
    }


def summarise(
    fit_rmsds: list[float] | np.ndarray,
    green_below: float = 1.0,
    amber_below: float = 2.0,
    min_fraction: float = 0.2,
) -> dict[str, object]:
    """run 全体のフィット品質をまとめる。

    平均だけでなく**二峰性の手がかり**も出す。フィット RMSD が二峰なら、ポケットが
    2 つの構造状態を行き来しているので、単一の平均点を出すのは誤りになる（その場合は
    `pocket_state_id` で分ける）。ここでは「分けるべきかもしれない」という合図だけを出す。
    """
    values = np.asarray(fit_rmsds, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        return {
            "n_frames": int(values.size),
            "mean_a": None,
            "max_a": None,
            "verdict": str(FrameVerdict.RED),
            "possibly_bimodal": False,
        }

    mean = float(values.mean())
    worst = float(values.max())
    p95 = float(np.percentile(values, 95))
    verdict = verdict_for(max(mean, p95), green_below, amber_below)

    possibly_bimodal = _looks_bimodal(values, min_fraction)

    return {
        "n_frames": int(values.size),
        "mean_a": round(mean, 4),
        "max_a": round(worst, 4),
        "p95_a": round(p95, 4),
        "verdict": str(verdict),
        "possibly_bimodal": possibly_bimodal,
    }


__all__ = [
    "FrameVerdict",
    "bimodal_split",
    "not_superposed",
    "summarise",
    "verdict_for",
]
