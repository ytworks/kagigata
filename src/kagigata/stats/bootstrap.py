"""自己相関を考慮した信頼区間。

**素朴な i.i.d. ブートストラップを使ってはいけない。** MD のフレーム列は強く
自己相関しており、各フレームを独立標本として再標本すると信頼区間が約 10 倍狭く出る。
しかもそれは**見た目では分からない**（区間が出ているので、精度が高いように見える）。
占有率 0.8 に ±0.01 の区間が付いていれば利用者は信じるが、本当は ±0.1 かもしれない。

だから移動ブロックブートストラップを使い、ブロック長を実測した自己相関時間から決める。
併せて有効サンプル数 `n_eff` を出し、**`n_eff` が小さいときは区間を出さない**
（偽の精度を出すより、出せないと言う）。

用語:
- 積分自己相関時間 `tau_int = 1 + 2 Σ ρ(t)`。白色雑音なら 1。
- 有効サンプル数 `n_eff = n / tau_int`。白色雑音なら n。
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

#: 自己相関の和を打ち切る規則。自己相関が最初に非正になったところで止める
#: （initial positive sequence 法）。素朴に全ラグを足すと雑音が溜まって発散する。
_MIN_LAGS = 1

#: ブロック長 = tau_int × これ。2 倍にするのは、ブロック内に相関が収まるようにするため。
BLOCK_LENGTH_FACTOR = 2.0

#: ブロック長の下限（フレーム）。短すぎると相関を壊せない。
MIN_BLOCK_LENGTH = 10


def integrated_autocorrelation_time(series: np.ndarray | list[float]) -> float:
    """積分自己相関時間。白色雑音で 1、相関が強いほど大きい。

    打ち切りは initial positive sequence 法（自己相関が最初に非正になるまで足す）。
    全ラグを足すと推定の雑音が溜まって値が暴れる。
    """
    values = np.asarray(series, dtype=float)
    n = values.size
    if n < 4:
        return 1.0
    variance = values.var()
    if variance <= 0:
        # 定数列。相関の概念が無いので、区間も意味を持たない。
        return float(n)

    centred = values - values.mean()
    # FFT で全ラグの自己共分散を一度に出す（n が 2000 程度なので十分速い）。
    size = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centred, size)
    autocovariance = np.fft.irfft(spectrum * np.conjugate(spectrum), size)[:n]
    autocorrelation = autocovariance / autocovariance[0]

    total = 0.0
    for lag in range(1, n):
        rho = float(autocorrelation[lag])
        if rho <= 0.0 and lag > _MIN_LAGS:
            break
        total += rho
    return float(max(1.0, 1.0 + 2.0 * total))


def _is_constant(values: np.ndarray) -> bool:
    """全フレームで同じ値か。`variance == 0` の判定を 1 箇所にまとめる。"""
    return bool(values.size >= 1 and values.var() <= 0.0)


def _constant_series_interval(
    values: np.ndarray, *, occupancy: float, confidence: float, min_n_eff: float
) -> dict[str, float | None]:
    """定数列の占有率と区間。**ゼロ失敗の厳密な下限を使う。**

    n 回の独立観測がすべて成立（失敗 0）なら、確率 p の 95% 下限は
    `alpha ** (1 / n)` である（Clopper-Pearson の片側、いわゆる「3 の法則」の
    厳密形）。すべて不成立なら上限が `1 - alpha ** (1 / n)`。

    **独立観測の数は保守的に数える。** 定数列では τ が推定できないので、
    ブロック長を下限値 `MIN_BLOCK_LENGTH` に固定してブロック数で数える。
    τ を使った値より小さくなる側なので、区間は広めに出る。

    `tau_int` は `None` を返す（推定できないものを数字で埋めない）。
    """
    n_blocks = max(1.0, values.size / MIN_BLOCK_LENGTH)
    alpha = 1.0 - confidence
    bound = float(alpha ** (1.0 / n_blocks))
    result: dict[str, float | None] = {
        "occupancy": occupancy,
        # **推定できないものは None。** 以前は n を入れていて、それが
        # n_eff = 1 に化けて core を塞いでいた。
        "tau_int": None,
        "n_eff": float(n_blocks),
        "block_length": float(MIN_BLOCK_LENGTH),
        "ci_lo": None,
        "ci_hi": None,
    }
    if n_blocks < min_n_eff:
        # 短すぎる定数列には区間を出さない（既存の方針どおり）。
        return result
    if occupancy >= 1.0:
        result["ci_lo"] = bound
        result["ci_hi"] = 1.0
    else:
        result["ci_lo"] = 0.0
        result["ci_hi"] = 1.0 - bound
    return result


def effective_sample_size(series: np.ndarray | list[float]) -> float:
    """有効サンプル数。これが小さいなら、区間を出しても意味が無い。"""
    values = np.asarray(series, dtype=float)
    if values.size == 0:
        return 0.0
    tau = integrated_autocorrelation_time(values)
    return float(values.size / tau)


def block_length_for(series: np.ndarray | list[float]) -> int:
    """移動ブロックブートストラップのブロック長。"""
    tau = integrated_autocorrelation_time(series)
    length = round(BLOCK_LENGTH_FACTOR * tau)
    n = len(series)
    return int(max(MIN_BLOCK_LENGTH, min(length, max(1, n // 2))))


def moving_block_bootstrap(
    series: np.ndarray | list[float],
    statistic: Callable[[np.ndarray], float] = np.mean,  # type: ignore[assignment]
    *,
    n_resamples: int = 1000,
    block_length: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """移動ブロックブートストラップで統計量の分布を作る。

    連続したブロックを重複ありで取り出して並べるので、**ブロック内の相関が保たれる**。
    これが i.i.d. ブートストラップとの違いであり、区間が正しく広くなる理由。
    """
    values = np.asarray(series, dtype=float)
    n = values.size
    if n == 0:
        return np.array([])
    length = block_length if block_length is not None else block_length_for(values)
    length = max(1, min(length, n))
    n_blocks = int(np.ceil(n / length))

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - length + 1, size=(n_resamples, n_blocks))
    offsets = np.arange(length)
    # (n_resamples, n_blocks, length) の添字を作り、必要な長さに切る。
    indices = (starts[:, :, None] + offsets[None, None, :]).reshape(n_resamples, -1)[:, :n]
    return np.apply_along_axis(statistic, 1, values[indices])


def occupancy_with_ci(
    series: np.ndarray | list[float],
    *,
    n_resamples: int = 1000,
    min_n_eff: float = 10.0,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float | None]:
    """占有率と、その信頼区間（出せるときだけ）。

    `n_eff` が `min_n_eff` を下回ったら **区間を None にする**。偽の精度を出すより、
    出せないと言う。出力列 `occupancy_ci95_lo/hi` が空になるのはこの場合。
    """
    values = np.asarray(series, dtype=float)
    if values.size == 0:
        return {
            "occupancy": None,
            "ci_lo": None,
            "ci_hi": None,
            "tau_int": None,
            "n_eff": 0.0,
            "block_length": None,
        }

    occupancy = float(values.mean())

    # **定数列は別扱いにする。** 以前は「相関の概念が無いので区間も意味を持たない」
    # として τ = n（= n_eff 1）にしていた。方針（偽の精度を出さない）とは整合して
    # いたが、**帰結が倒錯していた**。実測:
    #
    #     全フレーム成立（occ=1.0）     n_eff=1.0  tau=600 → CI 無し → core に入れない
    #     599/600 成立（occ=0.998）    n_eff=600  tau=1   → CI 出る   → core
    #
    # **100% 成立する接触が 99.83% のものより下に落ちる。** core は「頼れる
    # 相互作用」を指す主たる出力なので、この順序はどの CI 哲学を採っても擁護
    # できない。自己相関が推定できないのは退化のためで、証拠が足りないからではない。
    #
    # 代わりに**ゼロ失敗の厳密な下限**（Clopper-Pearson の片側）を使う。
    # n 回の独立観測がすべて成立なら、95% の下限は alpha^(1/n) である。
    # 独立観測の数は保守的にブロック数で数える（τ が使えないので、ブロック長は
    # 下限値に固定する）。これは区間を作っているが、**標本数を正直に反映した
    # 区間**であって偽の精度ではない。
    if _is_constant(values):
        return _constant_series_interval(
            values, occupancy=occupancy, confidence=confidence, min_n_eff=min_n_eff
        )

    tau = integrated_autocorrelation_time(values)
    n_eff = float(values.size / tau)
    length = block_length_for(values)

    result: dict[str, float | None] = {
        "occupancy": occupancy,
        "tau_int": tau,
        "n_eff": n_eff,
        "block_length": float(length),
        "ci_lo": None,
        "ci_hi": None,
    }
    if n_eff < min_n_eff:
        return result

    distribution = moving_block_bootstrap(
        values, n_resamples=n_resamples, block_length=length, seed=seed
    )
    tail = (1.0 - confidence) / 2.0 * 100.0
    result["ci_lo"] = float(np.percentile(distribution, tail))
    result["ci_hi"] = float(np.percentile(distribution, 100.0 - tail))
    return result


def iid_bootstrap(
    series: np.ndarray | list[float],
    *,
    n_resamples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """**比較のためだけに置いてある、間違った方法。**

    各フレームを独立標本として再標本する。自己相関した列に対して区間を約 10 倍
    狭く見せる。本番の経路では使わない。`tests/unit/test_stats.py` が、これより
    ブロックブートストラップの区間が広くなることを検査するのに使う
    （「正しくやると広くなる」を数値で示すため）。
    """
    values = np.asarray(series, dtype=float)
    if values.size == 0:
        return np.array([])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n_resamples, values.size))
    return values[indices].mean(axis=1)


__all__ = [
    "BLOCK_LENGTH_FACTOR",
    "MIN_BLOCK_LENGTH",
    "block_length_for",
    "effective_sample_size",
    "iid_bootstrap",
    "integrated_autocorrelation_time",
    "moving_block_bootstrap",
    "occupancy_with_ci",
]
