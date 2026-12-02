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
from typing import Any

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


#: 区間の幅がこれ未満なら「幅ゼロ」と見なす（Å ではなく占有率の単位）。
DEGENERATE_CI_WIDTH = 1e-9


def _exact_binomial_interval(
    occupancy: float, n_independent: float, confidence: float
) -> tuple[float, float]:
    """独立標本数だけから出す厳密な二項区間（Clopper-Pearson）。

    **幅ゼロの区間を出さないための受け皿。** 再標本化した分布が退化すると
    （周期的な列では、どのブロックも同じ占有率になるので起こる）
    パーセンタイルが 1 点に潰れ、**0 < p < 1 なのに幅 0 の 95% 区間**という
    あり得ない値が出る。標本数が許す精度を素直に出すのが正しい。

    `scipy` が無ければ正規近似に落ちる（幅が 0 にならないことが目的なので、
    近似でも目的は果たす）。
    """
    n = max(1.0, float(n_independent))
    successes = occupancy * n
    alpha = 1.0 - confidence
    try:
        from scipy.stats import beta

        lo = 0.0 if successes <= 0 else float(beta.ppf(alpha / 2.0, successes, n - successes + 1))
        hi = (
            1.0
            if successes >= n
            else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, n - successes))
        )
    except ImportError:  # pragma: no cover - scipy は MDAnalysis が連れてくる
        spread = 1.96 * (occupancy * (1.0 - occupancy) / n) ** 0.5
        lo, hi = occupancy - spread, occupancy + spread
    return max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))


def _constant_series_interval(
    values: np.ndarray,
    *,
    occupancy: float,
    confidence: float,
    n_independent: float | None = None,
) -> dict[str, float | None]:
    """定数列の占有率と区間。**ゼロ失敗の厳密な下限を使う。**

    n 回の独立観測がすべて成立（失敗 0）なら、確率 p の 95% 下限は
    `alpha ** (1 / n)` である（Clopper-Pearson の片側、いわゆる「3 の法則」の
    厳密形）。すべて不成立なら上限が `1 - alpha ** (1 / n)`。

    **独立観測の数は物理時間で数える**（`analysis.independent_block_ns`）。
    定数列では τ が推定できないので、観測時間を独立ブロックの長さで割る。
    フレーム数で数えてはいけない — 保存間隔を細かくするだけで区間が狭くなる。

    `tau_int` は `None` を返す（推定できないものを数字で埋めない）。
    """
    # **独立標本数は呼び出し側が物理時間から決める。** フレーム数から数えると
    # 保存間隔を細かくするだけで下限が 1 に近づく（レビュー指摘 [P1]: 全期間 ON の
    # 10 ns 軌道を 10 ps 保存で n_eff=100、95% 下限 0.970。物理は何も変わって
    # いない）。渡されないときは 1 と見る（= 区間を出さない）。
    n_blocks = max(1.0, float(n_independent if n_independent is not None else 1.0))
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
    # **`min_n_eff` でこの下限を捨てない**（オーナーの要求仕様 2026-12-01）。
    #
    # ここで出すのは Clopper-Pearson のゼロ失敗の厳密な境界で、**自己相関の
    # 推定を必要としない**。独立観測数は物理時間で数えた `n_blocks` そのもので、
    # 標本が少なければ下限が小さく出るだけ（n=1 なら 0.05、n=10 なら 0.741）。
    # 偽の精度ではなく、標本数を正直に反映した区間である。
    #
    # 以前はここに `if n_blocks < min_n_eff: return result` があり、**厳密に
    # 計算できた下限を捨てて列を空にしていた**。実測で手元の 9 run すべてで
    # `occupancy_ci95_lo` が空（553 行）、`core` が 0 件になっていた。
    # `occupancy_with_ci_by_run` の docstring が「区間を黙って消さないのは、
    # 主たる出力が消えるから」と書いているのに、その直後の経路で消していた。
    #
    # 相関した標本からブートストラップで狭すぎる区間を作る経路（非定数列）には
    # `min_n_eff` を**そのまま残す**。あちらは推定した τ に依存するので、
    # 標本が足りなければ区間そのものが信用できない。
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
        return _constant_series_interval(values, occupancy=occupancy, confidence=confidence)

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
    "DEGENERATE_CI_WIDTH",
    "MIN_BLOCK_LENGTH",
    "block_length_for",
    "effective_sample_size",
    "iid_bootstrap",
    "integrated_autocorrelation_time",
    "moving_block_bootstrap",
    "occupancy_with_ci",
]


def occupancy_with_ci_by_run(
    series_by_run: dict[str, np.ndarray],
    *,
    frame_interval_ns: float,
    independent_block_ns: float,
    n_resamples: int = 1000,
    min_n_eff: float = 10.0,
    confidence: float = 0.95,
    seed: int = 0,
    min_runs_for_between_run: int = 5,
) -> dict[str, Any]:
    """**run を独立な単位として扱う占有率と区間。**

    レビュー指摘 [P1]: 占有率は run 平均の平均なのに、区間は全フレームの
    連結列から出していた。実測の反例 — 1,000 フレームで 90% の run と
    100 フレームで 10% の run を与えると、**占有率 0.500 に対して
    95% CI が [0.743, 0.902]** になり `core` に入った。点推定が区間の外にある。

    直し方:

    1. **run 内でブロックを再標本化する**（run 内の自己相関を保つ）
    2. **各標本で run 平均を等重みに集計する**（フレーム数の多い run が
       支配しない。占有率と同じ重み付け）
    3. 区間はその分布のパーセンタイル

    **独立標本数は物理時間で数える**（`independent_block_ns`）。フレーム数で
    数えると保存間隔を細かくするだけで区間が狭くなる。

    ## run 間の主張と run 内の主張を分ける

    レビュー指摘 [P1]: `n_eff` が常に時間ブロック数だったので、**独立 2 本でも
    門を通っていた**。各 run が等確率で 90% か 10% を取るモデル（真の平均 0.50）
    で全 4 通りを測ると、区間が真値を含むのは 2/4 — 95% 区間として機能して
    いない。**2 本では run 間のばらつきの精度を評価できない。**

    そこで `min_runs_for_between_run`（既定 5）本以上あるときだけ
    「run 間を含む区間」と称し、それ未満では**run 内の時間ブロックに基づく
    区間**として出す（`ci_basis` が `within_run_time_blocks…`）。どちらかは
    `ci_basis` 列で区別でき、run 間の情報は `occupancy_per_run` と
    `occupancy_between_run_sd` に出る。

    **区間を黙って消さないのは、主たる出力が消えるから。** `core` ティアは
    `occupancy_ci95_lo >= 0.5` を要求するので、区間を出さないと**レプリカを
    増やした人だけ core が出ない**という逆転が起きる。出す数の意味を
    `ci_basis` で正直に言うほうが、出さないより情報量が多い。

    返り値には `n_runs`（実 run 数）と `n_time_blocks`（物理時間ブロック数）を
    **別に**入れる。1 本の軌道に `n_runs_analysed=3` と出す誤解を避けるため。
    """
    usable = {name: np.asarray(series, dtype=float) for name, series in series_by_run.items()}
    usable = {name: series for name, series in usable.items() if series.size}
    if not usable:
        return {
            "occupancy": None,
            "ci_lo": None,
            "ci_hi": None,
            "tau_int": None,
            "n_eff": 0.0,
            "block_length": None,
            "n_runs": 0,
            "n_time_blocks": 0.0,
        }

    per_run = {name: float(series.mean()) for name, series in usable.items()}
    occupancy = float(np.mean(list(per_run.values())))
    total_ns = sum(series.size for series in usable.values()) * frame_interval_ns
    n_time_blocks = max(1.0, total_ns / independent_block_ns) if independent_block_ns > 0 else 1.0

    # 自己相関は run ごとに推定し、**最も相関の強い run**を代表に取る（楽観側に
    # 寄せない）。定数列しか無い場合は τ を推定できないので None。
    taus = [
        integrated_autocorrelation_time(series)
        for series in usable.values()
        if not _is_constant(series)
    ]
    tau = max(taus) if taus else None

    all_constant = all(_is_constant(series) for series in usable.values())
    runs_agree = len({round(value, 12) for value in per_run.values()}) == 1

    if all_constant and runs_agree:
        # **全 run が定数で、しかも同じ値**。ゼロ失敗（または全失敗）の厳密な
        # 境界が使える。物理時間ブロックだけが独立性の根拠になる。
        result = _constant_series_interval(
            np.concatenate(list(usable.values())),
            occupancy=occupancy,
            confidence=confidence,
            n_independent=n_time_blocks,
        )
        result["n_runs"] = len(usable)
        result["n_time_blocks"] = round(n_time_blocks, 3)
        result["ci_basis"] = "zero_failure_exact"
        result["ci_method"] = "exact_bound"
        return result

    if all_constant:
        # **run ごとに定数だが、run 間で値が違う。**
        #
        # レビュー指摘 [P1]: ここを定数列として扱っていたので、全 ON の run と
        # 全 OFF の run を渡すと**占有率 0.50 に対して CI [0, 0.139]** が出た
        # （全 OFF 用のゼロ失敗上限を 0.50 の点推定に当てていた。実測で再現）。
        # **点推定が区間の外にある**のは、どの区間の定義を採っても擁護できない。
        #
        # この入力では run 内に情報が無い（各 run は定数）。不確かさは
        # **run 間のばらつきだけ**から来る。だから run を単位に再標本化する
        # （run のブートストラップ）。独立標本は run の数であって、
        # フレーム数でも時間ブロック数でもない — 1 本の run が全期間 ON でも、
        # それは「1 つの独立な観測」である。
        values = np.array(list(per_run.values()), dtype=float)
        n_eff = float(len(values))
        result = {
            "occupancy": occupancy,
            "tau_int": None,
            "n_eff": n_eff,
            "block_length": None,
            "ci_lo": None,
            "ci_hi": None,
            "n_runs": len(usable),
            "n_time_blocks": round(n_time_blocks, 3),
            "occupancy_per_run": {name: round(value, 4) for name, value in per_run.items()},
            "ci_basis": "between_run_only",
            "ci_method": "run_bootstrap",
        }
        if n_eff < min_n_eff:
            # **区間を出さない。** 2 本の run が 0 と 1 に割れているとき、
            # 「0.50 ± 何か」と言える根拠は無い。`n_eff` と
            # `occupancy_per_run` を見れば、割れていること自体は分かる。
            return result
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, values.size, size=(n_resamples, values.size))
        samples = values[draws].mean(axis=1)
        tail = (1.0 - confidence) / 2.0 * 100.0
        result["ci_lo"] = float(np.percentile(samples, tail))
        result["ci_hi"] = float(np.percentile(samples, 100.0 - tail))
        return result

    # **二段の再標本化。外側で run、内側で時間ブロック。**
    #
    # レビュー指摘 [P1]: 以前は毎回**すべての run**を使って内側だけ再標本化して
    # いたので、run 間のばらつきが区間に入らなかった。実測の反例 — 周期的に
    # 観測して 90% と 10% になる独立 2 本で、等重みの推定値 0.50 に対し
    # 95% 区間が **[0.50, 0.50]**（幅ゼロ）。2 本が真っ二つに割れているのに
    # 「0.50 で確実」と言っていたことになる。
    #
    # 外側で run を復元抽出すれば、run 間のばらつきがそのまま区間に出る
    # （上の例なら [0.1, 0.9]。幅が最大なのは「どちらとも言えない」の正直な
    # 表現で、`ci_lo=0.1` なので `core` には入らない）。run が 1 本のときは
    # 外側が退化するので、根拠は時間ブロックだけになる（`n_time_blocks` 列と
    # `reproducibility_basis` でそれが分かる）。
    rng = np.random.default_rng(seed)
    names = list(usable)
    lengths = {
        name: max(
            MIN_BLOCK_LENGTH,
            min(round(BLOCK_LENGTH_FACTOR * (tau or 1.0)), max(1, series.size // 2)),
        )
        for name, series in usable.items()
    }

    def block_mean(name: str) -> float:
        """run 内の自己相関を保った再標本の平均。"""
        series = usable[name]
        length = min(lengths[name], series.size)
        n_blocks = int(np.ceil(series.size / length))
        starts = rng.integers(0, series.size - length + 1, size=n_blocks)
        picked = np.concatenate([series[s : s + length] for s in starts])[: series.size]
        return float(picked.mean())

    # **根拠を先に決めて、その根拠どおりに再標本化する。**
    #
    # レビュー指摘 [P1]: 表示は「run 内の時間ブロックに基づく区間」なのに、
    # **実際は run も復元抽出していた**（計算と表示が一致していない）。
    # run 内の条件付き区間を出すなら、**対象 run を固定して時間ブロックだけ**を
    # 振るのが筋である。
    between_run = len(usable) >= min_runs_for_between_run

    samples = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        if between_run:
            # 外側で run を復元抽出 → run 間のばらつきが区間に入る。
            drawn = [names[position] for position in rng.integers(0, len(names), size=len(names))]
        else:
            # **run は固定。** 観測した run の集合に条件付けた区間で、
            # 振るのは run 内の時間ブロックだけ。
            drawn = list(names)
        samples[index] = float(np.mean([block_mean(name) for name in drawn]))

    # **区間の根拠が run 間なら、有効標本数は run の数である。**
    #
    # レビュー指摘 [P1]: `n_eff` が常に時間ブロック数だったので、**独立 2 本でも
    # `n_eff=20` になり `min_n_eff` の門を通っていた**。各 run が等確率で 90% か
    # 10% を取るモデル（真の平均 0.50）で全 4 通りを測ると、区間が真値を含むのは
    # 2/4 — つまり 95% 区間として機能していない。2 本では run 間のばらつきの
    # 精度を評価できないので、区間を出さないのが正しい。
    #
    # run が 1 本のときは run 間の問いが立たない。そのときの区間は
    # **run 内の時間ブロックに基づく**もので、根拠を `ci_basis` で明示する
    # （既定の「各ポーズ 1 レプリカ」はこの経路）。
    # **run 間の主張をするには run の数が要る。** 足りないときは
    # **run 内の時間ブロックに基づく区間**として出し、`ci_basis` でそう言う。
    # 「run 間のばらつきを含む 95% 区間」と称さないのが要点で、黙って
    # 区間を消すと主たる出力（core ティア）が出なくなる。
    # **門は根拠ごとに違う。** `min_n_eff` は時間ブロックの有効標本数に対する
    # 門なので、run 間の区間に当てると「10 本以上のレプリカが要る」ことに
    # なってしまう（5 本でも区間が出ない）。run 間の根拠では run の数が標本数で、
    # その門は `min_runs_for_between_run` 自身である。
    if between_run:
        n_eff = float(len(usable))
        result_basis = "nested_run_then_block"
        enough = True
    else:
        n_eff = float(n_time_blocks)
        # **名前どおりの計算になっている**（run は固定、ブロックだけ振る）。
        result_basis = (
            "within_run_time_blocks"
            if len(usable) == 1
            else "within_run_time_blocks_insufficient_runs"
        )
        enough = n_eff >= min_n_eff
    result: dict[str, Any] = {
        "occupancy": occupancy,
        "tau_int": tau,
        "n_eff": round(n_eff, 3),
        "block_length": float(min(lengths.values())),
        "ci_lo": None,
        "ci_hi": None,
        "n_runs": len(usable),
        "n_time_blocks": round(n_time_blocks, 3),
        "occupancy_per_run": {name: round(value, 4) for name, value in per_run.items()},
        "ci_basis": result_basis,
        # **どう計算したか**（根拠とは別の事実）。
        "ci_method": "percentile_bootstrap",
    }
    if not enough:
        return result
    tail = (1.0 - confidence) / 2.0 * 100.0
    lo = float(np.percentile(samples, tail))
    hi = float(np.percentile(samples, 100.0 - tail))
    # **幅ゼロの区間は出さない。**
    #
    # 再標本化した分布が退化すると（周期的な列では、どのブロックも同じ
    # 占有率になるので起こる）パーセンタイルが 1 点に潰れ、**0 < p < 1 なのに
    # 幅 0 の 95% 区間**になる。どの標本モデルでもあり得ない値なので、
    # 標本数だけから出る厳密な二項区間に落とす。
    if hi - lo < DEGENERATE_CI_WIDTH and 0.0 < occupancy < 1.0:
        lo, hi = _exact_binomial_interval(occupancy, n_eff, confidence)
        # **根拠は変えない。** `ci_basis` は「何に基づく区間か」で、
        # こちらは「どう計算したか」である。混ぜると、根拠を知りたい読者が
        # 退化の事実に上書きされた表示を見ることになる（レビュー指摘 [P1]:
        # 計算と表示が一致していない、の別の形）。
        result["ci_method"] = "exact_binomial_degenerate_resample"
    result["ci_lo"] = lo
    result["ci_hi"] = hi
    return result
