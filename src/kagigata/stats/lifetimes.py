"""相互作用の寿命とイベント数。

ここには落とし穴が2つあり、どちらも素朴な実装が**もっともらしい誤った数字**を出す。

**1. フリッカーフィルタ無しのイベント計数。** 相互作用の判定は硬いカットオフなので、
距離が閾値の近くで揺れると on/off が1フレームごとに入れ替わる。素朴に数えると
イベント数が 10〜100 倍に膨らみ、測っているのは「カットオフのちらつき」であって
結合・解離ではない。だから短い脱落を埋めてから数える。

**2. 右打ち切りを無視した平均寿命。** 軌道の端にかかった区間は「まだ続いていた」ので、
観測できた長さは真の寿命の下限にすぎない。素朴に平均すると**最も強い相互作用が
系統的に不利になる**（ずっと成立しているものは1区間が軌道全体に広がり、その1点だけで
平均が決まる）。だから Kaplan–Meier で打ち切りを扱う。

極端な場合として、全区間が打ち切られている（= 常時成立）ときは平均が定義できない。
その場合は観測できた最長の長さを返し、`censored_fraction = 1.0` で「これは下限値」と
伝える。黙って軌道長を返すより、下限だと言う。
"""

from __future__ import annotations

import itertools

import numpy as np


def debounce(series: np.ndarray | list[bool], max_gap: int = 1) -> np.ndarray:
    """`max_gap` フレーム以下の脱落を埋める。

    **両端の脱落は埋めない。** 区間の内側の揺れだけを対象にする（端は「まだ始まって
    いない／もう終わった」であって、ちらつきではない）。
    """
    values = np.asarray(series, dtype=bool).copy()
    if max_gap <= 0 or values.size == 0:
        return values

    true_positions = np.flatnonzero(values)
    if true_positions.size < 2:
        return values

    for left, right in itertools.pairwise(true_positions):
        gap = right - left - 1
        if 0 < gap <= max_gap:
            values[left + 1 : right] = True
    return values


def episodes(series: np.ndarray | list[bool]) -> list[tuple[int, int]]:
    """連続して成立している区間を `(開始, 終了)` の組で返す（終了は含む）。"""
    values = np.asarray(series, dtype=bool)
    if values.size == 0 or not values.any():
        return []
    padded = np.concatenate(([False], values, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def kaplan_meier_mean(
    durations: np.ndarray | list[float], censored: np.ndarray | list[bool]
) -> tuple[float, bool]:
    """右打ち切りを扱った平均寿命（制限平均生存時間）。

    返すのは `(平均, 下限値かどうか)`。全てが打ち切られていると平均が定義できないので、
    観測できた最長の長さを返して「下限値」と伝える。

    実装は生存曲線の下の面積。`S(t)` は Kaplan–Meier 推定で、打ち切りはリスク集合から
    抜けるだけで下げない。
    """
    times = np.asarray(durations, dtype=float)
    is_censored = np.asarray(censored, dtype=bool)
    if times.size == 0:
        return 0.0, False
    if is_censored.all():
        # 全部打ち切り。平均は定義できないので、観測できた最長を下限として返す。
        return float(times.max()), True

    order = np.argsort(times)
    times = times[order]
    is_censored = is_censored[order]

    n_at_risk = times.size
    survival = 1.0
    area = 0.0
    previous_time = 0.0

    for time in np.unique(times):
        at_this_time = times == time
        n_events = int(np.count_nonzero(at_this_time & ~is_censored))
        n_leaving = int(np.count_nonzero(at_this_time))

        # 前の区間の面積を足してから生存確率を下げる。
        area += survival * (time - previous_time)
        previous_time = float(time)

        if n_at_risk > 0 and n_events > 0:
            survival *= 1.0 - n_events / n_at_risk
        n_at_risk -= n_leaving

    return float(area), False


def lifetime_stats(
    series: np.ndarray | list[bool],
    *,
    frame_interval_ns: float,
    flicker_frames: int = 1,
) -> dict[str, float | int | bool]:
    """1 本の成立／不成立の列から、イベント数と寿命をまとめる。

    `n_events_raw` と `n_events` の両方を返すのは、**フィルタがどれだけ効いたかを
    利用者に見せる**ため。差が大きい行は、カットオフの近くで揺れている相互作用だと
    分かる。
    """
    values = np.asarray(series, dtype=bool)
    n_frames = int(values.size)
    if n_frames == 0:
        return {
            "n_frames": 0,
            "n_events_raw": 0,
            "n_events": 0,
            "mean_lifetime_ns": 0.0,
            "median_lifetime_ns": 0.0,
            "max_lifetime_ns": 0.0,
            "censored_fraction": 0.0,
            "lifetime_is_lower_bound": False,
        }

    raw_episodes = episodes(values)
    filtered = debounce(values, max_gap=flicker_frames)
    kept = episodes(filtered)

    if not kept:
        return {
            "n_frames": n_frames,
            "n_events_raw": len(raw_episodes),
            "n_events": 0,
            "mean_lifetime_ns": 0.0,
            "median_lifetime_ns": 0.0,
            "max_lifetime_ns": 0.0,
            "censored_fraction": 0.0,
            "lifetime_is_lower_bound": False,
        }

    # 区間の長さ（ns）。フレーム数 × 保存間隔。
    durations = np.array(
        [(end - start + 1) * frame_interval_ns for start, end in kept], dtype=float
    )
    # **軌道の端にかかった区間は右打ち切り。** まだ続いていたので、観測長は下限。
    censored = np.array([start == 0 or end == n_frames - 1 for start, end in kept], dtype=bool)

    mean, is_lower_bound = kaplan_meier_mean(durations, censored)
    return {
        "n_frames": n_frames,
        "n_events_raw": len(raw_episodes),
        "n_events": len(kept),
        "mean_lifetime_ns": round(mean, 6),
        "median_lifetime_ns": round(float(np.median(durations)), 6),
        "max_lifetime_ns": round(float(durations.max()), 6),
        "censored_fraction": round(float(censored.mean()), 6),
        "lifetime_is_lower_bound": bool(is_lower_bound),
    }


__all__ = ["debounce", "episodes", "kaplan_meier_mean", "lifetime_stats"]
