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


def kaplan_meier_curve(
    durations: np.ndarray | list[float], censored: np.ndarray | list[bool]
) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier の生存曲線 `(時刻, S(時刻))`。打ち切りは下げない。

    中央値も制限平均もここから出す。**曲線を 1 箇所で作る**のは、
    平均と中央値が別の実装から出て食い違うのを避けるため。
    """
    times = np.asarray(durations, dtype=float)
    is_censored = np.asarray(censored, dtype=bool)
    if times.size == 0:
        return np.array([]), np.array([])
    order = np.argsort(times)
    times, is_censored = times[order], is_censored[order]

    n_at_risk = times.size
    survival = 1.0
    xs: list[float] = []
    ys: list[float] = []
    for time in np.unique(times):
        at_this_time = times == time
        n_events = int(np.count_nonzero(at_this_time & ~is_censored))
        if n_at_risk > 0 and n_events > 0:
            survival *= 1.0 - n_events / n_at_risk
        n_at_risk -= int(np.count_nonzero(at_this_time))
        xs.append(float(time))
        ys.append(float(survival))
    return np.array(xs), np.array(ys)


def kaplan_meier_median(
    durations: np.ndarray | list[float], censored: np.ndarray | list[bool]
) -> float | None:
    """Kaplan-Meier の中央生存時間。**未到達なら `None`。**

    レビュー指摘 [P2]: 以前は観測した長さの素朴な中央値を出していた。
    実測の反例 — 10 ps で終わった 1 件と 1 ns 時点で継続中の 2 件では
    `median_lifetime_ns=1.0` と出たが、**生存曲線は最後まで 2/3 なので
    中央値には到達していない**。打ち切りを無視した中央値は、長い寿命を
    系統的に短く見せる（打ち切られた長い事象を「その長さで終わった」と
    数えるため）。

    `None` を返すのは「測れなかった」の意味で、0 とは違う。出力では空欄にする。
    """
    xs, ys = kaplan_meier_curve(durations, censored)
    if xs.size == 0:
        return None
    reached = np.flatnonzero(ys <= 0.5)
    if not reached.size:
        return None
    first = reached[0]
    below = np.flatnonzero(ys < 0.5 - 1e-12)
    if np.isclose(ys[first], 0.5) and below.size:
        return float((xs[first] + xs[below[0]]) / 2)
    return float(xs[first])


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

    xs, ys = kaplan_meier_curve(times, is_censored)
    area = 0.0
    previous_time = 0.0
    survival = 1.0
    for time, value in zip(xs, ys, strict=True):
        # 前の区間の面積を足してから生存確率を下げる。
        area += survival * (time - previous_time)
        previous_time = float(time)
        survival = float(value)

    # **曲線が 0 に届いていなければ制限平均である。**
    #
    # レビュー指摘 [P2]: 「0.67 ns は 1 ns までの制限平均です。積分上限を出力し、
    # 観測期間を超える平均を確定値として表示しないようにしてください」。
    # 打ち切りが残っている（S(最長) > 0）ときは、真の平均はこれ以上になる。
    restricted = bool(survival > 0.0)
    return float(area), restricted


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
    # **観測終了時にも続いている区間だけが右打ち切り。** まだ続いていたので、観測長は下限。
    censored = np.array([end == n_frames - 1 for start, end in kept], dtype=bool)

    mean, is_lower_bound = kaplan_meier_mean(durations, censored)
    median = kaplan_meier_median(durations, censored)
    return {
        "n_frames": n_frames,
        "n_events_raw": len(raw_episodes),
        "n_events": len(kept),
        "mean_lifetime_ns": round(mean, 6),
        # **未到達は空欄。** 打ち切りを無視した素朴な中央値は、長い寿命を
        # 系統的に短く見せる（レビュー指摘 [P2]）。
        "median_lifetime_ns": "" if median is None else round(median, 6),
        "max_lifetime_ns": round(float(durations.max()), 6),
        "censored_fraction": round(float(censored.mean()), 6),
        "lifetime_is_lower_bound": bool(is_lower_bound),
    }


__all__ = ["debounce", "episodes", "kaplan_meier_mean", "lifetime_stats"]


def lifetimes_across_runs(
    series_by_run: dict[str, np.ndarray],
    *,
    frame_interval_ns: float,
    flicker_frames: int = 1,
) -> dict[str, float | int | bool]:
    """**run ごとに寿命を出してから合わせる。**

    連結した列に `lifetime_stats` を掛けてはいけない。独立な軌道の境界を
    またいだ 1 イベントとして数えるので、**観測していない持続を報告する**。

    実測（レビュー指摘 [P1]）: 独立な 20 ns 軌道 2 本で同じ接触を全期間 ON に
    すると、連結列では「イベント 1 件・平均 40 ns・最大 40 ns」になった。
    連続して観測した最長区間は 20 ns である。

    合わせ方:

    - `n_events` / `n_events_raw`: run をまたいだ**合計**（別の軌道の別の事象）
    - 寿命の平均・中央値: run 内のイベント長を全部集めてから取る
      （run ごとの平均の平均ではない。イベント数が違う run を等重みにすると、
      1 イベントの run が 10 イベントの run と同じ重みになる）
    - 最大寿命: run 内の最大の最大
    - `censored_fraction`: 打ち切られたイベントの割合（run 合計で数える）
    - `lifetime_is_lower_bound`: どれか 1 本でも打ち切られていれば真。
      **軌道が短くて切れた寿命は下限である**ことを伝える
    """
    per_run = [
        lifetime_stats(
            np.asarray(series, dtype=bool),
            frame_interval_ns=frame_interval_ns,
            flicker_frames=flicker_frames,
        )
        for series in series_by_run.values()
        if len(series)
    ]
    if not per_run:
        return lifetime_stats(
            np.array([], dtype=bool),
            frame_interval_ns=frame_interval_ns,
            flicker_frames=flicker_frames,
        )

    # **イベント長と打ち切りを run 内で取る。** `episodes` は連続区間を返すので、
    # run ごとに掛ければ境界をまたがない。
    #
    # 長さは `(end - start + 1)` フレーム。**`end - start` では 1 フレームの
    # イベントが 0 ns になる**（レビュー指摘 [P1]: 10 ps 間隔の
    # `OFF, ON, OFF` で寿命 0 ns。保存間隔が寿命の分解能の床なので、
    # 1 フレーム成立したなら 1 保存間隔である）。`lifetime_stats` の中では
    # 正しく `+1` していたのに、こちらの経路だけ落ちていた。
    lengths: list[float] = []
    censored_flags: list[bool] = []
    for series in series_by_run.values():
        values = np.asarray(series, dtype=bool)
        if not values.size:
            continue
        filtered = debounce(values, max_gap=flicker_frames)
        last = values.size - 1
        for start, end in episodes(filtered):
            lengths.append((end - start + 1) * frame_interval_ns)
            # **軌道の端にかかった区間は右打ち切り**（まだ続いていた）。
            censored_flags.append(end == last)

    n_events = sum(int(record["n_events"]) for record in per_run)
    # **仕様どおり Kaplan-Meier で集計する。** 以前は run をまたいだ長さの
    # 単純平均だった（レビュー指摘 [P1]）。打ち切り寿命の単純平均は
    # **最も強い相互作用を系統的に不利にする** — 全期間続いた接触は必ず
    # 打ち切られるので、観測長で頭を打つ。計画 §4.2 が Kaplan-Meier を
    # 指定しているのはそのため。
    durations_all = np.array(lengths)
    censored_all = np.array(censored_flags, dtype=bool)
    mean, is_lower_bound = (
        kaplan_meier_mean(durations_all, censored_all) if lengths else (0.0, False)
    )
    median = kaplan_meier_median(durations_all, censored_all) if lengths else None
    return {
        "n_frames": sum(int(record["n_frames"]) for record in per_run),
        "n_events_raw": sum(int(record["n_events_raw"]) for record in per_run),
        "n_events": n_events,
        "mean_lifetime_ns": round(float(mean), 4),
        # **Kaplan-Meier の中央値。未到達なら空欄**（0 ではない）。
        #
        # レビュー指摘 [P2]: 以前は観測した長さの素朴な中央値だった。
        # 10 ps で終わった 1 件と 1 ns 時点で継続中の 2 件では 1.0 ns と
        # 出たが、**生存曲線は最後まで 2/3 なので中央値には到達していない**。
        "median_lifetime_ns": "" if median is None else round(float(median), 4),
        "max_lifetime_ns": round(max(lengths), 4) if lengths else 0.0,
        # **積分上限。** `mean_lifetime_ns` が制限平均のときは、この時刻までの
        # 面積である（観測期間を超える平均を確定値として出さないため）。
        "lifetime_horizon_ns": round(max(lengths), 4) if lengths else 0.0,
        "censored_fraction": (round(float(np.mean(censored_flags)), 4) if censored_flags else 0.0),
        # **打ち切りが全部なら下限値である。** run ごとの判定を or で束ねると
        # 「1 本でも打ち切りがあれば下限」になり、強すぎる（他の run で
        # 終わりまで観測できていれば平均は定義できる）。集計した側で決める。
        "lifetime_is_lower_bound": bool(is_lower_bound),
        # **run の数も出す。** 1 本の軌道から出た寿命と、複数本から出た寿命は
        # 読み方が違う。
        "n_runs_for_lifetime": len(per_run),
    }
