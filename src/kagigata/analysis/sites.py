"""サブサイトに属する点と原子対だけで座標・方向・幾何の指標を集計する。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..pharm.mapping import DirectionKind, mapping_for
from ..pharm.points import mean_direction
from ..stats.cluster import LOCALIZED_SPREAD_A, ClusterResult, run_weights
from .groups import FrameRecord, GroupedObservations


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
            float(np.sqrt(np.sum((centres - grand) ** 2) / (len(centres) - 1))), 4
        )
    elif per_run_centres:
        # **1 run では run 間のばらつきを測れない。** 0 と書くと「ばらつきが無い」に
        # 読めるので、空のままにする（偽の精度を出さない）。
        out["sigma_between_run"] = ""

    clouds = [p for p in points_by_run.values() if len(p)]
    array = np.asarray(all_points, dtype=float)
    weights = None
    if clouds and sum(map(len, clouds)) == len(array):
        array = np.concatenate(clouds)
        weights = np.concatenate([np.full(len(p), 1 / (len(p) * len(clouds))) for p in clouds])
    if array.ndim == 2 and len(array) >= 3:
        covariance = np.cov(array.T, aweights=weights, ddof=0)
        values, vectors = np.linalg.eigh(covariance)
        axis = vectors[:, -1]
        total = float(values.sum())
        largest = float(values[-1])
        out["anisotropy"] = (
            round(1.0 - (total - largest) / (2.0 * largest), 4) if largest > 1e-12 else 0.0
        )
        if np.isclose(values[-1], values[-2]):
            return out
        out["cov_axis1_x"] = round(float(axis[0]), 4)
        out["cov_axis1_y"] = round(float(axis[1]), 4)
        out["cov_axis1_z"] = round(float(axis[2]), 4)
    return out


def pair_statistics(records: list[FrameRecord]) -> dict[str, Any]:
    """二座の 1 観測を 2 原子対として数えない。距離と角度は別々に欠測を除く。"""
    pairs = {
        (r.run_id, r.frame, r.observation_id if r.observation_id is not None else i): r
        for i, r in enumerate(records)
    }
    out: dict[str, Any] = {}
    for field in ("distance_a", "angle_deg"):
        valid = [r for r in pairs.values() if np.isfinite(getattr(r, field))]
        if valid:
            values = np.array([getattr(r, field) for r in valid])
            weights = run_weights([r.run_id for r in valid])
            mean = np.average(values, weights=weights)
            out["mean_" + field] = float(mean)
            # 角度は原子対ごとに欠測し得る。有限な観測が 1 つでは、
            # 全原子対が複数あっても角度のばらつきは測れない。
            if field == "angle_deg" and len(valid) < 2:
                out["sd_angle_deg"] = None
            else:
                out["sd_" + field] = float(
                    np.sqrt(np.average((values - mean) ** 2, weights=weights))
                )
    return out


def point_runs(group: GroupedObservations) -> list[str]:
    """明示の点対応を優先する。旧い束では run ごとの追加順で復元する。"""
    runs = group.point_runs or [run for run, points in group.points_by_run.items() for _ in points]
    return runs if len(runs) == len(group.points) else [""] * len(group.points)


def direction_metrics(
    group: GroupedObservations, kind: DirectionKind, members: np.ndarray | None = None
) -> dict[str, Any]:
    """全点・サブサイト共通の方向集計。欠測を詰める前の添字で run を引く。"""
    directions = group.point_directions or group.directions
    indices = range(len(directions)) if members is None else members
    valid = [i for i in indices if directions[i] is not None]
    if not valid:
        return {}
    runs = group.point_runs or point_runs(group)
    # 旧形式で方向しか残っていない場合は、対応を推測せず各方向に等しい重みを置く。
    aligned = [runs[i] for i in valid] if len(runs) == len(directions) else None
    axis, cone = mean_direction(np.array([directions[i] for i in valid]), kind, runs=aligned)
    out = {"dir_cone_halfangle_deg": cone}
    if axis is not None:
        for suffix, value in zip("xyz", axis, strict=True):
            out["direction_" + suffix] = round(float(value), 4)
    return out


def measure_sites(group: GroupedObservations, cluster: ClusterResult) -> None:
    """点の添字からサイトの観測を復元する。欠測列には別サイトの値を流用しない。"""
    runs = point_runs(group)
    for i, site in enumerate(cluster.subsites):
        members = set(site.members)
        records = [
            r
            for r in group.records
            if r.point_index in members or (r.point_index is None and cluster.n_subsites == 1)
        ]
        by_run: dict[str, list[np.ndarray]] = {}
        for j in site.members:
            by_run.setdefault(runs[j], []).append(group.points[j])
        m: dict[str, Any] = {
            "localized": cluster.localized
            if cluster.n_subsites == 1
            else site.spread_a <= LOCALIZED_SPREAD_A
        }
        if group.point_definitions:
            m["point_definition"] = ";".join(
                sorted(
                    {group.point_definitions[j] for j in site.members if group.point_definitions[j]}
                )
            )
        if group.records:
            for key in ("mean_distance_a", "sd_distance_a", "mean_angle_deg", "sd_angle_deg"):
                m[key] = None
            m.update(pair_statistics(records))
        for key in (
            "sigma_within_run",
            "sigma_between_run",
            "anisotropy",
            "cov_axis1_x",
            "cov_axis1_y",
            "cov_axis1_z",
        ):
            m[key] = None
        m.update(position_spread(by_run, np.array([group.points[j] for j in site.members])))
        if group.point_directions:
            for key in ("direction_x", "direction_y", "direction_z", "dir_cone_halfangle_deg"):
                m[key] = None
            m.update(
                direction_metrics(group, mapping_for(group.interaction).direction, site.members)
            )
        cluster.subsites[i] = replace(site, metrics=m, records=tuple(records))
