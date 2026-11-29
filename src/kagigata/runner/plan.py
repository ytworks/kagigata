"""`--dry-run` が出すジョブ計画と、実時間・ディスクの見積り。

**これが、AI エージェントが 5 日の計算に踏み込む前にコストを知る唯一の手段。**

2 GPU × 3 レプリカ × 20 ns という既定は、低分子 1 行で約 13 時間、10 行で約 5 日に
なる。研究としては妥当だが対話的な反復には向かないので、着手前に数字を見せる。
対策も計画に添える（top_n を下げる / jobs_per_gpu を上げる / 短い MD で篩う）。

見積りは当たらなくてよい。桁を外さないことが目的で、`doctor` が測った実測値でも
置き換えられるようにしてある。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from ..config.schema import Config
from ..inputs.rows import Mode, PpiRow, SmallMoleculeRow

#: 1 GPU あたりの MD の進み（ns/day）。50k 原子程度の溶媒化系、4 fs + HMR、混合精度で
#: RTX PRO 6000 1枚の控えめな見積り。実測で置き換えてよい。
NS_PER_DAY_PER_GPU = 300.0

#: 複数ジョブが1枚の GPU を共有したときの合計の伸び。MPS 有りで約 1.5 倍。
#: MPS 無しではタイムスライスで合計がほぼ増えないので 1.0。
MPS_AGGREGATE_FACTOR = 1.5

#: 1 run の軌道のディスク見積り（GB）。約 1,400 原子 × 2,000 フレーム ≈ 17 MB に
#: チェックポイントとログの余裕を見た値。
GB_PER_RUN = 0.025

#: 平衡化の長さ（ns 相当）。プロダクションに比べて小さいが無視はしない。
EQUILIBRATION_NS = 1.1


@dataclass(frozen=True)
class MDJobPlan:
    """投入される MD ジョブ1つ。"""

    row_id: str
    pose: int
    replica: int
    ns: float
    seed: int

    @property
    def job_id(self) -> str:
        return f"{self.row_id}/pose_{self.pose}/rep_{self.replica}"

    def to_payload(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "row": self.row_id,
            "pose": self.pose,
            "replica": self.replica,
            "ns": self.ns,
            "seed": self.seed,
        }


@dataclass
class RunPlan:
    """`--dry-run` の中身。"""

    mode: Mode
    n_rows: int
    jobs: list[MDJobPlan] = field(default_factory=list)
    gpu_uuids: list[str] = field(default_factory=list)
    slots: int = 1
    disk_gb: float = 0.0
    hours: float = 0.0
    waves: int = 0
    advice: list[str] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "n_rows": self.n_rows,
            "n_md_jobs": len(self.jobs),
            "gpu_uuids": self.gpu_uuids,
            "slots": self.slots,
            "waves": self.waves,
            "estimated_hours": round(self.hours, 1),
            "estimated_disk_gb": round(self.disk_gb, 2),
            "total_ns": round(sum(job.ns for job in self.jobs), 1),
            "advice": self.advice,
            "jobs": [job.to_payload() for job in self.jobs],
        }


def seed_for(seed: int, row_id: str, pose: int, replica: int, stage: str = "md") -> int:
    """ジョブごとの種を1つの `--seed` から決定的に導出する。

    **導出した種は全てマニフェストに記録する**（種無しの RNG をどこにも置かない）。
    同じ `--seed` なら同じ種になるので、run を再現できる。
    """
    text = f"{seed}|{row_id}|{pose}|{replica}|{stage}"
    # hash() はプロセスごとに変わるので使えない。安定した値が要る。

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def build_plan(
    rows: list[SmallMoleculeRow | PpiRow],
    config: Config,
    mode: Mode,
    gpu_uuids: list[str] | None = None,
) -> RunPlan:
    """行から MD ジョブの計画を作り、実時間とディスクを見積る。"""
    jobs: list[MDJobPlan] = []
    for row in rows:
        n_poses = 1 if mode == "ppi" else (row.n_poses or config.docking.top_n)
        replicas = row.replicas or config.md.replicas
        ns = row.md_ns or config.md.ns
        for pose in range(n_poses):
            for replica in range(replicas):
                jobs.append(
                    MDJobPlan(
                        row_id=row.row_id,
                        pose=pose,
                        replica=replica,
                        ns=ns,
                        seed=seed_for(config.seed, row.row_id, pose, replica),
                    )
                )

    uuids = list(gpu_uuids or [])
    n_gpus = max(1, len(uuids))
    slots = n_gpus * config.resources.jobs_per_gpu

    # 1枚を複数ジョブで共有すると、1ジョブの速度は落ちる。合計の伸びは MPS 有りで
    # 約 1.5 倍、無しではほぼ無い（タイムスライス）。
    aggregate = MPS_AGGREGATE_FACTOR if config.resources.mps else 1.0
    if config.resources.jobs_per_gpu == 1:
        aggregate = 1.0
    ns_per_hour = NS_PER_DAY_PER_GPU / 24.0 * n_gpus * aggregate

    total_ns = sum(job.ns + EQUILIBRATION_NS for job in jobs)
    hours = total_ns / ns_per_hour if ns_per_hour > 0 else 0.0
    waves = -(-len(jobs) // slots) if slots else 0

    plan = RunPlan(
        mode=mode,
        n_rows=len(rows),
        jobs=jobs,
        gpu_uuids=uuids,
        slots=slots,
        disk_gb=len(jobs) * GB_PER_RUN,
        hours=hours,
        waves=waves,
    )
    plan.advice = _advice(plan, config, mode)
    return plan


def _advice(plan: RunPlan, config: Config, mode: Mode) -> list[str]:
    """見積りが重いときに、何を下げれば効くかを添える。

    数字だけ見せて放り出すと、利用者は何を変えればよいか分からない。優先順に並べる。
    """
    advice: list[str] = []
    if plan.hours <= 24:
        return advice

    days = plan.hours / 24.0
    advice.append(f"この計画は約 {days:.1f} 日かかる。対話的な反復には向かない")
    if mode == "small-molecule" and config.docking.top_n > 3:
        shorter = plan.hours * 3 / config.docking.top_n
        advice.append(
            f"docking.top_n を {config.docking.top_n} から 3 に下げると約 "
            f"{shorter / 24:.1f} 日になる（検証する結合仮説の数が減る）"
        )
    if config.resources.jobs_per_gpu == 1:
        advice.append(
            "resources.jobs_per_gpu を 2 にして resources.mps を true にすると"
            "約 1.5 倍の合計スループットが見込める（要実測。MPS はマシン全体の"
            "共有状態なので、他のテナントに影響し得る）"
        )
    if config.md.ns > 10:
        advice.append(
            f"md.ns を {config.md.ns:g} から 10 に下げて篩い、残ったものだけ"
            f"{config.md.ns:g} ns で確認するという二段構えにできる"
        )
    if len(plan.gpu_uuids) <= 1:
        advice.append("GPU が1枚しか指定されていない。空きがあれば --gpu-ids に足せる")
    return advice


__all__ = [
    "EQUILIBRATION_NS",
    "GB_PER_RUN",
    "MPS_AGGREGATE_FACTOR",
    "NS_PER_DAY_PER_GPU",
    "MDJobPlan",
    "RunPlan",
    "build_plan",
    "seed_for",
]
