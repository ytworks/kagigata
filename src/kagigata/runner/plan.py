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

#: **実測値**。RTX PRO 6000 Blackwell 1枚、TIP3P 水箱、PME 1.0 nm、HBonds 拘束、
#: 4 fs、混合精度、OpenMM 8.4（stock CUDA プラットフォーム）で測った ns/day。
#: 2026-11-29 に `spikes/bench_md.py` 相当で実測（20,000 ステップ、暖機 200 ステップ後）。
#:
#: 最初は 300 ns/day と推測していたが、**実測は 3.7 倍速かった**。推測のままだと
#: 見積りが桁を外し、利用者（と AI）の判断を誤らせる。
#:
#: 系は水箱だが、実際の 50k 原子系は約 5k がタンパク質で約 45k が水なので、
#: スループットを決めるのは原子数と PME であり、妥当な代理になる。
#: **cuPotential はこの箱で stock の約 2.9 倍だった**（49k 原子で 3200 対 1100 ns/day、
#: ポテンシャルエネルギーは 0.1% 以内で一致）。既定のバックエンドにしている理由がこれ。
MEASURED_NS_PER_DAY: dict[str, dict[int, float]] = {
    "openmm": {
        24_486: 1598.6,
        49_053: 1105.0,
        98_544: 706.7,
    },
    # 49k 原子のみ実測（2 回の測定で 3194.5 / 3247.3）。他の大きさは stock と同じ
    # 傾きを仮定して比で伸ばす。
    "cupotential": {
        24_486: 1598.6 * 2.94,
        49_053: 3220.0,
        98_544: 706.7 * 2.94,
    },
}

#: stock に対する cuPotential の実測倍率（49k 原子）。
CUPOTENTIAL_SPEEDUP = 2.94

#: 原子数が分からない段階で仮定する系の大きさ。低分子 + 受容体 + 溶媒の典型。
#: `build_systems` が実際の原子数を知ったら、そちらで置き換えられる。
DEFAULT_SYSTEM_ATOMS = 50_000

#: 1枚に 2 ジョブ載せたときの合計の伸び、**MPS 有りの実測値**。
#:
#: 2 GPU・約 12,000 原子・cuPotential・本番 1.0 ns × 4 ジョブで、同じセッション内で
#: 3 回ずつ測った（`spikes/m3_mps_measure.sh`）:
#:
#:     jobs_per_gpu=1       133.3 / 141.4 / 139.0 秒   本番 2592 / 2444 / 2486 ns/day
#:     jobs_per_gpu=2 MPS    67.8 /  49.5 /  68.7 秒   本番 5100 / 6986 / 5031 ns/day
#:
#: この実行では **2.05 倍**（中央値の比）。別のセッションでは基準が 93〜95 秒で、
#: そのときの比は 1.39 倍だった。**MPS 側の壁時計は約 68 秒で安定していて、
#: 基準側が揺れる** — jobs_per_gpu=1 は 2 波に分かれるので、各波の起動と平衡化
#: （CPU 律速）が他テナントの CPU 負荷を拾う。
#:
#: したがって実測の幅は **1.4〜2.2 倍**で、見積りには下端寄りの 1.5 を使う
#: （計画の仮定値と同じだが、根拠が仮定から実測に変わった）。
MPS_AGGREGATE_FACTOR = 1.5

#: 1枚に 2 ジョブ載せたときの合計の伸び、**MPS 無し（タイムスライス）の実測値**。
#:
#: 2 GPU・約 12,000 原子・cuPotential で測った（`spikes/m3_mps_measure.sh`）:
#:
#:     本番 1.0 ns × 4 ジョブ   jobs_per_gpu=1 →  93.2 /  95.3 秒  本番 3710 / 3625
#:                             jobs_per_gpu=2 → 138.1 / 143.9 秒  本番 2502 / 2401
#:     本番 0.05 ns × 8 ジョブ  jobs_per_gpu=1 → 167.1 秒 / 172 jobs/h
#:                             jobs_per_gpu=2 → 135.3 秒 / 213 jobs/h  = 1.23 倍
#:
#: **本番が支配する長さでは 0.67 倍（33% の損失）**で、計画の予測どおり。短い run で
#: 1.23 倍出たのは起動と平衡化の GPU 空き時間が埋まるからで、20 ns には外挿できない。
#:
#: **それだけでなく壊れた。** 同じ構成の 2 回目で cuPotential が 4 ジョブ同時に
#: `CUDA_ERROR_LAUNCH_FAILED (719)` で落ち、ドライバが **Xid 43** を記録した
#: （ECC の訂正不能エラーは 0 なのでハードは健全。アプリ起因のチャネル障害）。
#: そのあと GPU の使用率カウンタが 100% に張り付いた（プロセスは 0、計算は正常）。
#:
#: 遅いだけなら警告で済むが壊れるので、**「mps=true なのにデーモンに届かない」は
#: スーパーバイザが拒否する**（`runner/supervisor.py`）。この値は「拒否しなければ
#: どうなるか」の記録として残す。
TIME_SLICED_AGGREGATE_FACTOR = 0.67

#: 1 run の軌道のディスク見積り（GB）。約 1,400 原子 × 2,000 フレーム ≈ 17 MB に
#: チェックポイントとログの余裕を見た値。
GB_PER_RUN = 0.025

#: 平衡化の長さ（ns 相当）。プロダクションに比べて小さいが無視はしない。
EQUILIBRATION_NS = 1.1


def ns_per_day_for(n_atoms: int = DEFAULT_SYSTEM_ATOMS, backend: str = "cupotential") -> float:
    """その大きさの系で 1 GPU が1日に進む ns。実測点の対数補間。

    stock OpenMM の実測は 24k / 49k / 99k 原子の3点で、この範囲では ns/day がほぼ
    `n_atoms^-0.59` に乗る。範囲外は端の傾きで外挿する（桁を外さないのが目的で、
    当てることは目的でない）。
    """
    import itertools
    import math

    table = MEASURED_NS_PER_DAY.get(backend, MEASURED_NS_PER_DAY["openmm"])
    points = sorted(table.items())
    if n_atoms <= points[0][0]:
        lower, upper = points[0], points[1]
    elif n_atoms >= points[-1][0]:
        lower, upper = points[-2], points[-1]
    else:
        lower, upper = points[0], points[-1]
        for left, right in itertools.pairwise(points):
            if left[0] <= n_atoms <= right[0]:
                lower, upper = left, right
                break

    slope = (math.log(upper[1]) - math.log(lower[1])) / (math.log(upper[0]) - math.log(lower[0]))
    return float(math.exp(math.log(lower[1]) + slope * (math.log(n_atoms) - math.log(lower[0]))))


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
    #: 見積りに使ったバックエンドと実測値。**仮定を見えるようにしておく。**
    backend: str = "cupotential"
    ns_per_day_per_gpu: float = 0.0
    assumed_system_atoms: int = DEFAULT_SYSTEM_ATOMS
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
            "backend": self.backend,
            "ns_per_day_per_gpu": self.ns_per_day_per_gpu,
            "assumed_system_atoms": self.assumed_system_atoms,
            "total_ns": round(sum(job.ns for job in self.jobs), 1),
            "advice": self.advice,
            "jobs": [job.to_payload() for job in self.jobs],
        }


#: 導出した種の上限。**OpenMM の `setRandomNumberSeed` は符号付き 32 ビットを取る。**
#: 符号なし 32 ビットのまま渡すと、値が 2^31 を超えたジョブだけが
#: `OverflowError: argument 2 of type 'int'` で落ちる。実測で 4 レプリカのうち
#: 3 本が落ちた（残り 1 本は偶然 2^31 未満だった）。**半分のジョブが落ちる種類の
#: バグで、しかも run ごとに落ちる本数が変わる**ので、原因が見えにくい。
MAX_SEED = 2**31 - 1


def seed_for(seed: int, row_id: str, pose: int, replica: int, stage: str = "md") -> int:
    """ジョブごとの種を1つの `--seed` から決定的に導出する。

    **導出した種は全てマニフェストに記録する**（種無しの RNG をどこにも置かない）。
    同じ `--seed` なら同じ種になるので、run を再現できる。

    返す値は `1..MAX_SEED`。0 を避けるのは、**OpenMM が種 0 を「毎回ランダムに選べ」
    の意味に使う**ため。0 を渡すと、そのジョブだけ静かに再現しなくなる。
    """
    text = f"{seed}|{row_id}|{pose}|{replica}|{stage}"
    # hash() はプロセスごとに変わるので使えない。安定した値が要る。

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % MAX_SEED + 1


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

    # 1枚を複数ジョブで共有すると、1ジョブの速度は落ちる。合計は、MPS 無しでは
    # **実測で 0.65 倍（損失）**、MPS 有りでは約 1.5 倍（仮定値、未実測）。
    # 設定が `jobs_per_gpu > 1` を `mps: true` と一緒でなければ拒むので、
    # 実際に 0.65 の側に落ちるのは「MPS を要求したがデーモンが居ない」場合である。
    # それは見積りからは分からないので、ここでは設定の宣言を信じる。
    if config.resources.jobs_per_gpu == 1:
        aggregate = 1.0
    else:
        aggregate = MPS_AGGREGATE_FACTOR if config.resources.mps else TIME_SLICED_AGGREGATE_FACTOR
    ns_per_day = ns_per_day_for(DEFAULT_SYSTEM_ATOMS, config.md.backend)
    ns_per_hour = ns_per_day / 24.0 * n_gpus * aggregate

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
        backend=config.md.backend,
        ns_per_day_per_gpu=round(ns_per_day, 1),
        assumed_system_atoms=DEFAULT_SYSTEM_ATOMS,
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
    "CUPOTENTIAL_SPEEDUP",
    "DEFAULT_SYSTEM_ATOMS",
    "EQUILIBRATION_NS",
    "GB_PER_RUN",
    "MEASURED_NS_PER_DAY",
    "MPS_AGGREGATE_FACTOR",
    "TIME_SLICED_AGGREGATE_FACTOR",
    "MDJobPlan",
    "RunPlan",
    "build_plan",
    "ns_per_day_for",
    "seed_for",
]
