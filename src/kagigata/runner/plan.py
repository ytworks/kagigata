"""`--dry-run` が出すジョブ計画と、実時間・ディスクの見積り。

既定では低分子 1 行につき最大 4 ポーズ、PPI は 1 ポーズで、
各ポーズに 1 レプリカ × 100 ns を見込む。ドッキングで選ばれたポーズが
上限に満たない場合、実際のジョブ数は計画より少なくなる。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Final

from ..config.schema import Config
from ..errors import UsageError
from ..inputs.rows import Mode, PpiRow, SmallMoleculeRow, SnapshotRow
from ..seeds import seed_for
from .docking import DockingPool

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

#: XTC の 1 原子 1 フレームあたりのバイト数（**実測**）。
#:
#: 実走した 2 系から測った。XTC は圧縮されるので、float32 の生の 12 B/原子より
#: ずっと小さい:
#:
#:     トリプシン  744 KiB /（200 フレーム × 985 原子） = 3.87 B
#:     MDM2–p53    967 KiB /（200 フレーム × 1285 原子） = 3.86 B
#:
#: 2 系でほぼ一致したので、原子数とフレーム数に比例すると見てよい。
BYTES_PER_ATOM_FRAME = 3.9

#: 入力の重原子 1 個あたり、水素を補ったあとの原子数の目安。
#: タンパク質は重原子とほぼ同数の水素を持つ（クランビン 46 残基で重原子 327 ＋
#: 水素 325）。**軌道にはタンパク質とリガンドを全部残す**ので、部分集合の原子数は
#: 入力の重原子数からこの比で見積もる。
ATOMS_PER_INPUT_HEAVY_ATOM = 2.1

#: 入力から原子数が読めないときの部分集合の原子数（余裕側）。**この数字は
#: 拒否ゲートに効く**ので、小さく出してはいけない（過小だと、受け付けた
#: バッチが書いている最中にディスクを使い切る）。
FALLBACK_SUBSET_ATOMS = 12000

#: 1 run あたりの軌道以外の見積り（GB）。**実測。**
#:
#: 実走した run ディレクトリを測ったら 4.4 MB で、ほぼ全部が再開用の
#: チェックポイント `state.xml.gz`（4.4 MB）だった。残りは
#: `subset_topology.pdb` 79 KB とログ類で 10 KB 未満:
#:
#:     state.xml.gz          4398 KiB   ← 全系の状態。原子数に比例する
#:     subset_topology.pdb     79 KiB
#:     job.json / job.log / md_result.json  約 5 KiB
#:
#: `ns` には比例しないので固定費として足す。`output.keep` が `analysis` 以下なら
#: 解析後に `state.xml.gz` は捨てられるが、**走っている最中には要る**ので
#: 見積りには入れる。
PER_RUN_OVERHEAD_GB = 0.005

#: 平衡化の長さ（ns 相当）。プロダクションに比べて小さいが無視はしない。
EQUILIBRATION_NS = 1.1

#: スナップショット 1 行が書く成果物の見積り（GB）。CSV・PyMOL・3D ビューア・
#: 2D 図・kagiana クエリ・`frames.parquet`・`provenance.json` の合計。
#: 本番で出た 3D ビューアの実測が 114–460 KB、CSV が数百 KB なので余裕側に 2 MB。
SNAPSHOT_EXPORTS_GB = 0.002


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
    docking: DockingPool | None = None
    job_disk_gb: dict[str, float] = field(default_factory=dict)
    snapshot_disk_gb: dict[str, float] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            **({"docking": asdict(self.docking)} if self.docking else {}),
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


#: CLI のフラグと、それが衝突しうる行の列。
#:
#: 行の値（`MD_NS` など）は設定の既定より強い。そこに CLI のフラグが来ると
#: どちらを採っても片方が黙って消えるので、**拒む**。
ROW_OVERRIDE_CONFLICTS: tuple[tuple[str, str, str], ...] = (
    ("ns", "md_ns", "MD_NS"),
    ("replicas", "replicas", "REPLICAS"),
    ("n_poses", "n_poses", "N_POSES"),
)


def check_no_override_conflict(
    rows: list[Any], *, ns: float | None, replicas: int | None, n_poses: int | None
) -> None:
    """CLI のフラグと行の指定が衝突していたら拒む。

    **黙って片方を選んではいけない。** 実測で踏んだ症状:

        kagigata run --input examples/trypsin/input.csv --ns 100 --replicas 1
        → 12 ジョブ / 24 ns（CSV の MD_NS=2.0, REPLICAS=3 が勝っていた）

    利用者は 100 ns を頼んで 2 ns を得る。設定モデルを `extra="forbid"` に
    しているのは「設定したつもりの値が効かないまま長い計算が走る」のを防ぐため
    なので、同じ事故を別の入口から通してはいけない。

    どちらが正しいかは**こちらには分からない**（行ごとに違う長さを指定したい人も、
    一括で上げたい人も居る）。だから推測せず、名指しして対処法を言う。
    """
    given = {"ns": ns, "replicas": replicas, "n_poses": n_poses}
    for flag, attribute, column in ROW_OVERRIDE_CONFLICTS:
        value = given[flag]
        if value is None:
            continue
        clashing = [
            row
            for row in rows
            if getattr(row, attribute, None) is not None and getattr(row, attribute) != value
        ]
        if not clashing:
            continue
        first = clashing[0]
        raise UsageError(
            "row_override_conflict",
            f"--{flag.replace('_', '-')} {value} を渡したが、"
            f"{len(clashing)} 行が列 {column} で別の値を指定している"
            f"（例: 行 {getattr(first, 'row_number', '?')} の {getattr(first, 'row_id', '?')} は "
            f"{getattr(first, attribute)}）",
            f"CSV の {column} 列を消すか、--{flag.replace('_', '-')} を渡さないこと",
        )


#: 脂質も保存するときに軌道が何倍になるか。**実測**（`addMembrane` が置く脂質の
#: 原子数 ÷ タンパク質とリガンドの原子数）:
#:
#:     グリコフォリン A   脂質 14,472 / 溶質 1,322  = 10.95
#:     GLP-1R            脂質 64,320 / 溶質 6,723  =  9.57
#:     GIPR              脂質 64,588 / 溶質 6,653  =  9.71
#:
#: 余裕側に倒して一番大きい値を採る（この数字は拒否ゲートに効くので、
#: 小さく出すほうが危ない）。入力 PDB には膜が無く、脂質の数は調製で決まるので
#: **事前には数えられない**。
LIPID_ATOM_MULTIPLIER: Final = 12.0


def subset_atoms_for(rows: list[Any], *, keep_lipids: bool = False) -> dict[str, int]:
    """行ごとの部分集合の原子数の見積り。**軌道にはタンパク質とリガンドを全部残す。**

    入力 PDB の重原子（水・脂質を除く）から出す。読めなければ余裕側の既定に倒す
    （この数字は拒否ゲートに効くので、小さく出すほうが危ない）。

    `keep_lipids=True`（`membrane.exclude_lipid_interactions=false`）のときは
    **脂質も軌道に入る**ので `LIPID_ATOM_MULTIPLIER` を掛ける。膜は調製で作るので
    入力からは数えられず、実測の比で倒すしかない。
    """
    from ..inputs.structure import read_structure

    factor = ATOMS_PER_INPUT_HEAVY_ATOM * (LIPID_ATOM_MULTIPLIER if keep_lipids else 1.0)
    found: dict[str, int] = {}
    for row in rows:
        try:
            info = read_structure(row.pdb_path)
        except Exception:
            # 読めない入力は検証が別に拒否する。ここでは見積りを止めない。
            found[row.row_id] = FALLBACK_SUBSET_ATOMS
            continue
        # `ChainInfo.n_atoms` は水と水素を除いた数（`inputs/structure.py`）。
        heavy = sum(chain.n_atoms for chain in info.chains)
        found[row.row_id] = max(1, int(heavy * factor))
    return found


def disk_gb_for(
    jobs: list[MDJobPlan], config: Config, subset_atoms: dict[str, int] | None = None
) -> float:
    """計画のディスク所要（GB）。**`ns` と保存間隔に比例させる。**

    以前は 1 run あたり 0.025 GB の**定数**で、20 ns・2,000 フレームを前提にしていた。
    既定が 100 ns になった時点で実測と 2.2 倍ずれた（見積り 25 MB 対 実測約 54 MB）。
    ディスクは**上限超過なら拒否する**側の数字なので、小さく出るのは危ない:
    受け付けたバッチが書いている最中にディスクを使い切り、半端な成果物が残る
    （計画 §7 が最悪の失敗モードとして挙げているもの）。

    フレーム数は `ns` と `md.save_interval_ps` から出す。保存を細かくすれば
    その分だけ増えるのが式に乗る。
    """
    frames_per_ns = 1000.0 / max(config.md.save_interval_ps, 1e-9)
    total = 0.0
    for job in jobs:
        frames = job.ns * frames_per_ns
        atoms = (subset_atoms or {}).get(job.row_id, FALLBACK_SUBSET_ATOMS)
        trajectory_gb = frames * atoms * BYTES_PER_ATOM_FRAME / 1024**3
        total += trajectory_gb + PER_RUN_OVERHEAD_GB
    return total


def _snapshot_disk_gb(rows: list[Any]) -> float:
    """スナップショット 1 行あたりのディスク所要（GB）。

    **軌道が無いので `disk_gb_for` では 0.0 になる。** この数字は
    `check_disk` の拒否ゲートに効くので、**小さく出すほうが危ない**（受け付けた
    バッチが書いている最中にディスクを使い切る）。書くのは調製後トポロジの PDB、
    解析が読むフレーム PDB、座標の npy、それと成果物である。

    PDB 1 行は約 80 バイト。原子数は入力の重原子から見積る
    （`subset_atoms_for` が水素を含めた数に膨らませたもの）。
    """
    atoms = subset_atoms_for(rows, keep_lipids=False)
    total = 0.0
    for row in rows:
        n_atoms = atoms.get(row.row_id, FALLBACK_SUBSET_ATOMS)
        # PDB 2 枚（system/topology.pdb と rep_0/subset_topology.pdb）＋ 座標の npy。
        structures = n_atoms * (2 * 80 + 24) / 1024**3
        total += structures + SNAPSHOT_EXPORTS_GB
    return total


def build_plan(
    rows: list[SmallMoleculeRow | PpiRow | SnapshotRow],
    config: Config,
    mode: Mode,
    gpu_uuids: list[str] | None = None,
) -> RunPlan:
    """行から MD ジョブの計画を作り、実時間とディスクを見積る。

    **スナップショットは MD ジョブを 1 つも作らない。** 時間 0・GPU 0 枚で、
    見積るのはディスクだけである。
    """
    if mode == "snapshot":
        sizes = {row.row_id: _snapshot_disk_gb([row]) for row in rows}
        plan = RunPlan(
            mode=mode,
            n_rows=len(rows),
            jobs=[],
            gpu_uuids=[],
            slots=0,
            disk_gb=sum(sizes.values()),
            snapshot_disk_gb=sizes,
            hours=0.0,
            waves=0,
            backend="",
            ns_per_day_per_gpu=0.0,
            assumed_system_atoms=0,
        )
        plan.advice = [
            "snapshot モードは MD を走らせない。投入した構造 1 つを 1 フレームとして"
            "解析するので、GPU を使わず、占有率・寿命・再現性・信頼区間・ティアの列は"
            "空になる（空は「測っていない」であって 0 ではない）"
        ]
        return plan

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

    # **並列はジョブ数で上限が決まる。** GPU が 2 枚あってもジョブが 1 個なら
    # 1 枚しか働かない。実測で踏んだ: PPI（1 ポーズ × 1 レプリカ = 1 ジョブ）の
    # 見積りが 0.4 h と出たが、2 枚で割っていたせいで**実際の約半分**だった。
    # 既定が 1 レプリカになってジョブ数が減ったので、この誤りが効くようになった。
    effective_gpus = min(n_gpus, max(1, len(jobs)))
    ns_per_hour = ns_per_day / 24.0 * effective_gpus * aggregate

    total_ns = sum(job.ns + EQUILIBRATION_NS for job in jobs)
    hours = total_ns / ns_per_hour if ns_per_hour > 0 else 0.0
    waves = -(-len(jobs) // slots) if slots else 0

    atoms = subset_atoms_for(
        rows,
        keep_lipids=config.membrane.enabled and not config.membrane.exclude_lipid_interactions,
    )
    estimates = {job.job_id: disk_gb_for([job], config, atoms) for job in jobs}
    plan = RunPlan(
        mode=mode,
        n_rows=len(rows),
        jobs=jobs,
        gpu_uuids=uuids,
        slots=slots,
        disk_gb=sum(estimates.values()),
        job_disk_gb=estimates,
        docking=DockingPool.resolve(config, len(rows)) if mode == "small-molecule" else None,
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
    "ATOMS_PER_INPUT_HEAVY_ATOM",
    "BYTES_PER_ATOM_FRAME",
    "CUPOTENTIAL_SPEEDUP",
    "DEFAULT_SYSTEM_ATOMS",
    "EQUILIBRATION_NS",
    "FALLBACK_SUBSET_ATOMS",
    "LIPID_ATOM_MULTIPLIER",
    "MEASURED_NS_PER_DAY",
    "MPS_AGGREGATE_FACTOR",
    "PER_RUN_OVERHEAD_GB",
    "TIME_SLICED_AGGREGATE_FACTOR",
    "MDJobPlan",
    "RunPlan",
    "build_plan",
    "disk_gb_for",
    "ns_per_day_for",
    "subset_atoms_for",
]
