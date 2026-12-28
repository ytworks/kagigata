"""GPU の発見と、明示プールの解決。

`CUDA_VISIBLE_DEVICES` の読み方と `CUDA_DEVICE_ORDER` の扱いは cuFEP の
`src/cufep/scheduler.py`（Apache-2.0, ytworks）から取り込んだ。あちらが既に
「`CUDA_VISIBLE_DEVICES=2` のとき CUDA device 0 が物理 GPU 2 である」という罠を
コード化しているので、書き直さない。

本モジュールが cuFEP と違う点は3つ、いずれも本プロダクトの要件から来る。

1. **GPU の同一性は UUID で持つ。** コンテナを `--gpus '"device=6,7"'` で起動すると、
   その2枚はコンテナ内では 0 と 1 に見える。つまりインデックスはホストとコンテナで
   別の意味を持つので、マニフェストやジョブ記録に書いた番号は、別のコンテナでの
   再開時に無意味になる。記録するのは常に UUID。
2. **プールに既定値を置かない。** もっともらしい `[0, 1]` という既定は、この箱で
   実際に走っている cuFEP ジョブに正面衝突する。未指定なら拒否する。
3. **他ジョブが載った GPU を既定で拒否する。** 黙って共有して双方を遅くするのではなく、
   GPU の UUID と相手の PID を名指しした構造化エラーで落ちる。
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from .errors import EnvironmentNotReady, ErrorCode, ResourceRefused, UsageError

#: MPS のサーバプロセスの名前。MPS 有りのとき、クライアントの仕事はこのプロセスに
#: 付け替えられるので、自分の MPS サーバを「他ジョブ」と数えないために要る。
MPS_SERVER_NAME: Final = "nvidia-cuda-mps-server"

#: 他ジョブが載っているとみなす使用率の既定閾値（%）。
DEFAULT_MAX_FOREIGN_UTILIZATION_PCT: Final = 20.0

#: 1ジョブに要ると見込む空き VRAM の既定閾値（GB）。
#: 50k 原子の溶媒化系は実測 1–2 GB だが、余裕を見てこの値にしている。
DEFAULT_MIN_FREE_VRAM_GB: Final = 8.0


@dataclass(frozen=True)
class GpuProcess:
    """GPU 上で走っている計算プロセス。他ジョブ検出のために要る。"""

    pid: int
    used_memory_mb: int
    name: str

    def to_payload(self) -> dict[str, Any]:
        return {"pid": self.pid, "used_memory_mb": self.used_memory_mb, "name": self.name}


@dataclass(frozen=True)
class MachineGpu:
    """NVML（= nvidia-smi）が見るマシン上の GPU 1 枚。

    `index` は NVML の番号であって、このプロセスの CUDA device 番号ではない。
    両者の対応は `visible_gpus` が付ける。
    """

    index: int
    uuid: str
    name: str
    utilization_pct: float
    memory_total_mb: int
    memory_free_mb: int
    compute_capability: tuple[int, int] | None
    processes: tuple[GpuProcess, ...] = ()

    @property
    def free_vram_gb(self) -> float:
        return self.memory_free_mb / 1024.0

    def to_payload(self) -> dict[str, Any]:
        cc = (
            f"{self.compute_capability[0]}.{self.compute_capability[1]}"
            if self.compute_capability
            else None
        )
        return {
            "index": self.index,
            "uuid": self.uuid,
            "name": self.name,
            "utilization_pct": self.utilization_pct,
            "memory_total_mb": self.memory_total_mb,
            "memory_free_mb": self.memory_free_mb,
            "compute_capability": cc,
            "processes": [p.to_payload() for p in self.processes],
        }


@dataclass(frozen=True)
class VisibleGpu:
    """このプロセスが使える GPU: CUDA device 番号と、NVML 番号と UUID。"""

    cuda_index: int
    machine_index: int
    uuid: str


@dataclass(frozen=True)
class PooledGpu:
    """プールに入った GPU 1 枚。

    `config_id` は利用者が書いたもの（"6" や UUID の接頭辞）で、エラーメッセージを
    利用者の語彙で書くために保持する。永続化するのは `uuid` だけ。
    """

    config_id: str
    cuda_index: int
    uuid: str
    free_vram_gb: float
    utilization_pct: float

    def to_payload(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "cuda_index": self.cuda_index,
            "uuid": self.uuid,
            "free_vram_gb": round(self.free_vram_gb, 2),
            "utilization_pct": self.utilization_pct,
        }


# --------------------------------------------------------------------------
# NVML への問い合わせ
# --------------------------------------------------------------------------
def query_machine_gpus() -> list[MachineGpu]:
    """マシン上の全 GPU を NVML で読む。NVML が使えなければ空リスト。

    空リストは「GPU が無い」ではなく「調べられなかった」を意味する。呼び出し側は
    その区別をして、調べられないことを理由に黙って先に進まないようにする。
    """
    try:
        import pynvml
    except ImportError:
        return []
    try:
        pynvml.nvmlInit()
    except Exception:
        return []
    try:
        found: list[MachineGpu] = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            found.append(_read_one(pynvml, handle, index))
        return found
    except Exception:
        return []
    finally:
        # shutdown の失敗は診断の価値が無い（既に読み終えている）。
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def _read_one(pynvml: Any, handle: Any, index: int) -> MachineGpu:
    """NVML のハンドル1個から `MachineGpu` を組み立てる。

    個々の項目は取れないことがある（権限、ドライバの版）。全体を落とさずに
    その項目だけ既定値にする。
    """

    def _text(value: Any) -> str:
        return value.decode() if isinstance(value, bytes) else str(value)

    try:
        uuid = _text(pynvml.nvmlDeviceGetUUID(handle))
    except Exception:
        uuid = f"UNKNOWN-{index}"
    try:
        name = _text(pynvml.nvmlDeviceGetName(handle))
    except Exception:
        name = "unknown"
    try:
        utilization = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
    except Exception:
        utilization = 0.0
    try:
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total_mb = int(memory.total // (1024 * 1024))
        free_mb = int(memory.free // (1024 * 1024))
    except Exception:
        total_mb, free_mb = 0, 0
    try:
        major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        capability: tuple[int, int] | None = (int(major), int(minor))
    except Exception:
        capability = None
    processes: list[GpuProcess] = []
    try:
        for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            used = getattr(proc, "usedGpuMemory", None)
            try:
                process_name = _text(pynvml.nvmlSystemGetProcessName(proc.pid))
            except Exception:
                process_name = "unknown"
            processes.append(
                GpuProcess(
                    pid=int(proc.pid),
                    used_memory_mb=int(used // (1024 * 1024)) if used else 0,
                    name=process_name,
                )
            )
    except Exception:
        pass
    return MachineGpu(
        index=index,
        uuid=uuid,
        name=name,
        utilization_pct=utilization,
        memory_total_mb=total_mb,
        memory_free_mb=free_mb,
        compute_capability=capability,
        processes=tuple(processes),
    )


# --------------------------------------------------------------------------
# CUDA の番号付けと可視性
# --------------------------------------------------------------------------
def use_pci_bus_order(environ: dict[str, str] | None = None) -> None:
    """CUDA に PCI バス順で GPU を番号付けさせる（nvidia-smi と同じ順）。

    CUDA の既定 `FASTEST_FIRST` では順序が未規定なので、CUDA device 番号と
    nvidia-smi の GPU を対応付けられない。CUDA コンテキストを作る前に設定する
    必要があり、子プロセスはこれを継承する。利用者が別の順序を設定していたら拒否する。

    cuFEP の `use_pci_bus_order` と同じ約束。
    """
    env = os.environ if environ is None else environ
    order = env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if order != "PCI_BUS_ID":
        raise EnvironmentNotReady(
            ErrorCode.INVALID_ARGUMENT,
            f"CUDA_DEVICE_ORDER={order} では CUDA device 番号がどの GPU を指すか決められない",
            "CUDA_DEVICE_ORDER を PCI_BUS_ID にするか、設定そのものを外すこと",
        )


def visible_gpus(
    machine: list[MachineGpu] | None = None,
    environ: dict[str, str] | None = None,
) -> list[VisibleGpu]:
    """このプロセスが使える GPU を CUDA device 番号の順で返す。

    `CUDA_VISIBLE_DEVICES` は CUDA が読むとおりに読む: NVML 番号または UUID
    （の接頭辞）のカンマ区切り。CUDA は並んだ順に 0, 1, ... と番号を振り、
    **GPU でない最初の項目で打ち切る**（`-1` や空値は全部隠す）。
    MIG インスタンスは扱わない。

    cuFEP の `visible_gpus` と同じ約束。
    """
    env = os.environ if environ is None else environ
    rows = query_machine_gpus() if machine is None else list(machine)
    by_index = {gpu.index: gpu for gpu in rows}
    mask = env.get("CUDA_VISIBLE_DEVICES")

    if mask is None:
        chosen = [by_index[i] for i in sorted(by_index)]
    else:
        chosen = []
        for entry in (e.strip() for e in mask.split(",")):
            if entry.upper().startswith("MIG-"):
                raise EnvironmentNotReady(
                    ErrorCode.NO_GPU,
                    f"CUDA_VISIBLE_DEVICES={mask}: MIG インスタンスには対応していない",
                    "MIG を使わない GPU を割り当てて実行し直すこと",
                )
            if entry.isdigit() and int(entry) in by_index:
                gpu = by_index[int(entry)]
            elif entry.upper().startswith("GPU-"):
                matches = [g for g in rows if g.uuid.upper().startswith(entry.upper())]
                if len(matches) != 1:
                    break
                gpu = matches[0]
            else:
                break  # CUDA は GPU でない最初の項目で打ち切る
            if gpu in chosen:
                break
            chosen.append(gpu)

    return [
        VisibleGpu(cuda_index=k, machine_index=gpu.index, uuid=gpu.uuid)
        for k, gpu in enumerate(chosen)
    ]


# --------------------------------------------------------------------------
# プールの解決
# --------------------------------------------------------------------------
def parse_gpu_ids(spec: str) -> list[str]:
    """`--gpu-ids` の値を項目のリストにする。`"6,7"` → `["6", "7"]`。

    空白と空項目は落とす。重複は利用者の誤りなので拒否する。
    """
    items = [part.strip() for part in spec.split(",")]
    items = [item for item in items if item]
    if not items:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"GPU の指定 {spec!r} から GPU を1枚も読み取れなかった",
            "空いている GPU の番号をカンマ区切りで渡すこと（例 --gpu-ids 6,7）",
        )
    duplicates = {item for item in items if items.count(item) > 1}
    if duplicates:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"GPU の指定に重複がある: {sorted(duplicates)}",
            "同じ GPU を2回書かないこと",
        )
    return items


def resolve_pool(
    spec: str | None,
    *,
    machine: list[MachineGpu] | None = None,
    environ: dict[str, str] | None = None,
    min_free_vram_gb: float = DEFAULT_MIN_FREE_VRAM_GB,
    max_foreign_utilization_pct: float = DEFAULT_MAX_FOREIGN_UTILIZATION_PCT,
    allow_busy: bool = False,
    mps_enabled: bool = False,
) -> list[PooledGpu]:
    """GPU プールを解決する。既定値は無い。

    `spec` が None なら拒否する。計画の判断で、もっともらしい既定（`0,1`）は
    この箱で走っている別ジョブに衝突するため、明示を強制する。

    `CUDA_VISIBLE_DEVICES` はプールを*選ばない* — 見える範囲を狭めるだけで、
    解決したプールがその部分集合でなければ拒否する。
    """
    if spec is None:
        raise UsageError(
            ErrorCode.MISSING_ARGUMENT,
            "使用する GPU が指定されていない",
            "空いている GPU を --gpu-ids で渡すこと（`kagigata doctor` が空きを一覧する）",
        )

    requested = parse_gpu_ids(spec)
    rows = query_machine_gpus() if machine is None else list(machine)
    if not rows:
        raise EnvironmentNotReady(
            ErrorCode.NO_GPU,
            "GPU を1枚も見つけられなかった（NVML が応答しない、またはドライバが無い）",
            "GPU のあるマシンで実行し、コンテナなら --gpus を渡すこと",
        )

    use_pci_bus_order(environ)
    visible = visible_gpus(rows, environ)
    if not visible:
        raise EnvironmentNotReady(
            ErrorCode.NO_GPU,
            "このプロセスから見える GPU が無い（CUDA_VISIBLE_DEVICES が全て隠している）",
            "CUDA_VISIBLE_DEVICES の設定を外すか、使う GPU を含めること",
        )

    visible_by_uuid = {gpu.uuid: gpu for gpu in visible}

    pool: list[PooledGpu] = []
    for item in requested:
        machine_gpu = _match_requested(item, rows)
        if not machine_gpu.uuid.startswith("GPU-"):
            raise EnvironmentNotReady(
                ErrorCode.NO_GPU,
                f"GPU {item} の UUID を取得できない",
                "NVML の権限とドライバを確かめてから実行し直すこと",
            )
        # 番号と UUID の併記で同じ GPU に 2 スロットを作らない。
        if any(gpu.uuid == machine_gpu.uuid for gpu in pool):
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                f"GPU {item} ({machine_gpu.uuid}) の指定が重複している",
                "1 枚の GPU につき番号または UUID のどちらかを 1 回だけ指定すること",
            )
        seen = visible_by_uuid.get(machine_gpu.uuid)
        if seen is None:
            mask = (os.environ if environ is None else environ).get("CUDA_VISIBLE_DEVICES")
            raise UsageError(
                ErrorCode.INVALID_ARGUMENT,
                f"GPU {item} ({machine_gpu.uuid}) はこのプロセスから見えない"
                f"（CUDA_VISIBLE_DEVICES={mask}）",
                "CUDA_VISIBLE_DEVICES が見せている GPU の中から選ぶこと",
            )
        pool.append(
            PooledGpu(
                config_id=item,
                cuda_index=seen.cuda_index,
                uuid=machine_gpu.uuid,
                free_vram_gb=machine_gpu.free_vram_gb,
                utilization_pct=machine_gpu.utilization_pct,
            )
        )

    if not allow_busy:
        check_pool_is_free(
            pool,
            machine=rows,
            min_free_vram_gb=min_free_vram_gb,
            max_foreign_utilization_pct=max_foreign_utilization_pct,
            mps_enabled=mps_enabled,
        )
    return pool


def _match_requested(item: str, rows: list[MachineGpu]) -> MachineGpu:
    """利用者が書いた1項目を、マシン上の GPU 1 枚に対応付ける。"""
    if item.isdigit():
        for gpu in rows:
            if gpu.index == int(item):
                return gpu
        available = ", ".join(str(gpu.index) for gpu in rows)
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"GPU {item} はこのマシンに無い（あるのは {available}）",
            "`kagigata doctor` で番号を確かめてから指定すること",
        )
    matches = [gpu for gpu in rows if gpu.uuid.upper().startswith(item.upper())]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise UsageError(
            ErrorCode.INVALID_ARGUMENT,
            f"UUID が {item!r} で始まる GPU は無い",
            "`kagigata doctor` が出す uuid をそのまま使うこと",
        )
    raise UsageError(
        ErrorCode.INVALID_ARGUMENT,
        f"UUID の接頭辞 {item!r} が {len(matches)} 枚に一致してしまう",
        "UUID をもっと長く書いて1枚に決まるようにすること",
    )


def check_pool_is_free(
    pool: list[PooledGpu],
    *,
    machine: list[MachineGpu] | None = None,
    min_free_vram_gb: float = DEFAULT_MIN_FREE_VRAM_GB,
    max_foreign_utilization_pct: float = DEFAULT_MAX_FOREIGN_UTILIZATION_PCT,
    own_pids: Iterable[int] = (),
    mps_enabled: bool = False,
) -> None:
    """プールの各 GPU に他ジョブが載っていないことを確かめる。

    **起動時だけでなく各ジョブの投入前にも呼ぶ。** 他ジョブは run の途中で現れる。

    `own_pids` は**自分が起こした MD ジョブの PID**。これを渡さないと、
    `jobs_per_gpu > 1` のときに**自分の 1 本目を「他のプロセス」として拒否する**
    （実測で踏んだ。2 本目の投入が `GPU_BUSY` で落ちた）。

    `mps_enabled` のときは `nvidia-cuda-mps-server` を他ジョブと数えない。
    MPS を使うと**クライアントの仕事がサーバのプロセスに付け替えられる**ので、
    自分の MPS サーバが「他のプロセスが使用中」として出てくる（実測で踏んだ。
    MPS 有りの測定が `GPU_BUSY` で落ちた）。**ただし空き VRAM の検査は外さない** —
    サーバが大きなメモリを抱えているなら、それは他テナントのクライアントが
    その口を使っているということなので、そちらで捕まえる。

    使用率の検査も、載っているのが自分のジョブだけなら飛ばす。使用率は GPU 単位の
    値なので、自分の仕事で 90% になっているのを「他ジョブが居る」と読めない。

    拒否するときは GPU の UUID と相手の PID を名指しする。「GPU が使用中です」だけ
    では、利用者も AI エージェントも次に何をすればよいか決められない。
    """
    rows = query_machine_gpus() if machine is None else list(machine)
    by_uuid = {gpu.uuid: gpu for gpu in rows}
    mine = {os.getpid(), *(int(pid) for pid in own_pids)}

    for entry in pool:
        gpu = by_uuid.get(entry.uuid)
        if gpu is None:
            continue  # 調べられないなら止めない。CUDA が後で文句を言う。
        foreign = [
            process
            for process in gpu.processes
            if process.pid not in mine and not (mps_enabled and _is_mps_server(process.name))
        ]
        # **使用率で「空き」を判定しない。** 実測で 2 通りの外し方を踏んだ:
        #
        #   - コンテキストの合間に瞬間的に 0% に見える（計画が書いていた罠。
        #     だから GPU ごとのロックファイルがある）
        #   - **Xid 43 のあと 100% に張り付く。** プロセスが 0 で、計算は正しく
        #     できるのに、使用率だけが 100% を返し続けた。これを「使用中」と
        #     読むと、空いている GPU で何も走らせられなくなる
        #
        # **「プロセスが見えないのにメモリが使われている」も使えない。**
        # 一度それで拒否する実装にしたが、**コンテナの中では `nvidia-smi` が
        # 他の PID 名前空間のプロセスを見られない**ので、これは日常的に起きる
        # （実測: ホストからは 0 MiB・0% の GPU が、コンテナ内からは
        # 636 MiB 使用・プロセス 0 に見えた）。これを拒否にすると、空いている
        # GPU で何も走らせられない。
        #
        # 残る信号は 2 つだけで、どちらも意味がある:
        #
        #   - **見えている他ジョブのプロセス**（ホストからは確実に見える）
        #   - **空き VRAM**（名前空間に関係なく NVML が報告する。他テナントが
        #     本当に仕事をしていれば、ここが下限を割る）
        #
        # nvidia-smi では見えないもの（コンテキストの合間の別の kagigata run）は
        # **GPU ごとのロックファイル**が捕まえる。計画がガードを 2 重にしている
        # 理由がこれで、片方だけでは足りない。
        #
        # 自分のジョブだけが載っているなら、使用率は自分が作ったもの。
        busy = bool(foreign) and gpu.utilization_pct > max_foreign_utilization_pct
        starved = gpu.free_vram_gb < min_free_vram_gb
        if not (foreign or busy or starved):
            continue

        reasons: list[str] = []
        if foreign:
            listed = ", ".join(f"pid {p.pid} ({p.name}, {p.used_memory_mb} MiB)" for p in foreign)
            reasons.append(f"他のプロセスが使用中: {listed}")
        if busy:
            reasons.append(
                f"使用率 {gpu.utilization_pct:.0f}% > {max_foreign_utilization_pct:.0f}%"
            )
        if starved:
            reasons.append(f"空き VRAM {gpu.free_vram_gb:.1f} GB < {min_free_vram_gb:.1f} GB")
        raise ResourceRefused(
            ErrorCode.GPU_BUSY,
            f"GPU {entry.config_id} ({entry.uuid}) は使えない: " + " / ".join(reasons),
            "`kagigata doctor` で空いている GPU を確かめて --gpu-ids を直すか、"
            "意図して共有するなら --allow-busy-gpus を付けること",
            details={"uuid": entry.uuid, "gpu": gpu.to_payload()},
        )


def mps_daemon_reachable(pipe_directory: str | Path | None = None) -> tuple[bool, str]:
    """MPS のデーモンに届くかを確かめる。(届くか, 説明) を返す。

    **要求しただけでは MPS にならない。** `CUDA_MPS_PIPE_DIRECTORY` にデーモンが
    居なければ、CUDA は黙って通常の時分割に落ちる。そして時分割は実測で:

    - 本番が支配する長さで**スループットが 0.67 倍**（損失）
    - **cuPotential が Xid 43 で落ちた**（4 ジョブ同時に
      `CUDA_ERROR_LAUNCH_FAILED`。ハードは健全で、アプリ起因のチャネル障害）

    つまり「MPS を要求したのに実は時分割」は、遅いだけでなく壊れる。
    設定の宣言を信じるのではなく、**実際に届くかを見る**。
    """
    directory = Path(
        pipe_directory
        if pipe_directory is not None
        else os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
    )
    control = directory / "control"
    if not control.exists():
        return False, f"{control} が無い（MPS デーモンが居ない）"
    return True, f"{control} にデーモンが居る"


def _is_mps_server(name: str) -> bool:
    """MPS のサーバプロセスか。名前はパス付きで来ることがある。"""
    return MPS_SERVER_NAME in str(name).rsplit("/", 1)[-1]


def free_gpus(
    machine: list[MachineGpu] | None = None,
    *,
    min_free_vram_gb: float = DEFAULT_MIN_FREE_VRAM_GB,
    max_foreign_utilization_pct: float = DEFAULT_MAX_FOREIGN_UTILIZATION_PCT,
) -> list[MachineGpu]:
    """他ジョブが載っていない GPU。`doctor` が「これを使え」と示すために使う。

    判定は `check_pool_is_free` と同じ理屈にする。**使用率だけで「使用中」と
    言わない** — Xid 43 のあと、プロセスが 0 で計算もできるのに使用率が 100% に
    張り付いた実例がある（それを使用中と読むと、空いている GPU を一覧から
    落としてしまう）。見えるプロセスが無いときはメモリで判定する。
    """
    rows = query_machine_gpus() if machine is None else list(machine)
    own_pid = os.getpid()
    free: list[MachineGpu] = []
    for gpu in rows:
        foreign = [process for process in gpu.processes if process.pid != own_pid]
        if foreign:
            continue
        if gpu.free_vram_gb < min_free_vram_gb:
            continue
        free.append(gpu)
    return free


__all__ = [
    "DEFAULT_MAX_FOREIGN_UTILIZATION_PCT",
    "DEFAULT_MIN_FREE_VRAM_GB",
    "GpuProcess",
    "MachineGpu",
    "PooledGpu",
    "VisibleGpu",
    "check_pool_is_free",
    "free_gpus",
    "mps_daemon_reachable",
    "parse_gpu_ids",
    "query_machine_gpus",
    "resolve_pool",
    "use_pci_bus_order",
    "visible_gpus",
]
