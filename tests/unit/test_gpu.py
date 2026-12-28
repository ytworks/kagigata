"""GPU プールの解決。

この箱の実情を模した合成データで検査する: GPU 8 枚、0〜5 は別ジョブ（cuFEP）が
使用中、6 と 7 が空き。NVML には触らない（`machine=` で差し込む）ので CI で回る。

守っているのは4つ。
1. `CUDA_VISIBLE_DEVICES=2` のとき CUDA device 0 が物理 GPU 2 である、という罠。
2. プールに既定値が無いこと。もっともらしい `0,1` は実際に別ジョブと衝突する。
3. 他ジョブが載った GPU を、相手の PID を名指しして拒否すること。
4. 同一性が UUID であること。インデックスはコンテナ境界で意味が変わる。
"""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from kagigata.errors import EnvironmentNotReady, ExitCode, ResourceRefused, UsageError
from kagigata.gpu import (
    GpuProcess,
    MachineGpu,
    free_gpus,
    parse_gpu_ids,
    resolve_pool,
    visible_gpus,
)

#: 別ジョブ（cuFEP）の PID に見立てた値。自分の PID とは必ず違う値にする。
FOREIGN_PID = 794014


def _gpu(
    index: int,
    *,
    busy: bool = False,
    free_mb: int | None = None,
    util: float = 0.0,
) -> MachineGpu:
    """1 枚の GPU。

    `free_mb` の既定は**使用中かどうかで変える**。実機の空き GPU は
    `memory.used` に 0 MiB を報告する（実測）。空きでも数百 MiB 使われている
    フィクスチャにすると、「プロセスは見えないのにメモリが使われている」
    （= 別コンテナのジョブ）の検査が効いているかを確かめられない。
    """
    if free_mb is None:
        free_mb = 97_887 - 558 if busy else 97_887
    return MachineGpu(
        index=index,
        # 実機の UUID は先頭から違う。先頭が共通だと接頭辞が一意に決まらず、
        # 「曖昧な接頭辞」の経路に入ってしまう（それは別のテストで確かめる）。
        uuid=f"GPU-{index:08x}-056f-5a18-64af-0dcb2d4b5aa1",
        name="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        utilization_pct=util,
        memory_total_mb=97_887,
        memory_free_mb=free_mb,
        compute_capability=(12, 0),
        processes=(
            (GpuProcess(pid=FOREIGN_PID, used_memory_mb=558, name="cufep/bin/python3.12"),)
            if busy
            else ()
        ),
    )


@pytest.fixture
def machine() -> list[MachineGpu]:
    """この箱の実情: 0〜5 が使用中、6〜7 が空き。"""
    return [_gpu(i, busy=i <= 5, util=93.0 if i == 1 else 0.0) for i in range(8)]


@pytest.fixture
def clean_env() -> dict[str, str]:
    """CUDA 系の環境変数が空の状態。`use_pci_bus_order` が書き込む先にもなる。"""
    return {}


# --------------------------------------------------------------------------
# parse_gpu_ids
# --------------------------------------------------------------------------
def test_parse_gpu_ids_splits_and_trims() -> None:
    assert parse_gpu_ids("6,7") == ["6", "7"]
    assert parse_gpu_ids(" 6 , 7 ") == ["6", "7"]
    assert parse_gpu_ids("6") == ["6"]


def test_parse_gpu_ids_refuses_empty() -> None:
    with pytest.raises(UsageError) as caught:
        parse_gpu_ids(" , ")
    assert caught.value.exit_code == ExitCode.USAGE
    assert caught.value.hint


def test_parse_gpu_ids_refuses_duplicates() -> None:
    """同じ GPU を2回書くと、スロット数が実態と合わなくなる。"""
    with pytest.raises(UsageError, match="重複"):
        parse_gpu_ids("6,6")


# --------------------------------------------------------------------------
# visible_gpus — CUDA の番号付けの罠
# --------------------------------------------------------------------------
def test_without_mask_every_gpu_is_visible_in_order(machine: list[MachineGpu]) -> None:
    visible = visible_gpus(machine, {})
    assert [v.cuda_index for v in visible] == list(range(8))
    assert [v.machine_index for v in visible] == list(range(8))


def test_single_masked_gpu_becomes_cuda_device_zero(machine: list[MachineGpu]) -> None:
    """これが罠そのもの。`CUDA_VISIBLE_DEVICES=2` では CUDA device 0 が物理 2。

    ここを取り違えると、ジョブが意図しない GPU に載る。
    """
    visible = visible_gpus(machine, {"CUDA_VISIBLE_DEVICES": "2"})
    assert len(visible) == 1
    assert visible[0].cuda_index == 0
    assert visible[0].machine_index == 2
    assert visible[0].uuid == machine[2].uuid


def test_mask_renumbers_in_the_listed_order(machine: list[MachineGpu]) -> None:
    """コンテナを device=6,7 で起動したときに中で起きること: 6,7 が 0,1 になる。"""
    visible = visible_gpus(machine, {"CUDA_VISIBLE_DEVICES": "6,7"})
    assert [(v.cuda_index, v.machine_index) for v in visible] == [(0, 6), (1, 7)]


def test_mask_order_is_respected_not_sorted(machine: list[MachineGpu]) -> None:
    visible = visible_gpus(machine, {"CUDA_VISIBLE_DEVICES": "7,6"})
    assert [(v.cuda_index, v.machine_index) for v in visible] == [(0, 7), (1, 6)]


def test_mask_stops_at_the_first_entry_that_is_no_gpu(machine: list[MachineGpu]) -> None:
    """CUDA は GPU でない最初の項目で打ち切る。`-1` は全部隠す。"""
    assert [
        v.machine_index for v in visible_gpus(machine, {"CUDA_VISIBLE_DEVICES": "6,nope,7"})
    ] == [6]
    assert visible_gpus(machine, {"CUDA_VISIBLE_DEVICES": "-1"}) == []
    assert visible_gpus(machine, {"CUDA_VISIBLE_DEVICES": ""}) == []


def test_mask_accepts_uuid_prefix(machine: list[MachineGpu]) -> None:
    prefix = machine[6].uuid[:12]
    visible = visible_gpus(machine, {"CUDA_VISIBLE_DEVICES": prefix})
    assert len(visible) == 1
    assert visible[0].machine_index == 6


# --------------------------------------------------------------------------
# resolve_pool
# --------------------------------------------------------------------------
def test_pool_has_no_default(machine: list[MachineGpu]) -> None:
    """既定値を置かないのが判断。もっともらしい `0,1` は別ジョブに衝突する。"""
    with pytest.raises(UsageError, match="指定されていない") as caught:
        resolve_pool(None, machine=machine, environ={})
    assert caught.value.exit_code == ExitCode.USAGE
    assert "doctor" in caught.value.hint


def test_pool_resolves_free_gpus(machine: list[MachineGpu], clean_env: dict[str, str]) -> None:
    pool = resolve_pool("6,7", machine=machine, environ=clean_env)
    assert [p.config_id for p in pool] == ["6", "7"]
    assert [p.cuda_index for p in pool] == [6, 7]
    # 永続化されるのは UUID。インデックスはコンテナ境界で意味が変わる。
    assert [p.uuid for p in pool] == [machine[6].uuid, machine[7].uuid]


@pytest.mark.parametrize("allow_busy", [False, True])
def test_pool_refuses_two_aliases_for_the_same_gpu(
    machine: list[MachineGpu], allow_busy: bool
) -> None:
    uuid = machine[6].uuid
    for spec in (f"6,{uuid}", f"{uuid[:12]},{uuid}", "6,06"):
        with pytest.raises(UsageError, match="重複"):
            resolve_pool(spec, machine=machine, environ={}, allow_busy=allow_busy)


def test_pool_requires_a_uuid_to_bind_the_worker() -> None:
    machine = [replace(_gpu(0), uuid="UNKNOWN-0")]
    with pytest.raises(EnvironmentNotReady, match="UUID"):
        resolve_pool("0", machine=machine, environ={})


def test_pool_refuses_a_gpu_owned_by_another_job(
    machine: list[MachineGpu], clean_env: dict[str, str]
) -> None:
    """黙って共有して双方を遅くするのではなく、相手を名指しして落ちる。"""
    with pytest.raises(ResourceRefused) as caught:
        resolve_pool("0,1", machine=machine, environ=clean_env)
    error = caught.value
    assert error.exit_code == ExitCode.RESOURCE
    assert error.code == "gpu_busy"
    assert str(FOREIGN_PID) in error.message, "相手の PID を名指しすること"
    assert "cufep" in error.message
    assert machine[0].uuid in error.message, "GPU を UUID で名指しすること"
    assert "--allow-busy-gpus" in error.hint


def test_allow_busy_lets_a_run_share_deliberately(
    machine: list[MachineGpu], clean_env: dict[str, str]
) -> None:
    pool = resolve_pool("0,1", machine=machine, environ=clean_env, allow_busy=True)
    assert [p.cuda_index for p in pool] == [0, 1]


def test_pool_refuses_a_gpu_with_too_little_free_vram(clean_env: dict[str, str]) -> None:
    machine = [_gpu(0, free_mb=1_000)]
    with pytest.raises(ResourceRefused, match="空き VRAM"):
        resolve_pool("0", machine=machine, environ=clean_env)


def test_pool_refuses_a_gpu_that_is_not_on_the_machine(
    machine: list[MachineGpu], clean_env: dict[str, str]
) -> None:
    with pytest.raises(UsageError, match="このマシンに無い"):
        resolve_pool("99", machine=machine, environ=clean_env)


def test_pool_refuses_a_gpu_hidden_by_cuda_visible_devices(
    machine: list[MachineGpu],
) -> None:
    """CUDA_VISIBLE_DEVICES はプールを選ばない。見える範囲を狭めるだけ。

    狭められた範囲の外を要求したら、黙って別の GPU に載せるのではなく拒否する。
    """
    env = {"CUDA_VISIBLE_DEVICES": "6"}
    with pytest.raises(UsageError, match="見えない"):
        resolve_pool("7", machine=machine, environ=env)


def test_pool_maps_to_cuda_index_inside_a_container(machine: list[MachineGpu]) -> None:
    """コンテナ内（device=6,7 で起動）では、物理 6 の CUDA device 番号は 0。

    プールの `cuda_index` はその番号でなければ、ジョブが別の GPU に載る。
    """
    env = {"CUDA_VISIBLE_DEVICES": "6,7"}
    pool = resolve_pool("6,7", machine=machine, environ=env)
    assert [p.cuda_index for p in pool] == [0, 1]
    assert [p.uuid for p in pool] == [machine[6].uuid, machine[7].uuid]


def test_pool_accepts_a_uuid_prefix(machine: list[MachineGpu], clean_env: dict[str, str]) -> None:
    pool = resolve_pool(machine[7].uuid[:12], machine=machine, environ=clean_env)
    assert len(pool) == 1
    assert pool[0].uuid == machine[7].uuid


def test_pool_refuses_an_ambiguous_uuid_prefix(clean_env: dict[str, str]) -> None:
    """短すぎる接頭辞で黙ってどれかに載せると、ジョブが意図しない GPU に行く。

    一意に決まらないなら拒否して、利用者に長く書かせる。
    """
    similar = [
        MachineGpu(
            index=i,
            uuid=f"GPU-same-prefix-{i}",
            name="x",
            utilization_pct=0.0,
            memory_total_mb=97_887,
            memory_free_mb=90_000,
            compute_capability=(12, 0),
        )
        for i in range(2)
    ]
    with pytest.raises(UsageError, match="2 枚に一致"):
        resolve_pool("GPU-same", machine=similar, environ=clean_env)


def test_resolve_pool_sets_pci_bus_order(machine: list[MachineGpu]) -> None:
    """CUDA device 番号と nvidia-smi の GPU を対応付けるための前提。"""
    env: dict[str, str] = {}
    resolve_pool("6", machine=machine, environ=env)
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_resolve_pool_refuses_a_foreign_device_order(machine: list[MachineGpu]) -> None:
    env = {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}
    with pytest.raises(EnvironmentNotReady, match="CUDA_DEVICE_ORDER"):
        resolve_pool("6", machine=machine, environ=env)


def test_resolve_pool_refuses_when_no_gpu_can_be_seen(clean_env: dict[str, str]) -> None:
    with pytest.raises(EnvironmentNotReady, match="1枚も見つけられなかった"):
        resolve_pool("0", machine=[], environ=clean_env)


# --------------------------------------------------------------------------
# free_gpus — doctor が「これを使え」と示すための元
# --------------------------------------------------------------------------
def test_free_gpus_finds_only_the_idle_pair(machine: list[MachineGpu]) -> None:
    assert [g.index for g in free_gpus(machine)] == [6, 7]


def test_free_gpus_ignores_this_process(machine: list[MachineGpu]) -> None:
    """自分が載せたプロセスを「他ジョブ」と数えると、再開のたびに自分を拒否する。"""
    mine = MachineGpu(
        index=0,
        uuid="GPU-mine",
        name="x",
        utilization_pct=0.0,
        memory_total_mb=97_887,
        memory_free_mb=90_000,
        compute_capability=(12, 0),
        processes=(GpuProcess(pid=os.getpid(), used_memory_mb=100, name="kagigata"),),
    )
    assert [g.index for g in free_gpus([mine])] == [0]


# --------------------------------------------------------------------------
# check_pool_is_free — 自分のジョブを他ジョブと数えないこと
# --------------------------------------------------------------------------
def test_pool_check_ignores_our_own_md_jobs() -> None:
    """**退行テスト。** `jobs_per_gpu > 1` のとき、2 本目の投入前の検査が
    1 本目（自分が起こしたジョブ）を「他のプロセス」として拒否していた。

    実 GPU で `--jobs-per-gpu 2` を測ろうとしたら `GPU_BUSY` で落ちて見つかった。
    使用率の検査も同時に外れていないと直らない（使用率は GPU 単位の値なので、
    自分の仕事で 90% になっているのを他ジョブと読めない）。
    """
    from kagigata.gpu import PooledGpu, check_pool_is_free

    our_job_pid = 31337
    gpu = MachineGpu(
        index=0,
        uuid="GPU-ours",
        name="x",
        utilization_pct=93.0,  # 自分の 1 本目が回している
        memory_total_mb=97_887,
        memory_free_mb=90_000,
        compute_capability=(12, 0),
        processes=(GpuProcess(pid=our_job_pid, used_memory_mb=698, name="kagigata"),),
    )
    pool = [
        PooledGpu(
            config_id="0",
            cuda_index=0,
            uuid="GPU-ours",
            free_vram_gb=90.0,
            utilization_pct=93.0,
        )
    ]

    # 自分の PID を渡せば通る。
    check_pool_is_free(pool, machine=[gpu], own_pids=[our_job_pid])

    # 渡さなければ拒否される（これが修正前の挙動）。
    with pytest.raises(ResourceRefused) as caught:
        check_pool_is_free(pool, machine=[gpu])
    assert str(our_job_pid) in str(caught.value)


def test_pool_check_still_refuses_a_foreign_job_on_a_shared_gpu() -> None:
    """自分の PID を渡しても、**他人のジョブは拒否し続ける**こと。

    上の修正でガードが緩んでいないことの確認。これが緩むと cuFEP の GPU に
    載ってしまう。
    """
    from kagigata.gpu import PooledGpu, check_pool_is_free

    our_job_pid = 31337
    gpu = MachineGpu(
        index=0,
        uuid="GPU-shared",
        name="x",
        utilization_pct=93.0,
        memory_total_mb=97_887,
        memory_free_mb=90_000,
        compute_capability=(12, 0),
        processes=(
            GpuProcess(pid=our_job_pid, used_memory_mb=698, name="kagigata"),
            GpuProcess(pid=FOREIGN_PID, used_memory_mb=558, name="cufep/bin/python3.12"),
        ),
    )
    pool = [
        PooledGpu(
            config_id="0",
            cuda_index=0,
            uuid="GPU-shared",
            free_vram_gb=90.0,
            utilization_pct=93.0,
        )
    ]

    with pytest.raises(ResourceRefused) as caught:
        check_pool_is_free(pool, machine=[gpu], own_pids=[our_job_pid])
    message = str(caught.value)
    assert str(FOREIGN_PID) in message, "相手の PID を名指ししていない"
    assert caught.value.hint


def test_pool_check_ignores_our_own_mps_server() -> None:
    """**退行テスト。** MPS 有りのとき、自分の MPS サーバを他ジョブと数えないこと。

    MPS を使うと**クライアントの仕事がサーバのプロセスに付け替えられる**ので、
    `nvidia-smi` には `nvidia-cuda-mps-server` だけが見える。実測で MPS 有りの
    測定が `GPU_BUSY: pid 1805 (nvidia-cuda-mps-server, 52 MiB)` で落ちた。
    """
    from kagigata.gpu import PooledGpu, check_pool_is_free

    gpu = MachineGpu(
        index=0,
        uuid="GPU-mps",
        name="x",
        utilization_pct=93.0,
        memory_total_mb=97_887,
        memory_free_mb=90_000,
        compute_capability=(12, 0),
        processes=(GpuProcess(pid=1805, used_memory_mb=52, name="nvidia-cuda-mps-server"),),
    )
    pool = [
        PooledGpu(
            config_id="0",
            cuda_index=0,
            uuid="GPU-mps",
            free_vram_gb=90.0,
            utilization_pct=93.0,
        )
    ]

    check_pool_is_free(pool, machine=[gpu], mps_enabled=True)

    # MPS を使わない設定では、見知らぬサーバは他ジョブとして拒否する。
    with pytest.raises(ResourceRefused):
        check_pool_is_free(pool, machine=[gpu], mps_enabled=False)


def test_a_loaded_mps_server_still_trips_the_vram_gate() -> None:
    """**ガードを緩めすぎないこと。**

    MPS サーバが大きなメモリを抱えているなら、他テナントのクライアントが
    その口を使っているということ。プロセス名で免除しても、空き VRAM の検査で
    捕まえる。
    """
    from kagigata.gpu import PooledGpu, check_pool_is_free

    gpu = MachineGpu(
        index=0,
        uuid="GPU-mps-busy",
        name="x",
        utilization_pct=99.0,
        memory_total_mb=97_887,
        memory_free_mb=2_000,  # 他テナントのクライアントが抱えている
        compute_capability=(12, 0),
        processes=(GpuProcess(pid=1805, used_memory_mb=90_000, name="nvidia-cuda-mps-server"),),
    )
    pool = [
        PooledGpu(
            config_id="0",
            cuda_index=0,
            uuid="GPU-mps-busy",
            free_vram_gb=2.0,
            utilization_pct=99.0,
        )
    ]
    with pytest.raises(ResourceRefused, match="空き VRAM"):
        check_pool_is_free(pool, machine=[gpu], mps_enabled=True)


def test_resolve_pool_passes_the_mps_flag_through() -> None:
    """**配線を守る。** `resolve_pool` 側でも MPS サーバを免除すること。

    上の検査は `check_pool_is_free` を直接見ている。`resolve_pool` にも同じ検査が
    あり、そちらに渡し忘れていたので MPS 有りの 2 本目の測定が `GPU_BUSY` で
    落ちた（1 本目は MPS サーバが起動する前だったので通っていた）。
    """
    gpu = MachineGpu(
        index=0,
        uuid="GPU-0000abcd-056f-5a18-64af-0dcb2d4b5aa1",
        name="x",
        utilization_pct=93.0,
        memory_total_mb=97_887,
        memory_free_mb=90_000,
        compute_capability=(12, 0),
        processes=(GpuProcess(pid=1805, used_memory_mb=52, name="nvidia-cuda-mps-server"),),
    )
    environ = {"CUDA_VISIBLE_DEVICES": gpu.uuid}

    pool = resolve_pool("0", machine=[gpu], environ=environ, mps_enabled=True)
    assert [item.uuid for item in pool] == [gpu.uuid]

    with pytest.raises(ResourceRefused):
        resolve_pool("0", machine=[gpu], environ=environ, mps_enabled=False)


def test_a_stuck_utilization_counter_does_not_block_an_idle_gpu() -> None:
    """**退行テスト。** プロセスが 0 で使用率だけ 100% の GPU を使えること。

    実測で踏んだ: cuPotential が Xid 43 で落ちたあと、GPU 6,7 は
    **プロセス 0・メモリ 0 MiB・使用率 100%** を返し続けた。計算は正しくできる
    （`doctor --require-cuda` が期待値を返した）のに、使用率を「使用中」と読んで
    いたので、空いている GPU で何も走らせられなかった。

    計画は「コンテキストの合間に 0% に見える」罠を書いていたが、
    **張り付く**罠は書いていなかった。
    """
    from kagigata.gpu import PooledGpu, check_pool_is_free

    stuck = MachineGpu(
        index=6,
        uuid="GPU-stuck",
        name="x",
        utilization_pct=100.0,  # Xid のあと張り付いた
        memory_total_mb=97_887,
        memory_free_mb=97_887,  # 誰も使っていない
        compute_capability=(12, 0),
        processes=(),
    )
    pool = [
        PooledGpu(
            config_id="6",
            cuda_index=0,
            uuid="GPU-stuck",
            free_vram_gb=95.6,
            utilization_pct=100.0,
        )
    ]
    check_pool_is_free(pool, machine=[stuck])
    assert [gpu.index for gpu in free_gpus([stuck])] == [6]


def test_an_invisible_job_is_caught_by_the_free_vram_gate() -> None:
    """**ガードを緩めすぎないこと。**

    使用率を空き判定に使わないので、名前空間をまたいで見えないジョブを捕まえる
    のは**空き VRAM** の役目になる。他テナントが本当に仕事をしていれば、
    ここが下限を割る。

    「プロセスが見えないのにメモリが少し使われている」を拒否にするのは**駄目**で、
    実測でコンテナ内からは常にそう見えた（ホストからは 0 MiB の GPU が、
    コンテナ内からは 636 MiB 使用・プロセス 0）。それで拒否すると何も走らない。
    nvidia-smi で見えないものは GPU ごとのロックファイルが捕まえる。
    """
    from kagigata.gpu import PooledGpu, check_pool_is_free

    hidden = MachineGpu(
        index=6,
        uuid="GPU-hidden",
        name="x",
        utilization_pct=0.0,  # 合間で 0% に見えている
        memory_total_mb=97_887,
        memory_free_mb=5_000,  # 誰かが本気で使っている
        compute_capability=(12, 0),
        processes=(),
    )
    pool = [
        PooledGpu(
            config_id="6",
            cuda_index=0,
            uuid="GPU-hidden",
            free_vram_gb=4.9,
            utilization_pct=0.0,
        )
    ]
    with pytest.raises(ResourceRefused, match="空き VRAM"):
        check_pool_is_free(pool, machine=[hidden])
    assert free_gpus([hidden]) == []


def test_a_little_unattributed_memory_does_not_block() -> None:
    """**コンテナ内では「プロセス 0・メモリ少し」が普通である。**

    これを拒否にしていた実装を直したときの退行テスト。実測で、ホストから
    0 MiB・0% に見える GPU が、コンテナ内からは 636 MiB 使用・プロセス 0 に
    見えた（`nvidia-smi` が他の PID 名前空間を見られないため）。
    """
    from kagigata.gpu import PooledGpu, check_pool_is_free

    in_container = MachineGpu(
        index=6,
        uuid="GPU-container-view",
        name="x",
        utilization_pct=0.0,
        memory_total_mb=97_887,
        memory_free_mb=97_887 - 636,
        compute_capability=(12, 0),
        processes=(),
    )
    pool = [
        PooledGpu(
            config_id="6",
            cuda_index=0,
            uuid="GPU-container-view",
            free_vram_gb=95.0,
            utilization_pct=0.0,
        )
    ]
    check_pool_is_free(pool, machine=[in_container])
    assert [gpu.index for gpu in free_gpus([in_container])] == [6]
