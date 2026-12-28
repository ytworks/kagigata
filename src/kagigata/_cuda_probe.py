"""OpenMM の CUDA プラットフォームが本当に動くかを確かめる探針。

`python -m kagigata._cuda_probe` として**別プロセスで**走らせ、結果を1行の JSON で
親に返す。結果は標準出力に書くが、これはパイプで親が読むものであって CLI の標準
出力ではない（`tests/unit/test_stdout_purity.py` はこのファイルを除外する）。

**別プロセスにする理由。** CUDA の初期化は import 時点で segfault し得る。同一
プロセスでやると doctor 自体が死んで報告が出せない。別プロセスなら、落ちたことを
「この検査は失敗」として報告できる。MD ジョブを1個1プロセスにするのと同じ理屈。

**この検査が要る理由。** `import openmm` が通ることと、その OpenMM が
`sm_120`（Blackwell）向けのカーネルを吐けることは別である。NVRTC が CUDA 12.8 より
古い OpenMM ビルドは sm_120 のコードを生成できず、**実際にコンテキストを作って
積分するまで分からない**。

**探針は「代表的な系」でなければならない。これは失敗から学んだ。** 最初の実装は
周期境界の `NonbondedForce` を持つ 64 粒子・箱 4 nm のアルゴンだった。それは通ったのに、
**実タンパク質系（約 12,000 原子）が `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` で落ちた。**
探針が通ったので環境は健全だと判断し、**誤った構成を2回コミットした。**

**何が違ったのかを実測で切り分けた**（ドライバに合わない NVRTC 13.4 を入れた状態で）:

| 変えたもの | 結果 |
|---|---|
| 力を1つだけ残す（結合／角度／二面角／非結合／バロスタット、どれでも） | 全て落ちる |
| **力も拘束も無い系**（原子だけ、12,000 原子） | **落ちる** |
| 64 原子・箱 4 nm | 通る |
| **64 原子・箱 8 nm**（原子数は同じ） | **落ちる** |
| 256 原子・箱 4 nm | 落ちる |

つまり原因は特定の力のカーネルではない。**箱と原子数が小さいと OpenMM が近傍リストの
カーネルを作らず、NVRTC をほとんど通らない**。小さすぎる探針は「NVRTC が使える PTX を
吐くか」をそもそも試していなかった。

したがって探針は**実 MD と同じ規模**にする（数千原子・箱数 nm）。加えて実 MD が使う
力と拘束を一通り持たせる:

- `PME`（`CutoffPeriodic` ではない。FFT と reciprocal space のカーネルは別物）
- `HarmonicBondForce`, `HarmonicAngleForce`, `PeriodicTorsionForce`
- `constraints`（`HBonds` 相当）
- `MonteCarloBarostat`（周期箱のスケーリング）

**`doctor --require-cuda` が通ったら実 MD も通る**という関係を成り立たせるのがこの探針の
存在理由であり、速さではない。それでも数秒で終わる。
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

#: 探針に置く分子の数。各分子は 4 原子（結合 2・角度 2・二面角 1・拘束 1）。
#: **実 MD と同じ規模にすることが要点**（上の表。小さいと近傍リストのカーネルを
#: 作らず、NVRTC の経路を通らない）。750 × 4 = 3,000 原子。
N_MOLECULES = 750

#: 積分するステップ数。
N_STEPS = 10

#: 箱の一辺（nm）。PME のカットオフ 1.0 nm の 3 倍以上（cuPotential の要求）を満たし、
#: かつ**近傍リストのカーネルが作られる大きさ**にする。
BOX_NM = 8.0

#: 結合長（nm）と結合角（rad）。角度は四面体角に近い値。
BOND_NM = 0.15
ANGLE_RAD = 1.9

#: 4 原子鎖の原子位置（nm、分子ローカル）。**上の BOND_NM / ANGLE_RAD の平衡値を
#: 満たす折れ線**として手で解いた値。直線に並べると角度エネルギーが 1 分子あたり
#: 600 kJ/mol 入り、10 ステップで系が飛んで NaN になる（実測）。探針が確かめたいのは
#: 「カーネルが載るか」であって「ひずんだ系が安定か」ではないので、平衡に置く。
CHAIN_OFFSETS_NM = (
    (0.0000, 0.0000, 0.0),
    (0.1500, 0.0000, 0.0),
    (0.1985, 0.1419, 0.0),
    (0.3485, 0.1419, 0.0),
)


def _build_system(openmm: Any, unit: Any) -> tuple[Any, list[Any]]:
    """結合・角度・二面角・拘束・PME を全部持つ小さな系を作る。

    実 MD が使うカーネルを一通り compile させることが目的。化学的な意味はない。
    """
    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(BOX_NM, 0, 0) * unit.nanometer,
        openmm.Vec3(0, BOX_NM, 0) * unit.nanometer,
        openmm.Vec3(0, 0, BOX_NM) * unit.nanometer,
    )

    bonds = openmm.HarmonicBondForce()
    angles = openmm.HarmonicAngleForce()
    torsions = openmm.PeriodicTorsionForce()
    nonbonded = openmm.NonbondedForce()
    nonbonded.setNonbondedMethod(openmm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(1.0 * unit.nanometer)
    # cuPotential が厳密な一致を要求する値（`engines/backend.py` と揃える）。
    # stock でも同じ値を使い、探針と本番で経路を変えない。
    nonbonded.setEwaldErrorTolerance(5e-4)

    positions: list[Any] = []
    all_bonds: list[tuple[int, int]] = []
    side = math.ceil(N_MOLECULES ** (1 / 3))
    spacing = BOX_NM / (side + 1)
    for molecule in range(N_MOLECULES):
        base = system.getNumParticles()
        # 4 原子の鎖。1 原子目を重くして拘束の相手にする。
        for atom in range(4):
            system.addParticle((12.0 if atom == 0 else 1.008) * unit.amu)
            # 電荷を交互に付ける。全部 0 だと PME の reciprocal 項が自明になる。
            charge = 0.2 if atom % 2 == 0 else -0.2
            nonbonded.addParticle(charge, 0.25 * unit.nanometer, 0.5 * unit.kilojoule_per_mole)
        # 結合は 0-1, 1-2 のみ。2-3 は**拘束**にする（HBonds が水素の結合を拘束に
        # 置き換えるのと同じ形）。同じ対に結合と拘束を二重に付けない。
        for atom in range(2):
            bonds.addBond(
                base + atom,
                base + atom + 1,
                BOND_NM * unit.nanometer,
                200000.0 * unit.kilojoule_per_mole / unit.nanometer**2,
            )
        for atom in range(2):
            angles.addAngle(
                base + atom,
                base + atom + 1,
                base + atom + 2,
                ANGLE_RAD * unit.radian,
                400.0 * unit.kilojoule_per_mole / unit.radian**2,
            )
        torsions.addTorsion(
            base,
            base + 1,
            base + 2,
            base + 3,
            2,
            0.0 * unit.radian,
            5.0 * unit.kilojoule_per_mole,
        )
        # SETTLE/CCMA のカーネルを通す。
        system.addConstraint(base + 2, base + 3, BOND_NM * unit.nanometer)
        # 除外の計算には拘束した対も結合として渡す（結合グラフは化学の話）。
        all_bonds.extend((base + a, base + a + 1) for a in range(3))

        origin_x = (molecule % side + 1) * spacing
        origin_y = ((molecule // side) % side + 1) * spacing
        origin_z = (molecule // (side * side) + 1) * spacing
        for offset_x, offset_y, offset_z in CHAIN_OFFSETS_NM:
            positions.append(
                openmm.Vec3(origin_x + offset_x, origin_y + offset_y, origin_z + offset_z)
                * unit.nanometer
            )

    # **1 回だけ呼ぶ。** 分子ごとに呼ぶと例外が重複し得る。
    nonbonded.createExceptionsFromBonds(all_bonds, 0.833, 0.5)

    system.addForce(bonds)
    system.addForce(angles)
    system.addForce(torsions)
    system.addForce(nonbonded)
    # 箱のスケーリングのカーネルを通す。実 MD は NPT で走る。
    system.addForce(openmm.MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin, 10))
    return system, positions


def probe(platform_name: str = "CUDA", device_index: str | None = None) -> dict[str, Any]:
    """代表的な小さな系を作って `platform_name` 上で積分し、エネルギーが有限か確かめる。"""
    try:
        import openmm
        from openmm import unit
    except Exception as error:
        return {"ok": False, "stage": "import", "error": f"{type(error).__name__}: {error}"}

    try:
        version = str(openmm.version.version)
    except Exception:
        version = "unknown"

    try:
        system, positions = _build_system(openmm, unit)

        integrator = openmm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds
        )
        integrator.setRandomNumberSeed(1)
        platform = openmm.Platform.getPlatformByName(platform_name)
        properties: dict[str, str] = {}
        if platform_name == "CUDA":
            properties["Precision"] = "mixed"
            if device_index is not None:
                properties["DeviceIndex"] = device_index

        context = openmm.Context(system, integrator, platform, properties)
        # 指定値の復唱では検査にならない。実際にできたコンテキストに問い合わせる。
        actual = context.getPlatform()
        if actual.getName() != platform_name:
            raise RuntimeError(f"要求した {platform_name} と実効 {actual.getName()} が異なる")
        used_device = None
        precision = None
        if platform_name == "CUDA":
            precision = actual.getPropertyValue(context, "Precision")
            if precision != properties["Precision"]:
                raise RuntimeError(f"CUDA の実効精度が mixed でない: {precision}")
            used_device = actual.getPropertyValue(context, "DeviceIndex").replace(" ", "")
            if not used_device or (device_index is not None and used_device != device_index):
                raise RuntimeError(
                    f"CUDA の実効 DeviceIndex が要求と異なる: {used_device!r} (要求 {device_index!r})"
                )

        context.setPositions(positions)
        context.setVelocitiesToTemperature(300 * unit.kelvin, 1)
        integrator.step(N_STEPS)
        state = context.getState(getEnergy=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

        if not math.isfinite(energy):
            return {
                "ok": False,
                "stage": "energy",
                "error": f"ポテンシャルエネルギーが有限でない: {energy}",
                "openmm_version": version,
            }
        return {
            "ok": True,
            "platform": actual.getName(),
            "openmm_version": version,
            "n_particles": system.getNumParticles(),
            "n_steps": N_STEPS,
            "potential_kj_per_mol": round(float(energy), 6),
            "device_index": used_device,
            "precision": precision,
            # どのカーネルを通したか。doctor の報告に載り、探針の網羅性が
            # 成果物の中で自己文書化される（小さすぎる探針で2回誤診したため）。
            "kernels": [
                "PME",
                "HarmonicBondForce",
                "HarmonicAngleForce",
                "PeriodicTorsionForce",
                "constraints",
                "MonteCarloBarostat",
            ],
        }
    except Exception as error:
        return {
            "ok": False,
            "stage": "context",
            "error": f"{type(error).__name__}: {error}",
            "openmm_version": version,
        }


def main() -> int:
    platform_name = sys.argv[1] if len(sys.argv) > 1 else "CUDA"
    device_index = sys.argv[2] if len(sys.argv) > 2 else None
    result = probe(platform_name, device_index)
    # 親がパイプで読む。CLI の標準出力ではない。
    sys.stdout.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
