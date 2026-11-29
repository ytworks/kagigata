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
積分するまで分からない**。だから小さな系を本当に 10 ステップ走らせる。
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

#: 探針に使う粒子数。カーネルを実際に走らせるに足り、かつ瞬時に終わる大きさ。
N_PARTICLES = 64

#: 積分するステップ数。
N_STEPS = 10


def probe(platform_name: str = "CUDA", device_index: str | None = None) -> dict[str, Any]:
    """小さな系を作って `platform_name` 上で積分し、エネルギーが有限か確かめる。"""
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
        # 周期境界の非結合力を持つ系にする。これを選ぶのは、PME ではないにせよ
        # 実際のカーネルを compile させて走らせるため。結合力だけの系では
        # NVRTC の経路をほとんど通らず、検査の意味が薄れる。
        system = openmm.System()
        box = 4.0  # nm
        system.setDefaultPeriodicBoxVectors(
            openmm.Vec3(box, 0, 0) * unit.nanometer,
            openmm.Vec3(0, box, 0) * unit.nanometer,
            openmm.Vec3(0, 0, box) * unit.nanometer,
        )
        force = openmm.NonbondedForce()
        force.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
        force.setCutoffDistance(1.0 * unit.nanometer)
        positions = []
        side = math.ceil(N_PARTICLES ** (1 / 3))
        spacing = box / (side + 1)
        for i in range(N_PARTICLES):
            system.addParticle(39.948 * unit.amu)  # アルゴン
            force.addParticle(0.0, 0.34 * unit.nanometer, 0.996 * unit.kilojoule_per_mole)
            x = (i % side + 1) * spacing
            y = ((i // side) % side + 1) * spacing
            z = (i // (side * side) + 1) * spacing
            positions.append(openmm.Vec3(x, y, z) * unit.nanometer)
        system.addForce(force)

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
        context.setPositions(positions)
        context.setVelocitiesToTemperature(300 * unit.kelvin, 1)
        integrator.step(N_STEPS)
        state = context.getState(getEnergy=True)
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

        used_device = None
        if platform_name == "CUDA":
            try:
                used_device = platform.getPropertyValue(context, "DeviceIndex")
            except Exception:
                used_device = None

        if not math.isfinite(energy):
            return {
                "ok": False,
                "stage": "energy",
                "error": f"ポテンシャルエネルギーが有限でない: {energy}",
                "openmm_version": version,
            }
        return {
            "ok": True,
            "platform": platform_name,
            "openmm_version": version,
            "n_particles": N_PARTICLES,
            "n_steps": N_STEPS,
            "potential_kj_per_mol": round(float(energy), 6),
            "device_index": used_device,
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
