#!/usr/bin/env python3
"""スパイク: 水素付加が種を固定すれば再現するか（レビュー指摘 [P1]）。

OpenMM の `Modeller.addHydrogens` は水素を**乱数の位置に置いてから**局所最小化で
直す。種を固定しないと同じ入力から違う構造が出る。

    scripts/in_docker.sh python spikes/snapshot_determinism_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kagigata.config.schema import Config  # noqa: E402
from kagigata.prep.system import prepare_protein  # noqa: E402

PDB = ROOT / "tests" / "data" / "complex_touching.pdb"


def hydrogens(seed: int | None, threads: str | None = None) -> np.ndarray:
    from openmm import Platform, unit

    if threads is not None:
        Platform.getPlatformByName("CPU").setPropertyDefaultValue("Threads", threads)
    _topology, positions, _info = prepare_protein(
        PDB, Config(resources={"gpu_ids": "6,7"}), seed=seed, force_cpu=True
    )
    return np.array(positions.value_in_unit(unit.nanometer), dtype=float)


def main() -> int:
    print("種を固定しない 3 回:")
    free = [hydrogens(None) for _ in range(3)]
    spread = [float(np.abs(free[0] - other).max()) for other in free[1:]]
    print(f"  1 回目との最大差: {spread} nm")
    unstable = any(value > 1e-9 for value in spread)
    print(f"  → {'変わる（レビュー指摘どおり）' if unstable else '変わらない'}")

    print("種を固定した 3 回（seed=7）:")
    fixed = [hydrogens(7) for _ in range(3)]
    spread = [float(np.abs(fixed[0] - other).max()) for other in fixed[1:]]
    print(f"  1 回目との最大差: {spread} nm")
    stable = all(value <= 1e-9 for value in spread)
    print(f"  → {'完全に一致' if stable else '一致しない'}")

    print("種とスレッド数をどちらも固定した 3 回（seed=7, Threads=1）:")
    pinned = [hydrogens(7, threads="1") for _ in range(3)]
    spread = [float(np.abs(pinned[0] - other).max()) for other in pinned[1:]]
    print(f"  1 回目との最大差: {spread} nm")
    stable = all(value <= 1e-12 for value in spread)
    print(f"  → {'完全に一致' if stable else '一致しない'}")

    print("違う種（seed=8）は違う構造になるか:")
    other = hydrogens(8)
    print(f"  seed=7 との最大差: {float(np.abs(fixed[0] - other).max()):.6f} nm")

    print(f"\n{'通った' if (unstable and stable) else '通らない'}")
    return 0 if stable else 1


if __name__ == "__main__":
    raise SystemExit(main())
