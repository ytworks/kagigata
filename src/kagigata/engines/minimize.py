"""最小化。**どのバックエンドで走らせても、最小化だけは stock のカーネルでやる。**

バックエンドの話なので `engines/` に置く（`stages/md.py` から呼ぶ）。ここに分けて
あるのは `stages/md.py` が 1 モジュール 600 行の上限に当たるためでもある。
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from .. import jsonio
from .md_state import simulation_for

#: 最小化の反復上限。
MINIMIZE_ITERATIONS: Final = 5000


def minimize(
    simulation: Any, built: Any, stock_system: Any | None, *, precision: str = "mixed"
) -> None:
    """最小化する。`stock_system` が `None` ならその場のバックエンドで。

    理由（すべて実測、222,614 原子の GPCR + 膜の系）:

    調製直後の系には、**PDBFixer が建てた側鎖の重原子が既存の重原子と 1 Å まで
    重なっている**ことがある（2.9 Å の cryo-EM 構造で 3 対、最小 1.031 Å。
    その側鎖が未観測なので PDBFixer がテンプレートから置く）。重なりは入力には
    無く、調製で生まれる。力は両バックエンドで同じ 1.9e8 kJ/mol/nm になるので、
    プラグインの力が違うわけではない。

    stock の最小化はそこから抜け出せる（PE 1.58e6 → -3.24e6 kJ/mol、最大
    8.1 Å 動く）。**プラグインの最小化は同じ系で 1 歩も進まない**（最大
    0.15 Å、PE は +1.02e6 kJ/mol のまま）。重なりを抱えたまま dynamics に
    入ると最初の一歩でカーネルが死に、デストラクタから
    `CUDA_ERROR_LAUNCH_FAILED (719)` を投げて**プロセスが abort する**
    （SIGABRT。子の Python では捕まえられないので、名前の付いた失敗にできない）。

    stock が解いた座標を渡せば、プラグインは同じエネルギーを 6 ppm 以内で返し、
    膜バロスタットが箱を動かしながら走る（3,000 歩を実測）。

    最小化は 1 run に 1 回で、本番（100 ns）の時間には効かない。系の複製は
    最大の系で 3.3 秒。**つまり速さを捨てずに落ちなくなる。**
    """
    import openmm as mm
    from openmm import unit

    def energy_of(context: Any) -> float:
        return float(
            context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoule_per_mole)
        )

    before = energy_of(simulation.context)
    if stock_system is None:
        simulation.minimizeEnergy(maxIterations=MINIMIZE_ITERATIONS)
        jsonio.progress(
            "md_minimized",
            on="backend",
            before_kj=round(before, 1),
            after_kj=round(energy_of(simulation.context), 1),
        )
        return

    # **stock の Context は使い終わったら捨てる。** プラグインの Context と
    # 同時に同じ GPU に載るので、長く持たない。
    start = (
        simulation.context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
    )
    helper_integrator = mm.VerletIntegrator(1.0 * unit.femtosecond)
    helper_integrator.setConstraintTolerance(1e-6)
    platform = simulation.context.getPlatform()
    if platform.getName() == "Reference":
        # 小系の照合でも走行側と同じプラットフォームを使う。
        from openmm import app

        helper = app.Simulation(built.topology, stock_system, helper_integrator, platform)
    else:
        helper = simulation_for(
            built.topology,
            stock_system,
            helper_integrator,
            precision,
            cpu=platform.getName() == "CPU",
        )
    helper.context.setPositions(start * unit.nanometer)
    helper.minimizeEnergy(maxIterations=MINIMIZE_ITERATIONS)
    state = helper.context.getState(getPositions=True, getEnergy=True)
    positions = state.getPositions(asNumpy=True)
    after = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    moved = float(
        np.linalg.norm(positions.value_in_unit(unit.nanometer) - start, axis=1).max() * 10.0
    )
    del helper, helper_integrator, state

    simulation.context.setPositions(positions)
    jsonio.progress(
        "md_minimized",
        on="openmm",
        before_kj=round(before, 1),
        after_kj=round(after, 1),
        handed_to_kj=round(energy_of(simulation.context), 1),
        max_moved_a=round(moved, 3),
        note=(
            "最小化は stock のカーネルで行い、座標をバックエンドに渡した。"
            "調製が建てた側鎖は既存の原子と重なることがあり、プラグインの"
            "最小化はそこから進めない（この関数に実測の経緯）。"
            "handed_to_kj が after_kj と離れていたら、2 つのバックエンドが"
            "同じ座標で違うエネルギーを出していることになる"
        ),
    )


__all__ = ["MINIMIZE_ITERATIONS", "minimize"]
