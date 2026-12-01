"""最小化を stock のカーネルでやり、その座標をバックエンドに渡すこと。

**守る退行はこれ**: プラグインのバックエンドが「最小化できない」ときに、
重なりを抱えた座標のまま dynamics に入ること。実測ではその一歩でカーネルが
死に、プロセスが SIGABRT で abort した（222,614 原子の膜系）。
修正前のコードは `simulation.minimizeEnergy()` を呼ぶだけだったので、
最小化が効かないバックエンドでは座標が動かない。ここではその状況を
「`minimizeEnergy` が何もしないバックエンド」として作る。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from kagigata.engines.minimize import minimize

openmm = pytest.importorskip("openmm")


@dataclass
class _Built:
    """`run_md` が渡すもののうち、最小化が使う部分だけ。"""

    topology: Any
    positions: Any


def _overlapping_pair() -> tuple[Any, Any, np.ndarray]:
    """重なった 2 原子の系。最小化すれば必ず離れる。"""
    import openmm as mm
    from openmm import app, unit

    system = mm.System()
    force = mm.NonbondedForce()
    force.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    for _ in range(2):
        system.addParticle(40.0 * unit.amu)
        force.addParticle(0.0, 0.34 * unit.nanometer, 1.0 * unit.kilojoule_per_mole)
    system.addForce(force)

    topology = app.Topology()
    chain = topology.addChain("A")
    residue = topology.addResidue("AR", chain)
    for name in ("AR1", "AR2"):
        topology.addAtom(name, app.element.argon, residue)

    positions = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]])
    return system, topology, positions


def _simulation(system: Any, topology: Any, positions: np.ndarray) -> Any:
    import openmm as mm
    from openmm import app, unit

    integrator = mm.VerletIntegrator(1.0 * unit.femtosecond)
    platform = mm.Platform.getPlatformByName("Reference")
    simulation = app.Simulation(topology, system, integrator, platform)
    simulation.context.setPositions(positions * unit.nanometer)
    return simulation


def _distance(simulation: Any) -> float:
    from openmm import unit

    coordinates = (
        simulation.context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
    )
    return float(np.linalg.norm(coordinates[1] - coordinates[0]))


def test_the_stock_minimum_reaches_the_backend_context() -> None:
    """**stock が解いた座標が、走る側の Context に入ること。**

    走る側の `minimizeEnergy` は何もしない（最小化できないバックエンドの代わり）。
    修正前のコードはそれを呼ぶだけだったので、ここで落ちる。
    """
    system, topology, positions = _overlapping_pair()
    stock_system = copy.deepcopy(system)
    simulation = _simulation(system, topology, positions)
    simulation.minimizeEnergy = lambda **_kwargs: None  # type: ignore[method-assign]

    assert _distance(simulation) == pytest.approx(0.05, abs=1e-6)
    minimize(simulation, _Built(topology, positions), stock_system)
    assert _distance(simulation) > 0.2, "stock が解いた座標が渡っていない"


def test_without_a_stock_system_it_minimizes_in_place() -> None:
    """`stock_system` が `None` なら、その場のバックエンドで最小化する。

    stock バックエンドでは複製を取らないので、この経路が本番で使われる。
    """
    system, topology, positions = _overlapping_pair()
    simulation = _simulation(system, topology, positions)

    minimize(simulation, _Built(topology, positions), None)
    assert _distance(simulation) > 0.2
