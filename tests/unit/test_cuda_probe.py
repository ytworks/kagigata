"""`doctor --require-cuda` の探針が**代表的な系**であることを守る。

これは退行テストである。元の探針は 64 原子・箱 4 nm の周期アルゴンで、**通ったのに
実タンパク質系（約 12,000 原子）が `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` で落ちた**。
その状態で誤った CUDA 構成を 2 回コミットした。

切り分けの実測（ドライバに合わない NVRTC を入れた状態）:

    力を1つだけ残す（どれでも）          落ちる
    力も拘束も無い 12,000 原子の系        落ちる
    64 原子・箱 4 nm                      通る
    64 原子・箱 8 nm                      落ちる   ← 原子数は同じ
    256 原子・箱 4 nm                     落ちる

原因は特定の力ではなく、**小さい系では OpenMM が近傍リストの kernel を作らず NVRTC を
ほとんど通らない**こと。探針を 3,000 原子・箱 8 nm に拡大したら、見逃した構成で実際に
落ちるようになった（確認済み）。

したがってここで守るのは「探針が小さくならないこと」と「実 MD が使う力を持つこと」。
**GPU は要らない**（系を組むだけで、積分はしない）。
"""

from __future__ import annotations

import pytest

from kagigata._cuda_probe import BOX_NM, CHAIN_OFFSETS_NM, N_MOLECULES, _build_system

openmm = pytest.importorskip("openmm")
unit = pytest.importorskip("openmm.unit")

#: 探針の最小規模。これを下回ると NVRTC の経路を通らず、検査が意味を失う。
#: 実測で 256 原子・箱 4 nm は落ちたが、余裕を見て実 MD 相当を要求する。
MIN_PROBE_ATOMS = 1000

#: 箱の最小の一辺（nm）。カットオフ 1.0 nm に対して近傍リストが作られる大きさ。
MIN_BOX_NM = 6.0


@pytest.fixture(scope="module")
def built() -> tuple:
    return _build_system(openmm, unit)


def test_probe_is_large_enough() -> None:
    """探針の規模。**小さくすると検査が無意味になる**のでここで止める。"""
    assert N_MOLECULES * len(CHAIN_OFFSETS_NM) >= MIN_PROBE_ATOMS, (
        f"探針が {N_MOLECULES * len(CHAIN_OFFSETS_NM)} 原子しかない。"
        f"小さい系では OpenMM が近傍リストの kernel を作らず、NVRTC が使える PTX を"
        f"吐けるかを検査できない（実測で 256 原子では通ってしまった）"
    )
    assert BOX_NM >= MIN_BOX_NM, f"箱が {BOX_NM} nm では近傍リストの kernel を通らない"


def test_probe_exercises_the_forces_real_md_uses(built: tuple) -> None:
    """実 MD が使う力と拘束を一通り持つこと。どれか欠けると経路が狭まる。"""
    system, _positions = built
    present = {type(force).__name__ for force in system.getForces()}
    assert present == {
        "HarmonicBondForce",
        "HarmonicAngleForce",
        "PeriodicTorsionForce",
        "NonbondedForce",
        "MonteCarloBarostat",
    }, f"探針の力が変わった: {sorted(present)}"
    assert system.getNumConstraints() == N_MOLECULES, "拘束の kernel を通らない"


def test_probe_uses_pme_not_plain_cutoff(built: tuple) -> None:
    """`PME` であること。`CutoffPeriodic` では FFT と reciprocal space を通らない。"""
    system, _positions = built
    nonbonded = next(
        force for force in system.getForces() if isinstance(force, openmm.NonbondedForce)
    )
    assert nonbonded.getNonbondedMethod() == openmm.NonbondedForce.PME
    # cuPotential が厳密な一致を要求する値。探針と本番で経路を変えない。
    assert nonbonded.getEwaldErrorTolerance() == pytest.approx(5e-4)


def test_box_is_at_least_three_cutoffs(built: tuple) -> None:
    """箱の各辺がカットオフの 3 倍以上（cuPotential の要求）。"""
    system, _positions = built
    vectors = system.getDefaultPeriodicBoxVectors()
    cutoff = 1.0
    for axis, vector in enumerate(vectors):
        edge = vector[axis].value_in_unit(unit.nanometer)
        assert edge >= 3 * cutoff, f"軸 {axis} の辺が {edge} nm"


def test_probe_geometry_sits_at_equilibrium(built: tuple) -> None:
    """初期配置が平衡にあること。

    直線に並べると角度エネルギーが 1 分子あたり約 600 kJ/mol 入り、10 ステップで
    系が飛んで NaN になった（実測）。探針が確かめたいのは「kernel が載るか」で
    あって「ひずんだ系が安定か」ではない。
    """
    system, positions = built
    for index, force in enumerate(system.getForces()):
        force.setForceGroup(index)
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    context.setPositions(positions)
    groups = {
        type(force).__name__: context.getState(getEnergy=True, groups={index})
        .getPotentialEnergy()
        .value_in_unit(unit.kilojoule_per_mole)
        for index, force in enumerate(system.getForces())
    }
    assert groups["HarmonicBondForce"] < 1.0, groups
    assert groups["HarmonicAngleForce"] < 1.0, groups


def test_no_overlapping_atoms(built: tuple) -> None:
    """原子が重なっていないこと。重なると 1e17 kJ/mol になり NaN に落ちる（実測）。"""
    import numpy as np

    _system, positions = built
    points = np.array([[v.x, v.y, v.z] for v in positions])
    # 全対の距離は 3,000 原子だと 9e6 要素で重いので、近傍だけ cKDTree で見る。
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    pairs = tree.query_pairs(r=0.10, output_type="ndarray")
    assert len(pairs) == 0, f"0.10 nm 未満の原子対が {len(pairs)} 組ある"
