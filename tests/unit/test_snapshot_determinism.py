"""調製が再現すること（レビュー指摘 [P1]）。

**OpenMM の水素付加は乱数で初期配置を決める**（`openmm/app/modeller.py` の
`delta = Vec3(random.random(), …)`）。固定しないと同じ入力から違う構造が出る。
レビューの再現: 付属のインスリン例を 3 回流すと検出が 32 / 32 / 31 行になり、
4 点クエリの 1 点が Donor と Hydrophobe のあいだで変わった。

**種だけでは足りなかった**（実測）。種は初期配置を支配して違う種では水素が
2.1 Å 動くが、そのあとの局所最小化が CPU のスレッド数ぶん非決定的で、同じ種でも
10 pm 級の差が残る。種とスレッド数の両方を固定して差 0.0 nm になる。
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.prep.system import prepare_protein

PDB = Path(__file__).parent.parent / "data" / "complex_touching.pdb"


def _config() -> Config:
    return Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]


def _positions(seed: int | None) -> np.ndarray:
    from openmm import unit

    _topology, positions, _info = prepare_protein(PDB, _config(), seed=seed, force_cpu=True)
    return np.array(positions.value_in_unit(unit.nanometer), dtype=float)


def test_the_same_seed_gives_the_same_structure() -> None:
    """**種が同じなら構造が同じ。** 呼び出しの間で `random` を進めても変わらない。

    進めるのは「別のプロセスなら `random` の状態が違う」ことの代わりである
    （状態が漏れ込んでいたらここで落ちる）。
    """
    first = _positions(7)
    random.random()
    random.seed(999)
    second = _positions(7)

    assert np.array_equal(first, second), (
        f"同じ種で差が出た（最大 {float(np.abs(first - second).max()):.6g} nm）"
    )


def test_a_different_seed_gives_a_different_structure() -> None:
    """**種が効いていること。** 効いていなければ上のテストは空振りする。"""
    spread = float(np.abs(_positions(7) - _positions(8)).max())
    assert spread > 0.01, f"種を変えても構造が変わらない（最大 {spread:.6g} nm）"


def test_the_seed_and_the_platform_are_recorded() -> None:
    """**使った種とプラットフォームを来歴に残す。** 残さないと再現できない。"""
    _topology, _unused, info = prepare_protein(PDB, _config(), seed=11, force_cpu=True)

    assert info["hydrogen_seed"] == 11
    assert info["hydrogen_platform"] == "CPU"


def test_the_md_path_is_untouched() -> None:
    """**MD の経路は従来どおり。** 種を渡さなければ何も固定しない。

    固定すると既存の MD 成果物の数値が動くので、ここは意図的に変えていない
    （`ANALYSIS_VERSION` を上げる話になる）。
    """
    _topology, _unused, info = prepare_protein(PDB, _config())

    assert info["hydrogen_seed"] is None
    assert info["hydrogen_platform"] == "auto"


def test_the_global_random_state_is_restored() -> None:
    """**呼び手の乱数列を奪わない。** 種を固定するのは呼び出しのあいだだけ。"""
    random.seed(1234)
    expected = [random.random() for _ in range(3)]

    random.seed(1234)
    _positions(7)
    actual = [random.random() for _ in range(3)]

    assert actual == expected


@pytest.mark.parametrize("seed", [0, -1])
def test_edge_seeds_still_work(seed: int) -> None:
    """境界の種でも落ちないこと（`seed_for` は 1..MAX を返すが、直接渡せる）。"""
    assert _positions(seed).shape[1] == 3
