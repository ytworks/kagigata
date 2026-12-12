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
from typing import Any

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.prep.system import prepare_protein

PDB = Path(__file__).parent.parent / "data" / "complex_touching.pdb"


def _config() -> Config:
    return Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]


#: 補完を起こすために落とす側鎖の原子（原子名, 残基名）。
_STRIP = frozenset(
    {
        ("CG", "LYS"),
        ("CD", "LYS"),
        ("CE", "LYS"),
        ("NZ", "LYS"),
        ("CG", "ARG"),
        ("CD", "ARG"),
        ("NE", "ARG"),
        ("CZ", "ARG"),
        ("NH1", "ARG"),
        ("NH2", "ARG"),
    }
)


def _with_missing_side_chains(path: Path) -> Path:
    """側鎖の末端を落とした受容体。**PDBFixer が建て直す入力になる。**

    実測で重原子 12 個が建つ。追跡しているフィクスチャは 8 件すべて
    `n_atoms_built = 0` なので、補完の経路を検めるにはこれが要る。
    """
    source = Path(__file__).parent.parent / "data" / "receptor.pdb"
    kept = [
        line
        for line in source.read_text(encoding="utf-8").splitlines(keepends=True)
        if not (line.startswith("ATOM") and (line[12:16].strip(), line[17:20].strip()) in _STRIP)
    ]
    path.write_text("".join(kept), encoding="utf-8")
    return path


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


def test_the_added_heavy_atoms_are_reproducible(tmp_path: Path) -> None:
    """**補完する重原子も固定されること**（レビュー指摘 5 巡目 [P2]）。

    `addMissingAtoms` は近接した補完原子を Langevin 積分器で緩和するので、
    積分器の乱数種を設定しないと**同じ入力・同じ種でも重原子が動く**。実測
    （GLP-1R–チルゼパチド、同じ行 ID・既定シードで新規の出力先に 2 回）—
    解析用 PDB の**重原子 139 個が 0.1 Å 以上**ずれ、R:GLN112 の NE2 は
    6.262 Å ずれた。価のエラーで止まる残基も実行ごとに違った。

    `_deterministic_hydrogens` では足りない（あちらが固定するのは Python の
    `random` と CPU のスレッド数で、OpenMM の積分器の種は別である）。

    **確率的な経路は小さなフィクスチャでは走らない。** PDBFixer が
    `integrator.step(200)` を回すのは**補完原子が 0.13 nm より近づいたときだけ**で
    （`addMissingAtoms` の実装）、クランビンの側鎖を 46 残基ぶん落として 142 原子を
    建てても走らなかった（実測。追跡しているフィクスチャ 8 件はそもそも
    `n_atoms_built = 0`）。走るのを確かめられたのは GLP-1R–チルゼパチドだけで、
    1 回の調製に 27 秒かかるので単体テストには入れない。

    だから**種が渡っていること自体**を捕まえる（3 巡目の教訓: 配線の欠陥は
    配線を見るテストでしか落ちない）。併せて、補完が起きる入力で結果が
    再現することも見る。
    """
    from openmm import unit
    from pdbfixer import PDBFixer

    stripped = _with_missing_side_chains(tmp_path / "stripped.pdb")
    config = _config()

    seen: list[Any] = []
    original = PDBFixer.addMissingAtoms

    def spy(self: Any, seed: Any = None) -> Any:
        seen.append(seed)
        return original(self, seed=seed)

    PDBFixer.addMissingAtoms = spy  # type: ignore[method-assign]
    try:
        first = prepare_protein(stripped, config, seed=7, force_cpu=True, align_planar_nh=True)
        random.seed(999)
        second = prepare_protein(stripped, config, seed=7, force_cpu=True, align_planar_nh=True)
        # MD の経路（種なし）は従来どおり渡さない。
        prepare_protein(stripped, config)
    finally:
        PDBFixer.addMissingAtoms = original  # type: ignore[method-assign]

    assert len(seen) == 3, seen
    assert seen[0] is not None, "調製の種が `addMissingAtoms` に渡っていない"
    assert seen[0] == seen[1], "同じ種から違う値が出ている"
    assert seen[2] is None, "MD の経路に種を渡している"

    built = int(first[2].get("n_atoms_built") or 0)
    assert built > 0, "補完が起きていないなら、再現性の側を検めていない"

    left = np.array(first[1].value_in_unit(unit.nanometer), dtype=float)
    right = np.array(second[1].value_in_unit(unit.nanometer), dtype=float)
    assert np.array_equal(left, right), (
        f"同じ種で構造が動いた（最大 {float(np.abs(left - right).max()):.6g} nm、"
        f"補完した重原子 {built} 個）"
    )


def test_the_ring_nh_alignment_is_off_for_md() -> None:
    """**MD の経路には当てない**（対照）。

    あちらは最小化と平衡化で水素が落ち着くので、ここで動かすと既存の軌道の
    出発構造が変わる。当てる理由は「最小化しない」ことそのものである。
    """
    _topology, _unused, info = prepare_protein(PDB, _config())

    assert info["planar_nh_realigned"] == []


def test_input_hydrogens_keep_their_measured_positions(tmp_path: Path) -> None:
    """**入力 PDB にあった水素は動かさない**（レビュー指摘 7 巡目 [P2]）。

    平面の N–H の向き直しは、調製が足した水素と**入力にあった水素の両方**を
    動かしていた。中性子・X 線で精密化した構造を水素ごと渡す利用者がいるので、
    それは測った値を書き換えることになる。

    実測（3INS を水素ごと渡した対照）— B:Leu6 の主鎖 H が入力位置から 0.250 Å
    動き、N–H…O が 139.65° から 160.41° に変わって `Q_strict` が 0 から 1、
    スコアが 0.784382 から 1.0、順位が 7 から 3 になり、**上位 4 検索点の 1 点が
    疎水点から Donor に入れ替わった**。

    ここでは、一度調製した構造の主鎖 H を 1 つだけ二等分線から 0.30 Å ずらして
    入力に使う。**ずらしたまま残ること**が、入力の水素を測った値として扱って
    いることの証拠である。
    """
    from openmm import unit
    from openmm.app import PDBFile

    config = _config()
    topology, positions, _info = prepare_protein(
        PDB, config, seed=7, force_cpu=True, align_planar_nh=True
    )
    with_hydrogens = tmp_path / "with_h.pdb"
    with with_hydrogens.open("w", encoding="utf-8") as handle:
        PDBFile.writeFile(topology, positions, handle)

    lines = with_hydrogens.read_text(encoding="utf-8").splitlines(keepends=True)
    index = next(
        position
        for position, line in enumerate(lines)
        if line.startswith("ATOM") and line[12:16].strip() == "H" and line[21] == "B"
    )
    place = np.array(
        [float(lines[index][30:38]), float(lines[index][38:46]), float(lines[index][46:54])]
    )
    nudged = place + np.array([0.30, 0.0, 0.0])
    lines[index] = (
        lines[index][:30] + f"{nudged[0]:8.3f}{nudged[1]:8.3f}{nudged[2]:8.3f}" + lines[index][54:]
    )
    with_hydrogens.write_text("".join(lines), encoding="utf-8")
    wanted = (lines[index][21], int(lines[index][22:26]))

    topology2, positions2, info = prepare_protein(
        with_hydrogens, config, seed=7, force_cpu=True, align_planar_nh=True
    )
    coordinates = np.array(positions2.value_in_unit(unit.angstrom), dtype=float)
    found = {
        (atom.residue.chain.id, int(atom.residue.id)): coordinates[atom.index]
        for atom in topology2.atoms()
        if atom.element is not None and atom.element.symbol == "H" and atom.name.strip() == "H"
    }
    assert wanted in found, f"主鎖の H が見つからない（{wanted}）"
    moved = float(np.linalg.norm(found[wanted] - nudged))

    assert moved < 1e-3, f"入力の水素を {moved:.4f} Å 動かした（測った値である）"
    # **全部明示されていれば直す対象は無い。**
    assert info["planar_nh_realigned"] == [], info["planar_nh_realigned"]
