"""参照座標系への復元。**本プロダクトの中核で、最大のリスク。**

計画がこれを「最初に書くテスト」と決めたのは、ここが**目で検証できない唯一の要所**
だから。座標系の取り違えは明らかに壊れるのではなく数 Å ずれる形で失敗し、
PyMOL で見ても「だいたい合っている」ように見えてしまう。だから数値で縛る。

中心にあるのが `test_round_trip_recovers_the_reference_within_0_1_a`。合成軌道は
参照構造に**既知の剛体変換をかけただけ**なので、復元が正しければ座標は厳密に
一致しなければならない。真値を仕込めるのが合成フィクスチャの利点で、実 MD では
この検査そのものが作れない（何が正解か分からない）。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from kagigata.frame import (
    FrameVerdict,
    RigidCore,
    kabsch,
    rigid_core_from_reference,
    rmsd,
    superpose,
    verdict_for,
)
from kagigata.frame.diagnostics import bimodal_split, summarise
from kagigata.frame.rigidcore import MIN_CORE_ATOMS, RigidCoreError
from kagigata.frame.superpose import apply_transform

DATA = Path(__file__).parent.parent / "data"
TOPOLOGY = DATA / "synthetic_topology.pdb"
TRAJECTORY = DATA / "synthetic_rigid.xtc"
TRUTH = DATA / "synthetic_truth.json"

#: 往復の許容誤差。計画が決めた値。XTC は固定小数点で座標を丸めるので、
#: 厳密なゼロにはならない（その丸めが 0.001 Å 程度）。
ROUND_TRIP_TOLERANCE_A = 0.1


def rotation_matrix(axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    theta = math.radians(degrees)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * (skew @ skew)


# --------------------------------------------------------------------------
# Kabsch — 純粋な数値計算
# --------------------------------------------------------------------------
def test_identity_transform_is_recovered() -> None:
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    rotation, translation = kabsch(points, points)
    assert np.allclose(rotation, np.eye(3), atol=1e-10)
    assert np.allclose(translation, 0.0, atol=1e-10)


def test_pure_translation_is_recovered() -> None:
    points = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    shift = np.array([3.0, -2.0, 7.5])
    rotation, translation = kabsch(points, points + shift)
    assert np.allclose(rotation, np.eye(3), atol=1e-10)
    assert np.allclose(translation, shift, atol=1e-10)


def test_pure_rotation_is_recovered() -> None:
    """90 度回転を手計算と照合する。"""
    points = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2.0, 0.5, -1]])
    expected = rotation_matrix(np.array([0, 0, 1.0]), 90.0)
    rotation, translation = kabsch(points, points @ expected.T)
    assert np.allclose(rotation, expected, atol=1e-10)
    assert np.allclose(translation, 0.0, atol=1e-8)


def test_transform_direction_is_mobile_to_reference() -> None:
    """**向きの約束。** 間違えると座標が鏡像になったり変換が逆に当たったりする。"""
    mobile = np.array([[0.0, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]])
    truth_rotation = rotation_matrix(np.array([1.0, 1, 0]), 37.0)
    truth_shift = np.array([-5.0, 2.0, 1.0])
    reference = mobile @ truth_rotation.T + truth_shift

    rotation, translation = kabsch(mobile, reference)
    assert np.allclose(apply_transform(mobile, rotation, translation), reference, atol=1e-9)


def test_rotation_is_never_a_reflection() -> None:
    """**分子では鏡像は別の分子。** det=-1 が出たら静かに壊れる。"""
    rng = np.random.default_rng(7)
    for _ in range(20):
        mobile = rng.normal(size=(8, 3))
        reference = rng.normal(size=(8, 3))  # わざと無関係な点群
        rotation, _ = kabsch(mobile, reference)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)
        assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9)


def test_too_few_points_is_refused() -> None:
    """2 点では回転が一意に決まらない。黙って何か返すより落ちる。"""
    with pytest.raises(ValueError, match="3 点以上"):
        kabsch(np.zeros((2, 3)), np.zeros((2, 3)))


def test_mismatched_shapes_are_refused() -> None:
    with pytest.raises(ValueError, match="形が違う"):
        kabsch(np.zeros((4, 3)), np.zeros((5, 3)))


def test_rmsd_of_identical_points_is_zero() -> None:
    points = np.array([[1.0, 2, 3], [4, 5, 6]])
    assert rmsd(points, points) == pytest.approx(0.0)


def test_rmsd_is_the_root_mean_square() -> None:
    """手計算と照合する。3 点が各 1 Å ずれていれば RMSD は 1 Å。"""
    left = np.zeros((3, 3))
    right = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    assert rmsd(left, right) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# **中心のテスト** — 往復が 0.1 Å 以内
# --------------------------------------------------------------------------
@pytest.mark.skipif(not TRAJECTORY.exists(), reason="合成軌道のフィクスチャが無い")
def test_round_trip_recovers_the_reference_within_0_1_a() -> None:
    """**計画が最初に書くと決めたテスト。**

    合成軌道は参照構造に既知の剛体変換をかけただけなので、内部構造は不変。
    復元が正しければ、全フレームの全原子が参照構造と一致しなければならない。

    最終フレームは 17.5 Å 並進し 58 度回転している。復元せずに座標を読めば
    そのぶんずれるので、このテストは「何もしない実装」では絶対に通らない。
    """
    mda = pytest.importorskip("MDAnalysis")
    universe = mda.Universe(str(TOPOLOGY), str(TRAJECTORY))
    reference = mda.Universe(str(TOPOLOGY)).atoms.positions.copy()
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))

    core = _core_for(reference)
    worst = 0.0
    for frame in universe.trajectory:
        restored, fit = superpose(frame.positions, core.indices, core.reference)
        deviation = np.abs(restored - reference).max()
        worst = max(worst, float(deviation))
        assert fit < ROUND_TRIP_TOLERANCE_A, (
            f"フレーム {frame.frame} のコアのフィットが {fit:.3f} Å"
        )

    assert worst < ROUND_TRIP_TOLERANCE_A, (
        f"全原子の最大ずれが {worst:.3f} Å（許容 {ROUND_TRIP_TOLERANCE_A} Å）"
    )
    assert truth["rigid"]["n_frames"] == len(universe.trajectory)


@pytest.mark.skipif(not TRAJECTORY.exists(), reason="合成軌道のフィクスチャが無い")
def test_without_superposition_the_frames_are_far_off() -> None:
    """**上のテストが何かを守っていることの裏取り。**

    復元しなければ最終フレームは大きくずれる。これを確かめないと、
    往復テストが「そもそも動いていない軌道」を見て通っているだけかもしれない。
    """
    mda = pytest.importorskip("MDAnalysis")
    universe = mda.Universe(str(TOPOLOGY), str(TRAJECTORY))
    reference = mda.Universe(str(TOPOLOGY)).atoms.positions.copy()

    universe.trajectory[-1]
    raw = float(np.abs(universe.atoms.positions - reference).max())
    assert raw > 5.0, f"軌道が動いていない（最大ずれ {raw:.2f} Å）。真値の仕込みを確認せよ"


def _core_for(reference: np.ndarray) -> RigidCore:
    """フィクスチャ用の剛直コア。全重原子を使う（小さな系なのでポケットを切らない）。"""
    mda = pytest.importorskip("MDAnalysis")
    universe = mda.Universe(str(TOPOLOGY))
    atoms = universe.atoms
    return rigid_core_from_reference(
        reference,
        atom_names=[str(name) for name in atoms.names],
        chain_ids=[str(getattr(atom, "segid", "A") or "A") for atom in atoms],
        residue_numbers=[int(resid) for resid in atoms.resids],
        elements=[str(name)[0] for name in atoms.names],
    )


# --------------------------------------------------------------------------
# 剛直コアの選択
# --------------------------------------------------------------------------
def _grid(n: int = 40, spacing: float = 2.0) -> dict[str, object]:
    """検査用の合成タンパク質。主鎖 4 原子 + 側鎖 1 原子の残基を並べる。"""
    positions: list[list[float]] = []
    names: list[str] = []
    chains: list[str] = []
    resids: list[int] = []
    elements: list[str] = []
    for index in range(n):
        base = index * spacing
        for name, element, offset in (
            ("N", "N", 0.0),
            ("CA", "C", 0.4),
            ("C", "C", 0.8),
            ("O", "O", 1.2),
            # 側鎖を 2 原子にしているのは、「主鎖だけでは最小原子数に足りないが
            # 重原子まで緩めれば足りる」場合をテストで作れるようにするため。
            ("CB", "C", 1.6),
            ("CG", "C", 2.0),
            ("HA", "H", 0.2),
        ):
            positions.append([base + offset, offset % 0.7, 0.0])
            names.append(name)
            chains.append("A")
            resids.append(index + 1)
            elements.append(element)
    return {
        "positions": np.array(positions),
        "atom_names": names,
        "chain_ids": chains,
        "residue_numbers": resids,
        "elements": elements,
    }


def test_core_excludes_hydrogens() -> None:
    """水素は位置の決まりが悪く、重ね合わせの土台にならない。"""
    grid = _grid()
    core = rigid_core_from_reference(**grid)  # type: ignore[arg-type]
    chosen = {grid["atom_names"][int(i)] for i in core.indices}  # type: ignore[index]
    assert "HA" not in chosen


def test_core_is_backbone_only_by_default() -> None:
    """**側鎖を入れてはいけない。** 動くものにフィットすると、その動きが座標系の
    回転として吸収され、測りたい動きが消える。"""
    grid = _grid()
    core = rigid_core_from_reference(**grid)  # type: ignore[arg-type]
    chosen = {grid["atom_names"][int(i)] for i in core.indices}  # type: ignore[index]
    assert chosen == {"N", "CA", "C", "O"}
    assert "CB" not in chosen
    assert core.selection["backbone_only"] is True


def test_ligand_is_never_in_the_core() -> None:
    """**リガンドを入れたら測定そのものが壊れる** — リガンドの動きがゼロになる。"""
    grid = _grid()
    ligand = np.arange(0, 6)  # 最初の残基をリガンドに見立てる
    core = rigid_core_from_reference(ligand_indices=ligand, cutoff_a=100.0, **grid)  # type: ignore[arg-type]
    assert not set(core.indices) & set(ligand.tolist())


def test_core_is_limited_to_the_pocket() -> None:
    """**全体でフィットするとポケットが滑る。** 近傍に限ることを確かめる。"""
    grid = _grid(n=40, spacing=2.0)
    core = rigid_core_from_reference(
        pocket_centre=np.array([0.0, 0.0, 0.0]),
        cutoff_a=10.0,
        **grid,  # type: ignore[arg-type]
    )
    far = rigid_core_from_reference(
        pocket_centre=np.array([0.0, 0.0, 0.0]),
        cutoff_a=100.0,
        **grid,  # type: ignore[arg-type]
    )
    assert len(core) < len(far), "カットオフが効いていない"
    assert core.selection["anchored_on"] == "pocket_centre"


def test_core_records_how_it_was_chosen() -> None:
    """provenance に入れる。後から「何に重ねたのか」が分からないと再現できない。"""
    core = rigid_core_from_reference(**_grid())  # type: ignore[arg-type]
    for key in ("cutoff_a", "backbone_only", "n_atoms", "n_residues", "anchored_on"):
        assert key in core.selection


def test_core_lists_its_residues() -> None:
    """出力列 `protein_in_rigid_core` の元になる。"""
    core = rigid_core_from_reference(**_grid(n=5))  # type: ignore[arg-type]
    assert core.residues == ("A:1", "A:2", "A:3", "A:4", "A:5")


def test_too_small_a_core_is_refused() -> None:
    """原子が少ないと回転が一意に決まらない。黙って続けるより落ちる。

    1 残基では主鎖 4 原子・重原子 6 原子で、緩めても最小原子数に届かない。
    """
    with pytest.raises(RigidCoreError, match="剛直コアの原子"):
        rigid_core_from_reference(**_grid(n=1))  # type: ignore[arg-type]


def test_a_small_system_requires_explicit_sidechain_opt_in() -> None:
    """主鎖 8 原子のとき、暗黙に側鎖を使ってはいけない。"""
    grid = _grid(n=2)
    with pytest.raises(RigidCoreError):
        rigid_core_from_reference(**grid)  # type: ignore[arg-type]
    core = rigid_core_from_reference(backbone_only=False, **grid)  # type: ignore[arg-type]
    assert len(core) >= MIN_CORE_ATOMS
    assert core.selection["backbone_only"] is False


def test_core_refuses_mismatched_metadata() -> None:
    grid = _grid(n=5)
    grid["atom_names"] = grid["atom_names"][:-1]  # type: ignore[index]
    with pytest.raises(ValueError, match="atom_names"):
        rigid_core_from_reference(**grid)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# 信頼度の判定
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("fit", "expected"),
    [
        (0.0, FrameVerdict.GREEN),
        (0.5, FrameVerdict.GREEN),
        (0.99, FrameVerdict.GREEN),
        (1.0, FrameVerdict.AMBER),
        (1.9, FrameVerdict.AMBER),
        (2.0, FrameVerdict.RED),
        (10.0, FrameVerdict.RED),
    ],
)
def test_verdict_thresholds(fit: float, expected: FrameVerdict) -> None:
    assert verdict_for(fit) == expected


def test_summarise_reports_the_worst_frame_too() -> None:
    """平均だけ見ると、数フレームだけ大きく外れた run を見逃す。"""
    report = summarise([0.1, 0.1, 0.1, 5.0])
    assert report["max_a"] == pytest.approx(5.0)
    assert report["mean_a"] == pytest.approx(1.325)


def test_summarise_flags_possible_bimodality() -> None:
    """フィットが二峰なら、ポケットが2状態を行き来している合図。

    単一の平均点を出すのが誤りになる場合を拾うための合図で、きちんとした判定は
    stats/cluster.py が行う。
    """
    unimodal = summarise([0.5, 0.52, 0.48, 0.51, 0.49, 0.5, 0.53, 0.47])
    assert unimodal["possibly_bimodal"] is False

    bimodal = summarise([0.2, 0.21, 0.19, 0.2, 3.0, 3.01, 2.99, 3.0])
    assert bimodal["possibly_bimodal"] is True


@pytest.mark.parametrize(
    "values",
    [
        np.linspace(0.5, 2.0, 6),
        np.linspace(0.5, 2.0, 1000),
        np.random.default_rng(13).uniform(0.5, 2.0, 1000),
        np.r_[np.random.default_rng(13).normal(1, 0.15, 500), 10000],
        np.r_[np.ones(81), np.full(19, 3)],
        np.r_[np.ones(50), np.full(50, 1.4999)],
    ],
)
def test_pocket_states_require_a_gap_and_two_populated_modes(values: np.ndarray) -> None:
    from kagigata.analysis.residue_metrics import _pocket_states
    from kagigata.config import Config

    assert summarise(values)["possibly_bimodal"] is False
    result = _pocket_states(values.tolist(), Config())
    assert result["n_states"] == 1
    assert result["threshold_a"] is None
    assert set(result["state_of_frame"].values()) == {0}


def test_single_outlier_does_not_mask_two_modes_or_disappear_from_diagnostics() -> None:
    from kagigata.analysis.residue_metrics import _pocket_states
    from kagigata.config import Config

    values = np.r_[10000.0, np.tile([1.0, 3.0], 500)]
    report = summarise(values)
    assert report["possibly_bimodal"] is True
    assert report["max_a"] == 10000
    assert report["mean_a"] == round(12000 / 1001, 4)
    assert report["verdict"] == "RED"
    result = _pocket_states(values.tolist(), Config())
    assert result["n_states"] == 2
    assert result["threshold_a"] == 2.0
    assert result["fraction_above"] == round(501 / 1001, 4)
    assert list(result["state_of_frame"].values()) == [1] + [0, 1] * 500


def test_bimodal_split_uses_gap_midpoint_and_inclusive_cutoffs() -> None:
    assert bimodal_split([1.0] * 4 + [1.25] + [3.0] * 5) == 2.125
    assert bimodal_split([0.2] * 20 + [0.7] * 80, 0.2) == pytest.approx(0.45)
    assert bimodal_split([0.2] * 20 + [0.7] * 80, 0.21) is None
    assert bimodal_split([1.0] * 3 + [3.0] * 2) is None
    assert bimodal_split([1.0] * 3 + [3.0] * 3 + [np.nan]) is None


def test_bimodal_split_chooses_highest_gain_among_valid_cuts() -> None:
    # 1 と 2 の間は利得 31.104 だが、中心差 1.44 は上側の 3σ に届かない。
    # 2 と 3.1 の間は利得 30.72 で中心差 1.6、下側の 3σ = 1.5 を超える。
    assert bimodal_split([1.0] * 3 + [2.0] * 3 + [3.1] * 2) == pytest.approx(2.55)
    # 両方が有効な場合は群間平方和で選ぶ。
    assert bimodal_split([1.0] * 4 + [2.0] * 2 + [3.2] * 4) == pytest.approx(2.6)


def test_summarise_handles_no_frames() -> None:
    report = summarise([])
    assert report["n_frames"] == 0
    assert report["verdict"] == str(FrameVerdict.RED), "測れていないものを信じない"


# --------------------------------------------------------------------------
# superpose の入口
# --------------------------------------------------------------------------
def test_superpose_applies_the_core_transform_to_every_atom() -> None:
    """**局所フィットの意味。** コアで変換を求め、全原子に当てる。

    ポケットの外が動いても、ポケットの座標はずれない。
    """
    grid = _grid(n=10)
    reference = grid["positions"]  # type: ignore[index]
    core = rigid_core_from_reference(**grid)  # type: ignore[arg-type]

    rotation = rotation_matrix(np.array([0.2, 0.9, 0.3]), 23.0)
    shift = np.array([4.0, -3.0, 8.0])
    moved = reference @ rotation.T + shift  # type: ignore[operator]

    restored, fit = superpose(moved, core.indices, core.reference)
    assert fit < 1e-8, "剛体変換なので厳密に戻るはず"
    assert np.allclose(restored, reference, atol=1e-8)


def test_superpose_refuses_a_mismatched_core() -> None:
    grid = _grid(n=10)
    core = rigid_core_from_reference(**grid)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="合わない"):
        superpose(grid["positions"], core.indices, core.reference[:-1])  # type: ignore[index]


def test_superpose_reports_a_large_fit_when_the_core_deforms() -> None:
    """コアが変形していれば RMSD が大きく出て、座標の品質が下がったと分かる。"""
    grid = _grid(n=10)
    reference = np.asarray(grid["positions"])  # type: ignore[arg-type]
    core = rigid_core_from_reference(**grid)  # type: ignore[arg-type]

    deformed = reference.copy()
    rng = np.random.default_rng(3)
    deformed[core.indices] += rng.normal(scale=2.0, size=(len(core), 3))

    _restored, fit = superpose(deformed, core.indices, core.reference)
    assert fit > 1.0
    assert verdict_for(fit) in {FrameVerdict.AMBER, FrameVerdict.RED}


def test_the_shared_core_is_remapped_for_each_replica(tmp_path: Path) -> None:
    """**退行テスト。保存範囲が違うレプリカで共有コアの番号がずれた。**

    レビュー指摘 [P1]（12 巡目）: 先頭レプリカで作った基準原子の「XTC 内番号」を
    そのまま次のレプリカにも当てていた。同じ物理座標を 10 Å（138 原子）と
    11 Å（193 原子）で保存した 2 本は、単独ではどちらも重ね合わせ RMSD
    0.0047 Å・GREEN・検索 2 点なのに、統合すると 2 本目の RMSD が 5.2627 Å に
    なって棄却され検索 0 点、逆順では `IndexError` になった。

    共有するのは**入力 PDB 上の原子 ID と参照座標**で、ローカル番号は run
    ごとに対応表で引き直す。共通が足りなければ理由を名指しして落ちる。
    """
    import numpy as np

    from kagigata.frame.inputframe import InputFrame
    from kagigata.frame.rigidcore import MIN_CORE_ATOMS, RigidCore, RigidCoreError, core_for_run

    n_input = 40

    class _Run:
        def __init__(self, run_id: str, frame: InputFrame) -> None:
            self.run_id = run_id
            self.input_frame = frame

    def frame_of(local_to_input: dict[int, int]) -> InputFrame:
        return InputFrame(
            input_pdb="x.pdb",
            input_pdb_sha256="",
            atom_map=local_to_input,
            input_positions=np.zeros((n_input, 3)),
            n_topology_atoms=len(local_to_input),
        )

    # 1 本目: 入力の 0..19 を局所 0..19 に。2 本目は保存範囲が広く（30 原子）、
    # **同じ入力原子が別の局所番号**になる（並びが逆）。
    first = _Run("rep0", frame_of({index: index for index in range(20)}))
    second = _Run("rep1", frame_of({index: 29 - index for index in range(30)}))

    core = RigidCore(
        indices=np.arange(MIN_CORE_ATOMS + 3),
        reference=np.arange(3 * (MIN_CORE_ATOMS + 3), dtype=float).reshape(-1, 3),
        residues=tuple(f"A:{index}" for index in range(MIN_CORE_ATOMS + 3)),
        selection={"n_atoms": MIN_CORE_ATOMS + 3},
    )

    # 先頭 run はそのまま。
    assert core_for_run(core, first, first) is core
    # 2 本目は入力 ID を介して引き直され、参照座標が対応したまま移る。
    remapped = core_for_run(core, first, second)
    assert len(remapped.indices) >= MIN_CORE_ATOMS
    # 共有コアの先頭（1 本目の局所 0 = 入力 0）は、2 本目では局所 29 になる。
    assert len(remapped.indices) == len(core.indices)
    assert int(remapped.indices[0]) == 29
    np.testing.assert_allclose(remapped.reference[0], core.reference[0])

    # 共通が足りなければ、理由を名指しして落ちる（単独結果を棄却しない）。
    disjoint = _Run("rep2", frame_of({index: index + 100 for index in range(5)}))
    with pytest.raises(RigidCoreError, match="共通の基準原子"):
        core_for_run(core, first, disjoint)


def test_the_fast_path_checks_the_mapping_not_the_atom_count() -> None:
    """**退行テスト。原子数が同じレプリカで共有コアの照合を省いていた。**

    レビュー指摘 [P1]（13 巡目）: 12 巡目の引き直しには「原子数が一致したら
    そのまま使う」高速経路が付いていた。保存対象の 2 残基が入れ替わった
    **114 原子ずつ**の 2 本では原子数が一致するので照合が省かれ、単独では
    0.0047 Å・検索 2 点なのに併合すると RMSD 4.4329 / 3.5756 Å・検索 0 点に
    なった。高速経路の条件は「基準原子のローカル番号 → 入力 PDB ID の対応が
    先頭 run と一致する」こと。
    """
    import numpy as np

    from kagigata.frame.inputframe import InputFrame
    from kagigata.frame.rigidcore import MIN_CORE_ATOMS, RigidCore, core_for_run

    n = MIN_CORE_ATOMS + 3

    class _Run:
        def __init__(self, run_id: str, local_to_input: dict[int, int]) -> None:
            self.run_id = run_id
            self.input_frame = InputFrame(
                input_pdb="x.pdb",
                input_pdb_sha256="",
                atom_map=local_to_input,
                input_positions=np.zeros((2 * n, 3)),
                n_topology_atoms=len(local_to_input),
            )

    straight = {index: index for index in range(n)}
    # **原子数は同じ（n 個）だが、前半と後半が入れ替わっている。**
    half = n // 2
    swapped = {index: ((index - half) % n) for index in range(n)}
    first = _Run("rep0", straight)
    same_count = _Run("rep1", swapped)

    core = RigidCore(
        indices=np.arange(n),
        reference=np.arange(3 * n, dtype=float).reshape(-1, 3),
        residues=tuple(f"A:{index}" for index in range(n)),
        selection={"n_atoms": n},
    )
    remapped = core_for_run(core, first, same_count)
    # 原子数が同じでも引き直される。局所 0（入力 0）は 2 本目では局所 half。
    assert remapped is not core, "原子数の一致で照合を省いている"
    assert int(remapped.indices[0]) == half
    np.testing.assert_allclose(remapped.reference[0], core.reference[0])

    # 対応が本当に同じレプリカは、そのまま使う（余計な引き直しをしない）。
    plain = _Run("rep2", dict(straight))
    assert core_for_run(core, first, plain) is core
