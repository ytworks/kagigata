"""ポーズの挙動を測る。**判定はしない。**

棄却という概念は無い（計画 §5、オーナー判断 2026-12-01）。run を落とすと、その
run で起きていたことが出力から消え、読み手には「相互作用が無かった」と区別が
付かない。だから**測った値を全部出し、行は必ず出す**。

ここで固定するのは測定そのもの: 投入ポーズ基準と後半基準の RMSD が別の量で
あること、対称等価の入れ替えで膨らまないこと、ボックス逸脱が出ること、
閾値を超えた基準が `exceeded` に名前で残ること（**行を消す根拠ではない**）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kagigata.analysis.pose_qc import (
    centre_excursion,
    ligand_rmsd_from_start,
    ligand_rmsd_second_half,
    measure_run,
)
from kagigata.config.schema import Config


def _positions(n_frames: int, drift_a: float) -> np.ndarray:
    """1 原子のリガンドが直線的に離れていく軌道。"""
    steps = np.linspace(0.0, drift_a, n_frames)
    return np.stack([np.array([[value, 0.0, 0.0]]) for value in steps])


def test_a_run_that_leaves_the_pocket_is_measured_not_dropped() -> None:
    """**離脱した run も測って返すだけ。** 落とさない（計画 §5）。"""
    measurement = measure_run(
        "rep0",
        ligand_positions=_positions(100, drift_a=40.0),
        zero_contact_fraction=0.0,
        config=Config(),
    )
    assert measurement.measured["ligand_rmsd_second_half_a"] > 4.0
    # 超えた基準は記録に残る。**行を消す根拠ではない。**
    assert any("RMSD" in item for item in measurement.exceeded), measurement.exceeded
    assert not hasattr(measurement, "passed"), "判定が残っている"


def test_a_stable_run_has_nothing_to_report() -> None:
    """動いていない run では `exceeded` が空になること。"""
    measurement = measure_run(
        "rep0",
        ligand_positions=_positions(100, drift_a=0.1),
        zero_contact_fraction=0.0,
        config=Config(),
    )
    assert measurement.exceeded == (), measurement.exceeded


def test_the_contactless_fraction_is_measured() -> None:
    """接触ゼロの割合が測って出ること。"""
    measurement = measure_run(
        "rep0",
        ligand_positions=_positions(100, drift_a=0.1),
        zero_contact_fraction=0.5,
        config=Config(),
    )
    assert measurement.measured["zero_contact_fraction"] == pytest.approx(0.5)
    assert any("接触ゼロ" in item for item in measurement.exceeded), measurement.exceeded


def test_all_criteria_are_measured_even_after_the_first_violation() -> None:
    """**最初の超過で止めない。** どの基準でどれだけ外れたかを全部残す。"""
    measurement = measure_run(
        "rep0",
        ligand_positions=_positions(100, drift_a=40.0),
        zero_contact_fraction=0.9,
        config=Config(),
    )
    assert len(measurement.exceeded) == 3, measurement.exceeded
    assert {
        "zero_contact_fraction",
        "ligand_rmsd_from_start_a",
        "ligand_rmsd_second_half_a",
    } <= set(measurement.measured)


def test_the_second_half_reference_is_the_second_half() -> None:
    """**全体の平均を参照にしてはいけない。**

    前半で抜けた run では参照そのものが中間に寄り、RMSD が小さく出る
    （抜けたのに通ってしまう）。後半だけで参照を取れば、後半が安定していれば
    小さく、後半も動いていれば大きく出る。
    """
    # 前半で大きく動き、後半は静止。後半基準なら小さいはず。
    first = np.linspace(0.0, 30.0, 50)
    second = np.full(50, 30.0)
    positions = np.stack([np.array([[value, 0.0, 0.0]]) for value in np.r_[first, second]])
    assert ligand_rmsd_second_half(positions) == pytest.approx(0.0, abs=1e-9)


def test_leaving_the_box_is_detected() -> None:
    """リガンド重心がボックスの外へ出たら、その距離が出ること。"""
    inside = np.stack([np.array([[0.0, 0.0, 0.0]])] * 10)
    outside = np.stack([np.array([[20.0, 0.0, 0.0]])] * 10)
    centre = np.zeros(3)
    edges = np.array([20.0, 20.0, 20.0])
    assert centre_excursion(inside, centre, edges) == pytest.approx(0.0)
    assert centre_excursion(outside, centre, edges) == pytest.approx(10.0)


def test_a_run_that_moves_to_another_site_and_settles_is_rejected() -> None:
    """**退行テスト。別の場所へ 12 Å 動いて安定した run が 0 Å で合格していた。**

    レビュー指摘 [P1] `analysis/pose_qc.py:163`: 基準が後半の自分の平均だけ
    だったので、「落ち着いているか」は測れても「**投入したポーズに居るか**」は
    測れていなかった。別のサイトへ移って別の接触を保つ run は、そこで静止して
    いれば RMSD 0 Å で通る。

    計画 §5 が言う基準は入力ポーズに対する RMSD である。
    """
    config = Config()
    # 前半で 12 Å 移動し、後半は静止。
    first = np.linspace(0.0, 12.0, 50)
    positions = np.stack(
        [np.array([[value, 0.0, 0.0]]) for value in np.r_[first, np.full(50, 12.0)]]
    )

    # 後半基準では落ち着いている（これが通っていた）。
    assert ligand_rmsd_second_half(positions) == pytest.approx(0.0, abs=1e-9)
    # 投入ポーズ基準では 12 Å 動いている。
    assert ligand_rmsd_from_start(positions) == pytest.approx(12.0, abs=1e-6)

    measurement = measure_run(
        "rep0", ligand_positions=positions, zero_contact_fraction=0.0, config=config
    )
    assert measurement.measured["ligand_rmsd_from_start_a"] == pytest.approx(12.0, abs=1e-4)
    assert any("投入ポーズ" in item for item in measurement.exceeded), measurement.exceeded


def test_the_box_check_runs_in_the_production_path() -> None:
    """**退行テスト。本番経路がボックスを判定器に渡していなかった。**

    レビュー指摘 [P1]: `qc.box_margin_a` は設定にあるのに、`pose_qc_of` が
    `box_centre` / `box_edges` を渡していなかったので検査が死んでいた
    （設定にあるのに効かない、というこの製品で繰り返し出ている形）。
    """
    from kagigata.analysis.pose_qc import pose_qc_of

    class _Fingerprint:
        n_frames = 10
        observations = ()

    class _Inputs:
        run_id = "rep0"
        box_centre = (0.0, 0.0, 0.0)
        box_edges = (10.0, 10.0, 10.0)

    class _Template:
        parent_indices = np.array([0])
        molecule = None

    # ボックス（辺 10 Å、中心 0）の外、x = 30 Å にリガンドが居る。
    restored = {index: np.array([[30.0, 0.0, 0.0]]) for index in range(10)}
    result = pose_qc_of(_Inputs(), Config(), _Fingerprint(), restored, _Template())
    assert "box_excursion_a" in result["measured"], (
        "ボックスの検査を通っていない（設定にあるのに効かない）"
    )
    assert result["measured"]["box_excursion_a"] == pytest.approx(25.0)
    assert any("ボックス" in item for item in result["exceeded"]), result["exceeded"]


def test_a_flipped_symmetric_group_does_not_fail_qc() -> None:
    """**対称等価な原子の入れ替わりで偽の棄却をしない**（計画 §5）。

    反転するフェニルや回転するメチルは、素朴な RMSD では動いたように見える。
    クラス内の置換で最小化すれば 0 になる。
    """
    # 2 原子が入れ替わるだけの軌道（同じクラス）。
    start = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    swapped = np.array([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    positions = np.stack([start, start, swapped, swapped])
    heavy = np.array([True, True])

    naive = ligand_rmsd_from_start(positions, heavy=heavy, classes=None)
    assert naive > 2.0, f"素朴な RMSD が動いて見えない（{naive}）。この検査の前提が崩れている"

    corrected = ligand_rmsd_from_start(positions, heavy=heavy, classes=np.array([0, 0]))
    assert corrected == pytest.approx(0.0, abs=1e-9), (
        f"対称等価な入れ替わりで RMSD {corrected} が出ている（偽の棄却になる）"
    )


def test_a_move_during_equilibration_is_caught(tmp_path: Path) -> None:
    """**退行テスト。平衡化中の 12 Å 移動がドリフト 0 Å で合格していた。**

    レビュー指摘 [P1] `analysis/pose_qc.py:92`: 基準が `chosen[0]`
    （**平衡化後の最初の保存フレーム**）だったので、投入位置から平衡化中に
    移った分は見えなかった。保存フレームの間では動いていないので 0 Å。

    基準は**保存した投入配座**にする。
    """
    # 投入ポーズは原点。保存が始まった時点でもう 12 Å 動いている。
    submitted = np.array([[0.0, 0.0, 0.0]])
    positions = np.stack([np.array([[12.0, 0.0, 0.0]])] * 20)

    # 最初の保存フレーム基準では 0 Å（これが通っていた）。
    assert ligand_rmsd_from_start(positions) == pytest.approx(0.0, abs=1e-9)
    # 投入ポーズ基準では 12 Å。
    assert ligand_rmsd_from_start(positions, submitted=submitted) == pytest.approx(12.0, abs=1e-6)

    measurement = measure_run(
        "rep0",
        ligand_positions=positions,
        zero_contact_fraction=0.0,
        config=Config(),
        submitted_positions=submitted,
    )
    assert measurement.measured["rmsd_reference"] == "submitted_pose"
    assert measurement.measured["ligand_rmsd_from_start_a"] == pytest.approx(12.0, abs=1e-4)

    # **基準が無いときは、そうと記録に残す**（平衡化中の移動は見えない）。
    without = measure_run(
        "rep0", ligand_positions=positions, zero_contact_fraction=0.0, config=Config()
    )
    assert without.measured["rmsd_reference"] == "first_saved_frame"


def test_the_submitted_pose_is_read_from_the_saved_conformer(tmp_path: Path) -> None:
    """低分子は入力 PDB にリガンドが無いので、投入ポーズは配座から取る。

    `pose_qc_of` が `inputs.input_conformer` を使うこと（参照座標が NaN の
    ときの唯一の出所）。
    """
    from kagigata.analysis.pose_qc import pose_qc_of

    class _Fingerprint:
        n_frames = 10
        observations = ()

    class _Inputs:
        run_id = "rep0"
        box_centre = None
        box_edges = None
        input_conformer = np.array([[0.0, 0.0, 0.0]])

    class _Template:
        parent_indices = np.array([0])
        molecule = None

    # 保存フレームでは静止しているが、投入ポーズからは 12 Å 離れている。
    restored = {index: np.array([[12.0, 0.0, 0.0]]) for index in range(10)}
    # 参照座標は NaN（低分子なので入力 PDB にリガンドが無い）。
    reference = np.array([[float("nan")] * 3])

    result = pose_qc_of(_Inputs(), Config(), _Fingerprint(), restored, _Template(), reference)
    assert result["measured"]["rmsd_reference"] == "submitted_pose", result["measured"]
    assert result["measured"]["ligand_rmsd_from_start_a"] == pytest.approx(12.0, abs=1e-4)


def test_equivalent_atom_swaps_do_not_inflate_the_second_half_spread() -> None:
    """**退行テスト。交換を補正する前に平均を取っていた。**

    レビュー指摘 [P1] `analysis/pose_qc.py:66`: 後半の揺らぎで、等価原子の
    交換を補正する**前に**フレーム平均を取っていたので、**後半の中で 2 原子が
    入れ替わると両方が中点に置かれ**、どのフレームも中点から離れて見えた
    （実測: 交換だけで 3 Å。レビューの例では 6 Å として棄却された）。

    各フレームを代表配座へ割り当て直してから平均と揺らぎを計算する。
    **本当に動いている分は検出できること**も同時に固定する（偽の合格にしない）。
    """
    base = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    swapped = np.array([[6.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    heavy = np.array([True, True])
    classes = np.array([0, 0])

    # (1) 後半の中で交換だけ → 0 Å。
    only_swap = np.stack([base] * 20 + [base] * 10 + [swapped] * 10)
    assert ligand_rmsd_second_half(only_swap, heavy=heavy, classes=classes) == pytest.approx(
        0.0, abs=1e-9
    ), "交換だけで揺らぎが出ている（偽の棄却になる）"

    # (2) 後半の中で本当に動く → 検出すること。
    shift = np.array([[0.0, 5.0, 0.0], [0.0, 5.0, 0.0]])
    drift = np.stack([base] * 20 + [base] * 10 + [base + shift] * 10)
    moved = ligand_rmsd_second_half(drift, heavy=heavy, classes=classes)
    assert moved > 1.0, f"後半で 5 Å 動いているのに揺らぎ {moved} Å"

    # (3) 交換と移動が同時 → 移動分だけ出ること。
    both = np.stack([base] * 20 + [base] * 10 + [swapped + shift] * 10)
    assert ligand_rmsd_second_half(both, heavy=heavy, classes=classes) == pytest.approx(
        moved, abs=1e-6
    ), "交換が移動分に上乗せされている"


# --------------------------------------------------------------------------
# 低分子の化学が復元できないときは止める（レビュー指摘の致命的なバグ）
# --------------------------------------------------------------------------
def test_a_small_molecule_pose_without_its_sdf_stops_the_analysis(tmp_path: Path) -> None:
    """**SDF が無い低分子ポーズは解析を止める。**

    結合次数と形式電荷は部分集合 PDB から復元できない。黙って進むと
    **化学構造が変わったまま結果が出る**。実測（レビュー指摘）—
    `CC(=O)[O-]`（電荷 −1）が `CC(O)O`（電荷 0）になり、元の `NegIonizable` と
    `ZnBinder` が特徴候補から消え、**元の分子に無い `Donor` が生じた**。
    同じ軌道で ARG22 とのイオン性接触が 1 群から **0 群**になった。

    「電荷と芳香性が失われる」ことは `_ligand_sdf_for` の docstring に以前から
    書いてあったのに、`None` を返して解析を続けていた。
    """
    from kagigata.errors import ErrorCode
    from kagigata.runner.failure import PipelineError
    from kagigata.runner.restore import _ligand_sdf_for

    class Ligand:
        is_protein = False

    class Pose:
        row_id = "r1"
        pose_index = 0
        ligand = Ligand()
        system_dir = tmp_path

    with pytest.raises(PipelineError) as caught:
        _ligand_sdf_for(Pose())
    assert caught.value.code == ErrorCode.RESUME_STATE_MISSING, caught.value.code
    assert "ligand.sdf" in str(caught.value), str(caught.value)


def test_a_protein_ligand_needs_no_sdf(tmp_path: Path) -> None:
    """PPI のリガンドは SDF を要らない（残基テンプレートから正しく復元される）。

    ここを止めると PPI 経路が動かなくなる。
    """
    from kagigata.runner.restore import _ligand_sdf_for

    class Ligand:
        is_protein = True

    class Pose:
        row_id = "r1"
        pose_index = 0
        ligand = Ligand()
        system_dir = tmp_path

    assert _ligand_sdf_for(Pose()) is None


def test_a_small_molecule_pose_with_its_sdf_is_accepted(tmp_path: Path) -> None:
    """SDF があればそれを使う（従来どおり）。"""
    from kagigata.runner.restore import _ligand_sdf_for

    (tmp_path / "ligand.sdf").write_text("placeholder", encoding="utf-8")

    class Ligand:
        is_protein = False

    class Pose:
        row_id = "r1"
        pose_index = 0
        ligand = Ligand()
        system_dir = tmp_path

    assert _ligand_sdf_for(Pose()) == tmp_path / "ligand.sdf"
