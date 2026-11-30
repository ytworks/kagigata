"""ポーズの品質管理。**設定にあるのに読む経路が無かった。**

レビュー指摘 [P1] `stages/analyze.py:505`: `qc.max_ligand_rmsd_a` /
`qc.box_margin_a` / `qc.max_zero_contact_fraction` は設定にあるのに、
**どこからも読まれていなかった**。完全に離脱した軌道も `n_runs_qc_pass` の母数に
入り、**結合中の相互作用の占有率を静かに引き下げていた**。

計画 §5 が挙げる 2 つの壊れ方をどちらも止める必要がある:

(a)「リガンドが出て行く前の 2 ns」から自信満々の core ティア表が作られる
(b) 非結合 run を黙って落とすと見かけの合意が水増しされる

(a) は棄却で、(b) は**母数を残すこと**で止める。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kagigata.analysis.pose_qc import (
    RunVerdict,
    centre_excursion,
    judge_run,
    ligand_rmsd_from_start,
    ligand_rmsd_second_half,
    summarise,
)
from kagigata.config.schema import Config


def _positions(n_frames: int, drift_a: float) -> np.ndarray:
    """1 原子のリガンドが直線的に離れていく軌道。"""
    steps = np.linspace(0.0, drift_a, n_frames)
    return np.stack([np.array([[value, 0.0, 0.0]]) for value in steps])


def test_a_run_that_leaves_the_pocket_is_rejected() -> None:
    """**離脱した run を棄却すること。** 放置すると残りの占有率を引き下げる。"""
    config = Config()
    verdict = judge_run(
        "rep0",
        ligand_positions=_positions(100, drift_a=40.0),
        zero_contact_fraction=0.0,
        config=config,
    )
    assert verdict.passed is False
    assert any("RMSD" in reason for reason in verdict.reasons), verdict.reasons
    assert "ligand_rmsd_second_half_a" in verdict.measured


def test_a_stable_run_passes() -> None:
    """動いていない run は通ること（偽の棄却をしない）。"""
    verdict = judge_run(
        "rep0",
        ligand_positions=_positions(100, drift_a=0.1),
        zero_contact_fraction=0.0,
        config=Config(),
    )
    assert verdict.passed is True, verdict.reasons


def test_too_many_contactless_frames_is_rejected() -> None:
    """**接触ゼロのフレームが多い run を棄却する。**

    放置すると、その run の相互作用が「本当に存在しない」として扱われ、
    全占有率を静かに引き下げる。
    """
    verdict = judge_run(
        "rep0",
        ligand_positions=_positions(100, drift_a=0.1),
        zero_contact_fraction=0.5,
        config=Config(),
    )
    assert verdict.passed is False
    assert any("接触ゼロ" in reason for reason in verdict.reasons), verdict.reasons


def test_all_criteria_are_measured_even_after_the_first_violation() -> None:
    """**最初の違反で止めない。** どの基準でどれだけ外れたかを記録に残す。

    「RMSD で落ちた」だけでは、接触ゼロも同時に起きていたのか分からない。
    """
    verdict = judge_run(
        "rep0",
        ligand_positions=_positions(100, drift_a=40.0),
        zero_contact_fraction=0.9,
        config=Config(),
    )
    # 接触ゼロ・投入ポーズからのずれ・後半の落ち着き、の 3 件が出る。
    assert len(verdict.reasons) == 3, verdict.reasons
    assert {
        "zero_contact_fraction",
        "ligand_rmsd_from_start_a",
        "ligand_rmsd_second_half_a",
    } <= set(verdict.measured)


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


def test_the_rejection_rate_keeps_the_denominator() -> None:
    """**棄却を黙って母数から外さない。**

    外すと「見かけの合意が水増しされる」（計画 §5）。3 本投入して 1 本棄却したら、
    母数 3・通過 2・離脱率 1/3 が全部出ること。
    """
    summary = summarise(
        [
            RunVerdict("r0", passed=True),
            RunVerdict("r1", passed=True),
            RunVerdict("r2", passed=False, reasons=("出て行った",)),
        ]
    )
    assert summary["n_runs_submitted"] == 3
    assert summary["n_runs_qc_pass"] == 2
    assert summary["n_runs_rejected"] == 1
    assert summary["rejection_fraction"] == pytest.approx(1 / 3, abs=1e-4)
    assert any(not entry["passed"] for entry in summary["verdicts"]), "理由が残っていない"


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

    verdict = judge_run(
        "rep0", ligand_positions=positions, zero_contact_fraction=0.0, config=config
    )
    assert verdict.passed is False, "別のサイトへ移った run が合格している"
    assert any("投入ポーズ" in reason for reason in verdict.reasons), verdict.reasons
    assert verdict.measured["ligand_rmsd_from_start_a"] == pytest.approx(12.0, abs=1e-4)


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
    assert result["passed"] is False
    assert any("ボックス" in reason for reason in result["reasons"]), result["reasons"]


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

    verdict = judge_run(
        "rep0",
        ligand_positions=positions,
        zero_contact_fraction=0.0,
        config=Config(),
        submitted_positions=submitted,
    )
    assert verdict.passed is False, "平衡化中に 12 Å 動いた run が合格している"
    assert verdict.measured["rmsd_reference"] == "submitted_pose"
    assert verdict.measured["ligand_rmsd_from_start_a"] == pytest.approx(12.0, abs=1e-4)

    # **基準が無いときは、そうと記録に残す**（平衡化中の移動は見えない）。
    without = judge_run(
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
    assert result["passed"] is False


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
