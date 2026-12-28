"""ポーズの挙動を**測る**。判定はしない。

**棄却という概念は無い**（計画 §5、オーナー判断 2026-12-01）。このプロダクトの
目的はどの相互作用が重要かを**重要順に出す**ことで、run を落とすとその run で
起きていたことが出力から消え、読み手には「相互作用が無かった」と区別が付かない。

ここで測るもの（出力 CSV の列と `provenance.json` に出る）:

- ポケット局所フィット後の**対称性補正済み**リガンド重原子 RMSD
  （投入ポーズ基準 `ligand_rmsd_from_start_a` と後半 50% の `ligand_rmsd_second_half_a`。
  別の量なので両方出す — 投入ポーズの近くで暴れている run と、別の場所で
  静止している run は違う）
- ボックス＋余白からの重心の逸脱（`box_excursion_a`）
- 接触ゼロのフレーム割合（`zero_contact_fraction`）

`qc.*` の 3 閾値は**報告のためだけに使う**。超えた基準は `exceeded` に記録し、
出力 CSV の `flags` に `pose_drifted` として出す。**行は消さない。**
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RunMeasurement:
    """1 本の run で測った値。**判定は持たない。**"""

    run_id: str
    #: 測った値。これが成果物に出る。
    measured: dict[str, Any] = field(default_factory=dict)
    #: 報告用の閾値を超えた基準。**行を消す根拠ではない。**
    exceeded: tuple[str, ...] = ()

    def to_payload(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "measured": self.measured,
            "exceeded": list(self.exceeded),
        }


def graph_permutations(molecule: Any, n_heavy: int) -> np.ndarray | None:
    """立体配置と結合を保つ重原子の置換だけを列挙する。過大な探索では同一対応を使う。"""
    if molecule is None or not 0 < n_heavy <= 512:
        return None
    from rdkit import Chem

    try:
        graph = Chem.RemoveHs(molecule)
        if graph.GetNumAtoms() != n_heavy:
            return None
        matches = graph.GetSubstructMatches(
            graph, uniquify=False, useChirality=True, maxMatches=1025
        )
    except (RuntimeError, ValueError, TypeError):
        return None
    if not matches or len(matches) > 1024:
        return None
    return np.asarray(matches, dtype=int)


def _submitted_coordinates(
    submitted: np.ndarray | None, n: int, heavy: np.ndarray | None
) -> np.ndarray | None:
    if submitted is None:
        return None
    try:
        xyz = np.asarray(submitted, dtype=float)
    except (TypeError, ValueError):
        return None
    if heavy is not None and heavy.size == n and heavy.any():
        if xyz.shape == (n, 3):
            xyz = xyz[heavy]
        n = int(heavy.sum())
    return xyz if xyz.shape == (n, 3) and np.isfinite(xyz).all() else None


def _second_half(
    positions: np.ndarray,
    heavy: np.ndarray | None,
    classes: np.ndarray | None,
    permutations: np.ndarray | None,
    submitted: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    chosen = positions
    if heavy is not None and heavy.size == positions.shape[1] and heavy.any():
        chosen = positions[:, heavy, :]
        if classes is not None:
            classes = classes[heavy]
    reference = _submitted_coordinates(submitted, positions.shape[1], heavy)
    if reference is None:
        reference = chosen[0]
    half = chosen[chosen.shape[0] // 2 :]
    # 旧呼出側が 2 原子だけからなる対を明示したときの互換性。
    # 多原子分子ではクラスだけから独立な入れ替えを推定しない。
    if (
        permutations is None
        and classes is not None
        and len(classes) == 2
        and classes[0] == classes[1]
    ):
        permutations = np.array([[0, 1], [1, 0]])
    if permutations is None or len(permutations) <= 1:
        return half, reference
    aligned = np.empty_like(half)
    for i, frame in enumerate(half):
        candidates = frame[permutations]
        aligned[i] = candidates[np.argmin(np.sum((candidates - reference) ** 2, axis=(1, 2)))]
    return aligned, reference


def ligand_rmsd_second_half(
    positions: np.ndarray,
    *,
    heavy: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    permutations: np.ndarray | None = None,
) -> float:
    """後半の揺らぎ。後半先頭の座標に対して原子対応を選び、平均からの RMSD を測る。"""
    if positions.ndim != 3 or len(positions) < 2:
        return 0.0
    half, _ = _second_half(positions, heavy, classes, permutations, positions[len(positions) // 2])
    return float(np.sqrt(np.mean(np.sum((half - half.mean(axis=0)) ** 2, axis=2), axis=1)).mean())


def ligand_rmsd_from_start(
    positions: np.ndarray,
    *,
    heavy: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    submitted: np.ndarray | None = None,
    permutations: np.ndarray | None = None,
) -> float:
    """復元座標を再フィットせず、投入ポーズからの後半の平均 RMSD を測る。"""
    if positions.ndim != 3 or not len(positions):
        return 0.0
    half, reference = _second_half(positions, heavy, classes, permutations, submitted)
    return float(np.sqrt(np.mean(np.sum((half - reference) ** 2, axis=2), axis=1)).mean())


def centre_excursion(positions: np.ndarray, box_centre: np.ndarray, box_edges: np.ndarray) -> float:
    """リガンド重心がボックスの面からどれだけ外へ出たか（Å）。内側なら 0。"""
    if positions.ndim != 3 or positions.shape[0] == 0:
        return 0.0
    centres = positions.mean(axis=1)
    half = np.asarray(box_edges, dtype=float) / 2.0
    outside = np.abs(centres - np.asarray(box_centre, dtype=float)) - half
    return float(max(0.0, outside.max()))


def measure_run(
    run_id: str,
    *,
    ligand_positions: np.ndarray | None,
    zero_contact_fraction: float,
    config: Any,
    box_centre: np.ndarray | None = None,
    box_edges: np.ndarray | None = None,
    heavy: np.ndarray | None = None,
    symmetry_classes: np.ndarray | None = None,
    permutations: np.ndarray | None = None,
    submitted_positions: np.ndarray | None = None,
) -> RunMeasurement:
    """1 本の run の挙動を測る。**全部の基準を測る。行を消す判定はしない。**

    閾値を超えたものは `exceeded` に名前で残す（報告のため）。「RMSD で超えた」
    だけでは接触ゼロも同時に起きていたのか分からないので、全部測ってから返す。
    """
    reasons: list[str] = []
    measured: dict[str, Any] = {"zero_contact_fraction": round(float(zero_contact_fraction), 4)}

    if zero_contact_fraction > config.qc.max_zero_contact_fraction:
        reasons.append(
            f"接触ゼロのフレームが {zero_contact_fraction:.1%} で上限 "
            f"{config.qc.max_zero_contact_fraction:.1%} を超えた"
        )

    if ligand_positions is not None and ligand_positions.size:
        # (1) **投入したポーズからのずれ。** これが計画 §5 の基準である。
        #
        # レビュー指摘 [P1]: 以前は (2) だけだったので、**別の場所へ 12 Å
        # 動いて、そこで安定した run が RMSD 0 Å で合格した**。
        submitted_positions = _submitted_coordinates(
            submitted_positions, ligand_positions.shape[1], heavy
        )
        measured["rmsd_permutations"] = len(permutations) if permutations is not None else None
        drift = ligand_rmsd_from_start(
            ligand_positions,
            permutations=permutations,
            heavy=heavy,
            classes=symmetry_classes,
            submitted=submitted_positions,
        )
        measured["ligand_rmsd_from_start_a"] = round(drift, 4)
        # **基準が投入ポーズか最初の保存フレームか**を記録に残す。後者だと
        # **平衡化中の移動が見えない**（レビュー指摘 [P1]: 投入位置から
        # 平衡化中に 12 Å 移った run がドリフト 0 Å で合格した）。
        measured["rmsd_reference"] = (
            "submitted_pose" if submitted_positions is not None else "first_saved_frame"
        )
        if drift > config.qc.max_ligand_rmsd_a:
            reasons.append(
                f"投入ポーズからのリガンド RMSD が {drift:.2f} Å で上限 "
                f"{config.qc.max_ligand_rmsd_a:.2f} Å を超えた"
            )
        # (2) **後半で落ち着いているか。** 別の量なので両方出す（投入ポーズの
        # 近くで暴れている run と、別の場所で静止している run は違う）。
        rmsd = ligand_rmsd_second_half(
            ligand_positions, heavy=heavy, classes=symmetry_classes, permutations=permutations
        )
        measured["ligand_rmsd_second_half_a"] = round(rmsd, 4)
        if rmsd > config.qc.max_ligand_rmsd_a:
            reasons.append(
                f"後半のリガンド RMSD が {rmsd:.2f} Å で上限 "
                f"{config.qc.max_ligand_rmsd_a:.2f} Å を超えた"
            )
        if box_centre is not None and box_edges is not None:
            excursion = centre_excursion(ligand_positions, box_centre, box_edges)
            measured["box_excursion_a"] = round(excursion, 4)
            if excursion > config.qc.box_margin_a:
                reasons.append(
                    f"リガンド重心がボックスの外 {excursion:.2f} Å まで出た"
                    f"（許容 {config.qc.box_margin_a:.2f} Å）"
                )

    return RunMeasurement(run_id=run_id, measured=measured, exceeded=tuple(reasons))


def pose_qc_of(
    inputs: Any,
    config: Any,
    fingerprint: Any,
    restored: dict[int, np.ndarray],
    ligand_template: Any,
    reference_positions: np.ndarray | None = None,
    *,
    contact_frames: set[int] | None = None,
) -> dict[str, Any]:
    """この run のポーズの挙動を測る。**判定はしない。**

    接触ゼロの割合は指紋から数える（1 件も相互作用が出なかったフレームの割合）。
    リガンド座標は復元済みのものを使う（並進・回転を除いてあるので、
    「ポケットから出た」と「箱ごと動いた」を混同しない）。

    `reference_positions` は**投入したポーズ**（入力 PDB の座標系）。
    レビュー指摘 [P1]: 渡さないと基準が最初の保存フレームになり、**平衡化中に
    12 Å 移った run がドリフト 0 Å で合格する**（保存が始まる前に動いている
    ので、保存フレームの間では動いていない）。PPI ではリガンド鎖が入力 PDB に
    あるのでそこから、低分子では保存した配座（`ligand.sdf`）から来る。
    """
    n_frames = int(getattr(fingerprint, "n_frames", 0) or 0)
    if n_frames <= 0:
        return {"measured": {}, "exceeded": [], "note": "フレームが無い"}

    with_contact = (
        contact_frames
        if contact_frames is not None
        else {int(observation.frame) for observation in fingerprint.observations}
    )
    zero_fraction = 1.0 - len(with_contact) / n_frames

    indices = np.asarray(ligand_template.parent_indices, dtype=int)
    positions = (
        np.stack([restored[key][indices] for key in sorted(restored)])
        if restored and indices.size
        else None
    )
    # **ボックスを渡す。** 渡さないと `box_excursion_a` が測れない
    # （レビュー指摘 [P1]: 本番経路が渡していなかったので値が出ていなかった）。
    box_centre = getattr(inputs, "box_centre", None)
    box_edges = getattr(inputs, "box_edges", None)
    heavy = _heavy_atoms(ligand_template)
    if heavy is not None and heavy.size != indices.size:
        # テンプレートと部分集合の原子数が合わないなら使わない。
        heavy = None
    # **投入ポーズの座標を基準にする。** 有限でない（低分子で入力 PDB に
    # リガンドが無い）ときは None に落ち、`measure_run` が最初の保存フレームを
    # 使う — そのときは「平衡化中の移動は見えない」と記録に残す。
    submitted = None
    if reference_positions is not None and indices.size:
        try:
            candidate = np.asarray(reference_positions, dtype=float)[indices]
        except (IndexError, ValueError):
            candidate = None
        # **有限性は「対応する重原子」で判定する。**
        #
        # レビュー指摘 [P1]: 全原子で `isfinite().all()` を見ていたので、
        # **PPI で調製時に追加された水素 1 個の参照座標が NaN だと、対応済みの
        # 重原子まで捨てていた**。基準が最初の保存フレームに落ち、重原子が
        # 12 Å 移動した run が RMSD 0 Å で合格した。水素は RMSD に使わない
        # （`heavy` で外す）ので、水素の NaN は基準を捨てる理由にならない。
        if candidate is not None:
            mask = heavy if (heavy is not None and heavy.size == candidate.shape[0]) else None
            checked = candidate if mask is None else candidate[mask]
            if checked.size and np.isfinite(checked).all():
                # 水素の NaN は使わないので 0 に潰す（`heavy` で外れる）。
                submitted = np.nan_to_num(candidate, nan=0.0)
    if submitted is None:
        submitted = _submitted_from_conformer(inputs, indices.size)

    measurement = measure_run(
        inputs.run_id,
        ligand_positions=positions,
        submitted_positions=submitted,
        zero_contact_fraction=zero_fraction,
        config=config,
        box_centre=None if box_centre is None else np.asarray(box_centre, dtype=float),
        box_edges=None if box_edges is None else np.asarray(box_edges, dtype=float),
        heavy=heavy,
        permutations=graph_permutations(
            getattr(ligand_template, "molecule", None), int(heavy.sum())
        )
        if heavy is not None
        else None,
    )
    return measurement.to_payload() | {"n_frames": n_frames}


def _submitted_from_conformer(inputs: Any, n_atoms: int) -> np.ndarray | None:
    """保存した配座（低分子の `ligand.sdf`）から投入ポーズの座標を作る。

    低分子は入力 PDB に存在しないので、参照座標が NaN になる。そのときの
    ただ一つの出所がこれ（`stages/prep_smallmol.py` が入力 PDB の座標系で
    残している）。原子の順序は系の組み立てと一致する。
    """
    conformer = getattr(inputs, "input_conformer", None)
    if conformer is None:
        return None
    values = np.asarray(conformer, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        return None
    # 原子数が合わないなら使わない（対応が取れていない座標を基準にしない）。
    return values if values.shape[0] == n_atoms else None


def _heavy_atoms(ligand_template: Any) -> np.ndarray | None:
    molecule = getattr(ligand_template, "molecule", None)
    if molecule is None:
        return None
    return np.array([atom.GetAtomicNum() > 1 for atom in molecule.GetAtoms()], dtype=bool)


__all__ = [
    "RunMeasurement",
    "centre_excursion",
    "ligand_rmsd_from_start",
    "ligand_rmsd_second_half",
    "measure_run",
    "pose_qc_of",
]
